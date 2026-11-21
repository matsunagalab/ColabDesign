"""Multi-GPU (jax.sharding / GSPMD) support for AfDesign.

floyd の P2P 直接コピーは破損するため、以下のルールで回避する（2026-11-12 検証済み）:
  1. NCCL_P2P_DISABLE=1 を必ず付ける（NCCL は SHM 経由で正しく動く）
  2. pjit 領域に入る全入力はホスト経由でレプリカ配置する（device_put(np, sh_rep)）
  3. 計算内の通信は with_sharding_constraint 経由で GSPMD/NCCL に任せる

env vars:
  COLABDESIGN_SHARD=1        有効化
  COLABDESIGN_SHARD_NDEV=2   使用デバイス数（default 2）

呼び出し側の要件:
  CUDA_VISIBLE_DEVICES=0,2 NCCL_P2P_DISABLE=1 PYTHONPATH=/home/shio/ColabDesign
"""
import os
import numpy as np
import jax

enabled = os.environ.get("COLABDESIGN_SHARD", "0") == "1"
ndev = int(os.environ.get("COLABDESIGN_SHARD_NDEV", "2"))

if enabled:
  from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
  _devs = np.array(jax.devices()[:ndev]).reshape(ndev, 1)
  mesh = Mesh(_devs, ("dev", "rep"))
  # 全リーフ レプリカ配置（入力ステージング・重み用）
  sh_rep = NamedSharding(mesh, P())
  # pair 活性化 (N_res, N_res, C_z) の残基軸分割
  sh_pair = NamedSharding(mesh, P("dev", None, None))
else:
  mesh = None
  sh_rep = None
  sh_pair = None


def constrain_pair(x):
  """pair 活性化を残基軸で GPU 分割に制約（分割不能サイズなら何もしない）"""
  if not enabled or x is None:
    return x
  if x.shape[0] % ndev != 0:
    return x
  from jax.lax import with_sharding_constraint
  return with_sharding_constraint(x, sh_pair)


def _stage_leaf(x):
  """1リーフをホスト経由でレプリカ配置にする（P2P 直接コピーを回避）"""
  if isinstance(x, (jax.Array, np.ndarray)):
    host = np.asarray(jax.device_get(x))
    return jax.device_put(host, sh_rep)
  if isinstance(x, (bool, int, float)):
    return jax.device_put(x, sh_rep)
  return x  # その他（str 等）はそのまま


def stage_rep(tree):
  """pytree の全配列リーフをホスト経由でレプリカ配置にステージングする"""
  if not enabled:
    return tree
  return jax.tree_util.tree_map(_stage_leaf, tree)
