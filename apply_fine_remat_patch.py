#!/usr/bin/env python3
"""fine-grained remat パッチを colabdesign/af/alphafold/model/modules.py に適用する。

変更内容:
  EvoformerIteration.__call__ の 10 個のサブモジュール呼び出しを、
  環境変数 COLABDESIGN_FINE_REMAT=1 のときだけ dropout_wrapper ごと remat で包む。
  （dropout_wrapper は module 実行 + dropout + residual を行う。これを remat 単位にすると
   逆伝播時の再計算ワークスペースが「1 サブモジュール分」になる）

数値への影響: なし（remat は計算順序を変えない。rng は safe_key が明示渡しなので不変）。
"""

path = 'colabdesign/af/alphafold/model/modules.py'
src = open(path).read()

# 1) import に os を追加（既になければ）
if 'import os' not in src.split('class EvoformerIteration')[0]:
    src = src.replace('import functools', 'import functools\nimport os', 1)

# 2) dropout_wrapper の定義直後に fine-grained remat ラッパーを追加
anchor = '''def dropout_wrapper(module,
                    input_act,
                    mask,
                    safe_key,
                    global_config,
                    use_dropout,
                    output_act=None,
                    **kwargs):'''
assert anchor in src, 'dropout_wrapper anchor not found'

helper = '''FINE_REMAT = os.environ.get("COLABDESIGN_FINE_REMAT", "0") == "1"

def fine_remat_wrapper(module,
                       input_act,
                       mask,
                       safe_key,
                       global_config,
                       use_dropout,
                       output_act=None,
                       **kwargs):
  """dropout_wrapper と同じだが、本体を remat で包む（fine-grained checkpointing）。

  COLABDESIGN_FINE_REMAT=1 のときのみ有効。数値は dropout_wrapper と完全一致する
  （remat は計算の再実行であり、rng は safe_key が明示渡しのため不変）。
  """
  def f(input_act, mask, safe_key):
    return dropout_wrapper(module, input_act, mask, safe_key,
                           global_config, use_dropout,
                           output_act=output_act, **kwargs)
  if FINE_REMAT:
    return hk.remat(f)(input_act, mask, safe_key)
  return f(input_act, mask, safe_key)


def dropout_wrapper(module,
                    input_act,
                    mask,
                    safe_key,
                    global_config,
                    use_dropout,
                    output_act=None,
                    **kwargs):'''
src = src.replace(anchor, helper, 1)

# 3) EvoformerIteration.__call__ 内の 10 個の dropout_wrapper_fn 呼び出しを fine_remat_wrapper に置換
#    （EvoformerIteration の __call__ の範囲だけを対象にする）
start = src.index('class EvoformerIteration(hk.Module):')
end = src.index('class EmbeddingsAndEvoformer(hk.Module):')
evo = src[start:end]
n_before = evo.count('dropout_wrapper_fn(')
evo_new = evo.replace('dropout_wrapper_fn(', 'fine_remat_wrapper(')
src = src[:start] + evo_new + src[end:]
print(f'置換した dropout_wrapper_fn 呼び出し: {n_before} 個（EvoformerIteration 内）')

open(path, 'w').write(src)
print('パッチ適用完了')
