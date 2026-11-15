"""Opt-in GSPMD sharding; disabled mode is exactly the upstream computation.

Residue counts need not divide device count: uneven *internal* constraints
are padded by XLA, whereas public inputs/outputs have replicated layouts.
No real/padded residues are added to the biological model or its loss.
"""
import os
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_mesh = None

# A/B switch: restore the original collective layout (batch-partitioned MSA
# row-attention logits, chunked OuterProductMean, unconstrained triangle
# multiplication). Results are numerically equivalent; only speed differs.
LEGACY_LAYOUT = os.environ.get('COLABDESIGN_DIST_LEGACY_LAYOUT', '0') == '1'

def configure(devices):
    global _mesh
    if len(devices) < 2:
        raise ValueError('Model parallelism needs at least two devices')
    _mesh = Mesh(np.asarray(devices), ('residue',))
    return _mesh

def enabled():
    return _mesh is not None

def shard(value, axis):
    if _mesh is None:
        return value
    spec = [None] * value.ndim
    spec[axis] = 'residue'
    return jax.lax.with_sharding_constraint(value, NamedSharding(_mesh, P(*spec)))

def model_jit(fn):
    if _mesh is None:
        return jax.jit(fn)
    replicated = NamedSharding(_mesh, P())
    return ParallelFunction(fn, replicated)


def place_replicated(tree, layout):
    """Avoid unsafe direct peer copies when committing single-GPU inputs.

    On floyd, a GPU0 -> GPU1/2 JAX device_put copied zeros (placement_check.py).
    Already-correct mesh arrays are retained; other arrays go through host memory.
    NCCL transfers inside the executable are configured independently.
    """
    def place(x):
        if isinstance(x, jax.Array) and x.sharding == layout:
            return x
        return jax.device_put(jax.device_get(x), layout)
    return jax.tree_util.tree_map(place, tree)


class ParallelFunction:
    def __init__(self, fn, layout):
        self.layout = layout
        self.fn = jax.jit(fn, in_shardings=layout, out_shardings=layout)

    def __call__(self, *args):
        return self.fn(*place_replicated(args, self.layout))

    def lower(self, *args):
        return self.fn.lower(*place_replicated(args, self.layout))
