"""Shared building blocks of the NeurFock network.

The network itself is `NeurFockBOALiteNet` (see `ao_integral.py`); this module holds the
node specification, the batch container, a cache proxy and the config-driven constructor.
"""
from dataclasses import dataclass
import torch

from .graph import GeometryCache


DEFAULT_NODE_SPEC = {
    (0, 1): 64,
    (1, -1): 32,
    (1, 1): 16,
    (2, 1): 24,
    (2, -1): 12,
    (3, -1): 16,
    (3, 1): 8,
    (4, 1): 8,
}


def parse_node_spec(cfg_spec=None) -> dict:
    if not cfg_spec:
        return dict(DEFAULT_NODE_SPEC)
    out = {}
    for k, v in cfg_spec.items():
        if isinstance(k, tuple):
            out[(int(k[0]), int(k[1]))] = int(v)
        else:
            # e.g. "0e", "1o", "2e"
            l = int(k[:-1])
            p = 1 if k[-1] == 'e' else -1
            out[(l, p)] = int(v)
    return out


@dataclass
class E3Batch:
    materials: list
    currents: list
    h_atoms: dict
    z_atoms: torch.Tensor
    dtype: torch.dtype


class _FieldHeadCacheProxy:
    """Exposes .clear_edge_cache() on model.field_head."""

    def __init__(self, head, geom_cache: GeometryCache):
        self._head = head
        self._cache = geom_cache

    def clear_edge_cache(self):
        self._cache.clear()

    def __getattr__(self, name):
        return getattr(self._head, name)


def make_e3_model(basis, config: dict, device):
    """Build the NeurFock network from a training config (dict with a 'model' section)."""
    mcfg = dict(config['model'])
    arch = str(mcfg.pop('arch', 'e3_ao')).lower()
    if arch != 'e3_ao':
        raise ValueError(f"unsupported model arch: {arch!r} (this repository has the NeurFock network, 'e3_ao')")

    # Keep IEEE fp32 exact (no TF32 rounding noise for equivariance & fine potentials)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

    from .ao_integral import NeurFockBOALiteNet
    return NeurFockBOALiteNet(basis=basis, **mcfg).to(device)
