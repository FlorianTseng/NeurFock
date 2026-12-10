"""Shared helpers of the NeurFock network: a C^2 smooth cutoff envelope, a radial basis
and a per-irrep O(3)-equivariant linear map."""
import math
import torch
from torch import nn


def smooth_cutoff(r: torch.Tensor, cutoff: float) -> torch.Tensor:
    """C^2 smooth quintic polynomial envelope: 1 at r=0, 0 with 0 first/second deriv at r>=cutoff."""
    u = (r / cutoff).clamp(0.0, 1.0)
    u3 = u * u * u
    return 1.0 - 10.0 * u3 + 15.0 * u3 * u - 6.0 * u3 * u * u


class ShiftedRadialBasis(nn.Module):
    """High-resolution radial basis combining dense near-nucleus knots (log/exp-spaced)
    and smooth outer knots, multiplied by C^2 smooth cutoff envelope.

    Unlike BOA's 8 coarse uniform Gaussians (0.85 A spacing, discontinuous at cutoff),
    32 multi-scale Gaussians resolve sharp core/valence v_xc(r) structure down to ~0.08 A.
    """

    def __init__(self, n_rbf: int = 32, cutoff: float = 5.5):
        super().__init__()
        self.n_rbf = int(n_rbf)
        self.cutoff = float(cutoff)
        # Quadratic spacing puts higher resolution near r=0 (nuclear core/valence region)
        t = torch.linspace(0.0, 1.0, n_rbf, dtype=torch.float64)
        centers = cutoff * (0.35 * t + 0.65 * t * t)
        # Adaptive widths proportional to local knot spacing (smooth overlap everywhere)
        diffs = torch.empty_like(centers)
        diffs[0] = centers[1] - centers[0]
        diffs[-1] = centers[-1] - centers[-2]
        diffs[1:-1] = 0.5 * (centers[2:] - centers[:-2])
        widths = (diffs * 1.15).clamp_min(0.08)
        self.register_buffer("centers", centers)
        self.register_buffer("inv_widths", 1.0 / widths)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        """dist: (E,) -> rbf: (E, n_rbf), smoothly vanishing at dist >= cutoff."""
        c = self.centers.to(dtype=dist.dtype, device=dist.device)
        iw = self.inv_widths.to(dtype=dist.dtype, device=dist.device)
        env = smooth_cutoff(dist, self.cutoff)
        g = torch.exp(-((dist[:, None] - c[None, :]) * iw[None, :]).square())
        return g * env[:, None]


class EquivariantLinear(nn.Module):
    """Per-irrep O(3)-equivariant linear map on dict[(l, p) -> Tensor(N, C, 2l+1)]."""

    def __init__(self, in_spec: dict, out_spec: dict, bias_scalar: bool = True):
        super().__init__()
        self.in_spec = dict(in_spec)
        self.out_spec = dict(out_spec)
        self.keys = [k for k in out_spec if k in in_spec and in_spec[k] > 0 and out_spec[k] > 0]
        self.weights = nn.ParameterDict()
        for l, p in self.keys:
            cin, cout = in_spec[(l, p)], out_spec[(l, p)]
            w = nn.Parameter(torch.empty(cout, cin))
            nn.init.normal_(w, std=1.0 / math.sqrt(cin))
            self.weights[f"{l}_{p}"] = w
        self.bias = (
            nn.Parameter(torch.zeros(out_spec[(0, 1)]))
            if (bias_scalar and (0, 1) in self.keys)
            else None
        )

    def forward(self, x: dict) -> dict:
        out = {}
        for l, p in self.keys:
            w = self.weights[f"{l}_{p}"]
            # x[(l,p)]: (N, Cin, 2l+1) -> (N, Cout, 2l+1) via batched GEMM on channel axis
            y = torch.einsum("dc,ncm->ndm", w, x[(l, p)])
            if l == 0 and p == 1 and self.bias is not None:
                y = y + self.bias[None, :, None]
            out[(l, p)] = y
        return out
