"""AO conventions of the frozen basis: per-element layout (slots), angular frame and atom Coulomb kernels."""
from functools import lru_cache
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from e3nn import o3
from pyscf import gto
from scipy.linalg import block_diag

from .paths import CONFIGS as ROOT


def inverse_sqrt(matrix):
    values, vectors = np.linalg.eigh(matrix)
    if values.min() <= 1e-10:
        raise ValueError(f"Singular orbital metric: {values.min()}")
    return (vectors * values**-0.5) @ vectors.T


@lru_cache(None)
def harmonic_conversion(l):
    """T makes e3nn function coefficients equal T @ PySCF coefficients."""
    mol = gto.M(atom="He 0 0 0", basis={"He": [[l, [1., 1.]]]},
                charge=2, spin=0, verbose=0)
    rng = np.random.default_rng(1234 + l)
    xyz = rng.normal(size=(100, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    ao = mol.eval_gto("GTOval_sph", xyz)
    sh = o3.spherical_harmonics(l, torch.tensor(xyz), normalize=True,
                               normalization="integral").numpy()
    mapping = np.linalg.lstsq(sh, ao, rcond=None)[0]
    u, singular, vt = np.linalg.svd(mapping)
    transform = u @ vt
    error = np.max(np.abs(sh @ transform * singular.mean() - ao))
    if error > 1e-10:
        raise ValueError(f"Cannot align l={l} spherical harmonics: {error}")
    return transform



class OrbitalBasis:
    """Vocabulary/layout fixed by all 66 elements."""
    def __init__(self, parameters_path=None):
        self.parameters = json.loads(Path(parameters_path or ROOT / "configs/element_parameters.json").read_text())
        reference = json.loads((ROOT/"configs/reference_pbe.json").read_text())
        actual = hashlib.sha256(json.dumps(self.parameters,sort_keys=True).encode()).hexdigest()
        if actual != reference["settings"]["element_parameters_sha256"]:
            raise ValueError("Fixed basis/pseudopotential parameter fingerprint mismatch")
        self.radials = {}
        for spec in self.parameters.values():
            counts = {}
            for shell in spec["basis"]:
                l = shell[0]
                counts[l] = counts.get(l, 0) + len(shell[1]) - 1
            for l, n in counts.items():
                self.radials[l] = max(self.radials.get(l, 0), n)
        self.radials = dict(sorted(self.radials.items()))
        self.slices = {}
        self.dim = 0
        for l, n in self.radials.items():
            self.slices[l] = slice(self.dim, self.dim + n * (2*l+1))
            self.dim += n * (2*l+1)
        self.elements = {gto.charge(e): e for e in self.parameters}

    @lru_cache(None)
    def atomic(self, element):
        # The fictitious zero-electron molecule is only an integral container.
        mol = gto.M(atom=f"{element} 0 0 0", basis={element:self.parameters[element]["basis"]},
                    charge=gto.charge(element), spin=0, unit="Angstrom", verbose=0)
        transforms, slots, counters = [], [], {}
        for shell in range(mol.nbas):
            l, n = mol.bas_angular(shell), mol.bas_nctr(shell)
            for _ in range(n):
                radial = counters.get(l, 0)
                start = self.slices[l].start + radial * (2*l+1)
                slots.extend(range(start, start+2*l+1))
                transforms.append(harmonic_conversion(l))
                counters[l] = radial+1
        angular = block_diag(*transforms)
        W = mol.intor("int1e_ovlp_sph")
        V = angular @ inverse_sqrt(W)
        C = V @ mol.intor("int2c2e_sph") @ V.T
        # An invariant constant scaling preserves Coulomb-induced channel mixing.
        C /= np.trace(C) / len(C)
        return mol, np.array(slots), angular, V, C
