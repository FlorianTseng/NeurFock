"""Build the pyscf cell and the Material for a fresh structure (prediction on a structure without a label archive)."""
import json

import numpy as np
import torch
from scipy.linalg import block_diag

from .basis import OrbitalBasis
from .data import Material
from .geometry import periodic_geometry
from .paths import CONFIGS
from .physics import metric_factors

LABEL_KE = 200.0     # ke_cutoff (Ha) the training labels are produced with


def make_pbc_cell(elements, positions, lattice, ke=LABEL_KE):
    """pyscf Cell with the frozen basis / pseudopotentials (lengths in Angstrom, ke_cutoff in Ha)."""
    from pyscf.pbc import gto as pbcgto
    params = json.loads((CONFIGS / 'configs/element_parameters.json').read_text())
    atom = [[e, list(map(float, p))] for e, p in zip(elements, positions)]
    els = sorted(set(elements))
    cell = pbcgto.Cell(atom=atom, a=np.asarray(lattice, dtype=float), unit='Angstrom',
                       basis={e: params[e]['basis'] for e in els},
                       pseudo={e: params[e]['pseudo'] for e in els}, verbose=0)
    cell.ke_cutoff = ke
    cell.precision = 1e-8
    cell.build()
    return cell


def make_material(basis, material_id, elements, positions, lattice, nelectron,
                  overlap, hcore, config):
    """Material for a fresh geometry; `config` needs config['model'] with cutoff / radial / lmax
    (cutoff 6.0, radial 8, lmax 6 for the released weights)."""
    atomic = [basis.atomic(e) for e in elements]
    angular = torch.tensor(block_diag(*[a[2] for a in atomic]), dtype=torch.float64)
    slots = torch.tensor(np.concatenate(
        [a[1] + i * basis.dim for i, a in enumerate(atomic)]), dtype=torch.long)
    s = torch.tensor(np.asarray(overlap), dtype=torch.float64)
    h = torch.tensor(np.asarray(hcore), dtype=torch.float64)
    root, invroot = metric_factors(s)
    d = basis.dim
    embedding = torch.zeros(len(elements) * d, len(s), dtype=torch.float64)
    embedding[slots, torch.arange(len(s))] = 1

    def static_blocks(matrix):
        matrix = matrix / (matrix.norm() / len(matrix) ** .5).clamp_min(1e-10)
        full = embedding @ matrix @ embedding.T
        return full.reshape(len(elements), d, len(elements), d).permute(0, 2, 1, 3)

    geometry, _ = periodic_geometry(elements, positions, lattice,
                                    config['model']['cutoff'], config['model']['radial'],
                                    config['model']['lmax'])
    return Material(material_id, elements, nelectron, s, angular, slots,
                    torch.tensor(positions, dtype=torch.float64),
                    torch.tensor(lattice, dtype=torch.float64),
                    torch.tensor([a[0].atom_charge(0) for a in atomic], dtype=torch.long),
                    static_blocks(angular @ s @ angular.T),
                    static_blocks(angular @ invroot @ h @ invroot @ angular.T),
                    geometry,
                    angular @ root @ angular.T, angular @ invroot @ angular.T,
                    angular @ s @ angular.T, angular @ h @ angular.T)
