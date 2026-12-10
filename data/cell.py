"""pyscf cell of a structure row with the frozen basis and pseudopotentials (DZVP-MOLOPT-SR-GTH + GTH-PBE)."""
import json

import numpy as np

from model.paths import CONFIGS

ELEMENT_PARAMETERS = CONFIGS / 'configs/element_parameters.json'
KE_CUTOFF = 200.0        # Ha; kinetic-energy cutoff of the FFT grid (training labels and generic crystals)
PRECISION = 1e-8
# A strongly skewed lattice is replaced by its Minkowski-reduced form: the same crystal on a much smaller
# FFT grid (labels are the same either way; the ratio compares the two grid sizes at KE_CUTOFF).
REDUCE_RATIO = 1.5


class StructureError(ValueError):
    """The structure cannot be used (not 3D-periodic, partial occupancy, odd electron count)."""


def load_tables():
    return json.loads(ELEMENT_PARAMETERS.read_text())


def maybe_reduce(row):
    """Minkowski-reduce the lattice when the reduced cell needs at least REDUCE_RATIO times fewer grid points.
    The original lattice and the reduction are kept inside the returned row."""
    from ase.geometry import minkowski_reduction
    from pyscf.data import nist
    from pyscf.pbc.tools import pbc as pbctools
    a = row['optimade']
    L = np.asarray(a['lattice_vectors'], float)
    R, U = minkowski_reduction.minkowski_reduce(L)
    mesh = lambda lat: np.prod(pbctools.cutoff_to_mesh(np.asarray(lat) / nist.BOHR, KE_CUTOFF))
    ratio = float(mesh(L) / mesh(R))
    if not np.isfinite(ratio) or ratio < REDUCE_RATIO:
        return row, ratio, False
    frac = np.asarray(a['cartesian_site_positions'], float) @ np.linalg.inv(R)
    cart_w = (frac % 1.0) @ R          # wrapped into the reduced cell, atom order unchanged
    r = dict(row, optimade=dict(
        a, lattice_vectors=np.asarray(R).tolist(),
        cartesian_site_positions=cart_w.tolist(),
        lattice_vectors_original=L.tolist(),
        minkowski_reduction=dict(mesh_ratio=round(ratio, 2), U=np.asarray(U).tolist())))
    return r, ratio, True


def one_cell(row, tables):
    """Structure row (OPTIMADE-like dict, Angstrom) -> pyscf Cell with the frozen basis."""
    from pyscf.pbc import gto as pgto
    a = row['optimade']
    if a.get('nperiodic_dimensions') != 3 or not all(d == 1 for d in a['dimension_types']):
        raise StructureError('not a 3D periodic structure')
    for sp in a['species']:
        if sp['chemical_symbols'] != [sp['name']] or sp['concentration'] != [1.0]:
            raise StructureError(f"partial occupancy on element {sp['name']} is not supported")
    atoms = [(sp, list(xyz)) for sp, xyz in zip(a['species_at_sites'], a['cartesian_site_positions'])]
    cell = pgto.Cell(atom=atoms, a=a['lattice_vectors'], unit='Angstrom', basis={}, pseudo={}, verbose=0)
    cell.ke_cutoff = KE_CUTOFF
    cell.precision = PRECISION
    for el in sorted(set(a['species_at_sites'])):
        cell.basis[el] = tables[el]['basis']
        cell.pseudo[el] = tables[el]['pseudo']
    cell.build()
    if cell.nelectron % 2:
        raise StructureError(
            f'odd electron count ({cell.nelectron}; valence electrons only, core electrons are in the '
            'pseudopotential): only closed-shell structures are supported')
    return cell
