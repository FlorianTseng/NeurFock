"""Structure files -> structure rows (Angstrom, OPTIMADE-like dict), plus a check that the structure can be computed.

A row is a plain dict: material_id, formula_pretty, nsites, elements, split, optimade (lattice_vectors,
cartesian_site_positions, species_at_sites, ...). Rows are the ledger of a dataset (pool.jsonl)."""
import time
import warnings
from pathlib import Path

from data.cell import load_tables, maybe_reduce, one_cell, StructureError

SUFFIXES = ('.cif', '.vasp', '.poscar', '.xyz', '.extxyz', '.traj')   # only these suffixes are recognized in a directory (case-insensitive)
VASP_NAMES = ('POSCAR', 'CONTCAR')     # plus file names containing these (uppercase) words
MAX_NAO = 2500                         # above this orbital count the 512-state label file of one material is too big for one GPU


def make_row(mid, lat, species, pos, split):
    """Structure row; lat and pos are in Angstrom."""
    import numpy as np
    lat, pos = np.asarray(lat, float), np.asarray(pos, float)
    els = sorted(set(species))
    return dict(
        material_id=mid,
        formula_pretty=''.join(f'{e}{species.count(e)}' for e in els),
        nsites=len(species), elements=els, split=split,
        optimade=dict(nperiodic_dimensions=3, dimension_types=[1, 1, 1],
                      species=[dict(name=e, chemical_symbols=[e], concentration=[1.0]) for e in els],
                      species_at_sites=list(species),
                      cartesian_site_positions=pos.round(8).tolist(),
                      lattice_vectors=lat.round(8).tolist()))


def list_structures(path) -> list:
    """File -> [itself]; directory -> all supported files inside, including subdirectories, sorted by name."""
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob('*') if p.is_file()
                      and (p.suffix.lower() in SUFFIXES or any(k in p.name for k in VASP_NAMES)))
    raise ValueError(f'Cannot find {path} (neither a file nor a directory)')


def read_row(path) -> dict:
    """Read one structure file (anything ase can read) -> structure row with split=None and a check entry.
    Unreadable or non-3D-periodic files still return a row, with the reason in row['check']."""
    import ase.io
    path = Path(path)
    try:
        frames = ase.io.read(path, index=':')      # multi-frame files: only the last frame is used
    except Exception:                              # ase raises all sorts of errors on a wrong format
        return dict(material_id=path.stem, nsites=0, elements=[],
                    check=dict(ok=False, reason='Cannot read this file: not a recognized structure file',
                               nao=None, nelec=None, natoms=None, seconds=0.0))
    if not frames:
        return dict(material_id=path.stem, nsites=0, elements=[],
                    check=dict(ok=False, reason='No structure in the file', nao=None, nelec=None,
                               natoms=None, seconds=0.0))
    atoms = frames[-1]
    if not atoms.pbc.all() or atoms.cell.volume <= 0:
        return dict(material_id=path.stem, nsites=len(atoms), elements=sorted(set(atoms.get_chemical_symbols())),
                    check=dict(ok=False, reason='Not a 3D periodic structure (no cell or no periodic boundaries)',
                               nao=None, nelec=None, natoms=len(atoms), seconds=0.0))
    if not len(atoms):
        return dict(material_id=path.stem, nsites=0, elements=[],
                    check=dict(ok=False, reason='No atoms in the structure', nao=None, nelec=None,
                               natoms=0, seconds=0.0))
    return make_row(path.stem, atoms.cell.array, atoms.get_chemical_symbols(), atoms.positions, None)


def check_rows(rows) -> list:
    """Add row['check'] (ok / reason, orbital count, electron count, seconds) to each row: the cell builds,
    the electron count is even, and the orbital count is within MAX_NAO."""
    tables = load_tables()
    for row in rows:
        if row.get('check'):
            continue
        t0 = time.time()
        chk = dict(ok=False, reason='', nao=None, nelec=None, natoms=row['nsites'])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                cell = one_cell(maybe_reduce(row)[0], tables)
            chk.update(nao=int(cell.nao_nr()), nelec=int(cell.nelectron))
            if chk['nao'] > MAX_NAO:
                chk['reason'] = f'Too many orbitals ({chk["nao"]}, limit {MAX_NAO})'
            else:
                chk['ok'] = True
        except KeyError as e:
            chk['reason'] = f'Contains an unsupported element {e.args[0]}'
        except StructureError as e:
            chk['reason'] = str(e)
        except Exception as e:
            chk['reason'] = f'Cell build failed: {type(e).__name__}: {str(e)[:120]}'
        chk['seconds'] = round(time.time() - t0, 3)
        row['check'] = chk
    return rows


def write_structure(path, row) -> None:
    """Write a row as extxyz (with cell and periodicity)."""
    import ase
    import ase.io
    a = row['optimade']
    atoms = ase.Atoms(symbols=a['species_at_sites'], positions=a['cartesian_site_positions'],
                      cell=a['lattice_vectors'], pbc=True)
    ase.io.write(str(path), atoms, format='extxyz')
