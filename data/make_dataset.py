"""Build a dataset directory from structure files.

    python -m data.make_dataset --out DATASET_DIR --src DIR_OR_FILE                 # one material per structure file, split 8:1:1
    python -m data.make_dataset --out DATASET_DIR --src STRUCTURE_FILE --frames --n 200   # rattle frames of one structure, split 6:2:2

Writes into DATASET_DIR: pool.jsonl (the ledger, one structure row per line), structures/<id>.extxyz and
dataset_report.md (which structures are usable and why the others are not). Test-purpose structures get no labels:
DFT is computed on the fly when they are evaluated."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data.structures import check_rows, list_structures, make_row, read_row, write_structure

SEED = 20261118
RATTLE = 0.10          # Angstrom: random displacement per atom and direction when rattling frames
MIN_DIST = 1.25        # Angstrom: closest atom pair allowed after rattling
TRAIN_SPLITS = ('train', 'validation')


def min_dist(lat, frac):
    """Closest atom-pair distance (Angstrom) of fractional coordinates in a lattice."""
    pos = frac @ lat
    best = 1e9
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                sh = np.array([sx, sy, sz]) @ lat
                d = np.linalg.norm(pos[:, None] - (pos + sh)[None], axis=-1)
                if sx == sy == sz == 0:
                    np.fill_diagonal(d, 1e9)
                best = min(best, d.min())
    return float(best)


def make_frames(row0, name, n, seed=SEED):
    """Rattle n frames out of one structure, split 6:2:2 (same seed -> identical frames)."""
    a = row0['optimade']
    lat = np.asarray(a['lattice_vectors'], float)
    inv = np.linalg.inv(lat)
    frac = np.asarray(a['cartesian_site_positions'], float) @ inv
    species = a['species_at_sites']
    if min_dist(lat, frac % 1.0) < MIN_DIST:
        raise ValueError(f'atoms of this structure are already closer than {MIN_DIST} Angstrom; rattling would make them overlap')
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    cut = (int(n * 0.6), int(n * 0.8))
    rows = []
    for i in range(n):
        split = 'train' if perm[i] < cut[0] else 'validation' if perm[i] < cut[1] else 'test'
        for _ in range(51):                    # redraw at most 50 times until no pair is closer than MIN_DIST
            f = (frac + rng.uniform(-RATTLE, RATTLE, size=frac.shape) @ inv) % 1.0
            if min_dist(lat, f) >= MIN_DIST:
                break
        else:
            raise ValueError(f'frame {i}: atoms still too close after 50 rattles')
        rows.append(make_row(f'{name}-{i:04d}', lat, species, f @ lat, split))
    return rows


def split_labels(n, seed=SEED):
    """Random splits for n valid structures, train:validation:test about 8:1:1 (with fewer than 3: all train)."""
    nv = max(1, round(n * 0.1)) if n >= 3 else 0
    perm = np.random.default_rng(seed).permutation(n)
    return ['train' if p < n - 2 * nv else 'validation' if p < n - nv else 'test' for p in perm]


def collect(name, src, frames, n):
    """Structure file(s) -> checked rows with splits."""
    if frames:
        row0 = check_rows([read_row(src)])[0]
        return [row0] if not row0['check']['ok'] else check_rows(make_frames(row0, name, n))
    files = list_structures(src)
    rows = [read_row(p) for p in files]
    dup = Counter(r['material_id'] for r in rows)
    for r, p in zip(rows, files):        # same file name in different subdirectories: the parent directory goes into the id
        if dup[r['material_id']] > 1:
            r['material_id'] = f'{p.parent.name}-{p.stem}'
    rows = check_rows(rows)
    good = [r for r in rows if r['check']['ok']]
    for r, s in zip(good, split_labels(len(good))):
        r['split'] = s
    return rows


def report(rows) -> str:
    good = [r for r in rows if r['check']['ok']]
    bad = [r for r in rows if not r['check']['ok']]
    sp = Counter(r['split'] for r in good)
    L = [f'{len(rows)} structures: {len(good)} usable, {len(bad)} unusable.',
         f'Split train / validation / test: {sp["train"]} / {sp["validation"]} / {sp["test"]}', '']
    if good:
        L += ['| Structure | Formula | Atoms | Orbitals | Electrons | Split |', '|---|---|---|---|---|---|']
        L += [f"| {r['material_id']} | {r['formula_pretty']} | {r['check']['natoms']} | {r['check']['nao']} "
              f"| {r['check']['nelec']} | {r['split']} |" for r in good]
    if bad:
        L += ['', 'Unusable:'] + [f"- {r['material_id']}: {r['check']['reason']}" for r in bad]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='dataset directory (created if missing)')
    ap.add_argument('--src', required=True, help='structure file, or a directory of structure files')
    ap.add_argument('--frames', action='store_true', help='rattle frames of the one structure given by --src')
    ap.add_argument('--n', type=int, default=200, help='number of rattled frames (with --frames)')
    args = ap.parse_args()
    if (args.out / 'pool.jsonl').exists():
        raise SystemExit(f'{args.out / "pool.jsonl"} already exists: this dataset was built; use a new directory')
    rows = collect(args.out.name, args.src, args.frames, args.n)      # read everything first: a failure leaves no half-built directory
    for d in ('', 'structures'):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    (args.out / 'pool.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for r in rows:
        if r['check']['ok']:
            write_structure(args.out / 'structures' / f"{r['material_id']}.extxyz", r)
    (args.out / 'dataset_report.md').write_text(report(rows))
    print(f'{args.out}: {report(rows).splitlines()[0]}', flush=True)


if __name__ == '__main__':
    main()
