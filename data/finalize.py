"""Finalize a labeled dataset directory: write the index and the state manifest the trainer reads, and a
ready-to-run training config.

    python -m data.finalize DATASET_DIR [--steps 500000]

Writes: index.json, mmap/manifest.json (train / validation materials with complete labels; test structures are
evaluation only and get no labels), train-config.json (hyperparameters of configs/train-template.json with the
schedule scaled to --steps and the paths of this dataset filled in; the run goes to DATASET_DIR/runs/<name>, pick
another run_name for a second run on the same data). Then loads one material with the trainer's own reader, so a
broken label shows up here and not after the training job has started."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from data.make_dataset import TRAIN_SPLITS

ROOT = Path(__file__).resolve().parents[1]        # repository root (holds configs/train-template.json)
FULL_STEPS = 500000                               # a full training run has at least this many steps; fewer is a pilot
CFG_MODEL = dict(cutoff=6.0, radial=8, lmax=6)    # geometry features of the material cache


def _why(er: Path):
    try:
        return json.loads(er.read_text())['error']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def train_config(dataset_dir, steps=FULL_STEPS) -> dict:
    """Training config for this dataset: hyperparameters of the template, schedule (warmup, logging, probes,
    frozen snapshots) scaled from the template's 20k steps to `steps`, paths filled in. log_every and save_every
    stay as they are (cheap, and a crash then costs at most 1000 steps)."""
    t = json.loads((ROOT / 'configs/train-template.json').read_text())
    k = steps / t['steps']
    d = Path(dataset_dir).resolve()
    t.update(
        run_name=d.name, run_dir=str(d / 'runs' / d.name), resume=True,
        index=str(d / 'index.json'), mmap_cache=str(d / 'mmap' / 'manifest.json'),
        probe_labels_dir=str(d / 'probe_labels'),
        steps=steps, warmup=max(1, round(t['warmup'] * k)),
        print_every=max(1, round(t['print_every'] * k)), probe_every=max(1, round(t['probe_every'] * k)),
        # frozen snapshots only trigger on a save step: align them to save_every slots; always keep the final step
        freeze_steps=sorted({s - s % t['save_every'] for s in (round(f * k) for f in t['freeze_steps'])} - {0} | {steps}))
    return t


def finalize(dataset_dir, steps=FULL_STEPS) -> dict:
    from model.data import TrajectoryDataset
    d = Path(dataset_dir).resolve()
    if not (d / 'pool.jsonl').exists():
        raise SystemExit(f'{d / "pool.jsonl"} not found: not a dataset directory')
    entries = d / 'entries'
    with open(d / 'pool.jsonl') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    labeled = [r for r in rows if r['check']['ok'] and r.get('split') in TRAIN_SPLITS]
    index_rows, manifest, failed, splits = [], [], [], dict(test=[r['material_id'] for r in rows if r.get('split') == 'test' and r['check']['ok']])
    for r in sorted(labeled, key=lambda r: r['material_id']):
        mid, split = r['material_id'], r['split']
        ep = entries / f'{mid}.json'
        if not ep.exists():
            failed.append(dict(mid=mid, error=_why(entries / f'{mid}.error.json') or 'labels not made yet'))
            continue
        ent = json.loads(ep.read_text())
        arch = d / 'archive' / ent['index_row']['directory']
        lost = [p.name for p in (arch / 'states.npz', d / 'probe_labels' / f'{mid}.npz', d / 'mmap' / ent['pfile'],
                                 arch / 'cell.json', arch / 'operators.npz') if not p.exists()]   # the five files the trainer reads
        if lost:
            failed.append(dict(mid=mid, error='label files incomplete: missing ' + ', '.join(lost)))
            continue
        index_rows.append(dict(ent['index_row'], split=split, start_id='perturb'))
        splits.setdefault(split, []).append(mid)
        manifest.append({k: v for k, v in ent.items() if k != 'index_row'})
    n = {s: len(splits.get(s, [])) for s in TRAIN_SPLITS}
    index = dict(schema_version=1, dataset_root=str(d / 'archive'),
                 note='one row per labeled material, train / validation only (test is evaluation only)',
                 trajectories=index_rows)
    index['sha256'] = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()   # TrajectoryDataset checks this fingerprint
    (d / 'index.json').write_text(json.dumps(index) + '\n')
    (d / 'mmap').mkdir(exist_ok=True)
    (d / 'mmap' / 'manifest.json').write_text(json.dumps(dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), source=str(d), dtype='float32',
        note=f'train={n["train"]}, validation={n["validation"]}; test is evaluation only, not included',
        counts=n, paths=manifest)) + '\n')
    if index_rows:      # really load one material with the trainer's reader
        TrajectoryDataset(str(d / 'index.json'), dict(model=CFG_MODEL, cache_materials=1)).material(index_rows[0])
    cfg = train_config(d, steps)
    (d / 'train-config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    return dict(index=d / 'index.json', manifest=d / 'mmap' / 'manifest.json', config=d / 'train-config.json',
                splits=splits, failed=failed, steps=steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset_dir', type=Path)
    ap.add_argument('--steps', type=int, default=FULL_STEPS, help='training steps the schedule is scaled to')
    args = ap.parse_args()
    info = finalize(args.dataset_dir, args.steps)
    sp = info['splits']
    print(f"materials: train {len(sp.get('train', []))}, validation {len(sp.get('validation', []))}, "
          f"test {len(sp.get('test', []))} (evaluation only)", flush=True)
    for f in info['failed']:
        print(f"  left out {f['mid']}: {f['error']}")
    print(f"index:    {info['index']}\nmanifest: {info['manifest']}\nconfig:   {info['config']}", flush=True)
    if args.steps < FULL_STEPS:
        print(f'Note: fewer than {FULL_STEPS} steps is a pilot run, not a full training (full training: at least {FULL_STEPS} steps)')
    if not sp.get('train') or not sp.get('validation'):
        print('Need at least 1 train and 1 validation material with labels before training; see the reasons above.')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
