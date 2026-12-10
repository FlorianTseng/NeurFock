"""NeurFock trainer (single-GPU or DDP).

Reads the dataset (index + mmap density-matrix cache + probe labels) produced by the data
pipeline, and writes checkpoints and logs under `run_dir` (default: runs/<run_name>/).

Per step: states are drawn in pairs (two states of the same material); the loss is the MSE of
the predicted v_xc at the probe points plus the MSE of the predicted difference between the two
states. Checkpoints: `best.pt` (lowest validation probe MSE), `best_diff.pt` (lowest validation
difference error; this is the one used for prediction), `last.pt` (resume), `step<N>.pt`.

Single GPU:  python -m nf_e3.train_ddp --config <config.json> --device cuda
Multi GPU:   torchrun --standalone --nproc_per_node=<N> -m nf_e3.train_ddp --config <config.json> --device cuda
"""
import argparse
import datetime
import json
import math
import os
import random
import shutil
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]     # relative paths in the config resolve against this
_THIS_DIR = str(Path(__file__).resolve().parent)
# nf_e3/model.py must not shadow the top-level `model` package when invoked as a script
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != _THIS_DIR]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.data import read_json, write_json, TrajectoryDataset
from pyscf.data import nist

from nf_e3.model import make_e3_model


def append(path, value):
    with open(path, 'a') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')


def probe_indices(paths, n=16):
    """Indices (into `paths`) of up to n evenly spaced entries for periodic validation."""
    idxs = np.linspace(0, len(paths) - 1, n).astype(int)
    return list(dict.fromkeys(idxs.tolist()))


class MaterialGPU:
    """One .to(device) per material object, LRU-evicted."""

    def __init__(self, capacity=64):
        self.d = OrderedDict()
        self.cap = capacity

    def get(self, m, device):
        hit = self.d.get(m.material_id)
        if hit is not None and hit[0] is m:
            self.d.move_to_end(m.material_id)
            return hit[1]
        if hit is not None:
            # The host object was rebuilt by the dataset LRU: content-equal, so reuse the device copy
            self.d.move_to_end(m.material_id)
            return hit[1]
        g = m.to(device)
        self.d[m.material_id] = (m, g)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return g


class MMStates:
    """Memory-mapped f32 state array -> fp64 torch tensor on slice."""

    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, k):
        return torch.tensor(self.arr[k]).double()


class PerturbStore:
    """Read-only per-material state (density matrices) + probe-label store."""

    def __init__(self, config, split, tds, max_paths=48):
        self.config = config
        self.tds = tds
        self.split = split
        self.max_paths = max_paths
        self.paths = []
        self.by_material = defaultdict(list)
        self.skipped = defaultdict(int)
        mc = _resolve(config['mmap_cache'])
        if not mc.exists():
            raise SystemExit(f'mmap_cache not found: {mc}')
        mm = read_json(mc)
        self.mmap_dir = mc.parent
        for r in mm['paths']:
            if 'error' in r:
                self.skipped['manifest_error'] += 1
                continue
            if r.get('split') != split:
                self.skipped['other_split'] += 1
                continue
            mid = r['mid']
            cand = tds.by_material.get(mid)
            if not cand:
                self.skipped['no_index_row'] += 1
                continue
            row = dict(cand[0])
            row['start_id'] = 'perturb'
            self.paths.append((row, r))
            self.by_material[mid].append(len(self.paths) - 1)
        self.cache = OrderedDict()
        self._probe_res = {}
        self._pf_pool = ThreadPoolExecutor(max_workers=8)
        self._pf = {}

    def __len__(self):
        return len(self.paths)

    def _load_entry(self, i):
        row, rec = self.paths[i]
        m = self.tds.material(row)
        d = dict(
            material=m,
            E=rec['E'],
            F_scale=rec['F_scale'],
            P=MMStates(np.load(self.mmap_dir / rec['pfile'], mmap_mode='r')),
        )
        pd = _resolve(self.config['probe_labels_dir'])
        mid = row['parent_material_id']
        res = self._probe_res.get(mid)
        if res is None:
            z = np.load(pd / f'{mid}.npz')
            xyz_A = np.asarray(z['probe_xyz'], dtype=np.float64) * nist.BOHR
            res = torch.tensor(xyz_A, dtype=torch.float64)
            self._probe_res[mid] = res
        d['probe_xyz_A'] = res
        d['probe_vals'] = np.asarray(np.load(pd / f'{mid}.npz')['vals'][:, :, 0])
        return d

    def preload_window(self, rows):
        rows = set(rows)
        if len(rows) > self.max_paths:
            rows = set(sorted(rows)[:self.max_paths])
        for k in [k for k in self._pf if k not in rows]:
            self._pf.pop(k)
        for i in rows:
            if i not in self.cache and i not in self._pf:
                self._pf[i] = self._pf_pool.submit(self._load_entry, i)

    def _entry(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        f = self._pf.pop(i, None)
        entry = f.result() if f is not None else self._load_entry(i)
        self.cache[i] = entry
        while len(self.cache) > self.max_paths:
            self.cache.popitem(last=False)
        return entry

    def state(self, i, k):
        e = self._entry(i)
        k = min(k, len(e['E']) - 1)
        return e, k


def _resolve(path) -> Path:
    """Paths in the config are absolute, or relative to the repository root (the trainer can be started from anywhere)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _vmrss_mb():
    try:
        with open('/proc/self/status') as f:
            for ln in f:
                if ln.startswith('VmRSS:'):
                    return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    ddp = int(os.environ.get('WORLD_SIZE', '1')) > 1
    if ddp:
        import torch.distributed as dist
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
        args.device = f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
        torch.cuda.set_device(args.device)
    else:
        rank, world = 0, 1
    is_main = rank == 0

    config = read_json(args.config)
    run_name = config['run_name']
    run_dir = Path(config['run_dir']) if 'run_dir' in config else (REPO_ROOT / 'runs' / run_name)
    if is_main or not ddp:
        if run_dir.exists() and not config.get('resume', False):
            raise SystemExit(f'run dir exists: {run_dir} — set resume:true or use a new run_name')
        run_dir.mkdir(parents=True, exist_ok=True)
    if ddp:
        torch.distributed.barrier()
    if is_main:
        write_json(run_dir / 'config.json', config)

    seed = int(config.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # The dataset cache key uses these geometry settings (neighbour cutoff / radial basis / lmax)
    tds_cfg = dict(config)
    tds_cfg['model'] = dict(cutoff=6.0, radial=8, lmax=6)
    full_index = read_json(_resolve(config['index']))
    tds = TrajectoryDataset(full_index, tds_cfg)

    train_store = PerturbStore(config, 'train', tds, max_paths=config.get('cache_paths', 64))
    val_store = PerturbStore(config, 'validation', tds, max_paths=24)
    if is_main:
        print(json.dumps(dict(
            arch='e3_ao',
            run_name=run_name,
            train_paths=len(train_store),
            val_paths=len(val_store),
            skipped=dict(train_store.skipped),
        )), flush=True)

    model = make_e3_model(tds.basis, config, args.device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    if is_main:
        print(f'NeurFock trainable params: {n_params:,} (precision={model.precision})', flush=True)

    opt = torch.optim.AdamW(
        params,
        lr=config['learning_rate'],
        weight_decay=config.get('weight_decay', 1e-6),
    )

    w_probe = float(config['loss'].get('w_probe', 1.0))
    w_diff_abs = float(config['loss'].get('w_diff_abs', 1.0))

    batch_n = int(config.get('batch', 48))
    micro = int(config.get('microbatch', 12))
    if micro % 2:
        raise SystemExit('microbatch must be even (states are drawn in pairs)')
    window = int(config.get('batch_window', 48))
    window_lifetime = max(1, (window * 14) // max(batch_n, 1))

    rng = np.random.default_rng(seed)
    pyrng = random.Random(seed)

    probe_train = probe_indices(train_store.paths)
    probe_val = probe_indices(val_store.paths)

    dev = args.device
    matgpu = MaterialGPU(config.get('matgpu_capacity', 64))

    def run_probes(step):
        model.eval()
        out = []
        with torch.no_grad():
            for split, store, idxs in (('train', train_store, probe_train),
                                       ('validation', val_store, probe_val)):
                for i in idxs:
                    try:
                        e, _ = store.state(int(i), 0)
                        m = e['material'].to(dev)
                        px = e['probe_xyz_A'].to(dev)
                        P0 = e['P'][0].to(dev)
                        _, vb0 = model([m], [P0])
                        vh0 = model.probe_field([m], vb0, [px])[0]
                        v0 = torch.tensor(np.asarray(e['probe_vals'][0]), dtype=torch.float64, device=dev)
                        lp = float((vh0 - v0).square().mean())
                        lrel = float(
                            (vh0 - v0).square().mean().sqrt() / v0.square().mean().sqrt().clamp_min(1e-30)
                        )

                        kk = len(e['probe_vals']) - 1
                        Pk = e['P'][kk].to(dev)
                        _, vbk = model([m], [Pk])
                        vhk = model.probe_field([m], vbk, [px])[0]
                        vk = torch.tensor(np.asarray(e['probe_vals'][kk]), dtype=torch.float64, device=dev)
                        dv_hat = vhk - vh0
                        dv = vk - v0
                        dh, dr = dv_hat - dv_hat.mean(), dv - dv.mean()
                        diff_rel = float(
                            (dh - dr).square().mean().sqrt()
                            / dr.square().mean().sqrt().clamp_min(1e-30)
                        )
                        out.append(dict(split=split, path_idx=int(i), l_probe=lp, l_probe_rel=lrel,
                                        l_probe_diff_rel=diff_rel))
                    except Exception as ex:  # noqa: BLE001
                        out.append(dict(split=split, path_idx=int(i), error=repr(ex)[:120]))
        model.clear_cache()
        model.train()
        agg = {}
        for split, store_, idxs_ in (('train', train_store, probe_train),
                                     ('validation', val_store, probe_val)):
            def _col(name):
                return [x[name] for x in out if x['split'] == split and name in x]
            pp = _col('l_probe')
            pr = _col('l_probe_rel')
            pdr = _col('l_probe_diff_rel')
            ids = [f"{store_.paths[i][0]['parent_material_id']}/perturb" for i in idxs_]
            agg[split] = dict(
                l_probe_med=float(np.median(pp)) if pp else None,
                l_probe_rel_med=float(np.median(pr)) if pr else None,
                l_probe_diff_rel_med=float(np.median(pdr)) if pdr else None,
                n_ok=len(pp),
                ids=ids,
            )
        return dict(step=step, probes=agg)

    # Resume handling with automatic sampler reset if mmap_cache changed!
    opt_step = 0
    saved = run_dir / 'last.pt'
    saved_prev = run_dir / 'last-prev.pt'
    st = None
    last_is_good = True
    if config.get('resume', False):
        for cand in (saved, saved_prev):
            if not cand.exists():
                continue
            try:
                st = torch.load(cand, map_location='cpu', weights_only=False)
                if cand is saved_prev:
                    last_is_good = False
                break
            except Exception as ex:  # noqa: BLE001
                if is_main:
                    print(f'WARN {cand.name} unreadable: {ex!r}', flush=True)
                st = None

    mat_ids = sorted(train_store.by_material)
    pyrng.shuffle(mat_ids)
    mat_pos = 0
    window_rows, window_step = None, 0
    coverage_materials, coverage_paths, coverage_states = set(), set(), set()
    best_val_lp = float('inf')
    best_val_diff = float('inf')

    if st is not None:
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['optimizer'])
        opt_step = int(st['opt_step'])
        if 'rng' in st:
            rng.bit_generator.state = st['rng']
        if 'pyrng' in st:
            pyrng.setstate(st['pyrng'])
        if 'torch_rng' in st:
            torch.set_rng_state(st['torch_rng'])
        coverage_materials = set(st.get('cov_materials_set', ()))
        coverage_paths = set(map(tuple, st.get('cov_paths_set', ())))
        coverage_states = set(map(tuple, st.get('cov_states_set', ())))
        if (run_dir / 'best.pt').exists() and st.get('best_val_lp') is not None:
            best_val_lp = float(st['best_val_lp'])
        if (run_dir / 'best_diff.pt').exists() and st.get('best_val_diff') is not None:
            best_val_diff = float(st['best_val_diff'])
        # Safe sampler restoration: reset if mmap_cache changed!
        if st.get('config', {}).get('mmap_cache') == config.get('mmap_cache') and st.get('sampler'):
            sm = st['sampler']
            if all(m in train_store.by_material for m in sm.get('mat_ids', ())):
                mat_ids = sm['mat_ids']
                mat_pos = sm['mat_pos']
                window_rows = sm['window_rows']
                window_step = sm['window_step']
        elif is_main:
            print('INFO: mmap_cache changed on resume — resetting sampler cleanly', flush=True)
        if is_main:
            print(f'Resumed from opt_step={opt_step}', flush=True)

    t0 = time.time()
    log_every = int(config.get('log_every', 20))
    print_every = int(config.get('print_every', 200))
    probe_every = int(config.get('probe_every', 5000))
    save_every = int(config.get('save_every', 5000))
    warmup_steps = int(config.get('warmup', 200))

    logfile = (run_dir / 'train.log').open('a', buffering=1) if is_main else open(os.devnull, 'w', buffering=1)

    def logline(text):
        if is_main:
            logfile.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')

    def _ckpt_payload(step_now, extra=None):
        payload = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=rng.bit_generator.state,
            pyrng=pyrng.getstate(),
            torch_rng=torch.get_rng_state(),
            opt_step=step_now,
            config=config,
            arch='e3_ao',
            sampler=dict(mat_ids=mat_ids, mat_pos=mat_pos, window_rows=window_rows, window_step=window_step),
            cov_materials=len(coverage_materials),
            cov_paths=len(coverage_paths),
            cov_states=len(coverage_states),
            cov_materials_set=sorted(coverage_materials),
            cov_paths_set=sorted(coverage_paths),
            cov_states_set=sorted(coverage_states),
            best_val_lp=best_val_lp,
            best_val_diff=best_val_diff,
        )
        if extra:
            payload.update(extra)
        return payload

    def save_best(dst_name, step_now, metric_name, metric_val):
        tmp = run_dir / f'{dst_name}.tmp'
        torch.save(_ckpt_payload(step_now, extra=dict(
            best_metric_name=metric_name,
            best_metric_val=float(metric_val),
        )), tmp)
        os.replace(tmp, run_dir / dst_name)
        msg = f'BEST step {step_now}  {metric_name}={metric_val:.6e} -> {dst_name}'
        print(msg, flush=True)
        logline(msg)

    def checkpoint(step_now):
        nonlocal last_is_good
        tmp = run_dir / 'last.pt.tmp'
        torch.save(_ckpt_payload(step_now), tmp)
        if saved.exists() and last_is_good:
            shutil.copyfile(saved, saved_prev)
        os.replace(tmp, saved)
        last_is_good = True
        if step_now in config.get('freeze_steps', []):
            shutil.copyfile(saved, run_dir / f'step{step_now}.pt')

    logline(f'start arch=e3_ao params={n_params} precision={model.precision} '
            f'opt_step={opt_step} steps={config["steps"]} world={world}')

    for opt_step in range(opt_step + 1, int(config['steps']) + 1):
        # Warmup + cosine LR schedule
        lr_max = float(config['learning_rate'])
        lr_min = float(config['minimum_learning_rate'])
        if warmup_steps > 0 and opt_step <= warmup_steps:
            lr = lr_min + (lr_max - lr_min) * (opt_step / warmup_steps)
        else:
            frac = min((opt_step - warmup_steps) / max(int(config['steps']) - warmup_steps, 1), 1.0)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        for g_ in opt.param_groups:
            g_['lr'] = lr

        if window_rows is None or opt_step - window_step >= window_lifetime:
            if mat_pos >= len(mat_ids):
                pyrng.shuffle(mat_ids)
                mat_pos = 0
            take = min(window, len(mat_ids) - mat_pos)
            window_mids = mat_ids[mat_pos:mat_pos + take]
            mat_pos += take
            window_rows = [i for mm in window_mids for i in train_store.by_material[mm]]
            window_step = opt_step
        chosen, pair_of = [], []
        for p_id in range(batch_n // 2):
            pi = window_rows[int(rng.integers(len(window_rows)))]
            ns = len(train_store.paths[pi][1]['E'])
            k1 = int(rng.integers(ns))
            k2 = (k1 + 1 + int(rng.integers(ns - 1))) % ns if ns > 1 else k1
            mid_s = train_store.paths[pi][0]['parent_material_id']
            for kk in (k1, k2):
                chosen.append((pi, kk))
                pair_of.append(p_id)
                coverage_materials.add(mid_s)
                coverage_paths.add((mid_s, 'perturb'))
                coverage_states.add((mid_s, 'perturb', kk))

        model.train()
        opt.zero_grad(set_to_none=not ddp)

        by_mat = OrderedDict()
        for c_idx, (pi, k) in enumerate(chosen):
            mid = train_store.paths[pi][0]['parent_material_id']
            by_mat.setdefault(mid, []).append((pi, k, pair_of[c_idx]))
        flat = [t for pairs in by_mat.values() for t in pairs]
        if world > 1:
            assert len(flat) == batch_n and batch_n % world == 0
            per = batch_n // world
            assert per % 2 == 0, f'per-rank slice {per} odd — would split pairs'
            flat = flat[rank * per:(rank + 1) * per]
        train_store.preload_window([pi for pi, _, _ in flat])
        states = []
        for pi, k, pid in flat:
            e = train_store._entry(pi)
            states.append((e['material'], e, k, pid))
        batch_n_eff = batch_n

        values, lp_vals, ldabs_vals = [], [], []
        step_obj = 0.0

        for c0 in range(0, len(states), micro):
            chunk = states[c0:c0 + micro]
            mats, Ps, meta = [], [], []
            for m_cpu, e, k, pid in chunk:
                mg = matgpu.get(m_cpu, dev)
                mats.append(mg)
                Ps.append(e['P'][k].to(dev))
                meta.append((mg, e, k, pid))

            _, vbatch = model(mats, Ps)
            px = [e['probe_xyz_A'].to(dev) for _, e, _, _ in meta]
            vhats = model.probe_field(mats, vbatch, px)

            mb_total = None
            t_list = []
            for j, (mg, e, k, pid) in enumerate(meta):
                v_full = torch.tensor(np.asarray(e['probe_vals'][k]), dtype=torch.float64, device=dev)
                res = (vhats[j] - v_full).square().mean()
                t = w_probe * res
                lp_vals.append(res.detach())
                mb_total = t if mb_total is None else mb_total + t
                t_list.append(t)
                values.append(t.detach())

            mb_delta = None
            by_pair = {}
            for j, (_, e, k, pid) in enumerate(meta):
                if pid is not None:
                    by_pair.setdefault(pid, []).append((j, e, k))
            for pid, js in sorted(by_pair.items()):
                if len(js) != 2:
                    continue
                (j1, e1, k1), (j2, e2, k2) = js
                if e1 is not e2 or k1 == k2:
                    continue
                dv_hat = vhats[j1] - vhats[j2]
                v1 = torch.tensor(np.asarray(e1['probe_vals'][k1]), dtype=torch.float64, device=dev)
                v2 = torch.tensor(np.asarray(e2['probe_vals'][k2]), dtype=torch.float64, device=dev)
                dv = v1 - v2
                l_dabs = 0.5 * (dv_hat - dv).square().mean()
                if not bool(torch.isfinite(l_dabs)):
                    logline(f'WARN step {opt_step}: nonfinite pair delta dropped')
                    continue
                d_term = 2.0 * (w_diff_abs * l_dabs)
                mb_delta = d_term if mb_delta is None else mb_delta + d_term
                ldabs_vals.append(l_dabs.detach())

            if not bool(torch.isfinite(torch.stack(t_list)).all()):
                fin = [t for t in t_list if bool(torch.isfinite(t))]
                bad = len(t_list) - len(fin)
                logline(f'WARN step {opt_step}: {bad} nonfinite state(s) dropped')
                if is_main:
                    append(run_dir / 'skipped.jsonl', dict(step=opt_step, nonfinite=bad))
                if not fin:
                    continue
                mb_total = sum(fin[1:], fin[0])

            if mb_delta is not None:
                mb_total = mb_total + mb_delta

            ((mb_total * (world if ddp else 1)) / batch_n_eff).backward()
            step_obj += float((mb_total / batch_n_eff).detach())

        values = [float(v) for v in values]
        lp_vals = [float(v) for v in lp_vals]
        ldabs_vals = [float(v) for v in ldabs_vals]
        if ddp:
            got = [None] * world
            torch.distributed.all_gather_object(
                got, dict(v=values, lp=lp_vals, da=ldabs_vals, so=step_obj)
            )
            if is_main:
                for g_ in got[1:]:
                    values += g_['v']
                    lp_vals += g_['lp']
                    ldabs_vals += g_['da']
                    step_obj += g_['so']

        skip = not values
        if ddp:
            flag = [skip]
            torch.distributed.broadcast_object_list(flag, src=0)
            skip = flag[0]
        if skip:
            if is_main:
                append(run_dir / 'skipped.jsonl', dict(step=opt_step))
            continue

        if ddp:
            for p_ in params:
                if p_.grad is not None:
                    torch.distributed.all_reduce(p_.grad, op=torch.distributed.ReduceOp.AVG)
        gn = float(torch.nn.utils.clip_grad_norm_(params, float(config.get('clip_grad_norm', 1.0))))
        if not math.isfinite(gn):
            logline(f'WARN step {opt_step}: nonfinite grad norm {gn} — skipping opt.step')
            opt.zero_grad(set_to_none=not ddp)
            continue
        opt.step()

        if is_main and opt_step % log_every == 0:
            rss = _vmrss_mb()
            row = dict(
                step=opt_step,
                loss=step_obj,
                lr=lr,
                grad=gn,
                l_probe=float(np.mean(lp_vals)) if lp_vals else None,
                l_d_abs=float(np.mean(ldabs_vals)) if ldabs_vals else None,
                n_ok=len(values),
                n_batch=batch_n_eff,
                wall=round(time.time() - t0, 2),
                rss_mb=round(rss, 1) if rss else None,
                cov_materials=len(coverage_materials),
                cov_paths=len(coverage_paths),
                cov_states=len(coverage_states),
            )
            append(run_dir / 'training.jsonl', row)

        if is_main and opt_step % print_every == 0:
            elapsed_m = (time.time() - t0) / 60.0
            sps = (time.time() - t0) / max(opt_step, 1)
            line = (
                f'step {opt_step}  lr {lr:.2e}  '
                f'loss {step_obj:.5f}  '
                f'l_probe {float(np.mean(lp_vals)):.4e}  '
                + (f'l_d_abs {float(np.mean(ldabs_vals)):.4e}  ' if ldabs_vals else '')
                + f'grad {gn:.2e}  cov {len(coverage_materials)}/{len(coverage_states)}  '
                f'{sps:.3f}s/step  elapsed {elapsed_m:.1f}m'
            )
            print('TRAIN', line, flush=True)
            logline('TRAIN ' + line)

        if is_main and opt_step % probe_every == 0:
            pr = run_probes(opt_step)
            append(run_dir / 'probes.jsonl', pr)
            print('PROBE', json.dumps(pr['probes']), flush=True)
            tr, va = pr['probes']['train'], pr['probes']['validation']
            def _f(x):
                return f'{x:.4e}' if isinstance(x, float) else str(x)
            logline(
                f'PROBE step {opt_step}  '
                f'train lp={_f(tr["l_probe_med"])} rel={_f(tr["l_probe_rel_med"])} '
                f'diff={_f(tr["l_probe_diff_rel_med"])} (n={tr["n_ok"]}) | '
                f'val lp={_f(va["l_probe_med"])} rel={_f(va["l_probe_rel_med"])} '
                f'diff={_f(va["l_probe_diff_rel_med"])} (n={va["n_ok"]})'
            )
            va_lp = va.get('l_probe_med')
            if isinstance(va_lp, float) and math.isfinite(va_lp) and va_lp < best_val_lp:
                best_val_lp = va_lp
                save_best('best.pt', opt_step, 'val_l_probe_med', va_lp)
            va_diff = va.get('l_probe_diff_rel_med')
            if isinstance(va_diff, float) and math.isfinite(va_diff) and va_diff < best_val_diff:
                best_val_diff = va_diff
                save_best('best_diff.pt', opt_step, 'val_l_probe_diff_rel_med', va_diff)

        if opt_step % save_every == 0 or opt_step == int(config['steps']):
            if is_main:
                checkpoint(opt_step)


    if opt_step >= int(config['steps']) and is_main:
        checkpoint(opt_step)
        (run_dir / 'COMPLETE').write_text(f'opt_step {opt_step} of {config["steps"]}\n')
        logline(f'COMPLETE step {opt_step}')

    if ddp:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if is_main:
        print('done', flush=True)


if __name__ == '__main__':
    main()
