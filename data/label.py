"""Make the training labels of a dataset directory (GPU, one GPU per process).

    python -m data.label --dataset DATASET_DIR [--shard i/n] [--device cuda]

For every train and validation structure (test structures get no labels) one pass of
PBE (gpu4pyscf multigrid, ke = 200 Ha) produces, per material:
  - archive/<mid>/{cell.json, operators.npz, states.npz}: the cell and its S / H_core in the frozen basis
  - probe_labels/<mid>.npz: the exchange-correlation potential v_xc(r) of 512 sampled density matrices at
    5000 real-space probe points (the training target)
  - mmap/<mid>.P.npy: the same 512 density matrices in the angular AO frame (the network input)
The 512 states are random Grassmannian rotations around two anchors: the H_core occupied projector and the
(perturbed) SCF ground state.
Resume: materials with entries/<mid>.json are skipped; failures are written to entries/<mid>.error.json.
--shard i/n labels only every n-th material starting at i, so n processes can share one dataset directory
(each material belongs to exactly one shard, whichever shards start first)."""
import argparse
import faulthandler
import gc
import hashlib
import json
import os
import time
import traceback
import zlib
from pathlib import Path

faulthandler.enable()

import numpy as np
import scipy.linalg as la

N_STATES = 512           # density matrices per material
N_PROBES = 5000          # probe points per material
GATE_5K = 1e-6           # the matrix projection of the sampled v_xc must reproduce the exact Veff - J to this rms
OCC_TOL = 1e-3           # occupation numbers of the saved states must be within this of 2 / 0
SYM_TOL = 1e-4
MIN_S_EIG = 1e-7
SEED = 20261127
CHUNK = 32

KIND_WEIGHTS = {"init": 0.72, "gapmix": 0.21, "occinv": 0.02, "small": 0.05}   # rotation kinds and their probabilities
INIT_SCALES = (0.05, 0.15, 0.4, 1.0)
GAPMIX_SCALES = (0.1, 0.3, 1.0)
SMALL_SCALE = 0.003
PARTNER_EPS = 2e-3


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def material_seed(seed: int, mid: str) -> int:
    return (seed * 1000003 + sum(ord(c) * (31 ** i) for i, c in enumerate(mid))) % (2 ** 31)


def rotation_matrix(kind, scale, eps, occ, rng, nao):
    """Skew-symmetric generator of a rotation that mixes occupied and virtual orbitals (init / gapmix /
    partner: random directions, gapmix weighted by the orbital energy gap; occinv: inside the occupied space)."""
    nocc = int(np.sum(occ == 2))
    g = np.zeros((nao, nao), dtype=np.float64)
    if kind in ("init", "small", "partner"):
        b = rng.normal(size=(nao - nocc, nocc)) / np.sqrt(nao)
    elif kind == "gapmix":
        gap = np.maximum(np.abs(eps[nocc:, None] - eps[None, :nocc]), 1e-3)
        b = rng.normal(size=(nao - nocc, nocc)) / gap / np.sqrt(nao)
    elif kind == "occinv":
        b = np.triu(rng.normal(size=(nocc, nocc)) / np.sqrt(nao), 1)
        g[:nocc, :nocc] = b - b.T
        return la.expm(scale * g)
    else:
        raise ValueError(kind)
    g[nocc:, :nocc] = b
    g[:nocc, nocc:] = -b.T
    if kind in ("gapmix", "partner"):
        g = g / max(float(np.sqrt((g ** 2).sum())), 1e-12)
    return la.expm(scale * g)


def sample_grassmann_states(aa: list, nao: int, n_states: int, mid: str):
    """n_states density matrices P = 2 C occ C^T: random isospectral rotations around the anchors aa.
    Every 16th state starts a partner pair: the second state is the same rotation pushed 2e-3 further, so the
    trainer gets closely neighbouring pairs of states (the difference loss)."""
    rng = np.random.default_rng(material_seed(SEED, mid))
    kinds = list(KIND_WEIGHTS)
    w = np.array([KIND_WEIGHTS[k] for k in kinds], dtype=np.float64)
    w /= w.sum()
    anchor_stride = max(3, int(round(2 / 0.125)))

    P_arr = np.empty((n_states, nao, nao), dtype=np.float64)
    base_out = np.empty(n_states, dtype=np.int32)
    last_anchor = -99
    anchor_Crot = None
    U_plus = None

    for i in range(n_states):
        if i == last_anchor + 2:
            base = int(base_out[i - 2])
            r = aa[base]
            Crot = anchor_Crot @ U_plus.T
        elif i == last_anchor + 1:
            base = int(base_out[i - 1])
            r = aa[base]
            U_plus = rotation_matrix("gapmix", PARTNER_EPS, r["eps"], r["occ"], rng, nao)
            Crot = anchor_Crot @ U_plus
        else:
            kind = kinds[int(rng.choice(len(kinds), p=w))]
            scale = (
                float(rng.choice(INIT_SCALES)) if kind == "init" else
                float(rng.choice(GAPMIX_SCALES)) if kind == "gapmix" else
                SMALL_SCALE if kind == "small" else 1.0
            )
            base = int(rng.integers(len(aa)))
            r = aa[base]
            U = rotation_matrix(kind, scale, r["eps"], r["occ"], rng, nao)
            Crot = r["C"] @ U
            if i % anchor_stride == 0 and i + 2 < n_states:
                last_anchor = i
                anchor_Crot = Crot
        P = ((Crot * r["occ"]) @ Crot.T)
        P_arr[i] = _sym(P)
        base_out[i] = base
    return P_arr


def process_one_material(root: Path, item: dict, row: dict, tables: dict, cfg_model: dict, device: str) -> dict:
    """Label one material; all files go under the dataset directory `root`. Returns the manifest entry."""
    import torch
    import cupy as cp
    from pyscf.data import nist
    from gpu4pyscf.pbc.dft import multigrid_v3 as mg, rks as gpu_rks
    from model.data import TrajectoryDataset
    from data.cell import maybe_reduce, one_cell
    from nf_e3.fast_eval import patch_cusolver_safe_eigh

    patch_cusolver_safe_eigh()          # ARM64 GPU nodes: libcusolver's eigh segfaults
    mid = item["mid"]
    split = item["split"]
    t0 = time.time()

    # 1. Minkowski reduction + cell in the frozen basis
    row_red, _ratio, is_red = maybe_reduce(row)
    cell = one_cell(row_red, tables)
    nao = int(cell.nao_nr())
    nelec = int(cell.nelectron)
    nocc = nelec // 2
    assert nelec % 2 == 0 and nocc > 0 and nocc < nao, f"invalid nocc={nocc}, nao={nao}"

    # 2. PBE engine (gpu4pyscf multigrid)
    g = gpu_rks.RKS(cell, kpt=np.zeros(3), xc="PBE").multigrid_numint(mesh=cell.mesh.copy())
    g._numint.allow_mesh_reduction = False
    g.chkfile = None
    g.verbose = 0
    ni = g._numint
    mesh = tuple(int(x) for x in ni.mesh)
    ngrids = int(np.prod(mesh))
    if ngrids < N_PROBES:
        raise RuntimeError(f"ngrids={ngrids} < {N_PROBES}")
    vol = float(cell.vol)
    weight = vol / ngrids
    Gv_bases = mg._get_Gv_bases(mesh, cell.reciprocal_vectors())

    s1e_np = _sym(cp.asnumpy(g.get_ovlp()).astype(np.float64))
    h1e_np = _sym(cp.asnumpy(g.get_hcore()).astype(np.float64))
    e_nuc = float(cell.energy_nuc())

    w_s = la.eigvalsh(s1e_np)
    if float(w_s[0]) < MIN_S_EIG:
        raise RuntimeError(f"ill_conditioned_S: min_eig={w_s[0]:.2e}")

    # 3. Two anchors: the H_core occupied projector P0, and (best effort) the SCF ground state
    eps0, C0 = la.eigh(h1e_np, s1e_np)
    occ = np.zeros(nao, dtype=np.float64)
    occ[:nocc] = 2.0
    P0 = _sym(2.0 * (C0[:, :nocc] @ C0[:, :nocc].T))
    aa = [dict(P=P0, C=C0, eps=eps0, occ=occ, tag="P0")]

    scf_conv = False
    scf_cycles = 0
    try:
        g.max_cycle = 25
        g.conv_tol = 1e-7
        g.conv_tol_grad = 1e-3
        g.damp = 0.2
        g.level_shift = 0.1
        g.diis_space = 8
        g.kernel(dm0=cp.asarray(P0, dtype=cp.float64))
        scf_conv = bool(g.converged)
        scf_cycles = int(getattr(g, "cycles", 0))
        P_scf = _sym(cp.asnumpy(g.make_rdm1()).astype(np.float64))
        if np.isfinite(P_scf).all() and abs(float(np.trace(P_scf @ s1e_np)) - nelec) < 1e-2:
            veff_scf = _sym(cp.asnumpy(g.get_veff(cell, cp.asarray(P_scf, dtype=cp.float64), dm_last=0, vhf_last=0)).astype(np.float64))
            F_scf = _sym(h1e_np + veff_scf)
            eps1, C1 = la.eigh(F_scf, s1e_np)
            P1 = _sym(2.0 * (C1[:, :nocc] @ C1[:, :nocc].T))
            if np.isfinite(P1).all() and abs(float(np.trace(P1 @ s1e_np)) - nelec) < 1e-4:
                aa.append(dict(P=P1, C=C1, eps=eps1, occ=occ, tag="SCF_END"))
    except Exception:
        pass          # a failed SCF only drops the second anchor; sampling around P0 is still valid

    # 4. 512 random Grassmannian density matrices around the anchors
    P_arr = sample_grassmann_states(aa, nao, N_STATES, mid)

    # 5. Gate: the matrix projection of the sampled v_xc must match the exact Veff - J of the engine
    gj = gpu_rks.RKS(cell, kpt=np.zeros(3), xc="0*PBE,0*PBE").multigrid_numint(mesh=cell.mesh.copy())
    gj._numint.allow_mesh_reduction = False
    gj.chkfile = None
    p0_cp = cp.asarray(P_arr[0], dtype=cp.float64)
    ve0_cp = g.get_veff(cell, p0_cp, dm_last=0, vhf_last=0, hermi=1)
    vj0_cp = gj.get_veff(cell, p0_cp, dm_last=0, vhf_last=0, hermi=1)
    ve0_np = cp.asnumpy(ve0_cp).astype(np.float64)
    vxc0_ref = ve0_np - cp.asnumpy(vj0_cp).astype(np.float64)
    f_scale = max(float(np.sqrt(np.mean((h1e_np + ve0_np) ** 2))), 1e-6)
    del gj, p0_cp, ve0_cp, vj0_cp

    # 6. One pass over the 512 states: v_xc at the 5000 probe points, plus total and xc energies
    rng_p = np.random.default_rng(zlib.crc32(mid.encode()))
    idx = np.sort(rng_p.choice(ngrids, N_PROBES, replace=False))
    idx_cp = cp.asarray(idx)
    coords = cell.get_uniform_grids(mesh, wrap_around=False)[idx]        # Bohr

    vals_gpu = cp.empty((N_STATES, N_PROBES), dtype=cp.float64)
    e_tot_arr = np.empty(N_STATES, dtype=np.float64)
    e_xc_arr = np.empty(N_STATES, dtype=np.float64)
    gate_rms = None
    vxc0_sym = None

    for k in range(N_STATES):
        dm1 = P_arr[k][None]
        dm_sc = mg._wannier_transform_dm(ni, dm1, None, 1, "GGA")
        rhoG, tauG = mg._eval_density(ni, dm_sc[0], with_tau=False)
        density = cp.empty((4, ngrids), dtype=cp.float64)
        mg._density_to_real_space(rhoG, tauG, Gv_bases, "GGA", out=density)
        density *= 1.0 / weight
        rho_sf = density[0].copy()
        xc_e, xc_f = ni.eval_xc_eff("PBE", density, deriv=1, xctype="GGA", spin=0, inplace=True)[:2]
        exc_k = float(mg.vec_dot(rho_sf, xc_e).get()) * weight
        ecoul_k, _ = mg._get_coulomb_in_place(rhoG, Gv_bases)
        ecoul_k = (0.5 / vol) * float(ecoul_k.get())
        e_xc_arr[k] = exc_k
        e_tot_arr[k] = float(np.sum(P_arr[k] * h1e_np)) + ecoul_k + exc_k + e_nuc

        xc_for_fock = xc_f.reshape(4, *mesh)
        xc_for_fock *= weight
        vxcG = cp.zeros(mesh, dtype=cp.complex128)
        mg._vxc_to_reciprocal_space(xc_for_fock, vxcG, Gv_bases, work=None)

        if k == 0:
            vm = mg._eval_xc_mat(ni, vxcG.copy())
            vb = cp.asnumpy(mg._inverse_wannier_transform_fock(ni, vm, None)).reshape(-1, nao, nao)[0]
            gate_rms = float(np.sqrt(np.mean((vb - vxc0_ref) ** 2)))
            vxc0_sym = float(np.max(np.abs(vb - vb.T)))
            if gate_rms > GATE_5K or vxc0_sym > SYM_TOL:
                raise RuntimeError(f"gate_fail: gate_rms={gate_rms:.2e} sym={vxc0_sym:.2e}")

        v_R = cp.fft.ifftn(vxcG).real.ravel()
        vals_gpu[k] = v_R[idx_cp] / weight

    vals_f32 = vals_gpu.get().astype(np.float32)
    if not np.isfinite(vals_f32).all():
        raise RuntimeError("non_finite_probe_vals")

    del g, vals_gpu
    cp.get_default_memory_pool().free_all_blocks()

    # 7. archive/<mid>/{cell.json, operators.npz, states.npz}
    arch_d = root / "archive" / mid
    arch_d.mkdir(parents=True, exist_ok=True)
    pos_ang = cell.atom_coords(unit="Angstrom")
    cellj = dict(
        atom=[[cell.atom_symbol(i), pos_ang[i].tolist()] for i in range(cell.natm)],
        a=(cell.lattice_vectors() * nist.BOHR).tolist(),
        unit="Angstrom", dimension=3, cart=0, spin=0,
        _bas=np.asarray(cell._bas).tolist(),
        _nelectron=nelec, _nao=nao,
    )
    (arch_d / "cell.json").write_text(json.dumps(cellj))
    np.savez(arch_d / "operators.npz", S=s1e_np, H_core=h1e_np)
    np.savez(arch_d / "states.npz", shared_operators_path=np.asarray("operators.npz"))
    irow = dict(
        parent_material_id=mid,
        directory=mid,                      # relative to dataset_root (= DATASET_DIR/archive)
        shared_operators_sha256=file_sha(arch_d / "operators.npz"),
        nelectron=nelec,
        split=split,
        nao=nao,
        start_id="perturb",
    )

    # 8. probe_labels/<mid>.npz + <mid>.json
    probe_dir = root / "probe_labels"
    probe_dir.mkdir(parents=True, exist_ok=True)
    tmp_pr = probe_dir / f"{mid}.{os.getpid()}.tmp.npz"
    np.savez(
        tmp_pr,
        vals=vals_f32[:, :, None],
        probe_xyz=coords,
        probe_idx=idx.astype(np.int64),
        n=np.int64(N_STATES),
        nao=np.int64(nao),
    )
    os.replace(tmp_pr, probe_dir / f"{mid}.npz")
    (probe_dir / f"{mid}.json").write_text(json.dumps(dict(
        mid=mid, n_probes=N_PROBES, n_states=N_STATES, nao=nao,
        mesh=list(mesh), gate_rms=gate_rms, vxc0_sym=vxc0_sym,
        scf_conv=scf_conv, scf_cycles=scf_cycles, n_anchors=len(aa),
        reduced=bool(is_red),
    )))

    # 9. mmap/<mid>.P.npy: the 512 states in the angular AO frame (float32)
    mini_idx = dict(dataset_root=str((root / "archive").resolve()), trajectories=[irow])
    mini_idx["sha256"] = hashlib.sha256(json.dumps(mini_idx, sort_keys=True).encode()).hexdigest()
    tds = TrajectoryDataset(mini_idx, dict(model=cfg_model))
    m_obj = tds.material(mini_idx["trajectories"][0])
    A = m_obj.angular.numpy()
    assert A.shape == (nao, nao), f"angular mismatch {A.shape} vs {nao}"

    mmap_dir = root / "mmap"
    mmap_dir.mkdir(parents=True, exist_ok=True)
    pfile = f"{mid}.P.npy"
    ptmp = mmap_dir / f"{mid}.{os.getpid()}.P.tmp.npy"
    pm = np.lib.format.open_memmap(ptmp, mode="w+", dtype=np.float32, shape=(N_STATES, nao, nao))
    at = torch.tensor(A, dtype=torch.float64, device=device)
    for s in range(0, N_STATES, CHUNK):
        k1 = min(s + CHUNK, N_STATES)
        pb = torch.tensor(P_arr[s:k1], dtype=torch.float64, device=device)
        pm[s:k1] = (at @ pb @ at.T).cpu().numpy()
    pm.flush()
    del pm, at
    os.replace(ptmp, mmap_dir / pfile)

    # occupation gate on the saved states: eigenvalues of S^1/2 P S^1/2 must be 2 (nocc times) and 0
    root_ = m_obj.metric_root.numpy()
    P_ang_chk = np.load(mmap_dir / pfile, mmap_mode="r")
    dev_ = 0.0
    want = np.array([2.0] * nocc + [0.0] * (nao - nocc), dtype=np.float64)
    for kk in sorted({0, N_STATES // 2, N_STATES - 1}):
        occ_k = np.linalg.eigvalsh(root_ @ np.asarray(P_ang_chk[kk], dtype=np.float64) @ root_)
        dev_ = max(dev_, float(np.abs(np.sort(occ_k)[::-1] - want).max()))
    if dev_ > OCC_TOL:
        raise RuntimeError(f"mmap_occ_gate_fail: occ_dev={dev_:.2e}")

    torch.cuda.empty_cache()

    return dict(
        mid=mid,
        start="perturb",
        pfile=pfile,
        n=N_STATES,
        E=[float(x) for x in e_tot_arr],
        Exc=[float(x) for x in e_xc_arr],
        F_scale=f_scale,
        split=split,
        nao=nao,
        natoms=int(cell.natm),
        els=item["els"],
        band_gap_eV=item.get("band_gap_eV"),
        occ_dev_max=dev_,
        gate_rms=gate_rms,
        scf_conv=scf_conv,
        n_anchors=len(aa),
        seconds=round(time.time() - t0, 1),
        index_row=irow,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--shard', default='0/1', help='i/n: label only every n-th material starting at i')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    import torch
    from data.cell import load_tables
    from data.make_dataset import TRAIN_SPLITS

    root = args.dataset
    pool = root / 'pool.jsonl'
    if not pool.exists():
        raise SystemExit(f'{pool} not found: build the dataset directory first (python -m data.make_dataset)')
    for d in ('entries', 'probe_labels', 'mmap'):
        (root / d).mkdir(parents=True, exist_ok=True)
    tables, cfg_model = load_tables(), dict(cutoff=6.0, radial=8, lmax=6)
    i, n = (int(x) for x in args.shard.split('/'))
    with open(pool) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # the shard is cut from the full list, so it is the same whichever shards have finished already
    todo = [r for r in rows if r['check']['ok'] and r.get('split') in TRAIN_SPLITS][i::n]
    todo = [r for r in todo if not (root / 'entries' / f"{r['material_id']}.json").exists()]
    print(f'shard {i}/{n}: {len(todo)} materials to label', flush=True)
    entries = root / 'entries'
    n_ok = n_err = 0
    for r in todo:
        mid = r['material_id']
        t0 = time.time()
        try:
            item = dict(mid=mid, split=r['split'], els=r['elements'], band_gap_eV=r.get('band_gap_eV'))
            entry = process_one_material(root, item, r, tables, cfg_model, args.device)
            tmp = entries / f'{mid}.{os.getpid()}.tmp.json'
            tmp.write_text(json.dumps(entry) + '\n')
            os.replace(tmp, entries / f'{mid}.json')
            (entries / f'{mid}.error.json').unlink(missing_ok=True)      # clear the trace of an earlier failure
            n_ok += 1
            print(f"OK {mid} ({r['formula_pretty']}, nao={entry['nao']}) {time.time() - t0:.0f}s | "
                  f"SCF {'converged' if entry['scf_conv'] else 'not converged'} | {n_ok} done", flush=True)
        except Exception as exc:
            n_err += 1
            err = f'{type(exc).__name__}: {exc}'
            (entries / f'{mid}.error.json').write_text(json.dumps(dict(mid=mid, error=err, traceback=traceback.format_exc()), indent=1) + '\n')
            print(f'ERR {mid} ({r.get("formula_pretty")}): {err}', flush=True)
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    print(f'FINISHED {n_ok} success, {n_err} failure', flush=True)


if __name__ == '__main__':
    main()
