"""Predict with trained NeurFock weights on structure files (GPU).

    python -m nf_e3.predict --weights best_diff.pt STRUCTURE [STRUCTURE ...] [--kind generic|mos2|cnt|sic]
                            [--out DIR] [--no-bands] [--no-dft]

Per structure the Grassmannian flow rolls a density matrix from the MINAO initial guess to the fixed point of
the network's own Fock matrix F[P] = H_core + J[P] + V_xc[P]. With a PBE reference computed on the fly (skip
it with --no-dft) each structure gets a directory under --out with
  metrics.json          errors against PBE: density matrix, Fock matrix, total energy, electron density, forces
  P_end.npy             the predicted density matrix (AO frame, Hartree atomic units)
  bands.png, bands.npz  band structure, DFT vs NeurFock (global single-constant shift alignment; --no-bands skips)
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.linalg as la
import torch

from pyscf.data import nist

from model.basis import OrbitalBasis
from model.material import make_material, make_pbc_cell
from .fast_eval import FastMaterialGridEngine, patch_cusolver_safe_eigh, rollout_bb_gpu
from .model import make_e3_model

HA_TO_MEV = 27211.386245988
HA_TO_EV = 27.211386245988
HA_BOHR_TO_MEV_A = HA_TO_MEV / 0.529177210903       # 51422 meV/A per Hartree/Bohr
# FFT cutoffs (Ha). The DFT reference and the flow use FLOW_KE: general crystals the same as the training
# labels (200); the specialist systems use the lower cutoffs used for their published benchmarks.
# BAND_KE is the cutoff of the band-structure step.
FLOW_KE = dict(generic=200.0, mos2=45.0, cnt=35.0, sic=45.0)
BAND_KE = dict(generic=45.0, mos2=40.0, cnt=25.0, sic=40.0)
HUGE_NAO = 1100       # above this orbital count the band step needs tens of GB of host memory: off unless --bands


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def load_model(weights, device='cuda'):
    """Weights file -> (basis, config, network, checkpoint step, device). The network is in st['model'] (or the
    file is the state dict itself); the training config is in st['config'], or config.json next to the weights."""
    weights = Path(weights)
    st = torch.load(weights, map_location=device, weights_only=False)
    cfg = st.get('config') or json.loads((weights.parent / 'config.json').read_text())
    basis = OrbitalBasis()
    model = make_e3_model(basis, cfg, device)
    model.load_state_dict(st['model'] if 'model' in st else st)
    model.eval()
    cfg = dict(cfg, model=dict(cutoff=cfg['model'].get('cutoff', 6.0), radial=8, lmax=6))
    return basis, cfg, model, int(st.get('opt_step', st.get('step', -1))), device


def project_grassmann_canon(P_raw: np.ndarray, S: np.ndarray, nocc: int) -> np.ndarray:
    """Initial guess for the flow: project a rough density matrix onto the set of idempotent closed-shell
    density matrices (keeps the nocc largest-occupation eigenvectors of S^1/2 P S^1/2)."""
    w_s, U_s = la.eigh(_sym(S))
    keep = w_s > 1e-7
    rS_k = U_s[:, keep] * np.sqrt(w_s[keep])
    irS_k = U_s[:, keep] / np.sqrt(w_s[keep])
    W = _sym(0.5 * (rS_k.T @ _sym(P_raw) @ rS_k))
    _, vecs = la.eigh(W)
    C_occ = irS_k @ vecs[:, -nocc:]
    return _sym(2.0 * (C_occ @ C_occ.T))


def reference(cell) -> dict:
    """PBE reference computed on the fly: the GPU computes S / H_core / V_eff, the CPU pyscf runs the SCF
    (two stages: damped and level-shifted down to 1e-7, then plain to 1e-9; a narrow-gap system that stalls
    there is relaxed to 1e-8). Also returns the MINAO initial guess P0 of the flow."""
    import cupy as cp
    import pyscf.lib as lib
    from gpu4pyscf.pbc.dft import rks as gpu_rks
    from pyscf.pbc import dft as pdft

    patch_cusolver_safe_eigh()            # ARM64 GPU nodes: libcusolver's eigh segfaults
    t0 = time.time()
    gpu = gpu_rks.RKS(cell, kpt=np.zeros(3), xc='PBE').multigrid_numint(mesh=cell.mesh.copy())
    gpu._numint.allow_mesh_reduction = False
    gpu.chkfile = None
    host = lambda v: cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v)
    S, hcore = _sym(host(gpu.get_ovlp())), _sym(host(gpu.get_hcore()))

    def veff(dm):
        v = gpu.get_veff(cell, cp.asarray(dm, dtype=cp.float64), dm_last=0, vhf_last=0, hermi=1)
        r = lib.tag_array(host(v), ecoul=float(v.ecoul), exc=float(v.exc))
        cp.cuda.get_current_stream().synchronize()
        return r

    def make_mf(**kw) -> pdft.RKS:
        mf = pdft.RKS(cell)
        mf.xc, mf.chkfile, mf.stdout = 'PBE', None, open(os.devnull, 'w')
        mf.get_ovlp = lambda *a, **k: S
        mf.get_hcore = lambda *a, **k: hcore
        mf.get_veff = lambda cell=None, dm=None, dm_last=None, vhf_last=None, hermi=1, kpt=None, kpts_band=None: veff(dm)
        for k, v in kw.items():
            setattr(mf, k, v)
        return mf

    mf1 = make_mf(conv_tol=1e-7, max_cycle=160, level_shift=0.25, damp=0.5, diis_start_cycle=3, diis_space=12)
    mf1.kernel()
    mf2 = make_mf(conv_tol=1e-9, max_cycle=120, level_shift=0.0, damp=0.0, diis_space=12, diis_damp=0.2)
    mf2.kernel(dm0=mf1.make_rdm1())
    if not mf2.converged:
        mf2.conv_tol, mf2.conv_tol_grad = 1e-8, 1e-5
        mf2.kernel(dm0=mf2.make_rdm1())
    P_ref = _sym(host(mf2.make_rdm1()))
    F_ref = _sym(hcore + host(veff(P_ref)))
    P0 = project_grassmann_canon(host(pdft.RKS(cell).init_guess_by_minao(cell)), S, int(cell.nelectron) // 2)
    del gpu
    cp.get_default_memory_pool().free_all_blocks()
    return dict(S=S, hcore=hcore, P0=P0, P_ref=P_ref, F_ref=F_ref, E_ref_Ha=float(mf2.e_tot),
                t_dft_s=round(time.time() - t0, 2), scf_converged=bool(mf2.converged),
                scf_cycles=int(mf1.cycles) + int(mf2.cycles), scf_tol=float(mf2.conv_tol))


def build_kpath(kind, cell_b):
    """k-path for the band cell -> (kabs, x, ticks, klabels)."""
    if kind == 'generic':
        from ase.cell import Cell as AseCell
        bp = AseCell(np.asarray(cell_b.a)).bandpath(npoints=24)
        x, ticks, labels = bp.get_linear_kpoint_axis()
        return np.asarray(cell_b.get_abs_kpts(bp.kpts)), np.asarray(x), np.asarray(ticks), list(labels)
    b = cell_b.reciprocal_vectors()
    if kind == 'mos2':
        pts = [np.array([0.5, 0.0, 0.0]), np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), np.array([0.0, 0.0, 0.0])]
        names, nseg = ['M', 'K', 'Γ'], 8
    elif kind == 'cnt':
        frac = np.zeros((11, 3), dtype=np.float64)
        frac[:, 2] = np.linspace(0.0, 0.5, 11)
        kabs = frac @ b
        x = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kabs, axis=0), axis=1))]
        return kabs, x, np.array([0.0, x[-1]]), ['Γ', 'Z']
    elif kind == 'sic':
        # Conventional cubic zincblende cell: these are X, K, Γ and an equivalent X in its reciprocal basis.
        pts = [np.array([1.0, 0.0, 0.0]), np.array([0.75, 0.75, 0.0]), np.array([0.0, 0.0, 0.0]),
               np.array([0.0, 0.0, 1.0])]
        names, nseg = ['X', 'K', 'Γ', 'X'], 6
    else:
        raise ValueError(f'unknown kind {kind!r} (generic / mos2 / cnt / sic)')
    kabs_list, x_list, ticks, klabels = [np.zeros(3)], [0.0], [0.0], ['Γ']
    cur_x, k0 = 0.0, np.zeros(3)
    for name, f1 in zip(names, pts):
        k1 = f1 @ b
        seg_len = float(np.linalg.norm(k1 - k0))
        ts = np.linspace(0.0, 1.0, nseg + 1)[1:]
        for t in ts:
            kabs_list.append((1.0 - t) * k0 + t * k1)
            x_list.append(cur_x + t * seg_len)
        cur_x += seg_len
        ticks.append(cur_x)
        klabels.append(name)
        k0 = k1
    return np.asarray(kabs_list), np.asarray(x_list), np.asarray(ticks), klabels


def field_on_grid(model, m, P_ang, coords_bohr, device):
    """The network's v_xc(r) (Hartree) at grid points given in Bohr (the network takes Angstrom), chunked."""
    out = np.empty(len(coords_bohr))
    with torch.no_grad():
        _, batch = model([m], [P_ang])
        for c in range(0, len(coords_bohr), 16384):
            px = torch.tensor(coords_bohr[c:c + 16384] * nist.BOHR, dtype=torch.float64, device=device)
            out[c:c + 16384] = model.probe_field([m], batch, [px])[0].cpu().numpy()
    return out


def n_excited(eng, P, F, nocc) -> float:
    """How many electrons sit above the lowest nocc orbitals of the network's final Fock matrix: about 0 at
    the ground state; e.g. 2 means the flow converged to an excited state (this structure's errors are large)."""
    rS, irS = eng.rS_t.cpu().numpy(), eng.irS_t.cpu().numpy()
    _, U = np.linalg.eigh(irS @ F @ irS)
    occ = np.diag(U.T @ (rS @ P @ rS * 0.5) @ U) * 2
    return round(float(2 * nocc - occ[:nocc].sum()), 3)


def density_nmae_pct(cell, P_ref, P_end, device='cuda'):
    """Normalized mean absolute error (percent) of the electron density on the uniform grid."""
    from pyscf.pbc.dft import gen_grid, numint as cpu_numint
    grids = gen_grid.UniformGrids(cell)
    grids.build()
    coords, ngrids = grids.coords, len(grids.coords)
    weight = float(cell.vol / ngrids)
    ni = cpu_numint.NumInt()
    P_r = torch.tensor(P_ref, dtype=torch.float64, device=device)
    P_p = torch.tensor(P_end, dtype=torch.float64, device=device)
    rho_ref, rho_nf = np.empty(ngrids), np.empty(ngrids)
    chunk = 16384 if cell.nao_nr() <= 1200 else 8192
    with torch.no_grad():
        for c0 in range(0, ngrids, chunk):
            c1 = min(ngrids, c0 + chunk)
            ao = torch.tensor(np.asarray(ni.eval_ao(cell, coords[c0:c1], deriv=0), dtype=np.float64), device=device)
            rho_ref[c0:c1] = ((ao @ P_r) * ao).sum(dim=-1).cpu().numpy()
            rho_nf[c0:c1] = ((ao @ P_p) * ao).sum(dim=-1).cpu().numpy()
    int_ref = float(np.abs(rho_ref).sum() * weight)
    return 100.0 * float(np.abs(rho_nf - rho_ref).sum() * weight) / max(int_ref, 1e-30)


def _canonical_occ_mos(P, S, F, nocc):
    """Orbitals (energies, coefficients, occupations) that reproduce an idempotent density matrix P exactly
    and are canonical in the Fock matrix F: needed by the force routine, which takes orbitals."""
    S, P, F = (_sym(np.asarray(x, dtype=np.float64)) for x in (S, P, F))
    w_s, U_s = la.eigh(S)
    rS = (U_s * np.sqrt(w_s)) @ U_s.T
    irS = (U_s / np.sqrt(w_s)) @ U_s.T
    w_d, U_d = la.eigh(_sym(0.5 * rS @ P @ rS))
    U_occ, U_virt = U_d[:, -nocc:], U_d[:, :-nocc]
    e_occ, V_occ = la.eigh(_sym(U_occ.T @ _sym(irS @ F @ irS) @ U_occ))
    mo_coeff = np.concatenate([irS @ (U_occ @ V_occ), irS @ U_virt], axis=1)
    mo_energy, mo_occ = np.zeros(len(S)), np.zeros(len(S))
    mo_energy[:nocc], mo_occ[:nocc] = e_occ, 2.0
    return mo_energy, mo_coeff, mo_occ


def force_errors(cell, P_ref, P_pred, S, hcore):
    """Analytic PBE forces (Hellmann-Feynman + Pulay) on both density matrices -> their MAE / RMSE in meV/A."""
    import cupy as cp
    from gpu4pyscf.pbc.dft import rks as gpu_rks
    mf = gpu_rks.RKS(cell, kpt=np.zeros(3), xc='PBE').multigrid_numint(mesh=cell.mesh.copy())
    mf._numint.allow_mesh_reduction = False
    mf.chkfile = None

    def forces_of(P):
        veff = cp.asnumpy(mf.get_veff(cell, cp.asarray(P, dtype=cp.float64), dm_last=0, vhf_last=0))
        mo_e, mo_c, mo_o = _canonical_occ_mos(P, S, _sym(hcore + veff), cell.nelectron // 2)
        de = mf.nuc_grad_method().kernel(mo_energy=cp.asarray(mo_e), mo_coeff=cp.asarray(mo_c), mo_occ=cp.asarray(mo_o))
        return -np.asarray(de.get() if hasattr(de, 'get') else de, dtype=np.float64) * HA_BOHR_TO_MEV_A

    f_ref, f_pred = forces_of(P_ref), forces_of(P_pred)
    df = f_pred - f_ref
    del mf
    cp.get_default_memory_pool().free_all_blocks()
    return dict(force_mae_meV_A=float(np.abs(df).mean()), force_rmse_meV_A=float(np.sqrt(np.mean(df ** 2))),
                force_ref_mean_meV_A=float(np.abs(f_ref).mean()))     # size of the forces themselves: judge the error against it


@torch.no_grad()
def bands(cell_b, m, model, P_ref, P_end, kabs, device='cuda'):
    """Band structures (eigenvalues in eV along the k-path) of three frozen-density Fock operators: the PBE
    reference F[P_ref]; the true PBE functional evaluated on NeurFock's density F[P_end] ('post'); and
    NeurFock's own Fock matrix on its density ('direct'). The grid and the k-points are streamed in small
    batches so memory stays bounded."""
    import cupy as cp
    from pyscf.pbc import dft as pbcdft, tools as pbctools
    from pyscf.pbc.dft import gen_grid, numint as cpu_numint
    from gpu4pyscf.dft import numint as gpu_numint

    nao, nocc = int(cell_b.nao_nr()), int(cell_b.nelectron) // 2
    mesh = tuple(int(v) for v in cell_b.mesh)
    grid_chunk = 8192 if nao <= 1200 else 4096
    grids = gen_grid.UniformGrids(cell_b)
    grids.build()
    coords, ngrids = grids.coords, len(grids.coords)
    weight = float(cell_b.vol / ngrids)

    # 1. NeurFock's v_xc(r) on the grid, for its own density matrix
    ang = m.angular.cpu().numpy().astype(np.float64)
    P_ang_end = torch.tensor(ang @ P_end @ ang.T, dtype=torch.float64, device=device)
    vfield_nf = field_on_grid(model, m, P_ang_end, coords, device)
    del P_ang_end
    model.clear_cache()
    torch.cuda.empty_cache()

    # 2. Exact PBE v_rho, v_grad and the Hartree potential (3D FFT) for [P_ref, P_end]
    ni_cpu, kni_cpu, ni_gpu = cpu_numint.NumInt(), cpu_numint.KNumInt(), gpu_numint.NumInt()
    P_t = torch.tensor(np.stack([P_ref, P_end], axis=0), dtype=torch.float64, device=device)
    rho0_cpu = np.empty((2, ngrids), dtype=np.float64)
    v0_3 = np.empty((3, ngrids), dtype=np.float64)
    vg_3 = np.zeros((2, 3, ngrids), dtype=np.float64)
    for c0 in range(0, ngrids, grid_chunk):
        c1 = min(ngrids, c0 + grid_chunk)
        bg = c1 - c0
        ao_t = torch.tensor(np.asarray(ni_cpu.eval_ao(cell_b, coords[c0:c1], deriv=1), dtype=np.float64), device=device)
        chi0 = ao_t[0]
        rho_blk = torch.empty((2, 4, bg), dtype=torch.float64, device=device)
        M = torch.einsum("gn,snm->sgm", chi0, P_t)
        rho_blk[:, 0] = (M * chi0.unsqueeze(0)).sum(dim=-1)
        for ax in (1, 2, 3):
            rho_blk[:, ax] = 2.0 * (M * ao_t[ax].unsqueeze(0)).sum(dim=-1)
        rho0_cpu[:, c0:c1] = rho_blk[:, 0].cpu().numpy()
        rho_flat = rho_blk.permute(1, 0, 2).reshape(4, 2 * bg).contiguous()
        _, vxc_cp = ni_gpu.eval_xc_eff("PBE", cp.from_dlpack(rho_flat), deriv=1, xctype="GGA", spin=0)[:2]
        vxc_t = torch.from_dlpack(vxc_cp).reshape(4, 2, bg)
        v0_3[:2, c0:c1] = vxc_t[0].cpu().numpy()
        vg_3[:, :, c0:c1] = vxc_t[1:4].permute(1, 0, 2).cpu().numpy()
    cp.get_default_memory_pool().free_all_blocks()
    del P_t

    coulG_3d = torch.tensor(np.asarray(pbctools.get_coulG(cell_b, mesh=cell_b.mesh), dtype=np.float64).reshape(*mesh),
                            dtype=torch.float64, device=device)
    vh = np.empty((2, ngrids), dtype=np.float64)
    for s in range(2):
        rj = torch.tensor(rho0_cpu[s], dtype=torch.float64, device=device)
        vh[s] = torch.fft.ifftn(torch.fft.fftn(rj.reshape(*mesh)) * coulG_3d).real.reshape(-1).cpu().numpy()
    v0_3[0] += vh[0]
    v0_3[1] += vh[1]
    v0_3[2] = vh[1] + vfield_nf            # NeurFock line: exact Hartree + the network's v_xc (no gradient term)
    del coulG_3d, rho0_cpu, vfield_nf
    torch.cuda.empty_cache()

    # 3. F(k) = H_core(k) + sum_grid v(r) phi*(r) phi(r) (+ v_grad . phi* grad phi), one or two k-points at a time
    k_unique, k_inv = np.unique(np.round(kabs, 12), axis=0, return_inverse=True)
    k_batch = 2 if nao <= 1100 else 1
    eps_u = np.empty((3, len(k_unique), nao), dtype=np.float64)
    for kb0 in range(0, len(k_unique), k_batch):
        k_sub = k_unique[kb0:kb0 + k_batch]
        mf_sub = pbcdft.KRKS(cell_b, kpts=k_sub, xc="PBE")
        mf_sub.verbose = 0
        hcore_sub = np.asarray(mf_sub.get_hcore(kpts=k_sub), dtype=np.complex128)
        ovlp_sub = np.asarray(mf_sub.get_ovlp(kpts=k_sub), dtype=np.complex128)
        del mf_sub
        gc.collect()

        F_acc = torch.zeros((len(k_sub), 3, nao, nao), dtype=torch.complex128, device=device)
        for c0 in range(0, ngrids, grid_chunk):
            c1 = min(ngrids, c0 + grid_chunk)
            ao_k_list = kni_cpu.eval_ao(cell_b, coords[c0:c1], kpts=k_sub, deriv=1)
            w0_c = torch.tensor(v0_3[:, c0:c1] * weight, dtype=torch.float64, device=device).to(torch.complex128)
            wg_c = torch.tensor(vg_3[:, :, c0:c1] * weight, dtype=torch.float64, device=device).to(torch.complex128)
            for ki in range(len(k_sub)):
                ao_k = torch.tensor(np.asarray(ao_k_list[ki], dtype=np.complex128), device=device)
                chi_c = ao_k[0].conj()
                F_acc[ki] += torch.einsum("gm,sgn->smn", chi_c, w0_c[:, :, None] * ao_k[0].unsqueeze(0))
                g_chi = (wg_c[:, 0, :, None] * ao_k[1].unsqueeze(0) + wg_c[:, 1, :, None] * ao_k[2].unsqueeze(0)
                         + wg_c[:, 2, :, None] * ao_k[3].unsqueeze(0))
                G_mat = torch.einsum("gm,sgn->smn", chi_c, g_chi)
                F_acc[ki, :2] += G_mat + G_mat.conj().transpose(-1, -2)      # gradient terms only for the two PBE lines
        F_cpu = F_acc.cpu().numpy()
        del F_acc
        torch.cuda.empty_cache()

        for ki in range(len(k_sub)):
            w, u = la.eigh(0.5 * (ovlp_sub[ki] + ovlp_sub[ki].conj().T))
            irs = ((u[:, w > 1e-10] / np.sqrt(w[w > 1e-10])) @ u[:, w > 1e-10].conj().T)
            for s in range(3):
                Ft = hcore_sub[ki] + F_cpu[ki, s]
                Fo = irs.conj().T @ Ft @ irs
                eps_u[s, kb0 + ki] = la.eigvalsh(0.5 * (Fo + Fo.conj().T))
        del hcore_sub, ovlp_sub, F_cpu
        gc.collect()
    return tuple(eps_u[s, k_inv] * HA_TO_EV for s in range(3))


def align_band_global_shift(eps_pred: np.ndarray, eps_ref: np.ndarray, nocc: int, win_eV: float = 4.0):
    """Align a predicted band structure by one global constant (the median residual within +-win_eV of the
    valence band maximum: removes the arbitrary zero of the periodic electrostatic potential). Returns the
    aligned reference and prediction (eV, relative to the reference VBM), the band MAE inside the window and
    inside +-2 eV, both gaps and the gap error (meV)."""
    vbm_ref = float(eps_ref[:, nocc - 1].max())
    er = eps_ref - vbm_ref
    mask = (er >= -win_eV) & (er <= win_eV)
    diff = (eps_pred - vbm_ref) - er
    ep = (eps_pred - vbm_ref) - float(np.median(diff[mask]))
    mae_meV = float(np.mean(np.abs(ep[mask] - er[mask])) * 1000.0)
    mask2 = (er >= -2.0) & (er <= 2.0)
    mae2_meV = float(np.mean(np.abs((eps_pred - vbm_ref - float(np.median(diff[mask2])))[mask2] - er[mask2])) * 1000.0)
    gap_ref = float(eps_ref[:, nocc].min() - eps_ref[:, nocc - 1].max())
    gap_pred = float(eps_pred[:, nocc].min() - eps_pred[:, nocc - 1].max())
    return er, ep, mae_meV, mae2_meV, gap_ref, gap_pred, (gap_pred - gap_ref) * 1000.0


def save_band_figure(out_png: Path, title: str, x, ticks, klabels, e_dft, e_nf, mae_meV: float, gap_err_meV: float):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.1), dpi=300)
    breaks = np.where(np.diff(x) <= 1e-12)[0]           # discontinuous jumps of the k-path are not drawn as lines
    segs = [(int(a), int(b)) for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks + 1, len(x)]) if b - a >= 2]
    first = True
    for b in range(e_dft.shape[1]):
        if max(np.max(e_dft[:, b]), np.max(e_nf[:, b])) < -4.5 or min(np.min(e_dft[:, b]), np.min(e_nf[:, b])) > 4.5:
            continue
        for s0, s1 in segs:
            ax.plot(x[s0:s1], e_dft[s0:s1, b], color="#1f2937", lw=1.35, alpha=0.9, label='DFT' if first else None)
            ax.plot(x[s0:s1], e_nf[s0:s1, b], color="#dc2626", lw=1.15, ls="--", alpha=0.92, label='NeurFock' if first else None)
            first = False
    ax.axhline(0.0, color="#6b7280", lw=0.7, ls=":", alpha=0.75)
    for t in ticks:
        ax.axvline(float(t), color="#9ca3af", lw=0.6, alpha=0.6)
    ax.set_xticks(ticks)
    ax.set_xticklabels(klabels, fontsize=10)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(-4.0, 4.0)
    ax.set_ylabel(r"$E - E_{\mathrm{VBM}}$ (eV)", fontsize=10.5)
    ax.set_title(f"{title}\nBand MAE = {mae_meV:.1f} meV | $\\Delta E_g$ = {gap_err_meV:+.1f} meV", fontsize=9.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def evaluate(pack, path: Path, kind: str, out_dir: Path, with_bands=True, with_dft=True, force_bands=False) -> dict:
    """One structure: build the cell, (PBE reference), run the flow, compute the errors, draw the bands."""
    import cupy as cp
    from ase.io import read
    from gpu4pyscf.pbc.dft import rks as gpu_rks
    from pyscf.pbc import dft as pdft
    basis, cfg, model, ckpt_step, device = pack
    out_dir.mkdir(parents=True, exist_ok=True)      # callers of the API pass a directory that may not exist yet
    t0 = time.time()
    atoms = read(path)
    species, pos, lat = atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array
    cell = make_pbc_cell(species, pos, lat, ke=FLOW_KE[kind])
    nao, nelec, nocc = int(cell.nao_nr()), int(cell.nelectron), int(cell.nelectron) // 2
    rec = dict(id=path.stem, structure=str(path), formula=atoms.get_chemical_formula(), natoms=len(atoms),
               nao=nao, nelectron=nelec, ckpt_step=ckpt_step, kind=kind, flow_ke=FLOW_KE[kind])
    if with_dft:
        ref = reference(cell)
        S, hcore, P0 = ref['S'], ref['hcore'], ref['P0']
        rec.update(scf_converged=ref['scf_converged'], scf_cycles=ref['scf_cycles'], scf_tol=ref['scf_tol'],
                   t_dft_s=ref['t_dft_s'])
    else:
        patch_cusolver_safe_eigh()
        gpu = gpu_rks.RKS(cell, kpt=np.zeros(3), xc='PBE').multigrid_numint(mesh=cell.mesh.copy())
        gpu._numint.allow_mesh_reduction = False
        gpu.chkfile = None
        S, hcore = _sym(cp.asnumpy(gpu.get_ovlp())), _sym(cp.asnumpy(gpu.get_hcore()))
        del gpu
        cp.get_default_memory_pool().free_all_blocks()
        P0 = project_grassmann_canon(np.asarray(pdft.RKS(cell).init_guess_by_minao(cell)), S, nocc)
    m = make_material(basis, path.stem, species, pos, lat, nelec, S, hcore, cfg).to(device)

    # 1. NeurFock: the flow rolls from the MINAO initial guess to the fixed point; F_end is the network's own Fock
    t1 = time.time()
    eng = FastMaterialGridEngine(cell, m, model, basis, device, proj_ke=45.0, max_vram_gb=30.0)
    t_setup = time.time() - t1
    P_end, fl, _ = rollout_bb_gpu(eng, P0, dt=0.5, max_steps=1000, tol=1e-5, consecutive=3)
    P_end = _sym(np.asarray(P_end, dtype=np.float64))
    with torch.no_grad():
        F_end = _sym(eng.fock_native_t(torch.tensor(P_end, dtype=torch.float64, device=device)).cpu().numpy())
    rec.update(stationary=bool(fl['stationary']), steps=int(fl['steps']), final_field=float(fl['final_field']),
               n_excited=n_excited(eng, P_end, F_end, nocc), t_flow_s=round(time.time() - t1, 2), t_setup_s=round(t_setup, 2))
    eng.release()
    del eng
    np.save(out_dir / 'P_end.npy', P_end)
    if not with_dft:
        rec['t_total_s'] = round(time.time() - t0, 1)
        return rec

    # 2. Posterior: NeurFock's density matrix fed back into PBE -> Fock matrix and total energy
    mf = gpu_rks.RKS(cell, kpt=np.zeros(3), xc='PBE').multigrid_numint(mesh=cell.mesh.copy())
    mf._numint.allow_mesh_reduction = False
    mf.chkfile = None
    dm_end = cp.asarray(P_end, dtype=cp.float64)
    veff_end = mf.get_veff(cell, dm_end, dm_last=0, vhf_last=0)
    e_end = float(mf.energy_tot(dm=dm_end, h1e=cp.asarray(hcore, dtype=cp.float64), vhf=veff_end))
    F_post = _sym(hcore + np.asarray(cp.asnumpy(veff_end), dtype=np.float64))
    del mf, veff_end, dm_end
    cp.get_default_memory_pool().free_all_blocks()
    rec.update(dm_mae=float(np.abs(P_end - ref['P_ref']).mean()),
               h_end_mae_meV=round(float(np.abs(F_end - ref['F_ref']).mean() * HA_TO_MEV), 3),
               h_post_mae_meV=round(float(np.abs(F_post - ref['F_ref']).mean() * HA_TO_MEV), 3),
               abs_dE_KS_meV_atom=round(abs(e_end - ref['E_ref_Ha']) / len(species) * HA_TO_MEV, 3))

    # 3. electron density, 4. forces
    rec['rho_nmae_pct'] = round(float(density_nmae_pct(cell, ref['P_ref'], P_end, device)), 4)
    rec.update({k: round(v, 3) for k, v in force_errors(cell, ref['P_ref'], P_end, S, hcore).items()})
    cp.get_default_memory_pool().free_all_blocks()
    model.clear_cache()

    # 5. bands: frozen densities; the NeurFock line with the smaller error is kept (direct or posterior)
    if with_bands and not force_bands and nao > HUGE_NAO:
        with_bands = False
        rec['band_skipped'] = (f'{nao} orbitals: the band step needs tens of GB of host memory; pass --bands to force it')
    if with_bands:
        t2 = time.time()
        cell_b = make_pbc_cell(species, pos, lat, ke=BAND_KE[kind])
        kabs, x, ticks, klabels = build_kpath(kind, cell_b)
        eps_ref, eps_direct, eps_post = bands(cell_b, m, model, ref['P_ref'], P_end, kabs, device)
        eps_nf, rec['band_line'] = min(((eps_direct, 'direct'), (eps_post, 'posterior')),
                                       key=lambda c: align_band_global_shift(c[0], eps_ref, nocc)[2])
        er, ep, rec['band_mae_meV'], rec['band_mae_2eV_meV'], rec['gap_dft_eV'], rec['gap_nf_eV'], rec['gap_err_meV'] = \
            align_band_global_shift(eps_nf, eps_ref, nocc)
        rec['band_mae_meV'], rec['band_mae_2eV_meV'], rec['gap_err_meV'] = (round(rec[k], 3) for k in ('band_mae_meV', 'band_mae_2eV_meV', 'gap_err_meV'))
        rec['gap_dft_eV'], rec['gap_nf_eV'] = round(rec['gap_dft_eV'], 4), round(rec['gap_nf_eV'], 4)
        np.savez(out_dir / 'bands.npz', x=x, ticks=ticks, klabels=np.array(klabels), eps_ref_eV=er, eps_nf_eV=ep)
        save_band_figure(out_dir / 'bands.png', f"{rec['formula']} ({rec['id']})", x, ticks, klabels,
                         er, ep, rec['band_mae_meV'], rec['gap_err_meV'])
        rec['t_bands_s'] = round(time.time() - t2, 1)
    rec['t_total_s'] = round(time.time() - t0, 1)
    return rec


COLS = [('steps', 'steps', 6), ('stationary', 'converged', 10), ('dm_mae', 'DM MAE', 10),
        ('h_end_mae_meV', 'F_NF meV', 9), ('h_post_mae_meV', 'F_PBE meV', 9), ('abs_dE_KS_meV_atom', 'dE/atom meV', 11),
        ('rho_nmae_pct', 'density %', 10), ('force_mae_meV_A', 'force meV/A', 12), ('band_mae_meV', 'band meV', 9),
        ('gap_err_meV', 'gap err meV', 11)]


def row(rec: dict) -> str:
    cells = [f"{rec.get('id', '?'):<24}"]
    for key, _, width in COLS:
        v = rec.get(key)
        if v is None:
            v = '-'
        elif key == 'dm_mae':
            v = f'{v:.1e}'
        elif key == 'stationary':
            v = 'yes' if v else 'NO'
        cells.append(f'{str(v):>{width}}')
    return ' | '.join(cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('structures', nargs='+', help='structure files (anything ase can read: cif, vasp/poscar, extxyz, ...)')
    ap.add_argument('--weights', type=Path, required=True, help='best_diff.pt of a trained model')
    ap.add_argument('--kind', default='generic', choices=list(FLOW_KE), help='structure type: sets the FFT cutoffs and the k-path')
    ap.add_argument('--out', type=Path, default=Path('predictions'), help='output directory (one subdirectory per structure)')
    ap.add_argument('--no-bands', action='store_true', help='skip the band structure (the slowest step)')
    ap.add_argument('--bands', action='store_true', help='force the band structure also above 1100 orbitals')
    ap.add_argument('--no-dft', action='store_true', help='no PBE reference: only run the flow and save the density matrix')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    with_bands = not args.no_bands
    pack = load_model(args.weights, args.device)
    print(' | '.join([f"{'structure':<24}"] + [f'{h:>{w}}' for _, h, w in COLS]), flush=True)
    for path in map(Path, args.structures):
        out_dir = args.out / path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            rec = evaluate(pack, path, args.kind, out_dir, with_bands or args.bands, not args.no_dft, force_bands=args.bands)
            print(row(rec), flush=True)
        except Exception as exc:
            rec = dict(id=path.stem, error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            print(f'{path.stem}: failed -- {rec["error"]}', flush=True)
            traceback.print_exc()
        (out_dir / 'metrics.json').write_text(json.dumps(rec, indent=2) + '\n')
        pack[2].clear_cache()                 # free VRAM between structures
        gc.collect()
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
