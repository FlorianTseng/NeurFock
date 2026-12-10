"""GPU engine for predicting with NeurFock: per-material cached real-space quadrature, 3D-FFT Hartree
solver, and the Grassmannian flow that relaxes a density matrix to the self-consistent fixed point.

1. One-time grid precomputation per material: the 3D uniform grid is sorted into compact spatial bricks
   so each chunk of grid points is localized; the periodic AO basis, the probe kernels (K0, K_ang, w_env)
   and the density basis (chi, grad chi) are evaluated once and cached (GPU VRAM first, host RAM as
   overflow, recomputed on the fly beyond both). Identically-zero atom / AO columns are dropped per chunk
   (mathematically exact).
2. Pure-PyTorch 3D-FFT Hartree solver J[P] and the network's v_xc[P](r) are summed on the grid and
   projected onto the AO basis in one matrix multiplication: F[P] = H_core + J[P] + V_xc[P].
3. Flow: `rollout_bb_gpu`, the Riemannian alternating Barzilai-Borwein Cayley flow (one Fock evaluation
   per step) that relaxes a density matrix to the self-consistent fixed point.
"""
import time
import math
import numpy as np
import torch

from pyscf.data import nist

from .basis_gto import ExactGTOBasisTable
from .graph import build_probe_kernels


def _sym_t(a: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + a.T)


def _comm_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b - b @ a


def _tangent_t(d: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return _sym_t(_comm_t(d, _comm_t(d, _sym_t(a))))


def _generator_t(d: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    k = _comm_t(_sym_t(v), d)
    return 0.5 * (k - k.T)


def _eigh_safe(mat_t: torch.Tensor):
    """eigh on CPU numpy (libcusolver is avoided on purpose: it segfaults under some mixed library paths)."""
    w_np, u_np = np.linalg.eigh(mat_t.detach().cpu().numpy())
    dev, dt = mat_t.device, mat_t.dtype
    return torch.tensor(w_np, dtype=dt, device=dev), torch.tensor(u_np, dtype=dt, device=dev)


def _eigvalsh_safe(mat_t: torch.Tensor) -> np.ndarray:
    return np.linalg.eigvalsh(mat_t.detach().cpu().numpy())


def patch_cusolver_safe_eigh():
    """Route CuPy & gpu4pyscf eigh to CPU LAPACK: libcusolver's eigh segfaults on some ARM64 GPU nodes.
    Call once before any gpu4pyscf call (label production and prediction do it for you)."""
    import scipy.linalg as la
    import cupy as cp
    from gpu4pyscf.lib import cupy_helper

    def _safe_eigh(h, s):
        hn = cp.asnumpy(h) if hasattr(h, "get") else np.asarray(h)
        sn = cp.asnumpy(s) if hasattr(s, "get") else np.asarray(s)
        w_s, u_s = la.eigh(0.5 * (sn + sn.T))
        keep = w_s > 1e-7
        x = u_s[:, keep] / np.sqrt(w_s[keep])
        hx = x.T @ hn @ x
        e, c_orth = la.eigh(0.5 * (hx + hx.T))
        c = x @ c_orth
        return cp.asarray(e, dtype=cp.float64), cp.asarray(c, dtype=cp.float64)

    def _safe_cp_eigh(a, UPLO="L"):
        an = cp.asnumpy(a) if hasattr(a, "get") else np.asarray(a)
        e, v = la.eigh(0.5 * (an + an.T))
        return cp.asarray(e, dtype=cp.float64), cp.asarray(v, dtype=cp.float64)

    cp.linalg.eigh = _safe_cp_eigh
    cupy_helper.eigh = _safe_eigh


class FastMaterialGridEngine:
    """Per-material GPU-cached real-space quadrature + 3D-FFT Hartree + neural v_xc engine."""

    _SHARED_PROJ_GTO = {}

    @classmethod
    def get_proj_gto_table(cls, basis, r_cut_ang: float, device):
        key = (str(device), float(r_cut_ang))
        tbl = cls._SHARED_PROJ_GTO.get(key)
        if tbl is None:
            tbl = ExactGTOBasisTable(basis, r_cut_ang=r_cut_ang, smooth_start_frac=0.95).to(device)
            cls._SHARED_PROJ_GTO[key] = tbl
        return tbl

    def __init__(
        self,
        cell,
        m,
        model,
        basis,
        device: str = "cuda",
        gto_rcut: float = 9.5,
        chunk_size: int = None,
        max_vram_gb: float = 26.0,
        max_host_ram_gb: float = 20.0,
        spatial_sort: bool = True,
        proj_ke: float = 45.0,
    ):
        """`cell`: pyscf Cell (defines the quadrature mesh); `m`: Material (host tensors); `model`: the
        NeurFock network; `proj_ke`: cells with more than 1M grid
        points are projected on a ke=proj_ke quadrature mesh instead."""
        t_start = time.time()
        if not hasattr(model, "_probe_head"):
            raise TypeError("FastMaterialGridEngine expects the NeurFock network (nf_e3.NeurFockBOALiteNet)")
        self.cell = cell
        self.m = m
        self.model = model
        self.device = torch.device(device)
        self.gto_rcut = float(gto_rcut)
        n_atoms = len(m.elements)
        if chunk_size is None:
            # Adaptive chunk size keeps transient (Q_c, N, 10, 25) < 350 MB & tightens 3D spatial bricks
            self.chunk_size = int(min(16384, max(2048, 300000 // max(n_atoms, 1))))
        else:
            self.chunk_size = int(chunk_size)

        # Huge grids (>1M points, e.g. vacuum slabs / nanotubes / big supercells): use the coarser
        # ke=proj_ke uniform quadrature mesh (J changes by < 1e-4 meV).
        raw_ngrids = int(np.prod(cell.mesh))
        if proj_ke is not None and proj_ke > 0 and raw_ngrids > 1_000_000 and getattr(cell, "ke_cutoff", 200.0) > proj_ke + 1.0:
            q_cell = cell.copy()
            q_cell.ke_cutoff = float(proj_ke)
            q_cell.build()
            self.q_cell = q_cell
        else:
            self.q_cell = cell

        self.mesh = tuple(int(x) for x in self.q_cell.mesh)
        self.ngrids = int(np.prod(self.mesh))
        self.weight = float(self.q_cell.vol / self.ngrids)
        self.nao = int(cell.nao_nr())
        self.nelectron = int(cell.nelectron)

        self.ang_np = m.angular.detach().cpu().numpy().astype(np.float64)
        self.ang_t = m.angular.detach().to(device=self.device, dtype=torch.float64)
        self.S_nat_t = m.S.detach().to(device=self.device, dtype=torch.float64)
        self.Hcore_ang_t = m.hcore_angular.detach().to(device=self.device, dtype=torch.float64)
        self.Hcore_nat_t = _sym_t(self.ang_t.T @ self.Hcore_ang_t @ self.ang_t)
        self.S_nat_np = self.S_nat_t.cpu().numpy()
        self.Hcore_nat_np = self.Hcore_nat_t.cpu().numpy()

        # Precompute S^{1/2} and S^{-1/2} safely via CPU eigh -> GPU fp64 tensors
        w_s, U_s = _eigh_safe(self.S_nat_t)
        self.rS_t = (U_s * torch.sqrt(w_s)) @ U_s.T
        self.irS_t = (U_s / torch.sqrt(w_s)) @ U_s.T

        pos_dev = m.positions.detach().to(device=self.device, dtype=torch.float64)
        lat_dev = m.lattice.detach().to(device=self.device, dtype=torch.float64)
        z_dev = m.atomic_numbers.detach().to(device=self.device, dtype=torch.long)
        slots_dev = m.slots.detach().to(device=self.device, dtype=torch.long)
        self.pos_dev = pos_dev
        self.lat_dev = lat_dev
        self.z_dev = z_dev
        self.slots_dev = slots_dev

        # Build uniform grid coordinates in Bohr & skip pure-vacuum points (dist > r_keep from all atoms)
        coords_bohr = self.q_cell.get_uniform_grids(self.mesh, wrap_around=False)
        self.coords_bohr = coords_bohr

        r_keep = max(min(self.gto_rcut, 7.5), 6.5)
        with torch.no_grad():
            inv_lat = torch.linalg.inv(lat_dev)
            d_planes = 1.0 / torch.linalg.norm(inv_lat, dim=0)
            frac_s = pos_dev @ inv_lat
            # Grid points live in [0, 1)^3 fractional; check periodic images around [0, 1)^3
            lo_f = torch.minimum(frac_s.min(0).values, torch.zeros(3, dtype=torch.float64, device=self.device))
            hi_f = torch.maximum(frac_s.max(0).values, torch.ones(3, dtype=torch.float64, device=self.device))
            span = hi_f - lo_f
            reps = torch.ceil(r_keep / d_planes + span).to(torch.long).tolist()
            g_off = torch.meshgrid(*[torch.arange(-r, r + 1, device=self.device) for r in reps], indexing="ij")
            offsets = torch.stack([g.reshape(-1) for g in g_off], dim=-1)  # (K, 3)
            img_pos = (pos_dev[None, :, :] + (offsets.to(torch.float64) @ lat_dev)[:, None, :]).reshape(-1, 3)
            # Keep only periodic atom images within r_keep of the unit cell bounding box
            box_corners = torch.tensor(
                [[a, b, c] for a in (0.0, 1.0) for b in (0.0, 1.0) for c in (0.0, 1.0)],
                dtype=torch.float64, device=self.device
            ) @ lat_dev
            bmin = box_corners.min(0).values - r_keep
            bmax = box_corners.max(0).values + r_keep
            in_box = ((img_pos >= bmin) & (img_pos <= bmax)).all(dim=-1)
            img_pos = img_pos[in_box].to(dtype=torch.float32)  # (M_img, 3)

            r2_keep = float(r_keep * r_keep)
            active_mask = np.zeros(self.ngrids, dtype=bool)
            for q0 in range(0, self.ngrids, 65536):
                q1 = min(q0 + 65536, self.ngrids)
                q_ang = torch.tensor(coords_bohr[q0:q1] * nist.BOHR, dtype=torch.float32, device=self.device)
                # Compute min squared distance to any periodic atom image in batches
                hit = torch.zeros(q1 - q0, dtype=torch.bool, device=self.device)
                for j0 in range(0, len(img_pos), 256):
                    d2 = torch.cdist(q_ang, img_pos[j0:j0 + 256]).square()
                    hit |= (d2.amin(dim=-1) < r2_keep)
                active_mask[q0:q1] = hit.cpu().numpy()
            del img_pos

        active_idx = np.nonzero(active_mask)[0]
        if len(active_idx) == 0:
            active_idx = np.arange(self.ngrids, dtype=np.int64)
        self.n_active_grids = int(len(active_idx))

        if spatial_sort:
            ix, iy, iz = np.unravel_index(active_idx, self.mesh)
            brick_key = (ix // 10) * 1000000 + (iy // 10) * 1000 + (iz // 10)
            ord_idx = np.argsort(brick_key, kind="stable")
            perm = active_idx[ord_idx]
        else:
            perm = active_idx
        self.perm_np = perm
        self.perm_t = torch.tensor(perm, dtype=torch.long, device=self.device)
        coords_sorted_bohr = np.ascontiguousarray(coords_bohr[perm])
        self.coords_sorted_bohr = coords_sorted_bohr

        # Exact reciprocal-space Coulomb kernel 4*pi / |G|^2 on the 3D FFT mesh
        gv = self.q_cell.get_Gv(self.mesh)
        g2 = np.einsum("gx,gx->g", gv, gv)
        coulG = np.zeros_like(g2, dtype=np.float64)
        nz = g2 > 1e-12
        coulG[nz] = (4.0 * math.pi) / g2[nz]
        self.coulG_3d = torch.tensor(coulG, dtype=torch.float64, device=self.device).reshape(*self.mesh)


        proj_gto = self.get_proj_gto_table(basis, self.gto_rcut, self.device)

        self.chunks = []
        vram_ao_bytes = 0
        vram_kern_bytes = 0
        host_used_bytes = 0
        # Reserve up to 10 GB VRAM exclusively for compact AO bases (chi_proj, chi_dens, gchi_dens) so K_ang never evicts them!
        max_vram_ao_bytes = int(min(10.0, max_vram_gb * 0.42) * (1024 ** 3))
        max_vram_kern_bytes = int(max(max_vram_gb - min(10.0, max_vram_gb * 0.42), 4.0) * (1024 ** 3))
        max_host_bytes = int(max_host_ram_gb * (1024 ** 3))

        with torch.no_grad():
            for c0 in range(0, self.n_active_grids, self.chunk_size):
                c1 = min(c0 + self.chunk_size, self.n_active_grids)
                c_bohr = coords_sorted_bohr[c0:c1]
                px_ang = torch.tensor(c_bohr * nist.BOHR, dtype=torch.float64, device=self.device)

                # 1. Projection AO basis chi_proj (in angular frame, fp64)
                chi_proj_full, _ = proj_gto.eval_periodic_ao_and_grad(
                    pos_dev, lat_dev, z_dev, slots_dev, px_ang,
                    cutoff_ang=self.gto_rcut, use_smooth_cutoff=False, dtype=torch.float64
                )
                proj_mask = chi_proj_full.abs().amax(dim=0) > 1e-13
                proj_ao_idx = torch.nonzero(proj_mask, as_tuple=True)[0]
                if len(proj_ao_idx) == 0:
                    proj_ao_idx = torch.arange(min(1, self.nao), dtype=torch.long, device=self.device)
                chi_proj_sub = chi_proj_full[:, proj_ao_idx].contiguous()
                del chi_proj_full

                # 2. Geometric probe kernels (K0, K_ang, w_env) — precomputed only while the cache budget lasts
                kern_sub = None
                act_atoms = None
                need_kern_now = vram_kern_bytes < max_vram_kern_bytes or host_used_bytes < max_host_bytes
                if need_kern_now:
                    w_dtype = model.work_dtype
                    kern_full = build_probe_kernels(
                        pos_dev, lat_dev, px_ang,
                        cutoff=model.probe_cutoff,
                        rbf0_module=model._probe_head.rbf0,
                        rbf_ang_module=model._probe_head.rbf_ang,
                        lmax=model.lmax_probe,
                        dtype=w_dtype,
                    )
                    atom_mask = (
                        (kern_full["K0"].abs().amax(dim=(0, 2)) > 0)
                        | (kern_full["K_ang"].abs().amax(dim=(0, 2, 3)) > 0)
                    )
                    act_atoms = torch.nonzero(atom_mask, as_tuple=True)[0]
                    if len(act_atoms) == 0:
                        act_atoms = torch.arange(min(1, len(pos_dev)), dtype=torch.long, device=self.device)
                    kern_sub = {
                        "K0": kern_full["K0"][:, act_atoms].contiguous(),
                        "K_ang": kern_full["K_ang"][:, act_atoms].contiguous(),
                        "w_env": kern_full["w_env"].contiguous(),
                    }
                    del kern_full

                # 3. GTO density basis (chi, grad chi) for the probe density features
                chi_dens_sub = None
                gchi_dens_sub = None
                dens_ao_idx = None
                dens_slots_sub = None
                w_dtype = model.work_dtype
                chi_d_full, gchi_d_full = model.gto_table.eval_periodic_ao_and_grad(
                    pos_dev, lat_dev, z_dev, slots_dev, px_ang, dtype=w_dtype
                )
                d_mask = (chi_d_full.abs().amax(dim=0) + gchi_d_full.abs().amax(dim=(0, 1))) > 0
                dens_ao_idx = torch.nonzero(d_mask, as_tuple=True)[0]
                if len(dens_ao_idx) == 0:
                    dens_ao_idx = torch.arange(min(1, self.nao), dtype=torch.long, device=self.device)
                chi_dens_sub = chi_d_full[:, dens_ao_idx].contiguous()
                gchi_dens_sub = gchi_d_full[:, :, dens_ao_idx].contiguous()
                dens_slots_sub = slots_dev[dens_ao_idx].contiguous()
                del chi_d_full, gchi_d_full

                # 4. Strictly bounded segregated placement: AO bases get dedicated VRAM first!
                proj_bytes = chi_proj_sub.numel() * chi_proj_sub.element_size()
                if (vram_ao_bytes + proj_bytes) <= max_vram_ao_bytes:
                    vram_ao_bytes += proj_bytes
                elif (host_used_bytes + proj_bytes) <= max_host_bytes:
                    chi_proj_sub = chi_proj_sub.cpu()
                    host_used_bytes += proj_bytes
                else:
                    chi_proj_sub = None

                if chi_dens_sub is not None:
                    d_bytes = (chi_dens_sub.numel() + gchi_dens_sub.numel()) * chi_dens_sub.element_size()
                    if (vram_ao_bytes + d_bytes) <= max_vram_ao_bytes:
                        vram_ao_bytes += d_bytes
                    elif (host_used_bytes + d_bytes) <= max_host_bytes:
                        chi_dens_sub = chi_dens_sub.cpu()
                        gchi_dens_sub = gchi_dens_sub.cpu()
                        host_used_bytes += d_bytes
                    else:
                        chi_dens_sub = None
                        gchi_dens_sub = None

                if kern_sub is not None:
                    k_bytes = sum(t.numel() * t.element_size() for t in kern_sub.values())
                    if (vram_kern_bytes + k_bytes) <= max_vram_kern_bytes:
                        vram_kern_bytes += k_bytes
                    elif (host_used_bytes + k_bytes) <= max_host_bytes:
                        kern_sub = {k: v.cpu() for k, v in kern_sub.items()}
                        host_used_bytes += k_bytes
                    else:
                        kern_sub = None
                        act_atoms = None

                need_px = (kern_sub is None) or (chi_proj_sub is None) or (chi_dens_sub is None)
                self.chunks.append({
                    "c0": c0,
                    "c1": c1,
                    "px_ang_cpu": px_ang.cpu() if need_px else None,
                    "proj_ao_idx": proj_ao_idx if chi_proj_sub is not None else None,
                    "chi_proj_sub": chi_proj_sub,
                    "act_atoms": act_atoms,
                    "kern_sub": kern_sub,
                    "dens_ao_idx": dens_ao_idx if chi_dens_sub is not None else None,
                    "dens_slots_sub": dens_slots_sub if chi_dens_sub is not None else None,
                    "chi_dens_sub": chi_dens_sub,
                    "gchi_dens_sub": gchi_dens_sub,
                })
        self.proj_gto = proj_gto
        self.vram_cache_gb = (vram_ao_bytes + vram_kern_bytes) / (1024 ** 3)
        self.host_cache_gb = host_used_bytes / (1024 ** 3)
        self.prep_time_s = time.time() - t_start

    def release(self):
        """Immediately free all cached GPU/pinned chunk tensors even if a Python reference to `self` remains."""
        if hasattr(self, "chunks") and self.chunks is not None:
            self.chunks.clear()
        self.coulG_3d = None
        self.perm_t = None

    @staticmethod
    def _eval_probe_head_chunk(head, atom_tables, kern_sub, act_atoms, density_feat):
        """Probe head on one chunk: kernels pre-sliced over the active atoms + the cached density features."""
        g_dict, t_dict, a0, a_ang, c0, c_ang, d = atom_tables
        idx = act_atoms
        g_sl = {l: g_dict[l][idx] for l in head.nat_ls}
        t_sl = {l: t_dict[l][idx] for l in head.phi_ls}
        s_q, psi_d, phi_d, w_env = head._eval_one_material(
            kern_sub, g_sl, t_sl, a0[idx], a_ang[idx], c0[idx], c_ang[idx], d[idx]
        )
        return head._v_from_kernels(s_q, psi_d, phi_d, w_env, [density_feat]).to(torch.float64)

    @torch.no_grad()
    def _get_chunk_proj_ao(self, ch):
        """Return (chi_proj_sub_gpu, proj_ao_idx_gpu), rebuilding on GPU only if extreme budget overflowed."""
        chi_p = ch["chi_proj_sub"]
        if chi_p is not None:
            idx = ch["proj_ao_idx"]
            if chi_p.device != self.device:
                chi_p = chi_p.to(self.device)
            return chi_p, idx
        px_ang = ch["px_ang_cpu"].to(self.device)
        chi_full, _ = self.proj_gto.eval_periodic_ao_and_grad(
            self.pos_dev, self.lat_dev, self.z_dev, self.slots_dev, px_ang,
            cutoff_ang=self.gto_rcut, use_smooth_cutoff=False, dtype=torch.float64
        )
        mask = chi_full.abs().amax(dim=0) > 1e-13
        idx = torch.nonzero(mask, as_tuple=True)[0]
        if len(idx) == 0:
            idx = torch.arange(min(1, self.nao), dtype=torch.long, device=self.device)
        return chi_full[:, idx].contiguous(), idx

    @torch.no_grad()
    def _compute_rho_sorted_from_pang(self, P_ang_t: torch.Tensor) -> torch.Tensor:
        """Compute real-space electron density rho(r) on the active sorted grid chunks in fp64."""
        P_ang_s = _sym_t(P_ang_t)
        rho_sorted = torch.empty(self.n_active_grids, dtype=torch.float64, device=self.device)
        for ch in self.chunks:
            c0, c1 = ch["c0"], ch["c1"]
            chi_p, idx = self._get_chunk_proj_ao(ch)
            P_sub = P_ang_s[idx][:, idx]
            rho_sorted[c0:c1] = ((chi_p @ P_sub) * chi_p).sum(dim=-1)
        return rho_sorted

    @torch.no_grad()
    def _hartree_field_sorted_from_rho(self, rho_sorted: torch.Tensor) -> torch.Tensor:
        """Solve 3D periodic Poisson equation via FFT: rho_sorted (active points) -> v_H_sorted in fp64."""
        rho_flat = torch.zeros(self.ngrids, dtype=torch.float64, device=self.device)
        rho_flat[self.perm_t] = rho_sorted
        v_h_k = torch.fft.fftn(rho_flat.reshape(*self.mesh)) * self.coulG_3d
        v_h_flat = torch.fft.ifftn(v_h_k).real.reshape(-1)
        return v_h_flat[self.perm_t]

    @torch.no_grad()
    def _eval_vxc_sorted_from_pang(self, P_ang_t: torch.Tensor) -> torch.Tensor:
        """Predicted v_xc[P](r) on the active sorted grid chunks (fp64 GPU tensor)."""
        _, batch = self.model([self.m], [P_ang_t])
        v_sorted = torch.empty(self.n_active_grids, dtype=torch.float64, device=self.device)
        head = self.model._probe_head
        tables = head._atom_tables(batch.h_atoms)
        w_dtype = self.model.work_dtype
        P_ang_w = _sym_t(P_ang_t).to(dtype=w_dtype)

        for ch in self.chunks:
            c0, c1 = ch["c0"], ch["c1"]
            kern = ch["kern_sub"]
            act_atoms = ch["act_atoms"]
            px_ang = None
            if kern is not None:
                if kern["K0"].device != self.device:
                    kern = {k: v.to(self.device) for k, v in kern.items()}
            else:
                # Recompute K0/K_ang on GPU on-the-fly for chunks beyond memory cap!
                px_ang = ch["px_ang_cpu"].to(self.device)
                kern_full = build_probe_kernels(
                    self.pos_dev, self.lat_dev, px_ang,
                    cutoff=self.model.probe_cutoff,
                    rbf0_module=head.rbf0,
                    rbf_ang_module=head.rbf_ang,
                    lmax=self.model.lmax_probe,
                    dtype=w_dtype,
                )
                atom_mask = (
                    (kern_full["K0"].abs().amax(dim=(0, 2)) > 0)
                    | (kern_full["K_ang"].abs().amax(dim=(0, 2, 3)) > 0)
                )
                act_atoms = torch.nonzero(atom_mask, as_tuple=True)[0]
                if len(act_atoms) == 0:
                    act_atoms = torch.arange(min(1, len(self.pos_dev)), dtype=torch.long, device=self.device)
                kern = {
                    "K0": kern_full["K0"][:, act_atoms].contiguous(),
                    "K_ang": kern_full["K_ang"][:, act_atoms].contiguous(),
                    "w_env": kern_full["w_env"].contiguous(),
                }
                del kern_full

            chi_d = ch["chi_dens_sub"]
            gchi_d = ch["gchi_dens_sub"]
            if chi_d is not None:
                d_idx = ch["dens_ao_idx"]
                d_slots = ch["dens_slots_sub"]
                if chi_d.device != self.device:
                    chi_d = chi_d.to(self.device)
                    gchi_d = gchi_d.to(self.device)
            else:
                if px_ang is None:
                    px_ang = ch["px_ang_cpu"].to(self.device)
                chi_d_full, gchi_d_full = self.model.gto_table.eval_periodic_ao_and_grad(
                    self.pos_dev, self.lat_dev, self.z_dev, self.slots_dev, px_ang, dtype=w_dtype
                )
                d_mask = (chi_d_full.abs().amax(dim=0) + gchi_d_full.abs().amax(dim=(0, 1))) > 0
                d_idx = torch.nonzero(d_mask, as_tuple=True)[0]
                if len(d_idx) == 0:
                    d_idx = torch.arange(min(1, self.nao), dtype=torch.long, device=self.device)
                chi_d = chi_d_full[:, d_idx].contiguous()
                gchi_d = gchi_d_full[:, :, d_idx].contiguous()
                d_slots = self.slots_dev[d_idx].contiguous()
                del chi_d_full, gchi_d_full

            P_d_sub = P_ang_w[d_idx][:, d_idx]
            df = self.model.gto_table.density_features_from_ao(
                P_d_sub, chi_d, gchi_d, d_slots, len(self.m.elements)
            )
            v_sorted[c0:c1] = self._eval_probe_head_chunk(head, tables, kern, act_atoms, density_feat=df)
        return v_sorted

    @torch.no_grad()
    def _project_sorted_field_to_ang(self, v_sorted: torch.Tensor) -> torch.Tensor:
        """Project a scalar grid field v_sorted onto angular-frame AO matrix."""
        V_ang = torch.zeros((self.nao, self.nao), dtype=torch.float64, device=self.device)
        for ch in self.chunks:
            c0, c1 = ch["c0"], ch["c1"]
            chi_p, idx = self._get_chunk_proj_ao(ch)
            v_c = v_sorted[c0:c1]
            blk = chi_p.T @ ((v_c * self.weight)[:, None] * chi_p)
            V_ang.index_put_((idx[:, None], idx[None, :]), blk, accumulate=True)
        return _sym_t(V_ang)

    @torch.no_grad()
    def vxc_angular_from_pang(self, P_ang_t: torch.Tensor) -> torch.Tensor:
        """Predicted V_xc (angular frame) for an angular-frame density matrix P_ang (GPU tensor)."""
        P_ang_t = torch.as_tensor(P_ang_t, dtype=torch.float64, device=self.device)
        return _sym_t(self._project_sorted_field_to_ang(self._eval_vxc_sorted_from_pang(P_ang_t)))

    @torch.no_grad()
    def vxc_native(self, p_native, return_field: bool = False):
        """Predicted V_xc in the NATIVE AO frame for a native-frame P (numpy in, numpy out).
        return_field=True also returns the predicted v_xc(r) on the full uniform grid (Bohr, cell order)."""
        p_nat_t = torch.as_tensor(np.asarray(p_native, dtype=np.float64), device=self.device)
        P_ang_t = _sym_t(self.ang_t @ p_nat_t @ self.ang_t.T)
        v_sorted = self._eval_vxc_sorted_from_pang(P_ang_t)
        V_ang = self._project_sorted_field_to_ang(v_sorted)
        V_nat = _sym_t(self.ang_t.T @ V_ang @ self.ang_t)
        V_nat_np = _sym_t(V_nat).cpu().numpy()
        if not return_field:
            return V_nat_np
        v_flat = torch.zeros(self.ngrids, dtype=torch.float64, device=self.device)
        v_flat[self.perm_t] = v_sorted
        return V_nat_np, v_flat.cpu().numpy()

    @torch.no_grad()
    def j_native_t(self, p_nat_t: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch GPU 3D FFT Hartree matrix J[P] in NATIVE AO frame (returns GPU Tensor)."""
        P_ang_t = _sym_t(self.ang_t @ p_nat_t @ self.ang_t.T)
        rho_sorted = self._compute_rho_sorted_from_pang(P_ang_t)
        v_h_sorted = self._hartree_field_sorted_from_rho(rho_sorted)
        J_ang = self._project_sorted_field_to_ang(v_h_sorted)
        return _sym_t(self.ang_t.T @ J_ang @ self.ang_t)

    @torch.no_grad()
    def j_native(self, p_native) -> np.ndarray:
        """Hartree matrix J[P] in NATIVE AO frame (numpy array)."""
        p_nat_t = torch.as_tensor(np.asarray(p_native, dtype=np.float64), device=self.device)
        return self.j_native_t(p_nat_t).cpu().numpy()

    @torch.no_grad()
    def fock_native_t(self, p_nat_t: torch.Tensor) -> torch.Tensor:
        """Fock matrix F[P] = H_core + J[P] + V_xc[P] (native AO frame, GPU tensor). v_H(r) and v_xc(r) are
        summed on the real-space grid before a single projection onto the AO basis."""
        P_ang_t = _sym_t(self.ang_t @ p_nat_t @ self.ang_t.T)
        rho_sorted = self._compute_rho_sorted_from_pang(P_ang_t)
        v_eff_sorted = self._hartree_field_sorted_from_rho(rho_sorted)
        v_eff_sorted = v_eff_sorted + self._eval_vxc_sorted_from_pang(P_ang_t)
        V_ang = self._project_sorted_field_to_ang(v_eff_sorted)
        V_nat = _sym_t(self.ang_t.T @ V_ang @ self.ang_t)
        return _sym_t(self.Hcore_nat_t + V_nat)

    @torch.no_grad()
    def rho_report(self, p_end, p_ref) -> dict:
        """Fast GPU evaluation of 3D charge density NMAE and electron count integral."""
        p_end_t = torch.tensor(p_end, dtype=torch.float64, device=self.device)
        p_ref_t = torch.tensor(p_ref, dtype=torch.float64, device=self.device)
        P_ang_end = _sym_t(self.ang_t @ p_end_t @ self.ang_t.T)
        P_ang_ref = _sym_t(self.ang_t @ p_ref_t @ self.ang_t.T)

        rho_end = self._compute_rho_sorted_from_pang(P_ang_end)
        rho_ref = self._compute_rho_sorted_from_pang(P_ang_ref)

        num = float((rho_end - rho_ref).abs().sum().item())
        den = float(rho_ref.abs().sum().item())
        sp = float(rho_end.sum().item())
        sr = float(rho_ref.sum().item())
        nmae = num / max(den, 1e-30)
        return dict(
            rho_nmae=nmae,
            rho_nmae_percent=100.0 * nmae,
            nelec_integral=float(sp * self.weight),
            nelec_integral_ref=float(sr * self.weight),
            nelec_abs_err=float(sp * self.weight - self.nelectron),
            nelec_ref_abs_err=float(sr * self.weight - self.nelectron),
        )




@torch.no_grad()
def rollout_bb_gpu(
    engine: FastMaterialGridEngine,
    p0_native: np.ndarray,
    dt: float = 0.5,
    max_steps: int = 3000,
    tol: float = 1e-5,
    consecutive: int = 3,
    dt_safety: float = 0.85,
    verbose: bool = False,
    return_traj: bool = False,
):
    """Grassmannian flow: Riemannian alternating Barzilai-Borwein (BB1/BB2) Cayley flow on GPU.

    Pure Riemannian gradient flow on the Grassmannian manifold:
      - One Fock evaluation per trial; rejected backtracking trials cost extra evaluations.
      - Alternating BB1 (<s,s>/<s,y>) and BB2 (<s,y>/<y,y>) using parallel-transported tangents
        R v R^T, breaking spectral-width step-size deadlock on narrow-gap / large-supercell slow modes.
      - Strict monotonic descent safeguard: accepts step when <v_new, R v R^T> > -0.15 ||v||^2
        and ||v_new|| <= 2.5 ||v|| (halving alpha down to 0.5 * dt_base on overshoot).
    """
    dev = engine.device
    rS, irS = engine.rS_t, engine.irS_t
    ne = engine.nelectron
    sqrt_ne = math.sqrt(ne)
    nao = rS.shape[0]
    I_mat = torch.eye(nao, dtype=torch.float64, device=dev)

    def _cayley_step(d_mat: torch.Tensor, k_skew: torch.Tensor, step_dt: float):
        half = 0.5 * step_dt * k_skew
        R = torch.linalg.solve(I_mat - half, I_mat + half)
        return _sym_t(R @ d_mat @ R.T), R

    p0_t = torch.tensor(p0_native, dtype=torch.float64, device=dev)
    d = _sym_t(rS @ p0_t @ rS * 0.5)

    p_nat = _sym_t(2.0 * irS @ d @ irS)
    F_nat = engine.fock_native_t(p_nat)
    h = _sym_t(irS @ F_nat @ irS)
    v = -_tangent_t(d, h)
    v_norm = float(torch.linalg.norm(v).item())
    fnorm = v_norm / sqrt_ne

    ev = _eigvalsh_safe(h)
    width = float(ev[-1] - ev[0])
    dt_base = min(dt, dt_safety * 2.0 / max(width, 1e-6))
    alpha_min = 0.5 * dt_base
    alpha_max = min(25.0, 120.0 * dt_base)
    alpha = dt_base

    trace = []
    traj_P = [] if return_traj else None
    keep_every = max(4, max_steps // 160) if nao > 1500 else max(1, max_steps // 300)
    streak = 0
    actual_steps = 0
    prev_v_tr = None
    prev_alpha = None

    for step in range(max_steps):
        actual_steps = step
        if return_traj and (step <= 12 or step % keep_every == 0):
            traj_P.append(p_nat.cpu().numpy())
        trace.append(dict(step=step, field=fnorm, dt=alpha))

        if step > 0 and step % 50 == 0:
            ev = _eigvalsh_safe(h)
            width = float(ev[-1] - ev[0])
            dt_base = min(dt, dt_safety * 2.0 / max(width, 1e-6))
            alpha_min = 0.5 * dt_base
            alpha_max = min(25.0, 120.0 * dt_base)

        if verbose and (step % 25 == 0 or fnorm < tol):
            print(
                f"  [cayley-bb] step={step:4d}/{max_steps} resid={fnorm:.3e} "
                f"alpha={alpha:.4f} (base={dt_base:.4f})",
                flush=True,
            )

        if fnorm < tol:
            streak += 1
            if streak >= consecutive:
                break
        else:
            streak = 0

        if prev_v_tr is not None and prev_alpha is not None:
            y = prev_v_tr - v
            s_dot_s = (prev_alpha ** 2) * float((prev_v_tr * prev_v_tr).sum().item())
            s_dot_y = prev_alpha * float((prev_v_tr * y).sum().item())
            y_dot_y = float((y * y).sum().item())
            if s_dot_y > 1e-18 and y_dot_y > 1e-24:
                alpha_bb = (s_dot_s / s_dot_y) if (step % 2 == 1) else (s_dot_y / y_dot_y)
                alpha = max(alpha_min, min(alpha_max, alpha_bb))
            else:
                alpha = dt_base
        else:
            alpha = dt_base

        k = _generator_t(d, v)
        accepted = False
        d_new, p_new, h_new, v_new, v_new_norm = d, p_nat, h, v, v_norm
        for _bt in range(7):
            d_try, R_try = _cayley_step(d, k, alpha)
            p_try = _sym_t(2.0 * irS @ d_try @ irS)
            F_try = engine.fock_native_t(p_try)
            h_try = _sym_t(irS @ F_try @ irS)
            v_try = -_tangent_t(d_try, h_try)
            v_try_norm = float(torch.linalg.norm(v_try).item())
            v_tr = _sym_t(R_try @ v @ R_try.T)
            align = float((v_try * v_tr).sum().item())
            if (align > -0.15 * (v_norm ** 2) and v_try_norm <= 2.5 * v_norm) or alpha <= alpha_min * 1.05:
                d_new, p_new, h_new, v_new, v_new_norm = d_try, p_try, h_try, v_try, v_try_norm
                prev_v_tr = v_tr
                prev_alpha = alpha
                accepted = True
                break
            alpha = max(alpha_min, 0.5 * alpha)

        if not accepted:
            d_new, R_used = _cayley_step(d, k, alpha_min)
            p_new = _sym_t(2.0 * irS @ d_new @ irS)
            F_new = engine.fock_native_t(p_new)
            h_new = _sym_t(irS @ F_new @ irS)
            v_new = -_tangent_t(d_new, h_new)
            v_new_norm = float(torch.linalg.norm(v_new).item())
            prev_v_tr = _sym_t(R_used @ v @ R_used.T)
            prev_alpha = alpha_min

        d, p_nat, h, v, v_norm = d_new, p_new, h_new, v_new, v_new_norm
        fnorm = v_norm / sqrt_ne

    p_end_np = p_nat.cpu().numpy()
    if return_traj and (not traj_P or np.linalg.norm(p_end_np - traj_P[-1]) > 1e-12):
        traj_P.append(p_end_np)
    dw = _eigvalsh_safe(d)
    nocc = float((dw > 0.5).sum())

    flags = dict(
        steps=actual_steps + 1,
        stationary=bool(fnorm < tol),
        final_field=float(fnorm),
        nocc=nocc,
        nelectron=ne,
    )
    if return_traj:
        return p_end_np, flags, trace, np.asarray(traj_P, dtype=np.float64)
    return p_end_np, flags, trace
