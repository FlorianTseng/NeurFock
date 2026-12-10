"""Exact pure-PyTorch periodic contracted GTO evaluator in the e3nn angular AO layout.

Computes exact angular-frame atomic orbitals chi(r) and spatial gradients grad chi(r)
directly from the frozen OrbitalBasis parameters (no PySCF call at forward time),
using singularity-free real solid harmonics R_lm(r) = r^l Y_lm(r_hat) for l = 0..3.

All outputs are strictly O(3)-equivariant, lattice-translation invariant,
single-atom-image-flip invariant, and supercell-replication invariant.
"""
import math
import torch
from torch import nn
import numpy as np
from pyscf.data import nist

BOHR_TO_ANG = float(nist.BOHR)
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG


def solid_harmonics_and_grad(r_bohr: torch.Tensor):
    """Exact e3nn real solid harmonics R_lm(r) = r^l Y_lm^(e3nn, integral)(r_hat)
    and exact gradients dR_lm/dr (w.r.t. r in Bohr) for l = 0, 1, 2, 3.

    Matches e3nn.o3.spherical_harmonics(l, u, normalize=True, normalization="integral")
    (where e3nn uses y as the polar axis and l=1 is Cartesian [x, y, z] order!).

    Args:
        r_bohr: (..., 3) displacement vectors in Bohr.
    Returns:
        R:  dict[l -> (..., 2*l+1)]
        dR: dict[l -> (..., 2*l+1, 3)]  (gradient w.r.t. r_bohr)
    """
    x, y, z = r_bohr[..., 0], r_bohr[..., 1], r_bohr[..., 2]
    zero = torch.zeros_like(x)
    one = torch.ones_like(x)
    inv_s4pi = 1.0 / math.sqrt(4.0 * math.pi)

    # l = 0
    R0 = (inv_s4pi * one).unsqueeze(-1)
    dR0 = torch.zeros(r_bohr.shape[:-1] + (1, 3), dtype=r_bohr.dtype, device=r_bohr.device)

    # l = 1: e3nn order is Cartesian [x, y, z] * sqrt(3 / 4pi)
    c1 = math.sqrt(3.0) * inv_s4pi
    R1 = c1 * torch.stack((x, y, z), dim=-1)
    dR1 = torch.zeros(r_bohr.shape[:-1] + (3, 3), dtype=r_bohr.dtype, device=r_bohr.device)
    dR1[..., 0, 0] = c1
    dR1[..., 1, 1] = c1
    dR1[..., 2, 2] = c1

    # l = 2: e3nn polynomials * 1/sqrt(4pi)
    x2, y2, z2 = x * x, y * y, z * z
    x2z2 = x2 + z2
    s15 = math.sqrt(15.0) * inv_s4pi
    s5 = math.sqrt(5.0) * inv_s4pi
    h15 = 0.5 * s15
    R2 = torch.stack((
        s15 * x * z,
        s15 * x * y,
        s5 * (y2 - 0.5 * x2z2),
        s15 * y * z,
        h15 * (z2 - x2),
    ), dim=-1)
    dR2 = torch.stack((
        torch.stack((s15 * z, zero, s15 * x), dim=-1),
        torch.stack((s15 * y, s15 * x, zero), dim=-1),
        torch.stack((-s5 * x, 2.0 * s5 * y, -s5 * z), dim=-1),
        torch.stack((zero, s15 * z, s15 * y), dim=-1),
        torch.stack((-s15 * x, zero, s15 * z), dim=-1),
    ), dim=-2)

    # l = 3: e3nn polynomials * 1/sqrt(4pi)
    k0 = math.sqrt(35.0 / 8.0) * inv_s4pi
    k1 = math.sqrt(105.0) * inv_s4pi
    k2 = math.sqrt(21.0 / 8.0) * inv_s4pi
    k3 = 0.5 * math.sqrt(7.0) * inv_s4pi
    k5 = 0.5 * math.sqrt(105.0) * inv_s4pi
    R3 = torch.stack((
        k0 * x * (3.0 * z2 - x2),
        k1 * x * y * z,
        k2 * x * (4.0 * y2 - x2z2),
        k3 * y * (2.0 * y2 - 3.0 * x2z2),
        k2 * z * (4.0 * y2 - x2z2),
        k5 * y * (z2 - x2),
        k0 * z * (z2 - 3.0 * x2),
    ), dim=-1)
    dR3 = torch.stack((
        torch.stack((k0 * 3.0 * (z2 - x2), zero, k0 * 6.0 * x * z), dim=-1),
        torch.stack((k1 * y * z, k1 * x * z, k1 * x * y), dim=-1),
        torch.stack((k2 * (4.0 * y2 - 3.0 * x2 - z2), k2 * 8.0 * x * y, -k2 * 2.0 * x * z), dim=-1),
        torch.stack((-k3 * 6.0 * x * y, k3 * (6.0 * y2 - 3.0 * x2z2), -k3 * 6.0 * y * z), dim=-1),
        torch.stack((-k2 * 2.0 * x * z, k2 * 8.0 * y * z, k2 * (4.0 * y2 - x2 - 3.0 * z2)), dim=-1),
        torch.stack((-k5 * 2.0 * x * y, k5 * (z2 - x2), k5 * 2.0 * y * z), dim=-1),
        torch.stack((-k0 * 6.0 * x * z, zero, k0 * 3.0 * (z2 - x2)), dim=-1),
    ), dim=-2)

    return {0: R0, 1: R1, 2: R2, 3: R3}, {0: dR0, 1: dR1, 2: dR2, 3: dR3}


def smooth_envelope_and_deriv(r: torch.Tensor, r_start: float, r_cut: float):
    """C^2 smooth cutoff envelope f(r) = 1 for r <= r_start, 0 for r >= r_cut.
    Returns (f, df/dr). Both r, r_start, r_cut in the SAME units.
    """
    span = max(r_cut - r_start, 1e-8)
    u = ((r - r_start) / span).clamp(0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    f = 1.0 - 10.0 * u3 + 15.0 * u3 * u - 6.0 * u3 * u2
    df_du = -30.0 * u2 + 60.0 * u3 - 30.0 * u2 * u2
    in_zone = (r > r_start) & (r < r_cut)
    df_dr = torch.where(in_zone, df_du / span, torch.zeros_like(r))
    return f, df_dr


class ExactGTOBasisTable(nn.Module):
    """Precomputed normalized primitive Gaussian table for all elements in OrbitalBasis.

    Maps each atomic number Z -> exact contracted GTO radial functions for every
    (l, n) slot in the universal angular orbital layout (dim = basis.dim = 26).
    Calibrated at init directly against PySCF mol.eval_gto('GTOval_sph') @ angular.T
    so sign/normalization conventions match PySCF to machine precision (<1e-13).
    """

    def __init__(self, basis, r_cut_ang: float = 6.5, smooth_start_frac: float = 0.85):
        super().__init__()
        self.radials = dict(sorted(basis.radials.items()))
        self.dim = basis.dim
        self.r_cut_ang = float(r_cut_ang)
        self.r_start_ang = float(r_cut_ang * smooth_start_frac)

        # Universal (l, n) radial shell list in exact basis.slices order
        self.shell_l = []
        self.shell_slices = []
        offset = 0
        for l, n in self.radials.items():
            for _ in range(n):
                self.shell_l.append(l)
                self.shell_slices.append(slice(offset, offset + 2 * l + 1))
                offset += 2 * l + 1
        self.n_shells = len(self.shell_l)  # 3+2+2+1 = 8 shells

        # Determine max primitives across all elements
        max_prim = 1
        for el in basis.parameters:
            mol, _, _, _, _ = basis.atomic(el)
            for sh in range(mol.nbas):
                max_prim = max(max_prim, len(mol.bas_exp(sh)))
        self.max_prim = max_prim

        # Tables indexed by atomic number Z (0..118): (119, n_shells, max_prim)
        exps_tbl = np.zeros((119, self.n_shells, max_prim), dtype=np.float64)
        coef_tbl = np.zeros((119, self.n_shells, max_prim), dtype=np.float64)
        shell_l_arr = np.array(self.shell_l, dtype=np.int64)

        # Calibrate exact scalar scale per (Z, shell) against PySCF eval_gto
        rng = np.random.default_rng(2026)
        test_xyz_bohr = rng.normal(size=(16, 3))
        test_xyz_bohr = test_xyz_bohr / np.linalg.norm(test_xyz_bohr, axis=-1, keepdims=True) * 1.1
        r2_test = np.sum(test_xyz_bohr ** 2, axis=-1)
        R_test_t, _ = solid_harmonics_and_grad(torch.tensor(test_xyz_bohr, dtype=torch.float64))
        R_test = {l: v.numpy() for l, v in R_test_t.items()}

        # Build lookup: (l, radial_idx) -> universal shell idx
        ln_to_sh = {}
        idx_c = 0
        for l, n in self.radials.items():
            for r_i in range(n):
                ln_to_sh[(l, r_i)] = idx_c
                idx_c += 1

        for el in basis.parameters:
            mol, slots, angular, _, _ = basis.atomic(el)
            z = int(mol.atom_charge(0))
            ao_pyscf = mol.eval_gto("GTOval_sph", test_xyz_bohr)  # (16, nao_atom)
            ao_ang_full = np.zeros((16, self.dim), dtype=np.float64)
            ao_ang_full[:, slots] = ao_pyscf @ angular.T

            from pyscf.gto.mole import gto_norm
            counters = {}
            for sh in range(mol.nbas):
                l = int(mol.bas_angular(sh))
                nctr = int(mol.bas_nctr(sh))
                e_arr = np.asarray(mol.bas_exp(sh), dtype=np.float64)
                c_mat = np.asarray(mol.bas_ctr_coeff(sh), dtype=np.float64) * gto_norm(l, e_arr)[:, None]
                nprim = len(e_arr)
                for ic in range(nctr):
                    r_i = counters.get(l, 0)
                    counters[l] = r_i + 1
                    u_sh = ln_to_sh[(l, r_i)]
                    sl = self.shell_slices[u_sh]
                    raw_rad = np.exp(-r2_test[:, None] * e_arr[None, :]) @ c_mat[:, ic]  # (16,)
                    raw_ao = raw_rad[:, None] * R_test[l]  # (16, 2l+1)
                    ref_ao = ao_ang_full[:, sl]            # (16, 2l+1)
                    denom = float(np.sum(raw_ao * raw_ao))
                    scale = float(np.sum(raw_ao * ref_ao) / denom) if denom > 1e-30 else 0.0
                    err = float(np.max(np.abs(raw_ao * scale - ref_ao)))
                    if err > 1e-12:
                        raise RuntimeError(
                            f"GTO calibration mismatch for {el} l={l} n={r_i}: max_err={err:.2e}"
                        )
                    exps_tbl[z, u_sh, :nprim] = e_arr
                    coef_tbl[z, u_sh, :nprim] = c_mat[:, ic] * scale

        self.register_buffer("exps", torch.tensor(exps_tbl, dtype=torch.float64))
        self.register_buffer("coefs", torch.tensor(coef_tbl, dtype=torch.float64))
        self.register_buffer("shell_l_tensor", torch.tensor(shell_l_arr, dtype=torch.long))
        # Build shell mask per angular momentum l=0..3 over the d=26 universal AO layout
        l_masks = np.zeros((4, self.dim), dtype=np.float64)
        for l, sl in self.radials.items():
            l_masks[l, basis.slices[l]] = 1.0
        self.register_buffer("l_masks_26", torch.tensor(l_masks, dtype=torch.float64))

    def eval_periodic_ao_and_grad(
        self,
        positions_ang: torch.Tensor,
        lattice_ang: torch.Tensor,
        atomic_numbers: torch.Tensor,
        slots: torch.Tensor,
        probe_xyz_ang: torch.Tensor,
        cutoff_ang: float = None,
        use_smooth_cutoff: bool = True,
        dtype: torch.dtype = None,
    ):
        """Evaluate periodic angular-frame AO values chi(r) and gradients grad chi(r)
        (in Bohr^-1, matching PySCF/PBE atomic units) at probe_xyz_ang.

        Args:
            positions_ang:  (N, 3) Å
            lattice_ang:    (3, 3) Å
            atomic_numbers: (N,) long
            slots:          (N_AO,) long mapping into N * dim
            probe_xyz_ang:  (Q, 3) Å
        Returns:
            chi:      (Q, N_AO)
            grad_chi: (3, Q, N_AO)  (d chi / d r_bohr)
        """
        dev = probe_xyz_ang.device
        out_dtype = dtype or self.exps.dtype
        rcut = float(self.r_cut_ang if cutoff_ang is None else cutoff_ang)
        rstart = rcut * (self.r_start_ang / self.r_cut_ang) if self.r_cut_ang > 0 else rcut * 0.85

        lat = lattice_ang.to(device=dev, dtype=torch.float64)
        sites = positions_ang.to(device=dev, dtype=torch.float64)
        q_xyz = probe_xyz_ang.to(device=dev, dtype=torch.float64)
        z = atomic_numbers.to(device=dev, dtype=torch.long)
        n_atoms = len(sites)
        n_q = len(q_xyz)
        n_ao = len(slots)

        # Exact skewed-cell periodic offset bounds
        inv = torch.linalg.inv(lat)
        d_planes = 1.0 / torch.linalg.norm(inv, dim=0)
        frac = torch.cat([q_xyz, sites], dim=0) @ inv
        span = frac.max(0).values - frac.min(0).values
        reps = torch.ceil(rcut / d_planes + span).to(torch.long).tolist()
        grids = torch.meshgrid(
            *[torch.arange(-r, r + 1, device=dev) for r in reps], indexing="ij"
        )
        offsets = torch.stack([g.reshape(-1) for g in grids], dim=-1)  # (K, 3)

        # Collect edges (site, probe, disp_ang) within rcut
        si_l, qi_l, dv_l = [], [], []
        r2max = rcut * rcut
        for c0 in range(0, len(offsets), 16):
            oc = offsets[c0:c0 + 16]
            img = sites[None, :, :] + (oc.to(torch.float64) @ lat)[:, None, :]  # (k, N, 3)
            D = q_xyz[None, :, None, :] - img[:, None, :, :]                    # (k, Q, N, 3)
            r2 = (D * D).sum(-1)
            ok, q_idx, s_idx = torch.nonzero(r2 < r2max, as_tuple=True)
            if len(q_idx):
                si_l.append(s_idx)
                qi_l.append(q_idx)
                dv_l.append(D[ok, q_idx, s_idx])

        chi_full = torch.zeros((n_q, n_atoms, self.dim), dtype=out_dtype, device=dev)
        gchi_full = torch.zeros((3, n_q, n_atoms, self.dim), dtype=out_dtype, device=dev)

        if not si_l:
            sl_dev = slots.to(device=dev, dtype=torch.long)
            return (
                chi_full.reshape(n_q, n_atoms * self.dim)[:, sl_dev],
                gchi_full.reshape(3, n_q, n_atoms * self.dim)[:, :, sl_dev],
            )

        site_all = torch.cat(si_l)
        probe_all = torch.cat(qi_l)
        disp_ang_all = torch.cat(dv_l)

        exps_t = self.exps.to(device=dev, dtype=out_dtype)
        coefs_t = self.coefs.to(device=dev, dtype=out_dtype)
        rcut_b = rcut * ANG_TO_BOHR
        rstart_b = rstart * ANG_TO_BOHR

        # Chunk over edges to bound transient memory
        edge_chunk = 131072
        for e0 in range(0, len(site_all), edge_chunk):
            e1 = min(e0 + edge_chunk, len(site_all))
            s_e = site_all[e0:e1]
            q_e = probe_all[e0:e1]
            r_b = (disp_ang_all[e0:e1] * ANG_TO_BOHR).to(out_dtype)  # (E, 3) Bohr
            r2_b = (r_b * r_b).sum(-1)                               # (E,)
            r_norm = r2_b.clamp_min(1e-24).sqrt()                    # (E,)

            z_e = z[s_e]                                             # (E,)
            alpha = exps_t[z_e]                                      # (E, S, P)
            coef = coefs_t[z_e]                                      # (E, S, P)
            # exp(-alpha * r^2): mask zero-padded primitives where coef == 0
            gauss = torch.exp(-alpha * r2_b[:, None, None]) * coef   # (E, S, P)
            G = gauss.sum(-1)                                        # (E, S)
            dG_dr2 = -(gauss * alpha).sum(-1)                        # (E, S)

            if use_smooth_cutoff:
                env, denv_dr = smooth_envelope_and_deriv(r_norm, rstart_b, rcut_b)
                # d(env * G)/dr_vec = (2*env*dG_dr2 + denv_dr/r * G) * r_vec
                env_col = env[:, None]
                # denv_dr is 0 whenever r_norm <= rstart_b (away from 0), so / r_norm is safe
                coeff_r = 2.0 * env_col * dG_dr2 + (denv_dr / r_norm.clamp_min(1e-12))[:, None] * G
                G_eff = env_col * G
            else:
                G_eff = G
                coeff_r = 2.0 * dG_dr2

            R_d, dR_d = solid_harmonics_and_grad(r_b)
            # Assemble (E, 26) and (E, 26, 3)
            chi_e = torch.empty((e1 - e0, self.dim), dtype=out_dtype, device=dev)
            gchi_e = torch.empty((e1 - e0, self.dim, 3), dtype=out_dtype, device=dev)
            for sh_i, (l, sl) in enumerate(zip(self.shell_l, self.shell_slices)):
                g_val = G_eff[:, sh_i:sh_i + 1]             # (E, 1)
                cr_val = coeff_r[:, sh_i:sh_i + 1]          # (E, 1)
                Rl = R_d[l]                                 # (E, 2l+1)
                dRl = dR_d[l]                               # (E, 2l+1, 3)
                chi_e[:, sl] = g_val * Rl
                gchi_e[:, sl, :] = (
                    (cr_val * Rl).unsqueeze(-1) * r_b.unsqueeze(1)
                    + g_val.unsqueeze(-1) * dRl
                )

            # Accumulate into (Q, N, 26) via flat (Q*N) index
            flat_idx = q_e * n_atoms + s_e
            chi_full.view(n_q * n_atoms, self.dim).index_add_(0, flat_idx, chi_e)
            for axis in range(3):
                gchi_full[axis].view(n_q * n_atoms, self.dim).index_add_(
                    0, flat_idx, gchi_e[:, :, axis]
                )

        sl_dev = slots.to(device=dev, dtype=torch.long)
        chi_ao = chi_full.reshape(n_q, n_atoms * self.dim)[:, sl_dev]
        gchi_ao = gchi_full.reshape(3, n_q, n_atoms * self.dim)[:, :, sl_dev]
        return chi_ao, gchi_ao

    def density_features_from_ao(
        self,
        P_ang: torch.Tensor,
        chi: torch.Tensor,
        grad_chi: torch.Tensor,
        slots: torch.Tensor,
        n_atoms: int,
    ):
        """Given angular-frame P (N_AO, N_AO) and precomputed chi (Q, N_AO),
        grad_chi (3, Q, N_AO), compute exact local O(3)-invariant/equivariant
        electronic density descriptors at every probe point:
          - rho:      (Q,)    exact local electron density chi^T P chi
          - grad_rho: (Q, 3)  exact polar 1o gradient 2 (grad chi)^T P chi
          - tau:      (Q,)    exact kinetic-like density sum_a (d_a chi)^T P (d_a chi)
          - rho_l:    (Q, 4)  per-angular-momentum-shell density projections (s, p, d, f)
        """
        dtype = chi.dtype
        P = P_ang.to(device=chi.device, dtype=dtype)
        # Symmetrize P numerically
        P = 0.5 * (P + P.T)
        chiP = chi @ P                                       # (Q, N_AO)
        rho = (chiP * chi).sum(-1)                           # (Q,)

        # grad_rho[:, a] = 2 * sum_u (grad_chi[a] @ P)_u * chi_u = 2 * (grad_chi[a] * chiP).sum(-1)
        grad_rho = torch.stack(
            [2.0 * (grad_chi[a] * chiP).sum(-1) for a in range(3)], dim=-1
        )  # (Q, 3)

        # tau = sum_a ((grad_chi[a] @ P) * grad_chi[a]).sum(-1)
        tau = torch.zeros_like(rho)
        for a in range(3):
            ga = grad_chi[a]
            tau = tau + ((ga @ P) * ga).sum(-1)

        # Shell-decomposed densities: mask AO indices by l = 0, 1, 2, 3
        sl_mod = (slots.to(device=chi.device, dtype=torch.long) % self.dim)
        # l_masks_26: (4, 26) -> ao_l_masks: (4, N_AO)
        ao_l_masks = self.l_masks_26.to(device=chi.device, dtype=dtype)[:, sl_mod]
        # rho_l[:, l] = sum_{mu in l} chiP_{q, mu} * chi_{q, mu}  (Mulliken-like shell share of rho)
        rho_l = (chiP * chi) @ ao_l_masks.T                  # (Q, 4)

        return rho, grad_rho, tau, rho_l
