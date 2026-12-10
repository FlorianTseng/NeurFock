"""O(N) on-site + O(E) sparse-edge O(3)-equivariant encoder for density matrix P.

Unlike BOA (which packs all N^2 pairs into 2704-dim L<=6 tensors and normalizes
away P's amplitude via P / (||P||/sqrt(N))), this encoder:
  1. Computes exact physical matrices: raw P, Lowdin D = 0.5 S^{1/2} P S^{1/2},
     and symmetrized Mulliken Q = 0.5 (P S + S P) — ALL strictly O(3)-equivariant
     and O(1) size-intensive (NEVER divided by global ||P||/sqrt(N)!).
  2. Extracts ONLY the N on-site (26, 26) blocks + unique sparse edge (26, 26) blocks.
  3. Decomposes blocks into exact O(3) irreps (up to lmax_out) via orthogonal Wigner-3j
     Clebsch-Gordan projections + exact shell occupancy & bond-order invariants.
"""
import math
import torch
from torch import nn
from e3nn import o3


class SparseCGBlockEncoder(nn.Module):
    """Orthogonal Clebsch-Gordan encoder mapping (..., d, d) AO blocks -> dict[(l, p) -> (..., mult, 2l+1)]
    for all irreps in target_spec (l <= lmax_out)."""

    def __init__(self, radials: dict, target_keys: list):
        super().__init__()
        self.radials = dict(sorted(radials.items()))
        self.slices = {}
        offset = 0
        for l, n in self.radials.items():
            self.slices[l] = slice(offset, offset + n * (2 * l + 1))
            offset += n * (2 * l + 1)
        self.dim = offset
        self.target_keys = list(target_keys)
        target_set = set(target_keys)

        # Build compact orthogonal projection matrices W_{(l,p)}: (dim^2, mult*(2l+1))
        # directly from exact Wigner-3j contractions on the identity basis.
        self.mults = {k: 0 for k in target_keys}
        by_irrep = {k: [] for k in target_keys}
        eye = torch.eye(self.dim * self.dim, dtype=torch.float64).reshape(-1, self.dim, self.dim)
        for l1, n1 in self.radials.items():
            for l2, n2 in self.radials.items():
                p_out = (-1) ** (l1 + l2)
                for L in range(abs(l1 - l2), l1 + l2 + 1):
                    if (L, p_out) not in target_set:
                        continue
                    cg = math.sqrt(2 * L + 1) * o3.wigner_3j(l1, l2, L, dtype=torch.float64)
                    blk = eye[:, self.slices[l1], self.slices[l2]].reshape(
                        -1, n1, 2 * l1 + 1, n2, 2 * l2 + 1
                    )
                    # (dim^2, n1, n2, 2L+1) -> (dim^2, n1*n2, 2L+1)
                    proj = torch.einsum("eambn,mnk->eabk", blk, cg).reshape(-1, n1 * n2, 2 * L + 1)
                    by_irrep[(L, p_out)].append(proj)

        for k in target_keys:
            parts = by_irrep[k]
            if parts:
                mat = torch.cat(parts, dim=1)  # (dim^2, mult, 2L+1)
                self.mults[k] = mat.shape[1]
                self.register_buffer(f"proj_{k[0]}_{k[1]}", mat.reshape(self.dim * self.dim, -1))
            else:
                self.mults[k] = 0

        # Precompute per-shell diagonal indices for exact s/p/d/f orbital occupancy traces
        shell_diag_masks = []
        for l, n in self.radials.items():
            base = self.slices[l].start
            for r_i in range(n):
                m = torch.zeros(self.dim, dtype=torch.float64)
                m[base + r_i * (2 * l + 1): base + (r_i + 1) * (2 * l + 1)] = 1.0
                shell_diag_masks.append(m)
        self.register_buffer("shell_masks", torch.stack(shell_diag_masks, dim=0))  # (n_shells=8, dim)
        self.n_shells = len(shell_diag_masks)

    def encode(self, blocks: torch.Tensor) -> dict:
        """blocks: (..., d, d) -> dict[(l, p) -> (..., mult, 2l+1)]."""
        flat = blocks.flatten(-2)  # (..., d^2)
        out = {}
        for k in self.target_keys:
            m = self.mults[k]
            if m == 0:
                continue
            P = getattr(self, f"proj_{k[0]}_{k[1]}").to(dtype=flat.dtype, device=flat.device)
            y = flat @ P  # (..., m * (2l+1))
            out[k] = y.reshape(*flat.shape[:-1], m, 2 * k[0] + 1)
        return out


class DensityMatrixEncoder(nn.Module):
    """Encodes per-material (P, D, Q, static_S, static_H) into:
      - O(N) on-site equivariant node features (exact spec dict)
      - O(N) on-site physical scalar invariants (shell populations, purity, norms)
      - O(E) sparse-edge equivariant bond messages + invariant bond-order scalars
    """

    def __init__(self, radials: dict, node_spec: dict, lmax_sh: int = 3, edge_inv_dim: int = 48):
        super().__init__()
        self.node_spec = dict(node_spec)
        self.lmax_sh = int(lmax_sh)
        self.cg = SparseCGBlockEncoder(radials, list(node_spec.keys()))
        self.dim = self.cg.dim
        self.n_shells = self.cg.n_shells  # 8

        # On-site inputs: 3 dynamic matrices (P, D, Q) + 2 static matrices (static_S, static_H) = 5 copies
        self.n_on_mats = 5
        # Off-site inputs: 3 dynamic (P_ij, D_ij, Q_ij) + 2 static (static_S_ij, static_H_ij) = 5 copies
        self.n_off_mats = 5

        # Linear projections from CG multiplicities -> node_spec channels
        self.on_proj = nn.ParameterDict()
        self.off_proj = nn.ParameterDict()
        for k, c_out in node_spec.items():
            m = self.cg.mults[k]
            if m > 0 and c_out > 0:
                w_on = nn.Parameter(torch.empty(c_out, m * self.n_on_mats))
                nn.init.normal_(w_on, std=1.0 / math.sqrt(m * self.n_on_mats))
                self.on_proj[f"{k[0]}_{k[1]}"] = w_on

                w_off = nn.Parameter(torch.empty(c_out, m * self.n_off_mats))
                nn.init.normal_(w_off, std=1.0 / math.sqrt(m * self.n_off_mats))
                self.off_proj[f"{k[0]}_{k[1]}"] = w_off

        # Directional bond-multipole contractions (natural parity l=0..lmax_sh)
        self.dir_keys = [(l, (-1) ** l) for l in range(lmax_sh + 1) if self.cg.mults.get((l, (-1) ** l), 0) > 0]
        self.dir_proj = nn.ParameterDict()
        dir_total = 0
        for k in self.dir_keys:
            m = self.cg.mults[k]
            c_dir = 4  # compact 4 directional bond descriptors per l per dynamic/static stack
            w = nn.Parameter(torch.empty(c_dir, m * self.n_off_mats))
            nn.init.normal_(w, std=1.0 / math.sqrt(m * self.n_off_mats))
            self.dir_proj[f"{k[0]}_{k[1]}"] = w
            dir_total += c_dir

        # Raw scalar counts:
        # On-site scalars: 8*3 shell traces (P,D,Q) + 9 global block norms/inner-prods = 33
        self.on_scalar_dim = self.n_shells * 3 + 9
        # Off-site scalars: 10 bond norms/orders/overlaps + dir_total
        self.raw_edge_scalar_dim = 10 + dir_total
        self.edge_scalar_mlp = nn.Sequential(
            nn.Linear(self.raw_edge_scalar_dim, edge_inv_dim),
            nn.SiLU(),
            nn.Linear(edge_inv_dim, edge_inv_dim),
        )
        self.edge_inv_dim = edge_inv_dim

    def _extract_onsite_and_edges(self, m, P_ang: torch.Tensor, dst_local: torch.Tensor, src_local: torch.Tensor, dtype):
        """Extract ONLY O(N) on-site blocks and O(E_unique) sparse off-site blocks for one material."""
        dev = P_ang.device
        n = len(m.elements)
        d = self.dim
        P = (0.5 * (P_ang + P_ang.T)).to(device=dev, dtype=dtype)
        S = m.overlap_angular.to(device=dev, dtype=dtype)
        R = m.metric_root.to(device=dev, dtype=dtype)

        # Lowdin projector D and symmetrized Mulliken Q (both O(3)-equivariant & O(1) size-intensive)
        D = 0.5 * (R @ P @ R)
        D = 0.5 * (D + D.T)
        PS = P @ S
        Q = 0.5 * (PS + PS.T)

        # Map (N_AO, N_AO) -> (N, d, N, d) via slot indices ONLY for needed blocks!
        # Since n <= ~40 in training (or <= 512 in supercells), building per-atom slot lookup
        # avoids allocating an (N*d, N*d) dense tensor on huge supercells!
        slots = m.slots.to(device=dev, dtype=torch.long)
        atom_of_ao = slots // d      # (N_AO,)
        orb_of_ao = slots % d        # (N_AO,)

        # Helper to extract on-site (N, d, d) and sparse unique pairs (U, d, d) from a list of (N_AO, N_AO) matrices
        # Fast path when N <= 96 (all training materials): embed full (N, d, N, d) is tiny (<25 MB)
        if n <= 96:
            def _to_blocks(mat):
                full = mat.new_zeros(n * d, n * d)
                full[slots[:, None], slots[None, :]] = mat
                return full.reshape(n, d, n, d).permute(0, 2, 1, 3)  # (N, N, d, d)

            Pb = _to_blocks(P)
            Db = _to_blocks(D)
            Qb = _to_blocks(Q)
            Sb = m.static_S.to(device=dev, dtype=dtype)
            Hb = m.static_H.to(device=dev, dtype=dtype)

            diag_idx = torch.arange(n, device=dev)
            on_mats = torch.stack([Pb[diag_idx, diag_idx], Db[diag_idx, diag_idx],
                                   Qb[diag_idx, diag_idx], Sb[diag_idx, diag_idx],
                                   Hb[diag_idx, diag_idx]], dim=1)  # (N, 5, d, d)
            if len(dst_local) > 0:
                pair_key = dst_local * n + src_local
                uniq_key, inv_idx = torch.unique(pair_key, return_inverse=True)
                u_i = uniq_key // n
                u_j = uniq_key % n
                off_uniq = torch.stack([Pb[u_i, u_j], Db[u_i, u_j], Qb[u_i, u_j],
                                        Sb[u_i, u_j], Hb[u_i, u_j]], dim=1)  # (U, 5, d, d)
            else:
                off_uniq = P.new_zeros((0, 5, d, d))
                inv_idx = torch.zeros(0, dtype=torch.long, device=dev)
        else:
            # Vectorized O(N + U) GPU gather path (ZERO Python loops, ZERO N^2 * d^2 allocation!)
            # Cache static normalized S_norm / H_norm once per material to avoid redundant matmuls.
            S_norm = getattr(m, "_cached_S_norm", None)
            H_norm = getattr(m, "_cached_H_norm", None)
            if S_norm is None or S_norm.device != dev or S_norm.dtype != dtype:
                s_sc = (S.norm() / math.sqrt(len(S))).clamp_min(1e-10)
                R_inv = m.metric_invroot.to(device=dev, dtype=dtype)
                H_orth = R_inv @ m.hcore_angular.to(device=dev, dtype=dtype) @ R_inv
                h_sc = (H_orth.norm() / math.sqrt(len(H_orth))).clamp_min(1e-10)
                S_norm = S / s_sc
                H_norm = H_orth / h_sc
                m._cached_S_norm = S_norm
                m._cached_H_norm = H_norm

            nao = P.shape[0]
            # (N, d) lookup table mapping (atom, orbital_slot) -> AO index (or dummy `nao` zero-pad)
            atom_slot_to_ao = getattr(m, "_cached_atom_slot_to_ao", None)
            if atom_slot_to_ao is None or atom_slot_to_ao.device != dev or atom_slot_to_ao.shape != (n, d):
                atom_slot_to_ao = torch.full((n, d), nao, dtype=torch.long, device=dev)
                atom_slot_to_ao[atom_of_ao, orb_of_ao] = torch.arange(nao, dtype=torch.long, device=dev)
                m._cached_atom_slot_to_ao = atom_slot_to_ao

            # Gather each of the 5 matrices one-by-one (ZERO 5x(nao+1)^2 M_pad allocation -> saves 5+ GB at nao=16640!)
            ia = atom_slot_to_ao  # (N, d)
            on_mats = P.new_empty((n, 5, d, d))
            has_edges = len(dst_local) > 0
            if has_edges:
                pair_key = dst_local * n + src_local
                uniq_key, inv_idx = torch.unique(pair_key, return_inverse=True)
                u_i = uniq_key // n
                u_j = uniq_key % n
                ii = atom_slot_to_ao[u_i]  # (U, d)
                ij = atom_slot_to_ao[u_j]  # (U, d)
                U = len(u_i)
                off_uniq = P.new_empty((U, 5, d, d))
            else:
                off_uniq = P.new_zeros((0, 5, d, d))
                inv_idx = torch.zeros(0, dtype=torch.long, device=dev)

            buf_pad = P.new_zeros((nao + 1, nao + 1))
            for mi, M in enumerate((P, D, Q, S_norm, H_norm)):
                buf_pad[:nao, :nao] = M
                on_mats[:, mi] = buf_pad[ia[:, :, None], ia[:, None, :]]
                if has_edges:
                    if U <= 4096:
                        off_uniq[:, mi] = buf_pad[ii[:, :, None], ij[:, None, :]]
                    else:
                        for c0 in range(0, U, 4096):
                            c1 = min(c0 + 4096, U)
                            off_uniq[c0:c1, mi] = buf_pad[ii[c0:c1, :, None], ij[c0:c1, None, :]]
            del buf_pad

        return on_mats, off_uniq, inv_idx

    def forward(
        self,
        materials: list,
        currents: list,
        local_graphs: list,
        edge_env: torch.Tensor,
        edge_sh: torch.Tensor,
        dst_global: torch.Tensor,
        dtype: torch.dtype,
    ):
        """Encode batch of (material, P) pairs into:
          - node_h:      dict[(l, p) -> (N_tot, C, 2l+1)]  (on-site + sparse-edge bond multipoles)
          - on_scalars:  (N_tot, on_scalar_dim)
          - edge_feats:  (E_tot, edge_inv_dim)
        """
        on_list, off_u_list, off_inv_list = [], [], []
        u_offset = 0
        for m, P_ang, g in zip(materials, currents, local_graphs):
            on_m, off_u, inv_i = self._extract_onsite_and_edges(m, P_ang, g['dst'], g['src'], dtype)
            on_list.append(on_m)
            off_u_list.append(off_u)
            off_inv_list.append(inv_i + u_offset)
            u_offset += len(off_u)

        on_all = torch.cat(on_list, dim=0)     # (N_tot, 5, d, d)
        off_u_all = torch.cat(off_u_list, dim=0)  # (U_tot, 5, d, d)
        off_inv = torch.cat(off_inv_list, dim=0)  # (E_tot,)
        n_tot = len(on_all)
        dev = on_all.device

        # 1. Exact on-site physical scalar invariants (shell occupancies, purity, norms)
        sm = self.cg.shell_masks.to(dtype=dtype, device=dev)  # (8, d)
        P_on, D_on, Q_on, S_on, H_on = [on_all[:, i] for i in range(5)]
        tr_P = torch.einsum("nd,sd->ns", P_on.diagonal(dim1=-2, dim2=-1), sm)
        tr_D = torch.einsum("nd,sd->ns", D_on.diagonal(dim1=-2, dim2=-1), sm)
        tr_Q = torch.einsum("nd,sd->ns", Q_on.diagonal(dim1=-2, dim2=-1), sm)
        on_scalars = torch.cat([
            tr_P, tr_D, tr_Q,
            torch.stack([
                2.0 * D_on.diagonal(dim1=-2, dim2=-1).sum(-1),           # Lowdin charge
                Q_on.diagonal(dim1=-2, dim2=-1).sum(-1),                 # Mulliken charge
                (D_on @ D_on).diagonal(dim1=-2, dim2=-1).sum(-1),        # local purity tr(D_ii^2)
                P_on.square().sum((-1, -2)).add(1e-12).sqrt(),
                D_on.square().sum((-1, -2)).add(1e-12).sqrt(),
                Q_on.square().sum((-1, -2)).add(1e-12).sqrt(),
                (P_on * S_on).sum((-1, -2)),
                (D_on * H_on).sum((-1, -2)),
                (P_on * D_on).sum((-1, -2)),
            ], dim=-1),
        ], dim=-1)  # (N_tot, 33)

        # 2. On-site equivariant CG multipoles -> node_h
        enc_on = self.cg.encode(on_all)  # k -> (N_tot, 5, m, 2l+1)
        node_h = {}
        for k, c_out in self.node_spec.items():
            if c_out <= 0:
                continue
            if k in enc_on:
                x = enc_on[k].reshape(n_tot, -1, 2 * k[0] + 1)  # (N_tot, 5*m, 2l+1)
                w = self.on_proj[f"{k[0]}_{k[1]}"]
                node_h[k] = torch.einsum("dc,ncm->ndm", w, x)
            else:
                node_h[k] = on_all.new_zeros((n_tot, c_out, 2 * k[0] + 1))

        # 3. Sparse off-site bond invariants + equivariant bond multipole injection
        if len(off_inv) > 0:
            enc_off_u = self.cg.encode(off_u_all)  # k -> (U_tot, 5, m, 2l+1)
            P_u, D_u, Q_u, S_u, H_u = [off_u_all[:, i] for i in range(5)]
            bond_u = torch.stack([
                (D_u * D_u).sum((-1, -2)),                               # Wiberg/Lowdin bond order
                (D_u * D_u).sum((-1, -2)).add(1e-12).sqrt(),
                (P_u * P_u).sum((-1, -2)).add(1e-12).sqrt(),
                (Q_u * Q_u).sum((-1, -2)).add(1e-12).sqrt(),
                (S_u * S_u).sum((-1, -2)).add(1e-12).sqrt(),
                (H_u * H_u).sum((-1, -2)).add(1e-12).sqrt(),
                2.0 * (P_u * S_u).sum((-1, -2)),                         # Mulliken overlap population
                (D_u * H_u).sum((-1, -2)),
                (P_u * D_u).sum((-1, -2)),
                (Q_u * S_u).sum((-1, -2)),
            ], dim=-1)  # (U_tot, 10)

            # Directional projections along exact periodic bond vector Y_l(r_ij)
            dir_parts = []
            for k in self.dir_keys:
                l = k[0]
                sl = slice(l * l, (l + 1) * (l + 1))
                # Project unique pairs first (U_tot, c_dir, 2l+1), then index by off_inv & dot with Y_l
                xu = enc_off_u[k].reshape(len(off_u_all), -1, 2 * l + 1)
                wu = self.dir_proj[f"{l}_{k[1]}"]
                pu = torch.einsum("dc,ucm->udm", wu, xu)  # (U_tot, c_dir, 2l+1)
                pe = pu[off_inv]                          # (E_tot, c_dir, 2l+1)
                ye = edge_sh[:, sl]                       # (E_tot, 2l+1)
                dir_parts.append((pe * ye[:, None, :]).sum(-1) / math.sqrt(2 * l + 1))

            raw_e = torch.cat([bond_u[off_inv]] + dir_parts, dim=-1)
            edge_feats = self.edge_scalar_mlp(raw_e) * edge_env[:, None]

            # Inject smooth-cutoff-weighted off-site bond multipoles into destination atom i
            inv_deg = 1.0 / math.sqrt(24.0)
            for k, c_out in self.node_spec.items():
                if c_out <= 0 or k not in enc_off_u:
                    continue
                xu = enc_off_u[k].reshape(len(off_u_all), -1, 2 * k[0] + 1)
                wo = self.off_proj[f"{k[0]}_{k[1]}"]
                pu = torch.einsum("dc,ucm->udm", wo, xu)                 # (U_tot, c_out, 2l+1)
                pe = pu[off_inv] * (edge_env[:, None, None] * inv_deg)   # (E_tot, c_out, 2l+1)
                node_h[k] = node_h[k].index_add(0, dst_global, pe)
        else:
            edge_feats = on_all.new_zeros((0, self.edge_inv_dim))

        return node_h, on_scalars, edge_feats
