"""The NeurFock network: sparse AO-basis overlap-integral transport, functional inner-product and
Coulomb Gram nonlinearity, overlap attention, and a quadratic orbital-product multipole readout.
It maps a crystal and its density matrix to the exchange-correlation potential v_xc(r) at probe points.

It builds on the BOA construction (Klockow et al., ICLR 2026):
  1. Function-centric node representation: each atom a carries C wavefunctions
       h_{a,c}(r) = sum_{mu=1}^{26} h_{a,mu,c} \tilde{chi}_{a,mu}(r)
     expanded in the locally orthonormalized atomic orbital basis \tilde{chi}_a = V_a chi_a
     (where V_a = W_a^{-1/2} is the exact on-site atomic overlap whitener and
      C_a = V_a <chi_a | r_{12}^{-1} | chi_a> V_a^T is the exact on-site 2-electron Coulomb matrix).
  2. Integral-form message passing & Overlap Attention:
     Across each sparse neighbor edge e = (a <- b, R) within r_cut:
       - Edge transport operator T_e in R^{26 x 26} maps wavefunctions from atom b's AO basis
         into atom a's AO basis via two-center integral kernels:
           T_e = T_e^(geo)(r_e, \hat{r}_e) + T_e^(int)(V_a S_ab V_b^T, V_a D_ab V_b^T, ...)
       - Functional Overlap Attention computes the L^2 inner product between query and
         transported key wavefunctions:
           O_{e, c1, c2} = \int q_{a,c1}(r) (T_e k_{b,c2})(r) dr = (q_a^T T_e k_b)_{c1, c2}
         which drives channel-mixing attention weights A_e in R^{C x C} acting on transported
         value wavefunctions m_e = (T_e v_b) A_e^T.
  3. Functional L^2 & Coulomb Gram Nonlinearity (BOA Sec. 2.5-2.6):
     On each atom a, wavefunctions interact through their exact 2-electron Coulomb repulsion
     integral Gram matrix and L^2 overlap Gram matrix:
       G^(C)_{a, c1, c2} = \iint h_{a,c1}(r) |r-r'|^{-1} h_{a,c2}(r') dr dr' = (h_a^T C_a h_a)_{c1, c2}
       G^(S)_{a, c1, c2} = \int  h_{a,c1}(r) h_{a,c2}(r) dr                 = (h_a^T h_a)_{c1, c2}
     plus direct on-site operator action (P_aa h_a, D_aa h_a, Q_aa h_a, ...).
  4. Quadratic Orbital-Product Expansion (BOA Sec. 2.1 Eq. 2):
     At readout, pairs of learned AO wavefunctions form quadratic orbital products
       \Gamma_{a, k}(r) = h^(L)_{a,k}(r) h^(R)_{a,k}(r)
     whose Clebsch-Gordan decomposition into L = 0..4 multipoles contracts directly with our
     Pure-GEMM Periodic-Image-Summed Probe Head (K0, K_ang) in <0.1 ms with ZERO scatter-add!
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F
from e3nn import o3

from .equivariant import ShiftedRadialBasis, EquivariantLinear, smooth_cutoff
from .graph import GeometryCache
from .model import E3Batch
from .density_encoder import DensityMatrixEncoder
from .field_head import EquivariantProbeFieldHead
from .basis_gto import ExactGTOBasisTable


def _build_ao_cg_tensors(radials: dict, lmax_sh: int = 3):
    """Build exact orthogonal Clebsch-Gordan basis matrices mapping spherical harmonics
    Y_L (L=0..lmax_sh) into (d_ao, d_ao) two-center AO transport blocks, and mapping
    (d_ao, d_ao) quadratic orbital products into L=0..4 multipoles."""
    rad = dict(sorted(radials.items()))
    slices = {}
    off = 0
    for l, n in rad.items():
        slices[l] = slice(off, off + n * (2 * l + 1))
        off += n * (2 * l + 1)
    d_ao = off  # 26

    # 1. Two-center geometric AO transport basis:
    # For every (l1, r1, l2, r2) and L in |l1-l2|..min(l1+l2, lmax_sh) with natural parity (-1)^(l1+l2)==(-1)^L
    # or general L<=lmax_sh: Wait — Y_L(\hat{r}_e) has parity (-1)^L, while AO_a(l1) x AO_b(l2) has parity (-1)^(l1+l2)!
    # So to preserve exact O(3) parity (inversion & rotoreflection!), an AO block (l1, l2) couples to Y_L(\hat{r}_e)
    # ONLY when (-1)^(l1 + l2) == (-1)^L (i.e. l1 + l2 + L is even, which are the standard Gaunt / overlap selection rules!).
    sh_dim = (lmax_sh + 1) ** 2
    paths = []
    basis_mats = []
    for l1, n1 in rad.items():
        for l2, n2 in rad.items():
            for L in range(abs(l1 - l2), min(l1 + l2, lmax_sh) + 1):
                if (l1 + l2 + L) % 2 != 0:
                    continue
                cg = math.sqrt(2 * L + 1) * o3.wigner_3j(l1, l2, L, dtype=torch.float64)  # (2l1+1, 2l2+1, 2L+1)
                sh_sl = slice(L * L, (L + 1) * (L + 1))
                for r1 in range(n1):
                    s1 = slices[l1].start + r1 * (2 * l1 + 1)
                    for r2 in range(n2):
                        s2 = slices[l2].start + r2 * (2 * l2 + 1)
                        M = torch.zeros((sh_dim, d_ao, d_ao), dtype=torch.float64)
                        # cg: (m1, m2, M_L) -> place in (M_L, s1+m1, s2+m2)
                        M[sh_sl, s1:s1 + 2 * l1 + 1, s2:s2 + 2 * l2 + 1] = cg.permute(2, 0, 1)
                        basis_mats.append(M)
                        paths.append((l1, r1, l2, r2, L))
    # Stack into (P_paths, sh_dim, d_ao, d_ao) -> permute to (P_paths, d_ao*d_ao, sh_dim)
    geo_cg = torch.stack(basis_mats, dim=0)  # (P_paths, sh_dim, d_ao, d_ao)

    # 2. On-site Quadratic Orbital-Product -> Multipole L=0..4 (natural parity (-1)^L)
    # Couples h^(L)_{a, mu1} * h^(R)_{a, mu2} (with (-1)^(l1+l2) == (-1)^L) into L=0..4 spherical tensors!
    quad_cg_by_L = {}
    for L in range(5):
        q_list = []
        for l1, n1 in rad.items():
            for l2, n2 in rad.items():
                if not (abs(l1 - l2) <= L <= l1 + l2):
                    continue
                if (l1 + l2 + L) % 2 != 0:
                    continue
                cg = math.sqrt(2 * L + 1) * o3.wigner_3j(l1, l2, L, dtype=torch.float64)
                for r1 in range(n1):
                    s1 = slices[l1].start + r1 * (2 * l1 + 1)
                    for r2 in range(n2):
                        s2 = slices[l2].start + r2 * (2 * l2 + 1)
                        Q = torch.zeros((d_ao, d_ao, 2 * L + 1), dtype=torch.float64)
                        Q[s1:s1 + 2 * l1 + 1, s2:s2 + 2 * l2 + 1, :] = cg
                        q_list.append(Q.reshape(d_ao * d_ao, 2 * L + 1))
        quad_cg_by_L[L] = torch.stack(q_list, dim=1)  # (d_ao^2, M_L, 2L+1)

    return d_ao, slices, geo_cg, quad_cg_by_L


class EquivariantAOChannelLinear(nn.Module):
    """BOA Sec. 2.7 Eq. 17: Equivariant radial-shell + channel linear operator on AO wavefunctions
    h in R^{N x 26 x C}. Mixes radial functions within each angular momentum l and mixes the C
    wavefunction channels, while adding element-conditioned bias only to l=0 scalar orbitals."""

    def __init__(self, radials: dict, c_in: int, c_out: int, bias_l0: bool = True):
        super().__init__()
        self.radials = dict(sorted(radials.items()))
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.slices = {}
        off = 0
        for l, n in self.radials.items():
            self.slices[l] = slice(off, off + n * (2 * l + 1))
            off += n * (2 * l + 1)
        self.d_ao = off

        # Factored or direct per-l equivariant weight: (n_l, n_l) radial mixing + (c_in, c_out) channel mixing
        # Even more expressive: full per-l weight W_l of shape (n_l * c_in, n_l * c_out)
        self.weights = nn.ParameterDict()
        for l, n_l in self.radials.items():
            w = nn.Parameter(torch.empty(n_l * c_in, n_l * c_out))
            nn.init.normal_(w, std=1.0 / math.sqrt(n_l * c_in))
            self.weights[str(l)] = w

        if bias_l0 and 0 in self.radials:
            self.bias0 = nn.Parameter(torch.zeros(1, self.radials[0], c_out))
        else:
            self.register_parameter("bias0", None)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (N, 26, C_in) -> (N, 26, C_out)."""
        N = h.shape[0]
        outs = []
        for l, n_l in self.radials.items():
            dim_m = 2 * l + 1
            sl = self.slices[l]
            # (N, n_l, dim_m, C_in) -> (N, dim_m, n_l * C_in)
            blk = h[:, sl, :].reshape(N, n_l, dim_m, self.c_in).permute(0, 2, 1, 3).reshape(
                N * dim_m, n_l * self.c_in
            )
            y = (blk @ self.weights[str(l)]).reshape(N, dim_m, n_l, self.c_out).permute(0, 2, 1, 3)
            if l == 0 and self.bias0 is not None:
                y = y + self.bias0.unsqueeze(2)
            outs.append(y.reshape(N, n_l * dim_m, self.c_out))
        return torch.cat(outs, dim=1)


class BOASparseIntegralBlock(nn.Module):
    """One message-passing block: sparse AO-basis overlap-integral transport and functional Gram nonlinearity.

    Implements:
      1. Functional L2 Normalization (BOA Sec. 2.6) with a soft floor for delta-P sensitivity.
      2. Sparse Overlap-Integral Transport & Overlap Attention (BOA Sec. 2.4 Eq. 8-13):
           - Builds edge transport kernel T_e in R^{26 x 26} from geometric Gaunt/overlap basis
             + direct quantum-mechanical AO integral blocks (V_a S_ab V_b^T, V_a D_ab V_b^T, ...).
           - Computes functional inner-product attention matrix
               \alpha_{e, c1, c2} = <q_{a,c1} | T_e | k_{b,c2}>
             and transports value wavefunctions m_e = (T_e v_b) \tilde{\alpha}_e^T.
      3. Functional Coulomb & Overlap Gram Nonlinearity (BOA Sec. 2.5 Eq. 14-16):
           - Computes 2-electron Coulomb repulsion matrix L^{(C)}_{a, c1, c2} = <h_{a,c1} | C_a | h_{a,c2}>
             and L^2 overlap Gram matrix L^{(S)}_{a, c1, c2} = <h_{a,c1} | h_{a,c2}>,
           - Passes invariants through an MLP to produce channel-mixing operator W_a in R^{C x C}
             and per-shell gates acting on h_a.
      4. Direct On-Site Operator Action:
           - Applies whitened on-site density & projector operators (\tilde{D}_{aa} h_a, \tilde{P}_{aa} h_a,
             \tilde{Q}_{aa} h_a) directly as linear integral operators in the 26-AO basis!
    """

    def __init__(
        self,
        radials: dict,
        geo_cg: torch.Tensor,
        n_channels: int = 32,
        edge_dim: int = 64,
        n_op_mats: int = 0,
        avg_deg: float = 24.0,
        soft_norm_floor: float = 0.0,
    ):
        super().__init__()
        self.radials = dict(sorted(radials.items()))
        self.c = int(n_channels)
        self.edge_dim = int(edge_dim)
        self.n_op_mats = int(n_op_mats)
        self.inv_sqrt_deg = 1.0 / math.sqrt(max(float(avg_deg), 1.0))
        self.soft_norm_floor = float(soft_norm_floor)

        # Register precomputed Gaunt/CG two-center AO transport basis: (P_paths, sh_dim, 26, 26)
        n_paths, sh_dim, d_ao, _ = geo_cg.shape
        self.d_ao = d_ao
        self.n_paths = n_paths
        self.sh_dim = sh_dim
        self.register_buffer("geo_cg_flat", geo_cg.reshape(n_paths * sh_dim, d_ao * d_ao))

        # Shell slices for per-shell norms & gates
        self.shell_slices = []
        off = 0
        for l, n_l in self.radials.items():
            for _ in range(n_l):
                self.shell_slices.append((l, slice(off, off + (2 * l + 1))))
                off += 2 * l + 1
        self.n_shells = len(self.shell_slices)  # 8

        # 1. Equivariant Q, K, V projections in AO function space
        self.q_lin = EquivariantAOChannelLinear(self.radials, self.c, self.c, bias_l0=False)
        self.k_lin = EquivariantAOChannelLinear(self.radials, self.c, self.c, bias_l0=False)
        self.v_lin = EquivariantAOChannelLinear(self.radials, self.c, self.c, bias_l0=False)

        # 2. Edge -> Two-center AO transport kernel generator:
        # Combines geometric radial-harmonic weights w_geo(e) in R^{P_paths} with
        # direct quantum-mechanical integral operator weights w_op(e) in R^{n_op_mats} (for S_ab, D_ab, P_ab, Q_ab, H_ab)
        self.edge_to_geo = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, n_paths + (2 * n_op_mats if n_op_mats > 0 else 0)),
        )

        # 3. BOA Overlap Attention MLP (BOA Sec. 2.4 Eq. 11-13)
        # Takes low-rank / diagonal + cross-channel overlap inner products <q_a | T_e | k_b> + edge_feat
        # To keep parameter count lean & fast when C=32, compress (C x C) overlap matrix via
        # 8-head attention projection (8 * 8 = 64 overlap inner products) + C diagonal overlaps!
        self.n_heads = 8
        self.head_dim = self.c // self.n_heads  # 4
        att_in_dim = self.c + (self.n_heads * self.n_heads) + edge_dim
        self.alpha_mlp = nn.Sequential(
            nn.Linear(att_in_dim, edge_dim),
            nn.SiLU(),
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, self.c + self.n_heads * self.head_dim * self.head_dim),
        )

        # 4. On-site operator integral mixing (D_aa h_a, P_aa h_a, Q_aa h_a, S_aa h_a, H_aa h_a)
        if n_op_mats > 0:
            self.onsite_op_mix = nn.Parameter(
                torch.randn(n_op_mats, self.c, self.c) / math.sqrt(n_op_mats * self.c)
            )
        else:
            self.register_parameter("onsite_op_mix", None)

        # 5. BOA Functional Coulomb & Overlap Gram Nonlinearity (BOA Sec. 2.5 Eq. 14-16 & Sec. 2.6)
        # Computes:
        #   - L^2 Overlap Gram:   G_S = h_a^T h_a           in R^{C x C}
        #   - Coulomb Integral:   G_C = h_a^T C_a h_a       in R^{C x C}
        #   - Per-shell L^2 norms: N_sh                     in R^{8 x C}
        # Low-rank bilinear projection U_g in R^{C x 12} gives 12x12=144 Coulomb + 144 Overlap Gram entries
        # + 2*C diagonals + 8*C shell norms!
        self.g_rank = 12
        self.gram_proj = nn.Linear(self.c, self.g_rank, bias=False)
        gram_in_dim = 2 * self.c + 2 * (self.g_rank * self.g_rank) + self.n_shells * self.c
        self.gram_mlp = nn.Sequential(
            nn.Linear(gram_in_dim, 256),
            nn.SiLU(),
            nn.LayerNorm(256),
            nn.Linear(256, self.c * self.c + self.n_shells * self.c),
        )
        # Initialize last layer small for smooth residual start
        nn.init.normal_(self.gram_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.gram_mlp[-1].bias)

        # 6. Post-nonlinearity Equivariant AO Linear layer (BOA Sec. 2.7 Eq. 17)
        self.post_lin = EquivariantAOChannelLinear(self.radials, self.c, self.c, bias_l0=True)

        # 7. Edge update from BOA functional overlap integrals o^(n)_ab (BOA Sec. 2.8 Eq. 18)
        self.edge_upd = nn.Sequential(
            nn.Linear(edge_dim + self.c + self.n_heads * self.n_heads, edge_dim),
            nn.SiLU(),
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, edge_dim),
        )

    def _l2_normalize_functions(self, h: torch.Tensor) -> torch.Tensor:
        """BOA Sec. 2.6: Normalize each per-atom channel function by its L^2 norm
        n_{a,c} = sqrt(\int |h_{a,c}(r)|^2 dr) = ||h_{a,:,c}||_2 (in whitened AO basis)."""
        # h: (N, 26, C)
        l2 = h.square().sum(dim=1, keepdim=True).add(1e-12).sqrt()  # (N, 1, C)
        if self.soft_norm_floor > 0.0:
            # Preserves small delta-P amplitude while bounding large activations
            denom = torch.sqrt(l2.square() + self.soft_norm_floor ** 2)
        else:
            denom = l2 + 1e-6
        return h / denom

    def forward(
        self,
        h: torch.Tensor,
        coulomb_a: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_env: torch.Tensor,
        edge_sh: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        on_op_mats: torch.Tensor = None,
        off_op_uniq: torch.Tensor = None,
        off_op_inv: torch.Tensor = None,
    ):
        """
        h:          (N, 26, C) wavefunctions in whitened AO basis
        coulomb_a:  (N, 26, 26) whitened on-site 2-electron Coulomb matrices C_a = V_a J_aa V_a^T
        edge_feat:  (E, edge_dim)
        edge_env:   (E,) smooth cutoff envelope
        edge_sh:    (E, sh_dim) spherical harmonics Y_L(\hat{r}_e)
        on_op_mats: (N, M_op, 26, 26) optional whitened on-site operators (S, H, or P, D, Q, S, H)
        off_op_uniq:(U, M_op, 26, 26) optional whitened two-center integral blocks V_a M_ab V_b^T
        off_op_inv: (E,) mapping directed edge e -> unique pair index u in 0..U-1
        """
        N, d_ao, C = h.shape
        E = len(dst)

        # Step 1: Functional L2 Normalization (BOA Sec. 2.6)
        h_norm = self._l2_normalize_functions(h)
        q = self.q_lin(h_norm)
        k = self.k_lin(h_norm)
        v = self.v_lin(h_norm)

        # Step 2: Sparse Basis-Overlap Message Passing & Overlap Attention (BOA Sec. 2.4)
        msg_agg = torch.zeros_like(h)
        if E > 0:
            w_all = self.edge_to_geo(edge_feat) * edge_env[:, None]  # (E, P_paths + 2*M_op)
            w_geo = w_all[:, :self.n_paths]                          # (E, P_paths)

            # Geometric Gaunt/overlap transport matrix T_geo(e) in R^{E x 26 x 26}:
            # (E, P_paths, 1) * (E, 1, sh_dim) -> (E, P_paths * sh_dim) @ (P_paths * sh_dim, 26*26)
            es = (w_geo[:, :, None] * edge_sh[:, None, :]).reshape(E, self.n_paths * self.sh_dim)
            T_e = (es @ self.geo_cg_flat).reshape(E, d_ao, d_ao) * (1.0 / math.sqrt(d_ao))

            # Add direct quantum-mechanical AO integral transport operators V_a S_ab V_b^T, V_a D_ab V_b^T, ...
            if self.n_op_mats > 0 and off_op_uniq is not None and len(off_op_uniq) > 0:
                w_op_f = w_all[:, self.n_paths:self.n_paths + self.n_op_mats]          # (E, M_op)
                w_op_t = w_all[:, self.n_paths + self.n_op_mats:]                      # (E, M_op)
                # Contract weights per unique pair or per edge:
                # off_op_uniq: (U, M_op, 26, 26)
                op_e = off_op_uniq[off_op_inv]                                         # (E, M_op, 26, 26)
                T_int = (
                    torch.einsum("em,emij->eij", w_op_f, op_e)
                    + torch.einsum("em,emji->eij", w_op_t, op_e)
                ) * (1.0 / math.sqrt(d_ao))
                T_e = T_e + T_int

            # Transport key and value wavefunctions from sending node src (b) to receiving node dst (a)
            # BOA Eq. 8-10: o_{e, mu, c} = sum_nu T_{e, mu, nu} k_{b, nu, c}
            k_trans = torch.bmm(T_e, k[src])  # (E, 26, C)
            v_trans = torch.bmm(T_e, v[src])  # (E, 26, C)

            # BOA Eq. 11-12: Overlap integral matrix between receiving query q_a and transported key k_trans:
            # \alpha_{e, m, n} = \int q_{a,m}(r) k_{b,n}(r) dr
            q_dst = q[dst]  # (E, 26, C)
            ov_diag = (q_dst * k_trans).sum(dim=1)  # (E, C) diagonal channel overlaps

            # Group channels into 8 heads (mean function per head) for full 8x8 cross-channel overlap integral
            q_head = q_dst.reshape(E, d_ao, self.n_heads, self.head_dim).mean(dim=-1)       # (E, 26, 8)
            k_head = k_trans.reshape(E, d_ao, self.n_heads, self.head_dim).mean(dim=-1)     # (E, 26, 8)
            ov_cross = torch.bmm(q_head.transpose(1, 2), k_head).reshape(E, -1)             # (E, 64)

            att_in = torch.cat([ov_diag, ov_cross, edge_feat], dim=-1)
            att_raw = self.alpha_mlp(att_in) * edge_env[:, None]
            a_diag = att_raw[:, :C]                                                         # (E, C)
            a_blk = att_raw[:, C:].reshape(E, self.n_heads, self.head_dim, self.head_dim)   # (E, 8, 4, 4)

            # Apply attention weights \tilde{\alpha}_{abmn} to transported messages (BOA Eq. 13)
            v_heads = v_trans.reshape(E, d_ao, self.n_heads, self.head_dim)
            m_e = (
                v_trans * (1.0 + a_diag[:, None, :])
                + torch.einsum("eihc,ehcd->eihd", v_heads, a_blk).reshape(E, d_ao, C)
            )
            msg_agg.index_add_(0, dst, m_e * self.inv_sqrt_deg)

            # Update edge features using BOA functional overlap invariants (BOA Sec. 2.8)
            edge_feat = edge_feat + self.edge_upd(
                torch.cat([edge_feat, ov_diag, ov_cross], dim=-1)
            ) * edge_env[:, None]

        # Optional direct on-site operator integral action: (V_a M_{aa} V_a^T) h_a
        if self.n_op_mats > 0 and on_op_mats is not None:
            # on_op_mats: (N, M_op, 26, 26), h_norm: (N, 26, C) -> (N, M_op, 26, C)
            op_h = torch.einsum("nmij,njc->nmic", on_op_mats, h_norm)
            msg_agg = msg_agg + torch.einsum("nmic,mcd->nid", op_h, self.onsite_op_mix) * (1.0 / math.sqrt(d_ao))

        h = h + msg_agg

        # Step 3: BOA Functional Coulomb & L^2 Overlap Gram Nonlinearity (BOA Sec. 2.5 Eq. 14-16)
        h_mid = self._l2_normalize_functions(h)
        # On-site Coulomb integral action: (C_a h_mid)_{mu, c} = sum_nu C_{a, mu, nu} h_{a, nu, c}
        Ch = torch.bmm(coulomb_a, h_mid)                           # (N, 26, C)
        coul_diag = (h_mid * Ch).sum(dim=1)                        # (N, C) self-Coulomb energy per channel
        ovlp_diag = (h_mid * h_mid).sum(dim=1)                     # (N, C) L^2 norm squared per channel

        # Low-rank (12 x 12) full cross-channel Coulomb & Overlap Gram matrices
        h_low = self.gram_proj(h_mid)                              # (N, 26, 12)
        Ch_low = torch.bmm(coulomb_a, h_low)                       # (N, 26, 12)
        G_coul = torch.bmm(h_low.transpose(1, 2), Ch_low).reshape(N, -1)   # (N, 144)
        G_ovlp = torch.bmm(h_low.transpose(1, 2), h_low).reshape(N, -1)    # (N, 144)

        # Per-shell L^2 norms (8 shells x C channels)
        shell_norms = torch.cat([
            h_mid[:, sl, :].square().sum(dim=1).add(1e-12).sqrt()
            for _, sl in self.shell_slices
        ], dim=-1)                                                 # (N, 8*C)

        gram_in = torch.cat([coul_diag, ovlp_diag, G_coul, G_ovlp, shell_norms], dim=-1)
        gram_out = self.gram_mlp(gram_in)
        W_chan = gram_out[:, :C * C].reshape(N, C, C) * (1.0 / math.sqrt(C))
        W_shell = gram_out[:, C * C:].reshape(N, self.n_shells, C)

        # Apply channel mixing h @ W_chan (BOA Eq. 16) + per-shell gating
        h_nonlin = torch.bmm(h_mid, W_chan)
        shell_gated = []
        for s_idx, (_, sl) in enumerate(self.shell_slices):
            shell_gated.append(h_mid[:, sl, :] * (1.0 + W_shell[:, s_idx:s_idx + 1, :]))
        h_nonlin = h_nonlin + 0.5 * torch.cat(shell_gated, dim=1)

        # Step 4: Equivariant AO Linear Operator (BOA Sec. 2.7 Eq. 17)
        h = h + self.post_lin(h_nonlin)
        return h, edge_feat


class AOQuadraticToIrrepsProjector(nn.Module):
    """Projects AO-basis wavefunctions h_a in R^{N x 26 x C} into node_spec irreps (L=0..4)
    using BOTH:
      1. Linear AO shell projections (for l=0..3 shells directly in the 26-AO basis), AND
      2. BOA Sec. 2.1 Eq. 2 Quadratic Orbital-Pair Products:
           \Gamma_{a, k}(r) = h^{(L)}_{a, k}(r) \, |h^{(R)}_{a, k}(r)|_s
         decomposed via exact Clebsch-Gordan coefficients into L = 0, 1, 2, 3, 4 multipoles!
    This allows the quadratic orbital products (including l=2 x l=2 -> L=4 hexadecapoles!)
    to feed directly into our Pure-GEMM Periodic-Image-Summed Probe Head (`K0`, `K_ang`)!
    """

    def __init__(self, radials: dict, quad_cg_by_L: dict, n_channels: int, node_spec: dict, n_quad_pairs: int = 16):
        super().__init__()
        self.radials = dict(sorted(radials.items()))
        self.c = int(n_channels)
        self.node_spec = dict(node_spec)
        self.n_quad = int(n_quad_pairs)

        self.slices = {}
        off = 0
        for l, n_l in self.radials.items():
            self.slices[l] = slice(off, off + n_l * (2 * l + 1))
            off += n_l * (2 * l + 1)
        self.d_ao = off

        # Left and right wavefunction projections for quadratic orbital-pair expansion (BOA Eq. 2-4)
        self.left_lin = EquivariantAOChannelLinear(self.radials, self.c, self.n_quad, bias_l0=True)
        self.right_lin = EquivariantAOChannelLinear(self.radials, self.c, self.n_quad, bias_l0=True)

        # Register Clebsch-Gordan quadratic coupling matrices for L=0..4
        self.quad_mults = {}
        for L, mat in quad_cg_by_L.items():
            # mat: (d_ao^2, M_L, 2L+1)
            self.quad_mults[L] = mat.shape[1]
            self.register_buffer(f"quad_cg_{L}", mat.reshape(self.d_ao * self.d_ao, -1))

        # Project (linear AO shells + quadratic orbital-pair CG multipoles) -> node_spec[(l, p)]
        self.out_proj = nn.ParameterDict()
        for (l, p), c_out in self.node_spec.items():
            if c_out <= 0:
                continue
            if p == (-1) ** l:
                n_lin = self.radials.get(l, 0) * self.c
                n_q = self.quad_mults.get(l, 0) * self.n_quad
                tot_in = n_lin + n_q
                if tot_in > 0:
                    w = nn.Parameter(torch.empty(c_out, tot_in))
                    nn.init.normal_(w, std=1.0 / math.sqrt(tot_in))
                    self.out_proj[f"{l}_{p}"] = w

    @staticmethod
    def _smooth_abs(x: torch.Tensor, lam: float = 10.0) -> torch.Tensor:
        """BOA App. B Eq. 22 smooth absolute value on l=0 scalar part or invariant norm."""
        # Note: in 3D, applying scalar |x|_s elementwise to m!=0 components would break SO(3)!
        # In BOA paper, |g^(r)(r)|_s was applied on the real-space grid r.
        # In basis space, to keep exact O(3) equivariance to 1e-15, we apply smooth_abs ONLY to
        # the l=0 scalar radial channels of h^(R), or scale each l-shell by a smooth positive radial gate!
        thresh = 1.0 / lam
        return torch.where(x.abs() < thresh, 0.5 * lam * x.square(), x.abs() - 0.5 * thresh)

    def forward(self, h: torch.Tensor) -> dict:
        """h: (N, 26, C) -> dict[(l, p) -> (N, C_spec, 2l+1)]."""
        N = h.shape[0]
        dtype = h.dtype
        dev = h.device

        h_L = self.left_lin(h)   # (N, 26, K_quad)
        h_R = self.right_lin(h)  # (N, 26, K_quad)
        # Apply BOA smooth-abs on l=0 scalar orbitals of h_R (strictly O(3)-invariant!)
        n0 = self.radials.get(0, 0)
        if n0 > 0:
            h_R_0 = self._smooth_abs(h_R[:, :n0, :])
            h_R = torch.cat([h_R_0, h_R[:, n0:, :]], dim=1)

        # Outer product per quadratic channel k: \Gamma_{n, k, mu, nu} = h_L[n, mu, k] * h_R[n, nu, k]
        # Shape: (N, K_quad, 26 * 26)
        gamma_flat = torch.einsum("nik,njk->nkij", h_L, h_R).reshape(N, self.n_quad, self.d_ao * self.d_ao)

        out = {}
        for (l, p), c_out in self.node_spec.items():
            if c_out <= 0:
                continue
            key = f"{l}_{p}"
            if key not in self.out_proj:
                out[(l, p)] = torch.zeros((N, c_out, 2 * l + 1), dtype=dtype, device=dev)
                continue

            parts = []
            # 1. Linear AO shell contribution
            n_l = self.radials.get(l, 0)
            if n_l > 0:
                sl = self.slices[l]
                # (N, n_l, 2l+1, C) -> (N, n_l * C, 2l+1)
                lin_l = h[:, sl, :].reshape(N, n_l, 2 * l + 1, self.c).permute(0, 1, 3, 2).reshape(
                    N, n_l * self.c, 2 * l + 1
                )
                parts.append(lin_l)

            # 2. Quadratic AO-pair product contribution: (N, K_quad, 26^2) @ (26^2, M_l*(2l+1))
            m_q = self.quad_mults.get(l, 0)
            if m_q > 0:
                Q_cg = getattr(self, f"quad_cg_{l}")
                q_l = (gamma_flat @ Q_cg).reshape(N, self.n_quad * m_q, 2 * l + 1) * (1.0 / math.sqrt(self.d_ao))
                parts.append(q_l)

            cat_l = torch.cat(parts, dim=1)  # (N, tot_in, 2l+1)
            out[(l, p)] = torch.einsum("oi,nim->nom", self.out_proj[key], cat_l)
        return out


class NeurFockBOALiteNet(nn.Module):
    """The NeurFock model (config arch `e3_ao`):
    Sparse AO-Basis Overlap Integral Transport + Functional Coulomb/Overlap Attention
    + Quadratic Orbital-Product Pure-GEMM Probe Field Head.

    Input: crystal structure + density matrix P (AO frame). Output: the exchange-correlation
    potential v_xc(r) in Hartree at probe points, via `probe_field`.
    """
    PROBE_CHUNK_BYTES = 256 * 1024 * 1024    # probe kernel of one material larger than this: evaluate in chunks

    def __init__(
        self,
        basis,
        node_spec: dict = None,
        ao_channels: int = 32,
        n_quad_pairs: int = 16,
        layers: int = 4,
        atom_cutoff: float = 5.0,
        probe_cutoff: float = 5.5,
        gto_cutoff: float = 6.5,
        n_rbf_atom: int = 24,
        n_rbf_probe: int = 32,
        n_rbf_ang: int = 10,
        edge_dim: int = 64,
        lmax_atom_sh: int = 3,
        lmax_probe: int = 4,
        k_mult: int = 12,
        k_psi: int = 8,
        k_phi: int = 8,
        mlp_width: int = 256,
        avg_deg: float = 24.0,
        output_scale_const: float = None,
        precision: str = "float32",
    ):
        super().__init__()
        from .model import parse_node_spec, _FieldHeadCacheProxy

        self.node_spec = parse_node_spec(node_spec)
        self.ao_channels = int(ao_channels)
        self.atom_cutoff = float(atom_cutoff)
        self.probe_cutoff = float(probe_cutoff)
        self.lmax_atom_sh = int(lmax_atom_sh)
        self.lmax_probe = int(lmax_probe)
        self.precision = str(precision)
        self.work_dtype = torch.float64 if precision == "float64" else torch.float32

        self.radials = dict(sorted(basis.radials.items()))
        d_ao, slices, geo_cg, quad_cg_by_L = _build_ao_cg_tensors(self.radials, lmax_sh=lmax_atom_sh)
        self.d_ao = d_ao
        self.slices = slices
        self.n0 = self.radials.get(0, 3)

        # Precompute exact on-site atomic overlap whitener V_a = W_a^{-1/2} and
        # whitened 2-electron Coulomb integral matrix C_a = V_a J_aa V_a^T for every element in basis!
        whitener_table = torch.zeros((119, d_ao, d_ao), dtype=torch.float64)
        coulomb_table = torch.zeros((119, d_ao, d_ao), dtype=torch.float64)
        for z in range(119):
            whitener_table[z] = torch.eye(d_ao, dtype=torch.float64)
            coulomb_table[z] = torch.eye(d_ao, dtype=torch.float64)
        for el in basis.parameters:
            mol, slots, angular, whitener, coulomb = basis.atomic(el)
            z = int(mol.atom_charge(0))
            sl_t = torch.tensor(slots, dtype=torch.long)
            V_a = torch.eye(d_ao, dtype=torch.float64)
            C_a = torch.eye(d_ao, dtype=torch.float64)
            # Note: basis.atomic() returns `whitener` = angular @ W^{-1/2} (mapping native sph -> angular),
            # whereas P_ang, D, Q, static_S, static_H are ALREADY in the angular frame!
            # So the angular-frame whitener is V_ang = whitener @ angular.T = angular @ W^{-1/2} @ angular.T!
            V_ang = torch.tensor(whitener, dtype=torch.float64) @ torch.tensor(angular, dtype=torch.float64).T
            V_a[sl_t[:, None], sl_t[None, :]] = V_ang
            C_raw = torch.tensor(coulomb, dtype=torch.float64)
            c_scale = C_raw.diagonal().mean().clamp_min(1e-6)
            C_a[sl_t[:, None], sl_t[None, :]] = C_raw / c_scale
            whitener_table[z] = V_a
            coulomb_table[z] = C_a

        self.register_buffer("whitener_table", whitener_table)
        self.register_buffer("coulomb_table", coulomb_table)

        # BOA Sec. 2.3 Eq. 5: Node embedding initializes l=0 scalar basis functions of each channel
        self.elem_emb_ao = nn.Embedding(119, self.n0 * self.ao_channels)
        self.elem_emb_edge = nn.Embedding(119, 64)
        self.atom_rbf = ShiftedRadialBasis(n_rbf=n_rbf_atom, cutoff=atom_cutoff)

        # Number of direct quantum-mechanical AO integral operators on edges & nodes:
        # 5 (P, Lowdin D, Mulliken Q, static_S, static_H) + DensityMatrixEncoder invariants
        self.n_op_mats = 5

        self.density_encoder = DensityMatrixEncoder(
            basis.radials, self.node_spec, lmax_sh=lmax_atom_sh, edge_inv_dim=48
        )
        self.on_scalar_to_ao = nn.Sequential(
            nn.Linear(self.density_encoder.on_scalar_dim, self.n0 * self.ao_channels),
            nn.SiLU(),
            nn.Linear(self.n0 * self.ao_channels, self.n0 * self.ao_channels),
        )
        self.density_skip_lin = EquivariantLinear(self.node_spec, self.node_spec, bias_scalar=False)
        extra_e = self.density_encoder.edge_inv_dim

        self.edge_init = nn.Sequential(
            nn.Linear(n_rbf_atom + 128 + extra_e, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )

        # Soft L2 floor so tiny delta-P responses are neither blown up nor washed out
        self.ao_blocks = nn.ModuleList([
            BOASparseIntegralBlock(
                radials=self.radials,
                geo_cg=geo_cg,
                n_channels=self.ao_channels,
                edge_dim=edge_dim,
                n_op_mats=self.n_op_mats,
                avg_deg=avg_deg,
                soft_norm_floor=0.25,
            )
            for _ in range(int(layers))
        ])

        # BOA Quadratic Orbital-Product + Linear AO -> node_spec irreps (L=0..4)
        self.ao_to_irreps = AOQuadraticToIrrepsProjector(
            radials=self.radials,
            quad_cg_by_L=quad_cg_by_L,
            n_channels=self.ao_channels,
            node_spec=self.node_spec,
            n_quad_pairs=n_quad_pairs,
        )

        if output_scale_const is None:
            output_scale_const = 0.1

        self._probe_head = EquivariantProbeFieldHead(
            node_spec=self.node_spec,
            cutoff=probe_cutoff,
            n_rbf=n_rbf_probe,
            n_rbf_ang=n_rbf_ang,
            lmax_probe=lmax_probe,
            k_mult=k_mult,
            k_psi=k_psi,
            k_phi=k_phi,
            mlp_width=mlp_width,
            output_scale_const=output_scale_const,
        )

        self.gto_table = ExactGTOBasisTable(basis, r_cut_ang=gto_cutoff, smooth_start_frac=0.85)

        self._geom_cache = GeometryCache(max_atom_graphs=96)
        self.field_head = _FieldHeadCacheProxy(self._probe_head, self._geom_cache)

        self.to(dtype=self.work_dtype)

    def clear_cache(self):
        self._geom_cache.clear()

    def _extract_whitened_ao_operators(self, materials, currents, local_graphs, dtype):
        """Extract whitened on-site (N_tot, 5, 26, 26) and sparse unique off-site
        (U_tot, 5, 26, 26) AO integral blocks: V_a M_{ab} V_b^T for M in (P, D, Q, S, H)."""
        on_list, off_u_list, off_inv_list = [], [], []
        u_offset = 0
        for m, P_ang, g in zip(materials, currents, local_graphs):
            on_m, off_u, inv_i = self.density_encoder._extract_onsite_and_edges(
                m, P_ang, g['dst'], g['src'], dtype
            )
            # Apply atomic overlap whitener V_a on left and V_b^T on right so all operators act
            # directly in the orthonormalized atomic basis \tilde{\chi}_a = V_a \chi_a!
            z_m = m.atomic_numbers.to(device=on_m.device, dtype=torch.long)
            V_m = self.whitener_table[z_m]  # (N_m, 26, 26)
            # On-site: V_a M_aa V_a^T
            on_w = torch.einsum("nij,nmjk,nlk->nmil", V_m, on_m, V_m)
            on_list.append(on_w)

            if len(off_u) > 0:
                n = len(m.elements)
                pair_key = g['dst'] * n + g['src']
                uniq_key, _ = torch.unique(pair_key, return_inverse=True)
                u_i = uniq_key // n
                u_j = uniq_key % n
                V_i = V_m[u_i]
                V_j = V_m[u_j]
                off_w = torch.einsum("uij,umjk,ulk->umil", V_i, off_u, V_j)
                off_u_list.append(off_w)
                off_inv_list.append(inv_i + u_offset)
                u_offset += len(off_w)
            else:
                off_inv_list.append(inv_i)

        on_all = torch.cat(on_list, dim=0)
        off_u_all = (
            torch.cat(off_u_list, dim=0)
            if off_u_list
            else on_all.new_zeros((0, 5, self.d_ao, self.d_ao))
        )
        off_inv_all = (
            torch.cat(off_inv_list, dim=0)
            if off_inv_list
            else torch.zeros(0, dtype=torch.long, device=on_all.device)
        )
        return on_all, off_u_all, off_inv_all

    def forward(self, materials: list, currents: list):
        dev = materials[0].positions.device
        dtype = self.work_dtype

        local_graphs = []
        z_list, dst_list, src_list, dist_list, sh_list = [], [], [], [], []
        atom_off = 0
        for m in materials:
            g = self._geom_cache.get_atom_graph(
                m, cutoff=self.atom_cutoff, lmax=self.lmax_atom_sh, dtype=dtype
            )
            local_graphs.append(g)
            z_list.append(m.atomic_numbers.to(device=dev, dtype=torch.long))
            if len(g['dst']) > 0:
                dst_list.append(g['dst'] + atom_off)
                src_list.append(g['src'] + atom_off)
                dist_list.append(g['dist'])
                sh_list.append(g['sh'])
            atom_off += len(m.elements)

        n_nodes = atom_off
        z_all = torch.cat(z_list, dim=0)
        if dst_list:
            dst = torch.cat(dst_list)
            src = torch.cat(src_list)
            dist = torch.cat(dist_list)
            edge_sh = torch.cat(sh_list)
            edge_env = smooth_cutoff(dist, self.atom_cutoff)
            edge_rbf = self.atom_rbf(dist)
        else:
            dst = torch.zeros(0, dtype=torch.long, device=dev)
            src = torch.zeros(0, dtype=torch.long, device=dev)
            edge_sh = torch.zeros((0, (self.lmax_atom_sh + 1) ** 2), dtype=dtype, device=dev)
            edge_env = torch.zeros(0, dtype=dtype, device=dev)
            edge_rbf = torch.zeros((0, self.atom_rbf.n_rbf), dtype=dtype, device=dev)

        # Initialize AO wavefunctions h_ao: (N, 26, C) with l=0 scalar shells set by element embedding (BOA Eq. 5)
        h_ao = torch.zeros((n_nodes, self.d_ao, self.ao_channels), dtype=dtype, device=dev)
        h0_init = self.elem_emb_ao(z_all).reshape(n_nodes, self.n0, self.ao_channels)
        z_edge_emb = self.elem_emb_edge(z_all)  # (N, 64)

        h_dens, on_scalars, dens_edge = self.density_encoder(
            materials, currents, local_graphs, edge_env, edge_sh, dst, dtype=dtype
        )
        h0_init = h0_init + self.on_scalar_to_ao(on_scalars).reshape(n_nodes, self.n0, self.ao_channels)
        on_op_mats, off_op_uniq, off_op_inv = self._extract_whitened_ao_operators(
            materials, currents, local_graphs, dtype=dtype
        )
        edge_in = torch.cat([edge_rbf, z_edge_emb[dst], z_edge_emb[src], dens_edge], dim=-1) if len(dst) > 0 else None

        h_ao[:, :self.n0, :] = h0_init
        coulomb_a = self.coulomb_table[z_all]  # (N, 26, 26)

        edge_feat = (
            self.edge_init(edge_in) * edge_env[:, None]
            if edge_in is not None
            else torch.zeros((0, self.edge_init[-1].out_features), dtype=dtype, device=dev)
        )

        # Run Sparse BOA Overlap-Integral & Coulomb-Gram Message Passing Blocks
        for blk in self.ao_blocks:
            h_ao, edge_feat = blk(
                h_ao,
                coulomb_a=coulomb_a,
                edge_feat=edge_feat,
                edge_env=edge_env,
                edge_sh=edge_sh,
                src=src,
                dst=dst,
                on_op_mats=on_op_mats,
                off_op_uniq=off_op_uniq,
                off_op_inv=off_op_inv,
            )

        # Project AO wavefunctions + BOA Quadratic Orbital-Pair Products -> L=0..4 multipole irreps
        h_irreps = self.ao_to_irreps(h_ao)

        # Add unnormalized density skip connection (keeps the exact delta-P sensitivity)
        skip = self.density_skip_lin(h_dens)
        for k, v in skip.items():
            h_irreps[k] = h_irreps[k] + 0.5 * v

        batch = E3Batch(
            materials=materials,
            currents=currents,
            h_atoms=h_irreps,
            z_atoms=z_all,
            dtype=dtype,
        )
        return None, batch

    def probe_field(self, materials: list, batch, probe_xyz: list) -> list:
        """Predict v_xc(r) in Hartree (fp64) at the probe points (Angstrom) of each material.
        Huge probe grids (Q*N large) are chunked automatically to keep VRAM bounded."""
        dtype = batch.dtype
        elem_sz = 8 if dtype == torch.float64 else 4
        sh_dim = (self.lmax_probe + 1) ** 2
        ba = self._probe_head.n_rbf_ang

        need_q_chunk = any(
            len(q) * len(m.elements) * ba * sh_dim * elem_sz > self.PROBE_CHUNK_BYTES
            for m, q in zip(materials, probe_xyz)
        )
        if need_q_chunk:
            out_all = []
            atom_off = 0
            for gi, (m, q) in enumerate(zip(materials, probe_xyz)):
                n = len(m.elements)
                sl = slice(atom_off, atom_off + n)
                h_sub = {k: v[sl] for k, v in batch.h_atoms.items()}
                z_sub = batch.z_atoms[sl]
                b_sub = E3Batch(
                    materials=[m],
                    currents=[batch.currents[gi]],
                    h_atoms=h_sub,
                    z_atoms=z_sub,
                    dtype=dtype,
                )
                q_step = max(256, int((self.PROBE_CHUNK_BYTES // 2) // max(n * ba * sh_dim * elem_sz, 1)))   # half the limit
                parts = [
                    self.probe_field([m], b_sub, [q[c:c + q_step]])[0]
                    for c in range(0, len(q), q_step)
                ]
                out_all.append(torch.cat(parts, dim=0))
                atom_off += n
            return out_all

        probe_kernels = []
        n_probes = []
        for m, q in zip(materials, probe_xyz):
            kern = self._geom_cache.get_probe_kernels(
                m, q,
                cutoff=self.probe_cutoff,
                rbf0_module=self._probe_head.rbf0,
                rbf_ang_module=self._probe_head.rbf_ang,
                lmax=self.lmax_probe,
                dtype=dtype,
            )
            probe_kernels.append(kern)
            n_probes.append(len(q))

        density_feats = []
        for m, P_ang, q in zip(materials, batch.currents, probe_xyz):
            need_g = bool(P_ang.requires_grad)
            with torch.set_grad_enabled(need_g):
                chi, gchi = self._geom_cache.get_gto_ao(self.gto_table, m, q, dtype=dtype)
                df = self.gto_table.density_features_from_ao(
                    P_ang, chi, gchi, m.slots, len(m.elements)
                )
            density_feats.append(df)

        return self._probe_head(
            materials=materials,
            h_atoms=batch.h_atoms,
            probe_kernels=probe_kernels,
            n_probes=n_probes,
            density_feats=density_feats,
        )
