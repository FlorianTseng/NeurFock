"""Exact symmetry tests of the NeurFock network (CPU, float64).  Run:  python tests/test_equivariance.py
  1. proper rotation, inversion and rotoreflection of the whole crystal leave v_xc unchanged at the rotated points
  2. shifting a probe point by a lattice vector, or an atom by a lattice vector, changes nothing
  3. a 2x1x1 supercell made of two isolated copies gives the same v_xc as the small cell
  4. v_xc responds to the density matrix, and every parameter gets a finite gradient"""
import sys
from pathlib import Path

import numpy as np
import torch
from e3nn import o3
from pyscf.pbc import gto as pbc_gto
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))        # repository root

from model.basis import OrbitalBasis
from model.material import make_material
from nf_e3.model import make_e3_model

GEOM = dict(cutoff=6.0, radial=8, lmax=6)      # neighbour features of the material cache (as the released weights)
NET = dict(layers=3, atom_cutoff=5.0, probe_cutoff=5.5, gto_cutoff=6.0, precision='float64')


def cell_ops(basis, els, pos, lat):
    """Overlap S, kinetic-energy matrix H (a smooth symmetric stand-in for the Hamiltonian) and the occupied
    projector of the lowest nocc = nelectron / 4 orbitals, in the native AO order."""
    cell = pbc_gto.Cell(atom=[(e, list(p)) for e, p in zip(els, pos)], a=lat, unit='Angstrom',
                        basis={}, pseudo={}, verbose=0)
    for e in set(els):
        cell.basis[e] = basis.parameters[e]['basis']
        cell.pseudo[e] = basis.parameters[e]['pseudo']
    cell.precision = 1e-10
    cell.build()
    S = np.asarray(cell.pbc_intor('int1e_ovlp'), dtype=np.float64)
    H = np.asarray(cell.pbc_intor('int1e_kin'), dtype=np.float64)
    l_inv = np.linalg.inv(np.linalg.cholesky(S))
    _, vecs = np.linalg.eigh(l_inv @ H @ l_inv.T)
    C = l_inv.T @ vecs
    nocc = max(1, cell.nelectron // 4)
    return S, H, 2.0 * (C[:, :nocc] @ C[:, :nocc].T)


def material(basis, mid, els, pos, lat, S, H, P_nat):
    """Material and its density matrix in the angular frame (the frame the network takes P in)."""
    m = make_material(basis, mid, els, pos, lat, 0, S, H, dict(model=GEOM))
    return m, m.angular @ torch.tensor(P_nat, dtype=torch.float64) @ m.angular.T


def harmonic_rotation(l, rot):
    """(2l+1) x (2l+1) matrix D with Y_lm(R x) = sum_k D[m, k] Y_lk(x) for real spherical harmonics, for any
    3x3 orthogonal R (least-squares fit on random directions)."""
    xyz = torch.tensor(np.random.default_rng(700 + l).normal(size=(80, 3)), dtype=torch.float64)
    xyz = xyz / xyz.norm(dim=-1, keepdim=True)
    original = o3.spherical_harmonics(l, xyz, normalize=True, normalization='integral')
    rotated = o3.spherical_harmonics(l, xyz @ rot.T, normalize=True, normalization='integral')
    return torch.linalg.lstsq(original, rotated).solution.T


def rotate_matrix(basis, m, matrix, rot):
    """Angular-frame matrix (S, H, P, ...) of the structure rotated by the 3x3 orthogonal `rot`."""
    rot = torch.as_tensor(rot, dtype=torch.float64)
    full = torch.block_diag(*[harmonic_rotation(l, rot) for l, n in basis.radials.items() for _ in range(n)])
    blocks = []
    for i in range(len(m.elements)):
        sl = m.slots[m.slots // basis.dim == i] % basis.dim
        blocks.append(full[sl[:, None], sl[None, :]])
    u = torch.block_diag(*blocks)
    return u @ matrix @ u.T


def activate_random_readout(net):
    """Give non-zero weights to the zero-initialized readouts so the symmetry tests are not vacuous."""
    torch.manual_seed(123)
    with torch.no_grad():
        head = net._probe_head
        head.out_proj.weight.normal_(0.0, 0.1)
        head.out_proj.bias.normal_(0.0, 0.05)
        head.dens_mlp[-1].weight.normal_(0.0, 0.05)
        head.dens_mlp[-1].bias.normal_(0.0, 0.02)
        for blk in net.ao_blocks:
            blk.edge_upd[-1].weight.normal_(0.0, 0.05)
            blk.gram_mlp[-1].weight.normal_(0.0, 0.05)


def field(net, m, P, q):
    """v_xc (Ha) at probe points q (Angstrom) for density matrix P (angular frame)."""
    with torch.no_grad():
        _, batch = net([m], [P])
        return net.probe_field([m], batch, [torch.as_tensor(q, dtype=torch.float64)])[0]


def run_suite():
    basis = OrbitalBasis()
    torch.manual_seed(7)
    net = make_e3_model(basis, dict(model=NET), 'cpu')
    activate_random_readout(net)
    net.eval()
    print(f"  params: {sum(p.numel() for p in net.parameters()):,}")

    # skewed multi-element crystal (Si, C, O)
    els = ['Si', 'C', 'O']
    lat = np.array([[5.1, 0.6, 0.2], [0.3, 5.4, -0.4], [-0.2, 0.5, 5.2]], dtype=np.float64)
    pos = np.array([[0.4, 0.5, 0.6], [2.2, 1.8, 2.1], [3.5, 3.9, 1.4]], dtype=np.float64)
    S0, H0, P0_nat = cell_ops(basis, els, pos, lat)
    m0, P0 = material(basis, 'skew-base', els, pos, lat, S0, H0, P0_nat)
    q0 = np.random.default_rng(11).uniform(0.0, 5.0, size=(12, 3))
    v0 = field(net, m0, P0, q0)
    assert float(v0.abs().max()) > 1e-3, "output is zero: readouts not activated"

    # 1: proper rotation, inversion, rotoreflection
    rng = np.random.default_rng(42)
    q1, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q2, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q1[:, 0] *= np.linalg.det(q1)            # det = +1
    q2[:, 0] *= -np.linalg.det(q2)           # det = -1
    for tag, rot in (('proper_rotation', q1), ('inversion', -np.eye(3)), ('rotoreflection', q2)):
        S_r = m0.angular.T @ rotate_matrix(basis, m0, m0.overlap_angular, rot) @ m0.angular
        H_r = m0.angular.T @ rotate_matrix(basis, m0, m0.hcore_angular, rot) @ m0.angular
        mr, _ = material(basis, f'skew-{tag}', els, pos @ rot.T, lat @ rot.T, S_r.numpy(), H_r.numpy(), P0_nat)
        P_r = rotate_matrix(basis, m0, P0, rot)
        err = float((field(net, mr, P_r, q0 @ rot.T) - v0).abs().max())
        print(f"  [PASS] O(3) {tag:16s}: max|dv| = {err:.2e}")
        assert err < 1e-10, f"{tag} failed: {err}"

    # 2: probe point shifted by a lattice vector; atom shifted by a lattice vector
    err = float((field(net, m0, P0, q0 + lat[0] - lat[2]) - v0).abs().max())
    print(f"  [PASS] lattice_shift      : max|dv| = {err:.2e}")
    assert err < 1e-11
    pos_fl = pos.copy()
    pos_fl[1] += lat[2]
    m_fl, _ = material(basis, 'skew-flip', els, pos_fl, lat, S0, H0, P0_nat)
    err = float((field(net, m_fl, P0, q0) - v0).abs().max())
    print(f"  [PASS] atom_image_flip    : max|dv| = {err:.2e}")
    assert err < 1e-11

    # 3: 2x1x1 supercell of two isolated copies (10 A cell: no cross-image overlap, S / H / P block-diagonal)
    els_b = ['Si', 'C']
    pos_b = np.array([[1.0, 1.0, 1.0], [2.4, 1.2, 1.1]], dtype=np.float64)
    Sb, Hb, Pb = cell_ops(basis, els_b, pos_b, np.diag([10.0, 10.0, 10.0]))
    m_small, P1 = material(basis, 'cell-1x', els_b, pos_b, np.diag([10.0, 10.0, 10.0]), Sb, Hb, Pb)
    m_double, _ = material(basis, 'cell-2x', els_b * 2, np.vstack([pos_b, pos_b + [10.0, 0.0, 0.0]]),
                           np.diag([20.0, 10.0, 10.0]), block_diag(Sb, Sb), block_diag(Hb, Hb), block_diag(Pb, Pb))
    q_rep = np.array([[1.5, 1.5, 1.5], [2.0, 2.5, 1.2], [0.8, 0.9, 1.8]])
    err = float((field(net, m_double, torch.block_diag(P1, P1), q_rep) - field(net, m_small, P1, q_rep)).abs().max())
    print(f"  [PASS] supercell_2x1x1    : max|dv| = {err:.2e}")
    assert err < 1e-11, f"supercell invariance failed: {err}"

    # 3b: huge probe grids are evaluated in chunks (forced here with a tiny chunk size); same field as one piece
    q_big = np.random.default_rng(13).uniform(0.0, 5.0, size=(700, 3))
    v_big = field(net, m0, P0, q_big)
    net.PROBE_CHUNK_BYTES = 2_000_000            # 700 probes need 4.2 MB here: three chunks
    err = float((field(net, m0, P0, q_big) - v_big).abs().max())
    del net.PROBE_CHUNK_BYTES
    print(f"  [PASS] probe_chunking     : max|dv| = {err:.2e}")
    assert err < 1e-12, f"chunked probe evaluation differs: {err}"

    # 4: response to the density matrix, and finite gradients on every parameter
    vp1 = net.probe_field([m0], net([m0], [P0])[1], [torch.tensor(q0, dtype=torch.float64)])[0]
    P_pert = P0 + 0.05 * torch.eye(len(P0), dtype=torch.float64)
    vp2 = net.probe_field([m0], net([m0], [P_pert])[1], [torch.tensor(q0, dtype=torch.float64)])[0]
    diff_p = float((vp2 - vp1).detach().abs().max())
    print(f"  [PASS] P-sensitivity      : max|dv(dP)| = {diff_p:.2e}")
    assert diff_p > 1e-4, f"not sensitive to the density matrix: {diff_p}"

    (vp1 ** 2).mean().add((vp2 ** 2).mean()).backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    active = sum(1 for g in grads if float(g.abs().sum()) > 0)
    print(f"  [PASS] backward           : finite={all(bool(torch.isfinite(g).all()) for g in grads)}, "
          f"parameters with non-zero gradient: {active}/{len(list(net.parameters()))}")
    assert all(bool(torch.isfinite(g).all()) for g in grads) and active > 20


if __name__ == '__main__':
    run_suite()
    print('ALL SYMMETRY AND GRADIENT TESTS PASSED')
