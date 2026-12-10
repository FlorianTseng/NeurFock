"""Unit test verifying ExactGTOBasisTable against PySCF eval_ao (value + gradient + density)."""
import sys
from pathlib import Path
import numpy as np
import torch
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc.dft.numint import eval_ao
from pyscf.data import nist
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.basis import OrbitalBasis
from nf_e3.basis_gto import ExactGTOBasisTable, solid_harmonics_and_grad


def test_solid_harmonics_grad():
    rng = np.random.default_rng(0)
    r = torch.tensor(rng.normal(size=(10, 3)), dtype=torch.float64, requires_grad=True)
    R, dR = solid_harmonics_and_grad(r)
    for l in range(4):
        for m in range(2 * l + 1):
            if l == 0:
                g_auto = torch.zeros_like(r)
            else:
                g_auto = torch.autograd.grad(R[l][:, m].sum(), r, retain_graph=True)[0]
            err = float((g_auto - dR[l][:, m, :]).abs().max())
            assert err < 1e-13, f"solid harmonic grad l={l} m={m} err={err}"
    print("[PASS] solid_harmonics_and_grad matches autograd to <1e-13 (l=0..3)")


def test_periodic_gto_vs_pyscf():
    basis = OrbitalBasis()
    # Test SiC (has s, p, d) and CuO (has s, p, d, f? Cu has d)
    els = ['Si', 'C', 'O', 'Cu']
    lat = np.array([[5.2, 0.4, 0.1], [0.2, 5.4, 0.3], [0.1, 0.2, 5.1]], dtype=np.float64)
    pos = np.array([
        [0.5, 0.6, 0.7],
        [2.1, 1.9, 2.0],
        [3.4, 3.8, 1.2],
        [1.1, 3.5, 3.7],
    ], dtype=np.float64)
    cell = pbc_gto.Cell(
        atom=[(e, list(p)) for e, p in zip(els, pos)],
        a=lat, unit='Angstrom', basis={}, pseudo={}, verbose=0,
    )
    for e in set(els):
        cell.basis[e] = basis.parameters[e]['basis']
        cell.pseudo[e] = basis.parameters[e]['pseudo']
    cell.precision = 1e-10
    cell.build()

    atomic = [basis.atomic(e) for e in els]
    angular = block_diag(*[a[2] for a in atomic])
    slots = np.concatenate([a[1] + i * basis.dim for i, a in enumerate(atomic)])
    z = np.array([a[0].atom_charge(0) for a in atomic], dtype=np.int64)

    rng = np.random.default_rng(42)
    q_ang = rng.uniform(0.0, 5.0, size=(32, 3))
    q_bohr = q_ang / nist.BOHR

    # PySCF eval_ao with deriv=1 returns (4, Q, N_AO): [val, dx, dy, dz]
    ao_ref = np.asarray(eval_ao(cell, q_bohr, deriv=1), dtype=np.float64)
    chi_ref = ao_ref[0] @ angular.T
    gchi_ref = np.stack([ao_ref[a + 1] @ angular.T for a in range(3)], axis=0)

    # Pure-PyTorch table with large cutoff (11 A, no smooth damping) for exact PySCF match
    tbl = ExactGTOBasisTable(basis, r_cut_ang=11.0)
    chi_pt, gchi_pt = tbl.eval_periodic_ao_and_grad(
        torch.tensor(pos), torch.tensor(lat), torch.tensor(z),
        torch.tensor(slots), torch.tensor(q_ang),
        cutoff_ang=11.0, use_smooth_cutoff=False, dtype=torch.float64,
    )
    val_err = float(np.max(np.abs(chi_pt.numpy() - chi_ref)))
    grad_err = float(np.max(np.abs(gchi_pt.numpy() - gchi_ref)))
    print(f"[PASS] periodic GTO vs PySCF (r=11A no-damp): max|Δchi|={val_err:.2e}, max|Δ∇chi|={grad_err:.2e}")
    assert val_err < 1e-6 and grad_err < 1e-6

    # Also test smooth cutoff at r=6.5A matches autograd exactly!
    q_t = torch.tensor(q_ang, dtype=torch.float64, requires_grad=True)
    tbl65 = ExactGTOBasisTable(basis, r_cut_ang=6.5, smooth_start_frac=0.85)
    chi_s, gchi_s = tbl65.eval_periodic_ao_and_grad(
        torch.tensor(pos), torch.tensor(lat), torch.tensor(z),
        torch.tensor(slots), q_t, dtype=torch.float64,
    )
    # Check finite difference of chi_s vs gchi_s (convert Bohr^-1 -> Ang^-1 via / nist.BOHR)
    eps = 1e-6
    max_fd_err = 0.0
    for axis in range(3):
        dq = torch.zeros_like(q_t.detach())
        dq[:, axis] = eps
        c_p, _ = tbl65.eval_periodic_ao_and_grad(
            torch.tensor(pos), torch.tensor(lat), torch.tensor(z),
            torch.tensor(slots), q_t.detach() + dq, dtype=torch.float64,
        )
        c_m, _ = tbl65.eval_periodic_ao_and_grad(
            torch.tensor(pos), torch.tensor(lat), torch.tensor(z),
            torch.tensor(slots), q_t.detach() - dq, dtype=torch.float64,
        )
        fd = (c_p - c_m) / (2.0 * eps / nist.BOHR)
        max_fd_err = max(max_fd_err, float((fd - gchi_s[axis]).abs().max()))
    print(f"[PASS] smooth-cutoff GTO (r=6.5A) grad vs finite diff: max_err={max_fd_err:.2e}")
    assert max_fd_err < 1e-7

    # Check density accuracy at r=6.5A smooth vs PySCF exact on a random PSD density matrix P
    A = rng.normal(size=(len(slots), len(slots))) * 0.05
    P_ang = torch.tensor(A @ A.T, dtype=torch.float64)
    rho_ref = np.sum((chi_ref @ P_ang.numpy()) * chi_ref, axis=-1)
    rho_s, grho_s, tau_s, rhol_s = tbl65.density_features_from_ao(
        P_ang, chi_s.detach(), gchi_s.detach(), torch.tensor(slots), len(els)
    )
    rel_rho = float(np.sqrt(np.mean((rho_s.numpy() - rho_ref) ** 2)) / np.sqrt(np.mean(rho_ref ** 2)))
    print(f"[PASS] smooth-cutoff (6.5A) rho_P vs PySCF exact rel_RMSE={rel_rho:.3e}, sum(rho_l)-rho={float((rhol_s.sum(-1) - rho_s).abs().max()):.2e}")
    assert rel_rho < 1e-2
    assert float((rhol_s.sum(-1) - rho_s).abs().max()) < 1e-12


if __name__ == '__main__':
    test_solid_harmonics_grad()
    test_periodic_gto_vs_pyscf()
