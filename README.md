# ⚛️ NeurFock — neural Kohn–Sham flow

**NeurFock finds the self-consistent electrons of a crystal the way an SCF loop does — step by step — but with a
learned exchange-correlation potential.**

Give it a structure file: starting from a rough guess of the electron density, it relaxes the density matrix in a few
dozen to a few hundred steps and returns the density matrix (`P_end.npy`), the band structure (`bands.npz`,
`bands.png`) and a `metrics.json` with its errors against a PBE calculation of the same structure (density matrix,
Fock matrix, energy per atom, electron density, forces, bands, band gap); forces and energy themselves are not saved.

| | |
|:--|:--|
| 🧠 **Learned** | the exchange-correlation potential *v*<sub>xc</sub>(**r**) of *any* density matrix — converged or not — so the network can drive the loop instead of only judging the final answer |
| ✅ **Hamiltonian** | overlap **S** and core Hamiltonian **H**<sub>core</sub> from analytic integrals (PySCF); Coulomb term **J**[*P*] by a 3D FFT Poisson solve on the real-space grid |
| 🔒 **Guaranteed** | the density matrix keeps the right electron count and stays idempotent at every step (a gradient flow on the Grassmann manifold) |
| 📏 **Level of theory** | PBE · norm-conserving GTH pseudopotentials · DZVP-MOLOPT-SR-GTH basis · Γ point |

The whole cycle is in this repository: 🏗️ make DFT training labels → 🏋️ train → 🔮 predict.

## 🧠 How it works

1. **Input.** A crystal and a density matrix *P*. The first density matrix is the superposition of atomic densities, as
   in a standard SCF calculation.
2. **Network.** Every atom carries learnable functions expanded in its own orbitals. Neighbouring atoms exchange
   information through overlap-integral attention, and the last layer reads out *v*<sub>xc</sub>(**r**) at any point
   of space.
3. **Flow.** *P* follows the Riemannian gradient flow of the Kohn–Sham energy with adaptive step sizes. Each trial
   costs one Fock matrix **F**[*P*] = **H**<sub>core</sub> + **J**[*P*] + **V**<sub>xc</sub>[*P*] (rejected
   backtracking trials cost extra evaluations) and leaves *P* on the
   manifold (idempotent, correct electron number). The flow stops when ‖[**D**, **H**]‖<sub>F</sub> / √*N*<sub>e</sub>
   stays below 10⁻⁵ for three steps, where **D** = **S**<sup>1/2</sup>*P***S**<sup>1/2</sup>/2 and
   **H** = **S**<sup>−1/2</sup>**F**[*P*]**S**<sup>−1/2</sup>. This is ‖[*P*, **F**]‖ / (2√*N*<sub>e</sub>) in an
   orthonormal basis, reported as `final_field` in `metrics.json`.
4. **Training.** For each crystal 512 density matrices are sampled as random rotations around two anchors (the
   occupied orbitals of **H**<sub>core</sub>, and the SCF state when available, whether converged or not); their exact
   PBE *v*<sub>xc</sub> at 5000 probe points is the target. The loss is the squared error of *v*<sub>xc</sub> plus the
   squared error of the *difference* between two states of the same crystal — the quantity the flow relies on.

## 🛠 Installation

```bash
git clone https://github.com/FlorianTseng/NeurFock.git
cd NeurFock
python -m venv .venv && source .venv/bin/activate      # Python 3.11
pip install -r requirements.txt                         # torch, e3nn, pyscf, cupy, ase, matplotlib
pip install gpu4pyscf-cuda12x==1.8.1                    # CUDA build of PySCF (Linux x86-64), the version used here
python tests/test_gto_exact.py                          # installation check (CPU, a few seconds)
```

- A CUDA GPU is needed for labelling, training and prediction (everything below was run on A100-40GB GPUs).
- Other platforms (for example ARM): build [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) from source instead of
  the pip line. Newer versions of the packages than those in `requirements.txt` were not tested.
- Run every command from the repository root.
- A cache of prepared crystals goes to `~/.neurfock/workspace`; set the environment variable `NEURFOCK_WORKSPACE` to
  put it elsewhere.

## 🚀 Quick start

The three commands of the data pipeline, then training and prediction:

```bash
python -m data.make_dataset --out DATA --src my_structures/     # 1. structure files -> dataset directory
python -m data.label --dataset DATA --device cuda               # 2. DFT labels (GPU)
python -m data.finalize DATA                                     # 3. index + ready-to-run training config
bash scripts/train.sh DATA/train-config.json                     # 4. train (all GPUs of this machine)
python -m nf_e3.predict --weights DATA/runs/<name>/best_diff.pt my_structure.cif     # 5. predict
```

`<name>` is the directory name of `DATA`. Details for each step are in the sections below.

### 1️⃣ Predict with the published weights

🧰 Trained weights are **not** part of the git repository. Ready-made weights for the four examples in `examples/`
are published as release archives on the [Releases](https://github.com/FlorianTseng/NeurFock/releases) page:
one **general** model for inorganic crystals built from the 24 elements it was trained on (H, Li, Be, B, C, N, O, F,
Na, Mg, Al, Si, P, S, Cl, K, Ca, Cu, Zn, Ga, Ge, As, Se, Br), and **specialist** models for (8,0) carbon nanotubes,
MoS₂ monolayers and 3C-SiC.

| archive (tag `weights-v1`) | model for | predict with |
|:--|:--|:--|
| `neurfock-general.tar.gz` | inorganic crystals made of those 24 elements | `--kind generic` (the default) |
| `neurfock-cnt8.tar.gz` | (8,0) carbon nanotubes | `--kind cnt` |
| `neurfock-mos2-mono.tar.gz` | MoS₂ monolayers | `--kind mos2` |
| `neurfock-sic.tar.gz` | 3C-SiC | `--kind sic` |

Every archive is at `https://github.com/FlorianTseng/NeurFock/releases/download/weights-v1/<archive>` (checksums in
`SHA256SUMS.txt` on the release page):

```bash
wget https://github.com/FlorianTseng/NeurFock/releases/download/weights-v1/neurfock-general.tar.gz
tar xzf neurfock-general.tar.gz                              # best_diff.pt, best.pt and the training config

python -m nf_e3.predict --weights neurfock-general/best_diff.pt examples/generic/mp-625996.extxyz
```

The nanotube example needs `neurfock-cnt8.tar.gz`, fetched the same way:

```bash
python -m nf_e3.predict --weights neurfock-cnt8/best_diff.pt examples/cnt/cnt8-32atom-rattle.extxyz --kind cnt
```

The PBE reference is computed on the fly, so every run needs a GPU. You should see (the step count and the
last digits vary a little from run to run):

```
structure                |  steps |  converged |     DM MAE |  F_NF meV | F_PBE meV | dE/atom meV |  density % |  force meV/A |  band meV | gap err meV
mp-625996                |     72 |        yes |    1.6e-04 |     2.256 |      0.42 |       0.094 |     0.0476 |        6.208 |     0.375 |      -1.297
```

and a new folder `predictions/mp-625996/` with `metrics.json`, `P_end.npy` (the density matrix), `bands.png` and
`bands.npz`.

**How good is it?** Errors against a PBE calculation of the same structure, same basis (one A100-40GB):

| example | archive · `--kind` | atoms · orbitals | density matrix | Fock matrix | electron density | energy | forces | bands | band gap |
|---|---|:---:|---|---|---|---|---|---|---|---|
| Na₂H₂O₂ ([mp-625996](https://next-gen.materialsproject.org/materials/mp-625996)) | `neurfock-general` · `generic` | 6 · 54 | 1.6·10⁻⁴ | 2.3 meV | 0.05 % | 0.09 meV/atom | 6.2 meV/Å (1.7 %) | 0.4 meV | −1.3 meV |
| 3C-SiC, 8-atom cell | `neurfock-sic` · `sic` | 8 · 104 | 1.7·10⁻⁴ | 3.3 meV | 0.17 % | 0.31 meV/atom | 17.3 meV/Å (9.6 %) | 1.438 meV | −4.533 meV |
| MoS₂ monolayer, 3-atom cell | `neurfock-mos2-mono` · `mos2` | 3 · 52 | 1.3·10⁻⁴ | 3.8 meV | 0.08 % | 0.25 meV/atom | 0.10 meV/Å | 3.299 meV | +7.131 meV |
| (8,0) carbon nanotube, 32 atoms | `neurfock-cnt8` · `cnt` | 32 · 416 | 9.9·10⁻⁵ | 0.97 meV | 0.25 % | 1.13 meV/atom | 41 meV/Å (1.3 %) | 3.0 meV | +5.6 meV |

The force percentage is the error relative to the size of the forces themselves. On our own 178-crystal validation
set of the general model (not included in this release) the median errors are 0.25 meV/atom (energy), 6.6 meV/Å
(forces) and 4.7 meV (bands); the hardest tenth of the crystals lies well above that (> 21 meV/atom, > 70 meV/Å).

### 2️⃣ Pilot: label → train → predict in about 10 minutes

Six two-atom cells are bundled in `examples/train-set/`. This goes through the whole pipeline once; the 80 training
steps only show that everything works (the SiC line ends with `yes` under `converged`, with errors of tens of meV
and a band-gap error of about 0.2 eV), they do not make a useful model.

```bash
python -m data.make_dataset --out pilot --src examples/train-set     # 6 structures: 4 train, 1 validation, 1 test
python -m data.label --dataset pilot --device cuda                   # about 6 minutes
python -m data.finalize pilot --steps 80
bash scripts/train.sh pilot/train-config.json                       # about 3 minutes on one GPU
python -m nf_e3.predict --weights pilot/runs/pilot/best_diff.pt examples/train-set/SiC.extxyz
```

## 🏗 Build your own training data

### Step 1 — structures → dataset directory

```bash
python -m data.make_dataset --out DATA --src DIR_OR_FILE                         # one crystal per file, split 8:1:1
python -m data.make_dataset --out DATA --src STRUCTURE_FILE --frames --n 200    # 200 rattled copies of one crystal, split 6:2:2
```

- Files: `.cif`, `.vasp`, `.poscar`, `.xyz`, `.extxyz`, `.traj`, or names containing `POSCAR` / `CONTCAR`; a directory
  is searched recursively. The file stem becomes the structure id (with `--frames`: `<dataset directory>-<number>`;
  a stem that occurs in several sub-directories gets its parent directory as a prefix, e.g. `MoS2-POSCAR`).
- The split into train / validation / test is drawn once with a fixed seed and written to `DATA/pool.jsonl`.
  Test structures get no labels; they are only used when predicting.
- `--frames` is the way to make a **specialist** model for one material: every atom gets a random displacement of up
  to 0.1 Å per direction, so the network sees the density along a displacement path.
- `DATA/dataset_report.md` lists the usable structures and the reason why each unusable one was rejected.

A structure is usable when it is 3D-periodic, has an even number of (valence) electrons, contains only elements of
the frozen basis and has at most 2500 basis functions:

> Ag Al As Au B Ba Be Bi Br C Ca Cd Cl Co Cr Cs Cu F Fe Ga Ge H He Hf Hg I In Ir K Kr Li Mg Mn Mo N Na Nb Ni O Os
> P Pb Pd Pt Rb Re Rh Ru S Sb Sc Se Si Sn Sr Ta Tc Te Ti Tl V W Xe Y Zn Zr

### Step 2 — DFT labels (GPU)

```bash
python -m data.label --dataset DATA --device cuda                              # one GPU
mkdir -p logs && sbatch --array=0-7%8 scripts/label.sbatch DATA                # cluster: 8 GPUs; edit the EDIT lines first
```

For every train and validation structure one PBE calculation (gpu4pyscf multigrid integration, Γ point, the full
200 Ha mesh) is followed by the sampling of 512 density matrices, and the PBE *v*<sub>xc</sub> of each of them is
evaluated at 5000 probe points:

```
DATA/archive/<id>/cell.json, operators.npz, states.npz    cell and its S / H_core in the frozen basis
DATA/probe_labels/<id>.npz                               v_xc of the 512 states at the probe points (the training target)
DATA/mmap/<id>.P.npy                                     the 512 density matrices (the network input), 2 kB · (number of orbitals)²
DATA/entries/<id>.json                                   record of the labelling (or <id>.error.json when it failed)
```

- It takes about a minute per two-atom cell on an A100 and grows with the cell size.
- Materials that already have an `entries/<id>.json` are skipped, so an interrupted job is simply submitted again.
  `--shard i/n` labels only every *n*-th material, so several GPUs can share one directory.
- A labelling that raises is recorded in `entries/<id>.error.json` and the structure is left out: an ill-conditioned
  overlap matrix, fewer grid points than probe points, the consistency gate on the sampled *v*<sub>xc</sub>, non-finite
  values, saved states whose occupation numbers are off from 2 / 0, or any GPU error.
- An SCF that has not converged after 25 cycles is not a failure: the occupied orbitals of the Fock matrix of its
  last density matrix still serve as the second anchor, the console line reads `SCF not converged`,
  `entries/<id>.json` records `"scf_conv": false` and the structure stays in the training set. If that density matrix
  is unusable, the second anchor is dropped (`"n_anchors": 1`) and the 512 states are sampled around the
  **H**<sub>core</sub> orbitals alone.

### Step 3 — finalize

```bash
python -m data.finalize DATA                      # writes DATA/index.json, DATA/mmap/manifest.json, DATA/train-config.json
```

`train-config.json` is `configs/train-template.json` with the paths of this dataset filled in and the schedule scaled
to the number of training steps (`--steps`, default 500000). At least one train and one validation structure need
labels.

## 🏋️ Train your own weights

```bash
bash scripts/train.sh DATA/train-config.json                 # all GPUs of this machine (1-4) share one run
bash scripts/train.sh DATA/train-config.json 1               # one GPU
mkdir -p logs && sbatch scripts/train.sbatch DATA/train-config.json   # SLURM: edit the EDIT lines first
```

- **Full run or pilot.** A full training has at least 500,000 steps (the default of `finalize`; roughly ten days on one
  A100, about 1–2.5 s per step). Fewer steps is a pilot: `python -m data.finalize DATA --steps 10000` rescales
  warm-up, probing and snapshots to a 10,000-step schedule. The published weights use the shorter schedules recorded
  in their `config.json`: 200,000 steps for the general model and 20,000 for the specialists.
- **What is optimized.** AdamW with a warm-up and cosine learning rate (5·10⁻⁴ down to 10⁻⁵), batches of 48 states
  per step, gradient clipping at 1.0, the network in float32 (3.6 million parameters). All of it is in the config file.
- **What you get** in `DATA/runs/<name>/`: `training.jsonl` (loss curve), `probes.jsonl`, `train.log`, the checkpoints
  `best.pt`, `best_diff.pt` (**used for prediction**: lowest validation error of the *v*<sub>xc</sub> difference between
  two states), `last.pt` and milestone snapshots `step<N>.pt` (about 60 MB each), and the flag file `COMPLETE`.
- **Watch** `train.log`: `TRAIN` lines give the losses of the current step; `PROBE` lines the medians over up to 16
  train and up to 16 validation crystals (4 and 1 in the pilot; `lp` = *v*<sub>xc</sub> error, `diff` = error of the
  difference between two states).
  The validation `diff` picks `best_diff.pt`, the validation `lp` picks `best.pt`.
- **Interrupted?** Submit the same command again; the trainer resumes from `last.pt`.

To make a **specialist** model for one material: `make_dataset --frames` on its structure, label, finalize, train, and
predict with `--kind` `cnt`, `mos2` or `sic` when the material is one of those (this selects the k-path of the band
plot and cheaper FFT grids).

## 🔮 Predict in detail

```bash
python -m nf_e3.predict --weights best_diff.pt STRUCTURE [STRUCTURE ...] [--kind generic|mos2|cnt|sic]
                        [--out DIR] [--device DEVICE] [--no-bands] [--bands] [--no-dft]
```

| option | meaning |
|:--|:--|
| `--kind` | `generic` (default) for crystals; `cnt`, `mos2`, `sic` for the specialist systems. Sets the FFT grid and the k-path of the bands. Use it together with the weights trained for that system. |
| `--out DIR` | output directory, default `predictions/`; one sub-directory per structure |
| `--device` | device for the network and the flow, default `cuda`; the PBE reference needs a CUDA GPU in any case |
| `--no-bands` | skip the band structure — the slowest step for larger cells |
| `--bands` | force the band structure also above 1100 orbitals (needs tens of GB of host memory; off by default there) |
| `--no-dft` | no PBE reference: only run the flow and save the density matrix |

Files per structure and the columns of the printed table:

| | |
|:--|:--|
| `metrics.json` | all numbers below, the flow steps, the timings and the checkpoint step |
| `P_end.npy` | the predicted density matrix in the AO basis of the frozen basis set (float64, trace **S**·*P* = number of electrons) |
| `bands.png`, `bands.npz` | band structure, PBE vs NeurFock |

| column | meaning |
|:--|:--|
| `steps`, `converged` | flow steps; `yes` when the normalized residual stayed below 10⁻⁵ for three steps |
| `DM MAE` | mean absolute difference of the density matrix elements to the self-consistent PBE one |
| `F_NF meV` | Fock matrix built by NeurFock at its fixed point, vs the PBE Fock matrix |
| `F_PBE meV` | the true PBE functional evaluated on NeurFock's density matrix, vs the PBE Fock matrix |
| `dE/atom meV` | absolute difference between the Kohn–Sham energy of NeurFock's density matrix (evaluated with PBE) and the PBE energy, per atom |
| `density %` | normalised mean absolute error of the electron density on the FFT grid |
| `force meV/A` | mean absolute error of the force components |
| `band meV`, `gap err meV` | band structure error after removing one global energy shift; band gap error (unaffected by the shift) |

Bands and forces are computed from the final density matrix without further SCF cycles; the PBE band structure is
treated the same way, so the comparison is like for like.

**Starting from a better density matrix.** The flow always starts from the superposition of atomic densities, which
costs 50–190 steps for the small cells above and 250–500 for the 32-atom nanotube. `rollout_bb_gpu(engine, p0_native, …)`
in `nf_e3/fast_eval.py` accepts any other closed-shell density matrix of the same cell in the AO basis (idempotent,
trace **S**·*P* = *N*<sub>e</sub> — the format of `P_end.npy`), and `nf_e3/predict.py:evaluate` shows the calls needed
to build the engine. The function's default step limit is 3000; the prediction command uses 1000. Starting from the
density matrix of a nearby geometry helps, but less than one might hope: for the six-atom example with every atom
displaced at random by 0.02–0.10 Å, the density matrix of the undisplaced crystal saved about a third of the steps
(42–50 instead of 68–73) at the same accuracy.

## ⚠️ Limits to know

- **Level of theory.** Results are only as good as PBE with norm-conserving pseudopotentials and a double-ζ basis:
  no dispersion correction, no spin, no spin-orbit coupling, neutral closed-shell cells only.
- **Γ point only.** There is no k-point mesh. Give a cell for which the Γ point is adequate — the primitive cell of a
  semiconductor or insulator, or a supercell.
- **66 elements in the basis** (list above) and at most 2500 basis functions per cell. The data pipeline accepts all
  66, but the published general model was trained on only 24 of them (listed under "Predict with the published
  weights"). For the other 42 its element embeddings are still at random initialization and predictions are not
  validated. Magnetic or odd-electron systems are not supported.
- **Small cells are the hardest.** Very small cells (3–8 atoms) show the largest Fock matrix errors (1–4 meV); larger
  cells are usually more accurate.
- **Check `stationary` and `n_excited`.** `n_excited` counts the electrons that sit above the lowest orbitals of the
  final Fock matrix: about 0 for a ground state, 2 when the flow ended in an excited state (the errors of that
  structure are then large). A perfect (8,0) nanotube is a known case.
- **Step counts vary.** The number of flow steps changes from run to run, even on the same GPU (256–512 was seen for
  the nanotube above); the final density matrix differs between runs by about 10⁻⁴ per element at most — the same
  order as its error against PBE.
- **Bands are slow.** The band plot builds the Fock matrix at every k-point on a fine real-space grid — orbitals and
  their gradients at each k-point are the expensive part; the network's *v*<sub>xc</sub>(**r**) is evaluated once.
  It takes about 20 s for 54 orbitals and 2 min for 416 on an A100. Use `--no-bands` when you only need the density.
- **Speed.** For the small cells above GPU-PBE needs a few seconds and NeurFock is not faster. It is made for large
  cells, where one flow step is much cheaper than an SCF cycle. The timings of the flow and of PBE are in every
  `metrics.json`, so measure it on your own system.

## ❓ Troubleshooting

| symptom | what to do |
|:--|:--|
| `No module named 'gpu4pyscf'` | install the CUDA build of PySCF (see Installation) |
| `unexpected keyword argument` when building the network | the `model` section of the config has a key the network does not know; compare with `configs/train-template.json` |
| `pool.jsonl already exists: this dataset was built` | `make_dataset` does not overwrite an existing dataset; use a new `--out` directory |
| `left out <id>: ...` when finalizing | the structure has no complete labels; the reason is in the printed line — `labels not made yet` (run `data.label`), the error stored in `entries/<id>.error.json`, or `label files incomplete: missing ...` |
| `Need at least 1 train and 1 validation material` | label more structures, or fewer than 3 usable ones were given (then all are train) |
| `NO` in the `converged` column | the flow did not reach the normalized residual 10⁻⁵ in 1000 steps; the density matrix is still saved, the errors are usually larger |
| `Too many orbitals` in `dataset_report.md` | reduce the cell; the limit is 2500 basis functions |

## 🧪 Tests

```bash
python tests/test_equivariance.py     # rotations, inversion, lattice shifts, supercells, gradients of the network (float64)
python tests/test_gto_exact.py        # orbital evaluator of the network vs PySCF
```

Both run on the CPU and take seconds.

## 🗂 Repository layout

```
data/       make_dataset.py · label.py · finalize.py · structures.py · cell.py     the training-data pipeline
model/      basis.py · material.py · geometry.py · physics.py · neurfock_io.py · data.py (dataset reader)
            paths.py (NEURFOCK_WORKSPACE) · configs/element_parameters.json (the 66-element basis table)
            configs/reference_pbe.json (the reference settings and basis fingerprint)
nf_e3/      ao_integral.py · density_encoder.py · basis_gto.py · model.py · graph.py · field_head.py · equivariant.py
            train_ddp.py (trainer) · fast_eval.py (GPU engine + flow) · predict.py (prediction)
configs/    train-template.json
scripts/    train.sh · train.sbatch · label.sbatch
examples/   train-set/ (pilot) · generic/ · sic/ · mos2/ · cnt/
tests/      test_equivariance.py · test_gto_exact.py
requirements.txt · CITATION.bib
```

## 🙏 Acknowledgements

The network architecture builds on the BOA construction of Klockow *et al.* (ICLR 2026). DFT integrals and the PBE
reference come from [PySCF](https://github.com/pyscf/pyscf) and [gpu4pyscf](https://github.com/pyscf/gpu4pyscf);
equivariant layers use [e3nn](https://e3nn.org). The example structure mp-625996 is from the
[Materials Project](https://materialsproject.org) (Jain *et al.*, APL Mater. **1**, 011002 (2013)).

## 📖 Citation

If you use NeurFock, please cite:

```bibtex
@misc{zeng2026navigatingkohnshamenergylandscape, title={Navigating the Kohn-Sham Energy Landscape with Neural Fock Flow}, author={Yuxuan Zeng and Xiaodong Cao and Taoyuze Lv and Zhicheng Zhong}, year={2026}, eprint={2612.11410}, archivePrefix={arXiv}, primaryClass={cond-mat.mtrl-sci}, url={https://arxiv.org/abs/2612.11410}, }
```

The same entry is in [`CITATION.bib`](CITATION.bib).
