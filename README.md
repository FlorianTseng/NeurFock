# ⚛️ NeurFock

Neural Kohn–Sham flow for periodic crystals: make PBE training data, train a model, and predict density matrices and band structures.

## 🛠 Setup

Requirements: Linux, Python 3.11, and an NVIDIA GPU. The commands below were tested on A100-40GB GPUs.

```bash
git clone https://github.com/FlorianTseng/NeurFock.git
cd NeurFock
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gpu4pyscf-cuda12x==1.8.1
python tests/test_gto_exact.py
python tests/test_equivariance.py
```

Run all commands from the repository root. On non-x86 platforms, build [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) from source instead of using the pip line above.

The default cache is `~/.neurfock/workspace`. To use another directory:

```bash
export NEURFOCK_WORKSPACE=/path/to/cache
```

## 🏋️ Train

Put training structures in one directory. Supported formats include `.cif`, `.vasp`, `.poscar`, `.xyz`, `.extxyz`, and `.traj`. For a quick test, use the bundled `examples/train-set/`.

```bash
# 1. Build the dataset: structures are split into train/validation/test sets.
python -m data.make_dataset --out DATA --src my_structures/

# 2. Make the PBE training labels on a GPU.
python -m data.label --dataset DATA --device cuda

# 3. Write the dataset index and training configuration.
python -m data.finalize DATA

# 4. Train. By default all local GPUs are used; append "1" for one GPU.
bash scripts/train.sh DATA/train-config.json
```

The default schedule is 500,000 steps. Use `python -m data.finalize DATA --steps 10000` for a shorter run and edit `DATA/train-config.json` to change hyperparameters. Training resumes from `last.pt` when the same command is resubmitted.

For one-material models, add `--frames` to step 1 to generate rattled structures:

```bash
python -m data.make_dataset --out DATA --src STRUCTURE_FILE --frames --n 200
```

Checkpoints and logs are written to `DATA/runs/<name>/`; use `best_diff.pt` for prediction.

<details>
<summary>SLURM commands</summary>

Edit the marked account/partition lines in the scripts first.

```bash
mkdir -p logs
sbatch --array=0-7%8 scripts/label.sbatch DATA      # label with up to 8 GPUs
sbatch scripts/train.sbatch DATA/train-config.json # train
```

</details>

## 🔮 Predict

Download a trained model from [Releases](https://github.com/FlorianTseng/NeurFock/releases/tag/weights-v1):

| Weights | Use for | Prediction option |
|:--|:--|:--|
| `neurfock-general.tar.gz` | General crystals | default `--kind generic` |
| `neurfock-cnt8.tar.gz` | (8,0) carbon nanotubes | `--kind cnt` |
| `neurfock-mos2-mono.tar.gz` | MoS₂ monolayers | `--kind mos2` |
| `neurfock-sic.tar.gz` | 3C-SiC | `--kind sic` |

The general model is intended for its 24 training elements; the list is on the release page. For other archives, replace the filename in the `wget` command below.

```bash
wget https://github.com/FlorianTseng/NeurFock/releases/download/weights-v1/neurfock-general.tar.gz
tar xzf neurfock-general.tar.gz

python -m nf_e3.predict --weights neurfock-general/best_diff.pt examples/generic/mp-625996.extxyz
```

Bundled example structures for each `--kind` are under `examples/`. Or predict with your own checkpoint:

```bash
python -m nf_e3.predict --weights DATA/runs/<name>/best_diff.pt my_structure.cif
```

Outputs are saved under `predictions/<structure-id>/`:

- `P_end.npy`: predicted density matrix
- `bands.png`, `bands.npz`: PBE and predicted band structures
- `metrics.json`: errors and timing

Useful options: `--out DIR` changes the output directory, `--no-bands` skips the band calculation, and `--no-dft` skips the PBE reference. Results use the Γ point and closed-shell cells only.

## 📖 Citation

If you use NeurFock, please cite:

```bibtex
@misc{zeng2026navigatingkohnshamenergylandscape,
      title={Navigating the Kohn-Sham Energy Landscape with Neural Fock Flow}, 
      author={Yuxuan Zeng and Xiaodong Cao and Taoyuze Lv and Zhicheng Zhong},
      year={2026},
      eprint={2612.11410},
      archivePrefix={arXiv},
      primaryClass={cond-mat.mtrl-sci},
      url={https://arxiv.org/abs/2612.11410}, 
}
```

The same entry is in [`CITATION.bib`](CITATION.bib). The implementation uses [PySCF](https://github.com/pyscf/pyscf), [gpu4pyscf](https://github.com/pyscf/gpu4pyscf), and [e3nn](https://e3nn.org), and builds on the BOA construction of Klockow *et al.* (ICLR 2026).
