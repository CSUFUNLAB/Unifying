# Unifying MADDPG Framework for Wireless Federated Learning

Official reproducible implementation of the POMDP-based MADDPG resource allocation and client selection framework for Wireless Federated Learning, including all four datasets (**MNIST IID**, **MNIST Non-IID**, **CIFAR-10**, **TMD**), all four baselines (**Ideal**, **Rand**, **Orth**, **PDG**), offline data verification, CSV logging, and Figure 4–11 tolerance checks.

---

## 1. Environment & Dependency Pinning

The paper experiments use **Python 3.8** and **PyTorch 2.1.2** (CUDA 11.8 / cuDNN 8.7.0, NVIDIA Driver >= 520.61.05; tested on RTX 2080 Super / RTX 3090).

> **PyTorch Version Compatibility Note:** PyTorch is pinned to `2.1.2` (`torchvision==0.16.2`) to match the paper exactly and guarantee wheel compatibility with `python==3.8.18` and `torch-geometric==2.4.0`. Do not upgrade to PyTorch 2.2+ on Python 3.8.

### Option A: Conda (Recommended)
```bash
conda env create -f environment.yml
conda activate unifying-fl
```

### Option B: Pip
```bash
conda create -n unifying-fl python=3.8.18 -y
conda activate unifying-fl
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## 2. Offline Data Preparation & Verification

See [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md) for dataset sources, licenses, `.mat` schemas, TMD raw-to-pickle preprocessing, and Dirichlet Non-IID parameters (`alpha=1.0`, `seed=123`, `least_samples=10`).

### One-Time Online Preparation
```bash
python scripts/prepare_data.py --generate_mat --download_vision --generate_splits --write_checksums
```

### TMD Raw CSV to Pickle Preprocessing
```bash
python scripts/prepare_data.py --tmd_raw_csv /path/to/dataset_5secondWindow.csv --write_checksums
```

### Offline Integrity Verification (No Network Required)
```bash
python scripts/prepare_data.py --offline --verify_checksums
```

---

## 3. Verbatim Training Commands

All training runs save best checkpoints (minimizing `err_rate` for MNIST / MNIST Non-IID; maximizing `acc` for CIFAR-10 / TMD) and export fixed-schema CSVs to `results/raw/`.

### 3.1 Four Datasets ($N = 40$)
```bash
# MNIST (IID, err_rate minimized)
python main.py --n_index 40 --num_episodes 150 --max_steps 100 --curr_fl_task mnist --state_dim 6 --seed 42 --offline --tensorboard

# MNIST Non-IID (Dirichlet alpha=1.0, err_rate minimized)
python main.py --n_index 40 --num_episodes 150 --max_steps 100 --curr_fl_task mnist --is_noniid --dirichlet_alpha 1.0 --state_dim 6 --seed 42 --offline --tensorboard

# CIFAR-10 (acc maximized)
python main.py --n_index 40 --num_episodes 150 --max_steps 100 --curr_fl_task cifar10 --state_dim 6 --seed 42 --offline --tensorboard

# TMD (acc maximized)
python main.py --n_index 40 --num_episodes 150 --max_steps 150 --curr_fl_task tmd --state_dim 6 --seed 42 --offline --tensorboard
```

### 3.2 Scalability Across Client Counts ($N \in \{10, 20, 30, 40, 50, 60\}$, Fig. 11)
```bash
for N in 10 20 30 40 50 60; do
  python main.py --n_index $N --num_episodes 150 --max_steps 100 --curr_fl_task mnist --state_dim 6 --seed 42 --offline
done
```

---

## 4. Verbatim Evaluation & Baseline Commands (`evaluate.py`)

`evaluate.py` is the standalone evaluation entry covering **Unifying (MADDPG)** and all four paper baselines (**Ideal**, **Rand**, **Orth**, **PDG**) across multiple seeds.

### 4.1 Figures 4–10 (All 4 Datasets, $N = 40$, 3 Seeds, All 5 Methods)
```bash
# Fig. 4 & Fig. 8-10: MNIST IID
python evaluate.py --methods unifying ideal rand orth pdg --datasets mnist --num_clients 40 --seeds 42 43 44 --max_steps 100 --offline

# Fig. 5 & Fig. 8-10: MNIST Non-IID (Dirichlet alpha=1.0)
python evaluate.py --methods unifying ideal rand orth pdg --datasets mnist_noniid --num_clients 40 --seeds 42 43 44 --max_steps 100 --dirichlet_alpha 1.0 --offline

# Fig. 6 & Fig. 8-10: CIFAR-10
python evaluate.py --methods unifying ideal rand orth pdg --datasets cifar10 --num_clients 40 --seeds 42 43 44 --max_steps 100 --offline

# Fig. 7 & Fig. 8-10: TMD
python evaluate.py --methods unifying ideal rand orth pdg --datasets tmd --num_clients 40 --seeds 42 43 44 --max_steps 150 --offline
```

### 4.2 Figure 11 (Scalability Across Client Counts $N \in \{10, 20, 30, 40, 50, 60\}$)
```bash
python evaluate.py --methods unifying ideal rand orth pdg --datasets mnist --num_clients 10 20 30 40 50 60 --seeds 42 43 44 --max_steps 100 --offline
```

---

## 5. CSV Outputs, Schemas, and Paper Figure Verification

### Output Paths
- `results/raw/{method}_{dataset}_N{N}_seed{seed}_train_rounds.csv` — per-round training trace
- `results/raw/{method}_{dataset}_N{N}_seed{seed}_train_episodes.csv` — per-episode training summary
- `results/raw/{method}_{dataset}_N{N}_seed{seed}_eval.csv` — per-round evaluation trace (Figs. 4–7, 11)
- `results/raw/{method}_{dataset}_N{N}_seed{seed}_clients.csv` — per-client bandwidth, power, selection count, energy (Figs. 8–10)
- `results/summary/summary_metrics.csv` — seed-aggregated `mean`, `std`, and `var` per `(method, dataset, num_clients)`
- `results/summary/figure_verification.csv` — automated tolerance check mapping each result to Paper Figures 4–11

### Aggregation Rules
- For each `(method, dataset, num_clients)` group across seeds `s in --seeds`:
  - `best_metric`: `max` over rounds for `acc` (CIFAR-10, TMD); `min` over rounds for `err_rate` (MNIST, MNIST Non-IID).
  - `best_mean`, `best_std`, `best_var`: population mean, standard deviation, and variance (`ddof=0`) of `best_metric` across seeds.
  - `final_mean`, `final_std`, `final_var`: population mean, std, and variance of the final round metric across seeds.

---

## 6. Unit Tests

Verify wireless Shannon delay/energy formulas, 6D POMDP state, Eq. (39) reward components ($R_1\text{–}R_7$ + SLA terms), centralized MADDPG Critic, weighted FedAvg aggregation, metric directions, and baseline policies:
```bash
pytest -v tests/test_core_formulas.py
```
