# Dataset Manifest, Licenses, Preprocessing, and Offline Verification

This document specifies all datasets, licenses, preprocessing pipelines, Non-IID split parameters, and SHA-256 verification steps required for fully offline, reproducible experiments.

## 1. Datasets and Licenses

| Dataset | Local Path | Source | License | Metric & Direction |
| :--- | :--- | :--- | :--- | :--- |
| **MNIST** | `data/MNIST/` | Yann LeCun et al. (`torchvision.datasets.MNIST`) | CC BY-SA 3.0 | `err_rate` (minimize) |
| **MNIST Non-IID** | `data/MNIST/` + `data/manifests/` | Dirichlet partition ($\alpha = 1.0$, `seed = 123`, `least_samples = 10`) | CC BY-SA 3.0 | `err_rate` (minimize) |
| **CIFAR-10** | `data/cifar-10-batches-py/` | Alex Krizhevsky (`torchvision.datasets.CIFAR10`) | MIT License | `acc` (maximize) |
| **TMD** | `data/TMD/tmd_dict.pickle` | Bologna Transportation Mode Detection Dataset (Carpineti et al., PerCom 2018) | CC BY 4.0 | `acc` (maximize) |
| **Wireless Channel Data** | `data/original_data/original_data_1000_<N>_uniform.mat` | Synthetic Rayleigh-fading wireless FL channel traces ($N \in \{10, 20, 30, 40, 50, 60, 70, 80\}$) | MIT (this repo) | N/A |

## 2. Wireless Channel `.mat` Schema

Each `data/original_data/original_data_1000_<N>_uniform.mat` file stores 1,000 time slots for $N$ clients:
- `G`: `(1000, N)` uplink channel gain $g_n^t$
- `H`: `(1000, N)` independent downlink channel gain $h_n^t$
- `All_clients_dataset_info`: `(1000, N)` local dataset bit sizes $D_n$
- `All_clients_bandwidth_info`: `(1000, N)` reference bandwidths
- `All_clients_transmission_power_info`: `(1000, N)` reference client transmission powers
- `f`: `(1, N)` client CPU frequencies (Hz)
- `unit_cost`: `(1000, N)` unit resource costs
- `energy_harvesting`: `(1000, N)` harvested energy traces

To generate or augment `.mat` files with independent `H`:
```bash
python scripts/prepare_data.py --generate_mat --write_checksums
```

## 3. TMD Raw CSV to Pickle Preprocessing

To reproduce `data/TMD/tmd_dict.pickle` from the raw Bologna TMD 5-second-window CSV:
```bash
python scripts/prepare_data.py --tmd_raw_csv /path/to/dataset_5secondWindow.csv --write_checksums
```
Preprocessing steps:
1. Select the 13 numeric sensor features and 5-class transport mode target (`Still=0, Walking=1, Car=2, Bus=3, Train=4`).
2. Median-impute any missing numeric values.
3. Stratified 80/20 train/test split with `random_state=42`.
4. Fit `StandardScaler` exclusively on `train_x` and transform both `train_x` and `test_x`.

## 4. Fixed Client Splits & Non-IID Parameters

- **MNIST IID**: `datanumber = (RandomState(42).randint(100, 1000, N) / 5).astype(int)`, contiguous non-overlapping slices.
- **MNIST Non-IID**: Dirichlet label distribution (`niid_type="dir"`, `dirichlet_alpha=1.0`, `least_samples=10`, `seed=123`).
- **CIFAR-10**: `datanumber = (RandomState(42).randint(100, 4000, N) / 5).astype(int)`.
- **TMD**: Stratified IID split across $N$ clients with `random_state=42 + i`.

To export fixed JSON client split manifests into `data/manifests/`:
```bash
python scripts/prepare_data.py --generate_splits --dirichlet_alpha 1.0 --offline
```

## 5. Offline Availability & SHA-256 Verification

1. Pre-download MNIST and CIFAR-10 once on an online machine:
   ```bash
   python scripts/prepare_data.py --download_vision --write_checksums
   ```
2. On an offline machine, verify integrity and run training/evaluation with `--offline`:
   ```bash
   python scripts/prepare_data.py --offline --verify_checksums
   ```
