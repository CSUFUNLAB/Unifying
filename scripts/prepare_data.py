"""
Offline Data Preparation, Preprocessing, Split Manifest Generation, and Checksum Verification.

Covers all datasets required by the paper:
  1. Wireless channel & client metadata: data/original_data/original_data_1000_<N>_uniform.mat
     (includes independent uplink channel gain G and downlink channel gain H)
  2. TMD (Transportation Mode Detection): raw CSV -> standardized train/test pickle
     (data/TMD/tmd_dict.pickle)
  3. MNIST & CIFAR-10: local download or offline presence verification
  4. Fixed client partition manifests (IID and Dirichlet Non-IID alpha=1.0, seed=123)
  5. SHA-256 checksum generation & verification (data/checksums.sha256)
"""

import argparse
import hashlib
import json
import os
import pickle

import numpy as np


TMD_LABEL_MAP = {
    "Still": 0,
    "Walking": 1,
    "Car": 2,
    "Bus": 3,
    "Train": 4,
}


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def generate_channel_mat_files(
    data_dir="data",
    client_counts=(10, 20, 30, 40, 50, 60, 70, 80),
    num_slots=1000,
    seed=42,
    overwrite=False,
):
    """
    Generate or augment original_data_1000_<N>_uniform.mat with both uplink gain G
    and independent downlink gain H, plus client dataset size, bandwidth, power, CPU freq.
    """
    import scipy.io as scio

    out_dir = os.path.join(data_dir, "original_data")
    os.makedirs(out_dir, exist_ok=True)
    generated_paths = []

    for n_clients in client_counts:
        mat_path = os.path.join(out_dir, f"original_data_{num_slots}_{n_clients}_uniform.mat")
        rng = np.random.RandomState(seed + n_clients)

        if os.path.exists(mat_path) and not overwrite:
            existing = scio.loadmat(mat_path)
            if "H" not in existing and "h" not in existing:
                g_arr = np.array(existing["G"], dtype=np.float64)
                scale = float(np.maximum(np.mean(g_arr), 1e-12))
                rng_h = np.random.RandomState(seed + 1001)
                existing["H"] = rng_h.exponential(scale=scale, size=g_arr.shape).astype(np.float64)
                clean_dict = {k: v for k, v in existing.items() if not k.startswith("__")}
                scio.savemat(mat_path, clean_dict)
                print(f"[Augmented with H] {mat_path}")
            else:
                print(f"[Exists] {mat_path}")
            generated_paths.append(mat_path)
            continue

        # Distances uniformly distributed in [50, 500] m; path loss + Rayleigh fading
        distances = rng.uniform(50.0, 500.0, size=(1, n_clients))
        path_loss = (distances ** -3.0) * 1e-3
        g_up = path_loss * rng.exponential(scale=1.0, size=(num_slots, n_clients))
        h_down = path_loss * rng.exponential(scale=1.0, size=(num_slots, n_clients))

        mat_dict = {
            "All_clients_dataset_info": rng.uniform(1e5, 5e5, size=(num_slots, n_clients)),
            "All_clients_bandwidth_info": rng.uniform(1.0e3, 5.0e4, size=(num_slots, n_clients)),
            "All_clients_transmission_power_info": rng.uniform(1.0e-3, 1.5, size=(num_slots, n_clients)),
            "G": g_up,
            "H": h_down,
            "f": rng.uniform(1.0e9, 2.0e9, size=(1, n_clients)),
            "unit_cost": rng.uniform(0.1, 1.0, size=(num_slots, n_clients)),
            "energy_harvesting": rng.uniform(0.0, 1.0, size=(num_slots, n_clients)),
        }
        scio.savemat(mat_path, mat_dict)
        print(f"[Generated] {mat_path}")
        generated_paths.append(mat_path)

    return generated_paths


def preprocess_tmd_raw_to_pickle(
    raw_csv_path,
    output_pickle_path="data/TMD/tmd_dict.pickle",
    test_size=0.2,
    seed=42,
):
    """
    Preprocess raw Bologna Transportation Mode Detection (TMD) CSV into tmd_dict.pickle.

    Expected raw CSV format:
      - 13 numeric sensor feature columns (accelerometer, gyroscope, linear acceleration,
        sound, speed statistics over 5s windows)
      - 1 label column ('target' or last column) with 5 classes:
        Still (0), Walking (1), Car (2), Bus (3), Train (4)

    Steps:
      1. Drop rows with missing target; median-impute missing numeric features.
      2. Stratified 80/20 train/test split with fixed random_state=42.
      3. Fit StandardScaler strictly on train_x, transform train_x and test_x.
      4. Save pickle dict with keys: train_x, train_y, test_x, test_y, feature_names, label_map.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"Raw TMD CSV not found: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    target_col = "target" if "target" in df.columns else df.columns[-1]
    df = df.dropna(subset=[target_col]).copy()

    y_raw = df[target_col]
    if y_raw.dtype == object:
        y = y_raw.map(TMD_LABEL_MAP)
        if y.isna().any():
            unknown = y_raw[y.isna()].unique().tolist()
            raise ValueError(f"Unknown TMD labels: {unknown}")
        y = y.astype(np.int64).to_numpy()
    else:
        y = y_raw.astype(np.int64).to_numpy()

    feature_cols = [c for c in df.columns if c != target_col]
    if len(feature_cols) > 13:
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = numeric_cols[:13]
    if len(feature_cols) != 13:
        raise ValueError(f"Expected 13 numeric TMD feature columns, found {len(feature_cols)}.")

    x_df = df[feature_cols].copy()
    x_df = x_df.fillna(x_df.median(numeric_only=True))
    x = x_df.to_numpy(dtype=np.float32)

    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x).astype(np.float32)
    test_x = scaler.transform(test_x).astype(np.float32)

    os.makedirs(os.path.dirname(output_pickle_path), exist_ok=True)
    payload = {
        "train_x": train_x,
        "train_y": train_y,
        "test_x": test_x,
        "test_y": test_y,
        "feature_names": feature_cols,
        "label_map": TMD_LABEL_MAP,
        "seed": seed,
    }
    with open(output_pickle_path, "wb") as f:
        pickle.dump(payload, f)
    print(
        f"[Preprocessed TMD] {output_pickle_path} "
        f"(train={train_x.shape}, test={test_x.shape})"
    )
    return output_pickle_path


def prepare_vision_datasets(data_dir="data", offline=False):
    """Download or verify local offline availability of MNIST and CIFAR-10."""
    from fl_model.utils import load_cifar10, load_mnist

    download = not offline
    mnist_train, mnist_test = load_mnist(data_dir, download=download)
    print(f"[MNIST ready] train={len(mnist_train)}, test={len(mnist_test)}")
    cifar_train, cifar_test = load_cifar10(data_dir, download=download)
    print(f"[CIFAR-10 ready] train={len(cifar_train)}, test={len(cifar_test)}")


def generate_split_manifests(
    data_dir="data",
    client_counts=(10, 20, 30, 40, 50, 60),
    dirichlet_alpha=1.0,
    seed=123,
    offline=True,
):
    """
    Generate fixed JSON partition manifests recording exact client indices and Dirichlet
    parameters for reproducible IID and Non-IID experiments.
    """
    from fl_model.utils import load_mnist

    manifest_dir = os.path.join(data_dir, "manifests")
    os.makedirs(manifest_dir, exist_ok=True)
    mnist_train, _ = load_mnist(data_dir, download=not offline)
    labels = np.asarray(mnist_train.targets)

    written = []
    for n_clients in client_counts:
        dnums = (np.random.RandomState(42).randint(100, 1000, n_clients) / 5).astype(int)

        # IID contiguous split manifest
        iid_indices = [
            list(range(int(sum(dnums[:u])), int(sum(dnums[: u + 1]))))
            for u in range(n_clients)
        ]
        iid_path = os.path.join(manifest_dir, f"splits_mnist_iid_N{n_clients}_seed42.json")
        with open(iid_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": "mnist",
                    "partition": "iid",
                    "num_clients": n_clients,
                    "seed": 42,
                    "datanumber": dnums.tolist(),
                    "client_indices": iid_indices,
                },
                f,
                indent=2,
            )
        written.append(iid_path)

        # Non-IID Dirichlet split manifest
        num_classes = 10
        least_samples = 10
        n_total = len(labels)
        min_size = 0
        cnt = 0
        while min_size < least_samples:
            idx_batch = [[] for _ in range(n_clients)]
            for k in range(num_classes):
                idx_k = np.where(labels == k)[0]
                rng_k = np.random.RandomState(seed + cnt)
                rng_k.shuffle(idx_k)
                proportions = np.random.RandomState(seed + cnt).dirichlet(
                    np.repeat(dirichlet_alpha, n_clients)
                )
                cnt += 1
                proportions = np.array(
                    [p * (len(idx_j) < n_total / n_clients) for p, idx_j in zip(proportions, idx_batch)]
                )
                proportions = proportions / proportions.sum()
                splits = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [
                    idx_j + chunk.tolist()
                    for idx_j, chunk in zip(idx_batch, np.split(idx_k, splits))
                ]
                min_size = min(len(idx_j) for idx_j in idx_batch)

        noniid_indices = [
            np.random.RandomState(seed + j).permutation(idx_batch[j])[: dnums[j]].tolist()
            for j in range(n_clients)
        ]
        noniid_path = os.path.join(
            manifest_dir, f"splits_mnist_noniid_alpha{dirichlet_alpha}_N{n_clients}_seed{seed}.json"
        )
        with open(noniid_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": "mnist_noniid",
                    "partition": "dirichlet",
                    "dirichlet_alpha": dirichlet_alpha,
                    "least_samples": least_samples,
                    "num_clients": n_clients,
                    "seed": seed,
                    "datanumber": [len(x) for x in noniid_indices],
                    "client_indices": noniid_indices,
                },
                f,
                indent=2,
            )
        written.append(noniid_path)
    return written


def write_checksums(data_dir="data", checksum_file="data/checksums.sha256"):
    """Compute SHA-256 checksums for all required .mat and TMD pickle artifacts."""
    targets = []
    orig_dir = os.path.join(data_dir, "original_data")
    if os.path.isdir(orig_dir):
        for fname in sorted(os.listdir(orig_dir)):
            if fname.endswith(".mat"):
                targets.append(os.path.join(orig_dir, fname))
    tmd_pkl = os.path.join(data_dir, "TMD", "tmd_dict.pickle")
    if os.path.exists(tmd_pkl):
        targets.append(tmd_pkl)
    cifar_tar = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if os.path.exists(cifar_tar):
        targets.append(cifar_tar)

    lines = []
    for path in targets:
        rel = os.path.relpath(path, start=os.path.dirname(checksum_file) or ".").replace("\\", "/")
        lines.append(f"{sha256_file(path)}  {rel}")

    os.makedirs(os.path.dirname(checksum_file) or ".", exist_ok=True)
    with open(checksum_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"[Checksums written] {checksum_file} ({len(lines)} files)")
    return checksum_file


def verify_checksums(checksum_file="data/checksums.sha256"):
    """Verify all files listed in checksums.sha256."""
    if not os.path.exists(checksum_file):
        raise FileNotFoundError(f"Checksum file not found: {checksum_file}")
    base_dir = os.path.dirname(checksum_file) or "."
    all_ok = True
    with open(checksum_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, rel = line.split(None, 1)
            full_path = os.path.join(base_dir, rel)
            if not os.path.exists(full_path):
                print(f"[MISSING]  {rel}")
                all_ok = False
                continue
            actual = sha256_file(full_path)
            if actual != expected:
                print(f"[MISMATCH] {rel} (expected {expected[:12]}..., got {actual[:12]}...)")
                all_ok = False
            else:
                print(f"[OK]       {rel}")
    if not all_ok:
        raise RuntimeError("Dataset checksum verification failed.")
    print("All dataset checksums verified successfully.")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare and verify offline datasets for Unifying FL.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--generate_mat", action="store_true", help="Generate/augment .mat channel files with G and H")
    parser.add_argument("--overwrite_mat", action="store_true", help="Overwrite existing .mat files")
    parser.add_argument("--tmd_raw_csv", type=str, default=None, help="Path to raw TMD CSV to preprocess into pickle")
    parser.add_argument("--download_vision", action="store_true", help="Download MNIST and CIFAR-10 locally")
    parser.add_argument("--generate_splits", action="store_true", help="Generate fixed JSON split manifests")
    parser.add_argument("--dirichlet_alpha", type=float, default=1.0)
    parser.add_argument("--write_checksums", action="store_true", help="Write data/checksums.sha256")
    parser.add_argument("--verify_checksums", action="store_true", help="Verify data/checksums.sha256")
    parser.add_argument("--offline", action="store_true", help="Verify local datasets without network download")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.generate_mat:
        generate_channel_mat_files(data_dir=args.data_dir, overwrite=args.overwrite_mat)
    if args.tmd_raw_csv:
        preprocess_tmd_raw_to_pickle(
            raw_csv_path=args.tmd_raw_csv,
            output_pickle_path=os.path.join(args.data_dir, "TMD", "tmd_dict.pickle"),
        )
    if args.download_vision or args.offline:
        prepare_vision_datasets(data_dir=args.data_dir, offline=args.offline)
    if args.generate_splits:
        generate_split_manifests(
            data_dir=args.data_dir,
            dirichlet_alpha=args.dirichlet_alpha,
            offline=args.offline,
        )
    if args.write_checksums:
        write_checksums(
            data_dir=args.data_dir,
            checksum_file=os.path.join(args.data_dir, "checksums.sha256"),
        )
    if args.verify_checksums:
        verify_checksums(checksum_file=os.path.join(args.data_dir, "checksums.sha256"))


if __name__ == "__main__":
    main()
