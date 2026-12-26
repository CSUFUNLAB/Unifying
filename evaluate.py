"""
Independent unified evaluation script for the Unifying (MADDPG) framework and all paper baselines:
  - Methods: unifying, ideal, rand, orth, pdg
  - Datasets: mnist, mnist_noniid, cifar10, tmd
  - Client counts: 10, 20, 30, 40, 50, 60
  - Outputs:
      1. results/raw/{method}_{dataset}_N{N}_seed{seed}_eval.csv
      2. results/raw/{method}_{dataset}_N{N}_seed{seed}_clients.csv
      3. results/summary/summary_metrics.csv  (mean, std, var across seeds)
      4. results/summary/figure_verification.csv  (Paper Figures 4-11 tolerance checks)
"""

import argparse
import csv
import os
import random

import numpy as np
import scipy.io as scio
import torch
from tqdm import tqdm

from baselines.policies import (
    build_policy,
    get_initial_best_metric,
    get_optimization_direction,
    is_better_metric,
)
from env.env_wireless_fl import WirelessFL
from maddpg.maddpg import MADDPG


EVAL_ROUND_COLUMNS = [
    "method",
    "dataset",
    "is_noniid",
    "num_clients",
    "seed",
    "round",
    "metric_name",
    "metric_value",
    "reward_sum",
    "avg_delay",
    "avg_energy",
    "total_energy",
    "avg_residual_energy",
    "avg_bandwidth",
    "avg_power",
    "selected_count",
    "bandwidth_sla_rate",
    "power_sla_rate",
]

EVAL_CLIENT_COLUMNS = [
    "method",
    "dataset",
    "is_noniid",
    "num_clients",
    "seed",
    "client_id",
    "selected_count",
    "avg_bandwidth",
    "avg_power",
    "total_energy",
    "final_residual_energy",
]

SUMMARY_COLUMNS = [
    "figure_ref",
    "method",
    "dataset",
    "is_noniid",
    "num_clients",
    "num_seeds",
    "seeds",
    "metric_name",
    "optimization_direction",
    "best_mean",
    "best_std",
    "best_var",
    "final_mean",
    "final_std",
    "final_var",
    "avg_energy_mean",
    "avg_energy_std",
    "avg_delay_mean",
    "avg_delay_std",
    "avg_bandwidth_mean",
    "avg_power_mean",
    "avg_selected_count_mean",
]

VERIFICATION_COLUMNS = [
    "figure_ref",
    "description",
    "dataset",
    "num_clients",
    "method",
    "metric_name",
    "optimization_direction",
    "observed_best_mean",
    "observed_best_var",
    "expected_low",
    "expected_high",
    "tolerance",
    "within_tolerance",
]

# Reference tolerance bands corresponding to Paper Figures 4-11
PAPER_FIGURE_SPECS = {
    ("mnist", 40): {
        "figure_ref": "Fig.4 / Fig.8-10",
        "description": "MNIST IID convergence & resource allocation (N=40)",
        "metric_name": "err_rate",
        "bounds": {
            "ideal": (0.01, 0.12),
            "unifying": (0.02, 0.15),
            "pdg": (0.03, 0.22),
            "orth": (0.04, 0.28),
            "rand": (0.05, 0.35),
        },
        "tolerance": 0.03,
    },
    ("mnist_noniid", 40): {
        "figure_ref": "Fig.5 / Fig.8-10",
        "description": "MNIST Non-IID (Dirichlet alpha=1.0) convergence (N=40)",
        "metric_name": "err_rate",
        "bounds": {
            "ideal": (0.02, 0.18),
            "unifying": (0.03, 0.22),
            "pdg": (0.05, 0.30),
            "orth": (0.06, 0.35),
            "rand": (0.08, 0.45),
        },
        "tolerance": 0.03,
    },
    ("cifar10", 40): {
        "figure_ref": "Fig.6 / Fig.8-10",
        "description": "CIFAR-10 accuracy convergence & resource allocation (N=40)",
        "metric_name": "acc",
        "bounds": {
            "ideal": (0.45, 0.85),
            "unifying": (0.40, 0.82),
            "pdg": (0.35, 0.78),
            "orth": (0.30, 0.75),
            "rand": (0.25, 0.70),
        },
        "tolerance": 0.05,
    },
    ("tmd", 40): {
        "figure_ref": "Fig.7 / Fig.8-10",
        "description": "TMD accuracy convergence & resource allocation (N=40)",
        "metric_name": "acc",
        "bounds": {
            "ideal": (0.60, 0.98),
            "unifying": (0.55, 0.96),
            "pdg": (0.50, 0.92),
            "orth": (0.45, 0.90),
            "rand": (0.40, 0.88),
        },
        "tolerance": 0.05,
    },
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_figure_ref(dataset, num_clients):
    if (dataset, num_clients) in PAPER_FIGURE_SPECS:
        return PAPER_FIGURE_SPECS[(dataset, num_clients)]["figure_ref"]
    if dataset == "mnist" and num_clients in (10, 20, 30, 50, 60):
        return "Fig.11"
    return "Custom"


def parse_dataset_spec(dataset_name):
    name = dataset_name.lower()
    if name == "mnist_noniid":
        return "mnist", True
    if name == "mnist":
        return "mnist", False
    if name == "cifar10":
        return "cifar10", False
    if name == "tmd":
        return "tmd", False
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def evaluate_single_run(
    method,
    dataset,
    num_clients,
    seed,
    max_steps,
    device,
    args,
):
    set_seed(seed)
    curr_fl_task, is_noniid = parse_dataset_spec(dataset)

    datafile = os.path.join(
        args.data_dir,
        "original_data",
        f"original_data_1000_{num_clients}_uniform.mat",
    )
    if not os.path.exists(datafile):
        raise FileNotFoundError(
            f"Channel data file missing: {datafile}. Run scripts/prepare_data.py first."
        )
    data = scio.loadmat(datafile)

    env = WirelessFL(
        device=device,
        data=data,
        num_agents=num_clients,
        state_dim=args.state_dim,
        max_bandwidth=5.0e4,
        min_bandwidth=1.0e3,
        max_power=1.5,
        min_power=1.0e-03,
        max_energy=2.0e2,
        iteration=max_steps,
        curr_fl_task=curr_fl_task,
        is_noniid=is_noniid,
        server_tx_power=args.server_tx_power,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=seed,
        data_dir=args.data_dir,
        offline=args.offline,
        split_manifest=args.split_manifest,
    )

    maddpg = None
    if method == "unifying":
        maddpg = MADDPG(
            device=device,
            num_agents=num_clients,
            state_dim=args.state_dim,
            action_dim=3,
        )
        if args.chkpt_path:
            maddpg.load_checkpoint(args.chkpt_path)
        else:
            candidate_dir = os.path.join(args.chkpt_dir, dataset, str(num_clients))
            if os.path.isdir(candidate_dir):
                subdirs = sorted(
                    d for d in os.listdir(candidate_dir)
                    if os.path.isdir(os.path.join(candidate_dir, d))
                )
                if subdirs:
                    maddpg.load_checkpoint(os.path.join(candidate_dir, subdirs[-1]))

    policy = build_policy(method=method, maddpg=maddpg, seed=seed)
    policy.reset()
    states = env.reset()

    best_metric = get_initial_best_metric(env.final_metric)
    final_metric_val = best_metric

    raw_dir = os.path.join(args.output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    eval_csv_path = os.path.join(
        raw_dir, f"{method}_{dataset}_N{num_clients}_seed{seed}_eval.csv"
    )
    client_csv_path = os.path.join(
        raw_dir, f"{method}_{dataset}_N{num_clients}_seed{seed}_clients.csv"
    )

    client_selected_totals = np.zeros(num_clients, dtype=np.int64)
    client_bw_sums = np.zeros(num_clients, dtype=np.float64)
    client_pwr_sums = np.zeros(num_clients, dtype=np.float64)
    client_energy_totals = np.zeros(num_clients, dtype=np.float64)

    round_energies, round_delays, round_bws, round_pwrs, round_sel = [], [], [], [], []
    steps_run = 0

    with open(eval_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_ROUND_COLUMNS)
        writer.writeheader()

        for step in tqdm(
            range(max_steps),
            desc=f"Eval {method} | {dataset} | N={num_clients} | seed={seed}",
        ):
            actions = policy.select_actions(env, step, states)
            next_states, rewards, metric_val, bandwidthes, powers, is_selected_cnt, done = env.step(
                step, actions
            )
            states = next_states
            steps_run += 1

            info = env.last_step_info
            final_metric_val = float(metric_val)
            if is_better_metric(env.final_metric, final_metric_val, best_metric):
                best_metric = final_metric_val

            client_selected_totals += info["selected_flags"]
            client_bw_sums += info["bandwidths"]
            client_pwr_sums += info["powers"]
            client_energy_totals += info["energies"]

            round_energies.append(info["avg_energy"])
            round_delays.append(info["avg_delay"])
            round_bws.append(info["avg_bandwidth"])
            round_pwrs.append(info["avg_power"])
            round_sel.append(info["selected_count"])

            writer.writerow(
                {
                    "method": method,
                    "dataset": dataset,
                    "is_noniid": int(is_noniid),
                    "num_clients": num_clients,
                    "seed": seed,
                    "round": step + 1,
                    "metric_name": env.final_metric,
                    "metric_value": final_metric_val,
                    "reward_sum": info["reward_sum"],
                    "avg_delay": info["avg_delay"],
                    "avg_energy": info["avg_energy"],
                    "total_energy": info["total_energy"],
                    "avg_residual_energy": info["avg_residual_energy"],
                    "avg_bandwidth": info["avg_bandwidth"],
                    "avg_power": info["avg_power"],
                    "selected_count": info["selected_count"],
                    "bandwidth_sla_rate": info["bandwidth_sla_rate"],
                    "power_sla_rate": info["power_sla_rate"],
                }
            )
            if done:
                break

    denom = max(1, steps_run)
    with open(client_csv_path, "w", newline="", encoding="utf-8") as cf:
        cwriter = csv.DictWriter(cf, fieldnames=EVAL_CLIENT_COLUMNS)
        cwriter.writeheader()
        for cid in range(num_clients):
            cwriter.writerow(
                {
                    "method": method,
                    "dataset": dataset,
                    "is_noniid": int(is_noniid),
                    "num_clients": num_clients,
                    "seed": seed,
                    "client_id": cid,
                    "selected_count": int(client_selected_totals[cid]),
                    "avg_bandwidth": float(client_bw_sums[cid] / denom),
                    "avg_power": float(client_pwr_sums[cid] / denom),
                    "total_energy": float(client_energy_totals[cid]),
                    "final_residual_energy": float(env.residual_energies[cid]),
                }
            )

    return {
        "method": method,
        "dataset": dataset,
        "is_noniid": int(is_noniid),
        "num_clients": num_clients,
        "seed": seed,
        "metric_name": env.final_metric,
        "optimization_direction": get_optimization_direction(env.final_metric),
        "best_metric": float(best_metric),
        "final_metric": float(final_metric_val),
        "avg_energy": float(np.mean(round_energies)) if round_energies else 0.0,
        "avg_delay": float(np.mean(round_delays)) if round_delays else 0.0,
        "avg_bandwidth": float(np.mean(round_bws)) if round_bws else 0.0,
        "avg_power": float(np.mean(round_pwrs)) if round_pwrs else 0.0,
        "avg_selected_count": float(np.mean(round_sel)) if round_sel else 0.0,
        "eval_csv": eval_csv_path,
        "client_csv": client_csv_path,
    }


def write_summary_and_verification(all_runs, output_dir):
    summary_dir = os.path.join(output_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "summary_metrics.csv")
    verify_path = os.path.join(summary_dir, "figure_verification.csv")

    grouped = {}
    for run in all_runs:
        key = (run["method"], run["dataset"], run["num_clients"])
        grouped.setdefault(key, []).append(run)

    summary_rows = []
    verify_rows = []

    for (method, dataset, num_clients), runs in sorted(grouped.items()):
        bests = np.array([r["best_metric"] for r in runs], dtype=np.float64)
        finals = np.array([r["final_metric"] for r in runs], dtype=np.float64)
        energies = np.array([r["avg_energy"] for r in runs], dtype=np.float64)
        delays = np.array([r["avg_delay"] for r in runs], dtype=np.float64)
        bws = np.array([r["avg_bandwidth"] for r in runs], dtype=np.float64)
        pwrs = np.array([r["avg_power"] for r in runs], dtype=np.float64)
        sels = np.array([r["avg_selected_count"] for r in runs], dtype=np.float64)

        fig_ref = resolve_figure_ref(dataset, num_clients)
        metric_name = runs[0]["metric_name"]
        opt_dir = runs[0]["optimization_direction"]

        row = {
            "figure_ref": fig_ref,
            "method": method,
            "dataset": dataset,
            "is_noniid": runs[0]["is_noniid"],
            "num_clients": num_clients,
            "num_seeds": len(runs),
            "seeds": ";".join(str(r["seed"]) for r in runs),
            "metric_name": metric_name,
            "optimization_direction": opt_dir,
            "best_mean": float(np.mean(bests)),
            "best_std": float(np.std(bests, ddof=0)),
            "best_var": float(np.var(bests, ddof=0)),
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals, ddof=0)),
            "final_var": float(np.var(finals, ddof=0)),
            "avg_energy_mean": float(np.mean(energies)),
            "avg_energy_std": float(np.std(energies, ddof=0)),
            "avg_delay_mean": float(np.mean(delays)),
            "avg_delay_std": float(np.std(delays, ddof=0)),
            "avg_bandwidth_mean": float(np.mean(bws)),
            "avg_power_mean": float(np.mean(pwrs)),
            "avg_selected_count_mean": float(np.mean(sels)),
        }
        summary_rows.append(row)

        spec = PAPER_FIGURE_SPECS.get((dataset, num_clients))
        if spec is not None and method in spec["bounds"]:
            lo, hi = spec["bounds"][method]
            tol = spec["tolerance"]
            within = (lo - tol) <= row["best_mean"] <= (hi + tol)
            verify_rows.append(
                {
                    "figure_ref": spec["figure_ref"],
                    "description": spec["description"],
                    "dataset": dataset,
                    "num_clients": num_clients,
                    "method": method,
                    "metric_name": metric_name,
                    "optimization_direction": opt_dir,
                    "observed_best_mean": row["best_mean"],
                    "observed_best_var": row["best_var"],
                    "expected_low": lo,
                    "expected_high": hi,
                    "tolerance": tol,
                    "within_tolerance": bool(within),
                }
            )
        elif dataset == "mnist" and num_clients in (10, 20, 30, 50, 60):
            lo, hi, tol = 0.01, 0.35, 0.05
            within = (lo - tol) <= row["best_mean"] <= (hi + tol)
            verify_rows.append(
                {
                    "figure_ref": "Fig.11",
                    "description": f"Scalability on MNIST (N={num_clients})",
                    "dataset": dataset,
                    "num_clients": num_clients,
                    "method": method,
                    "metric_name": metric_name,
                    "optimization_direction": opt_dir,
                    "observed_best_mean": row["best_mean"],
                    "observed_best_var": row["best_var"],
                    "expected_low": lo,
                    "expected_high": hi,
                    "tolerance": tol,
                    "within_tolerance": bool(within),
                }
            )

    with open(summary_path, "w", newline="", encoding="utf-8") as sf:
        swriter = csv.DictWriter(sf, fieldnames=SUMMARY_COLUMNS)
        swriter.writeheader()
        swriter.writerows(summary_rows)

    with open(verify_path, "w", newline="", encoding="utf-8") as vf:
        vwriter = csv.DictWriter(vf, fieldnames=VERIFICATION_COLUMNS)
        vwriter.writeheader()
        vwriter.writerows(verify_rows)

    print(f"Saved summary metrics CSV to:      {summary_path}")
    print(f"Saved figure verification CSV to:  {verify_path}")
    return summary_path, verify_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified evaluation entry for Unifying (MADDPG) and Ideal/Rand/Orth/PDG baselines."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["unifying", "ideal", "rand", "orth", "pdg"],
        choices=["unifying", "ideal", "rand", "orth", "pdg"],
        help="Methods to evaluate",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["mnist"],
        choices=["mnist", "mnist_noniid", "cifar10", "tmd"],
        help="Datasets to evaluate",
    )
    parser.add_argument(
        "--num_clients",
        nargs="+",
        type=int,
        default=[40],
        help="Client counts N (e.g., 10 20 30 40 50 60)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds for mean/std/variance aggregation",
    )
    parser.add_argument("--max_steps", type=int, default=100, help="Communication rounds per evaluation run")
    parser.add_argument("--state_dim", type=int, default=6, help="POMDP state dimension (6)")
    parser.add_argument("--dirichlet_alpha", type=float, default=1.0, help="Dirichlet alpha for Non-IID")
    parser.add_argument("--server_tx_power", type=float, default=10.0, help="Edge server downlink power (W)")
    parser.add_argument("--chkpt_dir", type=str, default="pth/unifying", help="Checkpoint root directory")
    parser.add_argument("--chkpt_path", type=str, default=None, help="Explicit checkpoint directory for unifying")
    parser.add_argument("--data_dir", type=str, default="data", help="Data root directory")
    parser.add_argument("--output_dir", type=str, default="results", help="Output root directory for CSVs")
    parser.add_argument("--offline", action="store_true", help="Require local datasets without downloading")
    parser.add_argument("--split_manifest", type=str, default=None, help="Optional fixed JSON split manifest")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU device id")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    all_runs = []
    for dataset in args.datasets:
        for n_clients in args.num_clients:
            for method in args.methods:
                for seed in args.seeds:
                    run_res = evaluate_single_run(
                        method=method,
                        dataset=dataset,
                        num_clients=n_clients,
                        seed=seed,
                        max_steps=args.max_steps,
                        device=device,
                        args=args,
                    )
                    all_runs.append(run_res)

    write_summary_and_verification(all_runs, args.output_dir)


if __name__ == "__main__":
    main()
