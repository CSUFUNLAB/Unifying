import csv
import os
import random
from datetime import datetime

import numpy as np
import scipy.io as scio
import torch
from tensorboardX import SummaryWriter
from tqdm import tqdm

from baselines.policies import (
    get_initial_best_metric,
    get_optimization_direction,
    is_better_metric,
)
from env.env_wireless_fl import WirelessFL
from fl_model.federated import predict_by_global_model
from hyper_parameters import hyper_parameters
from maddpg.maddpg import MADDPG


TRAIN_ROUND_COLUMNS = [
    "method",
    "dataset",
    "is_noniid",
    "num_clients",
    "seed",
    "episode",
    "round",
    "metric_name",
    "metric_value",
    "reward_sum",
    "avg_delay",
    "avg_energy",
    "avg_residual_energy",
    "avg_bandwidth",
    "avg_power",
    "selected_count",
    "bandwidth_sla_rate",
    "power_sla_rate",
]

TRAIN_EPISODE_COLUMNS = [
    "method",
    "dataset",
    "is_noniid",
    "num_clients",
    "seed",
    "episode",
    "metric_name",
    "optimization_direction",
    "metric_value",
    "best_metric_value",
    "episode_reward_sum",
    "avg_delay",
    "avg_energy",
    "avg_bandwidth",
    "avg_power",
    "total_selected_count",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset_tag(curr_fl_task, is_noniid):
    task = curr_fl_task.lower()
    if "mnist" in task and is_noniid:
        return "mnist_noniid"
    return task


def train(args):
    writer = None
    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    dataset_tag = get_dataset_tag(args.curr_fl_task, args.is_noniid)

    if args.tensorboard:
        writer_path = os.path.join("writer", args.curr_fl_task, str(args.n_index), current_time)
        print(f"TensorBoard logs will be saved to: {writer_path}")
        os.makedirs(writer_path, exist_ok=True)
        writer = SummaryWriter(log_dir=writer_path)

    chkpt_dir = os.path.join(args.chkpt_dir, dataset_tag, str(args.n_index), f"seed{args.seed}_{current_time}")
    datafile = os.path.join(
        args.data_dir,
        "original_data",
        f"original_data_1000_{args.n_index}_uniform.mat",
    )
    if not os.path.exists(datafile):
        raise FileNotFoundError(
            f"Channel data file not found: {datafile}. Run scripts/prepare_data.py first."
        )
    data = scio.loadmat(datafile)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}, seed: {args.seed}, dataset: {dataset_tag}, N={args.n_index}")
    set_seed(args.seed)

    env = WirelessFL(
        device=device,
        data=data,
        num_agents=args.n_index,
        state_dim=args.state_dim,
        max_bandwidth=5.0e4,
        min_bandwidth=1.0e3,
        max_power=1.5,
        min_power=1.0e-03,
        max_energy=2.0e2,
        iteration=args.max_steps,
        curr_fl_task=args.curr_fl_task,
        is_noniid=args.is_noniid,
        server_tx_power=args.server_tx_power,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
        data_dir=args.data_dir,
        offline=args.offline,
        split_manifest=args.split_manifest,
    )
    maddpg = MADDPG(
        device=device,
        num_agents=args.n_index,
        state_dim=args.state_dim,
        action_dim=3,
    )

    opt_direction = get_optimization_direction(env.final_metric)
    best_metric = get_initial_best_metric(env.final_metric)

    raw_dir = os.path.join(args.output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    round_csv_path = os.path.join(
        raw_dir, f"unifying_{dataset_tag}_N{args.n_index}_seed{args.seed}_train_rounds.csv"
    )
    episode_csv_path = os.path.join(
        raw_dir, f"unifying_{dataset_tag}_N{args.n_index}_seed{args.seed}_train_episodes.csv"
    )

    with open(round_csv_path, "w", newline="", encoding="utf-8") as rf, open(
        episode_csv_path, "w", newline="", encoding="utf-8"
    ) as ef:
        round_writer = csv.DictWriter(rf, fieldnames=TRAIN_ROUND_COLUMNS)
        episode_writer = csv.DictWriter(ef, fieldnames=TRAIN_EPISODE_COLUMNS)
        round_writer.writeheader()
        episode_writer.writeheader()

        for episode in range(args.num_episodes):
            states = env.reset()
            episode_rewards = np.zeros(env.num_agents, dtype=np.float64)
            is_selected_cnt_episode = np.zeros(env.num_agents, dtype=np.float64)
            ep_delays, ep_energies, ep_bws, ep_pwrs = [], [], [], []

            for step in tqdm(range(args.max_steps), desc=f"Ep {episode + 1}/{args.num_episodes}"):
                actions = maddpg.select_actions(states, noise_std=0.05)
                next_states, rewards, metric_val, bandwidthes, powers, is_selected_cnt, done = env.step(
                    step, actions, writer, episode
                )

                # Store joint multi-agent transition for centralized Critic training
                maddpg.replay_buffer.add(states, actions, rewards, next_states, done)
                episode_rewards += rewards
                is_selected_cnt_episode += is_selected_cnt
                states = next_states

                info = env.last_step_info
                ep_delays.append(info["avg_delay"])
                ep_energies.append(info["avg_energy"])
                ep_bws.append(info["avg_bandwidth"])
                ep_pwrs.append(info["avg_power"])

                round_writer.writerow(
                    {
                        "method": "unifying",
                        "dataset": dataset_tag,
                        "is_noniid": int(args.is_noniid),
                        "num_clients": args.n_index,
                        "seed": args.seed,
                        "episode": episode + 1,
                        "round": step + 1,
                        "metric_name": env.final_metric,
                        "metric_value": metric_val,
                        "reward_sum": info["reward_sum"],
                        "avg_delay": info["avg_delay"],
                        "avg_energy": info["avg_energy"],
                        "avg_residual_energy": info["avg_residual_energy"],
                        "avg_bandwidth": info["avg_bandwidth"],
                        "avg_power": info["avg_power"],
                        "selected_count": info["selected_count"],
                        "bandwidth_sla_rate": info["bandwidth_sla_rate"],
                        "power_sla_rate": info["power_sla_rate"],
                    }
                )

                if args.tensorboard:
                    writer.add_scalar(f"Rewards/ep_{episode}", float(np.sum(rewards)), step + 1)
                    for i in range(env.num_agents):
                        writer.add_scalar(f"Bandwidth/ep_{episode}_agent_{i}", bandwidthes[i], step + 1)
                        writer.add_scalar(f"Power/ep_{episode}_agent_{i}", powers[i], step + 1)

                if len(maddpg.replay_buffer) >= args.maddpg_batch_size:
                    maddpg.update(args.maddpg_batch_size)

                if done:
                    break

            reward_record = float(np.sum(episode_rewards))
            eval_metric = float(
                predict_by_global_model(
                    gnet=env.global_net,
                    data=env.test_set,
                    targets=env.test_set.targets,
                    metric=env.final_metric,
                    nsamples=env.n_test_samples,
                    device=device,
                )
            )

            # Maximize acc (CIFAR-10, TMD); minimize err_rate / rmse (MNIST, MNIST Non-IID)
            if is_better_metric(env.final_metric, eval_metric, best_metric):
                best_metric = eval_metric
                os.makedirs(chkpt_dir, exist_ok=True)
                maddpg.save_checkpoint(chkpt_dir)

            episode_writer.writerow(
                {
                    "method": "unifying",
                    "dataset": dataset_tag,
                    "is_noniid": int(args.is_noniid),
                    "num_clients": args.n_index,
                    "seed": args.seed,
                    "episode": episode + 1,
                    "metric_name": env.final_metric,
                    "optimization_direction": opt_direction,
                    "metric_value": eval_metric,
                    "best_metric_value": best_metric,
                    "episode_reward_sum": reward_record,
                    "avg_delay": float(np.mean(ep_delays)) if ep_delays else 0.0,
                    "avg_energy": float(np.mean(ep_energies)) if ep_energies else 0.0,
                    "avg_bandwidth": float(np.mean(ep_bws)) if ep_bws else 0.0,
                    "avg_power": float(np.mean(ep_pwrs)) if ep_pwrs else 0.0,
                    "total_selected_count": int(np.sum(is_selected_cnt_episode)),
                }
            )
            rf.flush()
            ef.flush()

            if args.tensorboard:
                writer.add_scalar("TotalRewards", reward_record, episode + 1)
                writer.add_scalar(f"Metric/{env.final_metric}", eval_metric, episode + 1)

            print(
                f"Ep: {episode + 1} | sum_reward: {reward_record:.4f} | "
                f"{env.final_metric} ({opt_direction}): {eval_metric:.4f} | best: {best_metric:.4f}"
            )
            print("========================================================================")

    print(f"Saved training round CSV to:   {round_csv_path}")
    print(f"Saved training episode CSV to: {episode_csv_path}")
    print(f"Best checkpoint ({env.final_metric}={best_metric:.4f}) saved to: {chkpt_dir}")


if __name__ == "__main__":
    hyper_paras = hyper_parameters()
    parse_args = hyper_paras.parse_args_maddpg()
    train(parse_args)
