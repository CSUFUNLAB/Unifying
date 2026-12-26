import copy
import json
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from fl_model import utils
from fl_model.federated import (
    init_learning_models,
    train_local_models,
    aggregate_global_model,
    predict_by_global_model,
    add_ni_noise,
    data_partition_dir,
)
from fl_model.mnist_model import MNISTModel
from util.utils import determine_place


def generate_constrained_random_numbers(num_agents, total_sum, min_val=100, max_val=None):
    if max_val is None:
        max_val = min_val + int((total_sum / num_agents) * 2)

    weights = np.random.RandomState(42).dirichlet(np.ones(num_agents))
    numbers = min_val + (max_val - min_val) * weights
    current_sum = np.sum(numbers)
    numbers = (numbers / current_sum) * total_sum
    numbers = np.round(numbers).astype(int)

    diff = total_sum - np.sum(numbers)
    if diff != 0:
        numbers[-1] += diff

    for i in range(num_agents):
        if numbers[i] < min_val:
            numbers[i] = min_val

    return numbers


def calculate_sla_violation_rate(y_pred, alpha, beta):
    """
    Calculate SLA violation rate nu_{k,n} for predicted/allocated values against [alpha, beta].

    Args:
        y_pred: 1D array-like of allocated resource values.
        alpha: Lower SLA bound.
        beta: Upper SLA bound.

    Returns:
        Fraction of entries outside [alpha, beta] in [0, 1].
    """
    y_arr = np.asarray(y_pred, dtype=np.float64)
    if y_arr.size == 0:
        return 0.0
    violation_indicator = np.logical_or(y_arr < alpha, y_arr > beta).astype(np.float64)
    return float(np.mean(violation_indicator))


class WirelessFL:
    """
    Wireless Federated Learning POMDP environment aligned with the paper formulation:
      - 6-dimensional per-client state:
          s_n^t = [delay, residual_energy, uplink_channel_gain_g, downlink_channel_gain_h,
                   delta_acc, gradient_norm]
      - 3-dimensional per-client action (normalized in [0, 1]^3):
          a_n^t = [B_norm, P_norm, beta_prob]
          mapped to bandwidth B in [min_bandwidth, max_bandwidth],
          uplink power P in [min_power, max_power],
          and binary client selection indicator beta in {0, 1}.
      - Shannon capacity formulas for uplink/downlink delay and uplink energy:
          T_up   = S_up / (B * log2(1 + P * g / (N0 * B)))
          T_down = S_down / (B * log2(1 + P_server * h / (N0 * B)))
          E_up   = P * T_up = (P * S_up) / (B * log2(1 + P * g / (N0 * B)))
      - Composite reward (Eq. 39) with R1..R7 and two SLA violation penalty terms.
    """

    STATE_DIM_PAPER = 6

    def __init__(
        self,
        device,
        data,
        num_agents,
        state_dim=6,
        max_bandwidth=5.0e4,
        min_bandwidth=1.0e3,
        max_power=1.5,
        min_power=1.0e-03,
        max_energy=2.0e2,
        iteration=100,
        curr_fl_task="mnist",
        is_noniid=False,
        server_tx_power=10.0,
        dirichlet_alpha=1.0,
        seed=42,
        data_dir="data",
        offline=False,
        split_manifest=None,
        reward_weights=None,
    ):
        if state_dim != self.STATE_DIM_PAPER:
            raise ValueError(
                f"Paper POMDP state requires state_dim={self.STATE_DIM_PAPER} "
                f"([delay, residual_energy, g, h, delta_acc, gradient_norm]), got {state_dim}."
            )

        self.seed = int(seed)
        self.data_dir = data_dir
        self.offline = bool(offline)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.split_manifest = split_manifest
        self.curr_fl_task = curr_fl_task
        self.is_noniid = bool(is_noniid)

        self.trans_power = np.array(data["All_clients_transmission_power_info"], dtype=np.float64)
        # Edge server downlink transmission power P_s (Watts), constant scalar as defined in paper
        self.server_trans_power = float(server_tx_power)
        self.Gaussian_noise = 1.0e-08  # N0 (W/Hz)
        self.upload_data_size = 5.0e4  # S_up (bits)
        self.download_data_size = 1.0e4  # S_down (bits)

        # Independent uplink (g) and downlink (h) channel gains
        if "G" in data:
            self.uplink_channel_gain = np.array(data["G"], dtype=np.float64)
        elif "g" in data:
            self.uplink_channel_gain = np.array(data["g"], dtype=np.float64)
        else:
            raise KeyError("Channel data must contain uplink channel gain 'G' (or 'g').")

        if "H" in data:
            self.downlink_channel_gain = np.array(data["H"], dtype=np.float64)
        elif "h" in data:
            self.downlink_channel_gain = np.array(data["h"], dtype=np.float64)
        else:
            # Deterministically derive independent Rayleigh-faded downlink channel gains
            # when legacy .mat files only store uplink 'G'.
            rng_h = np.random.RandomState(self.seed + 1001)
            scale = np.maximum(np.mean(self.uplink_channel_gain), 1e-12)
            self.downlink_channel_gain = rng_h.exponential(
                scale=scale, size=self.uplink_channel_gain.shape
            ).astype(np.float64)

        # Backward-compatible alias pointing to uplink gain
        self.channel_gain = self.uplink_channel_gain

        self.data_set = np.array(data["All_clients_dataset_info"], dtype=np.float64)
        self.cpu_freq = np.array(data["f"], dtype=np.float64).reshape(-1)  # Hz
        self.cpu_cycles = 20.0
        self.capacitance_coefficient = 1.0e-28
        self.number_of_local_epochs = 1

        self.state = None
        self.residual_energies = None
        self.last_state_bandwidth = None
        self.last_state_power = None
        self.last_state_accuracy = None
        self.last_state_gradient_norm = None
        self.last_step_info = {}

        self.num_agents = int(num_agents)
        self.max_bandwidth = float(max_bandwidth)
        self.min_bandwidth = float(min_bandwidth)
        self.bandwidth_base_number = float(determine_place(self.max_bandwidth))
        self.max_power = float(max_power)
        self.min_power = float(min_power)
        self.init_gradient_norm = 1.0
        self.max_energy = float(max_energy)
        self.state_dim = int(state_dim)
        self.device = device

        # Paper reward weights (Eq. 39): all positive since R1..R5 are signed penalties and R6..R7 are positive gains
        default_weights = {
            "alpha1": 1.0,
            "alpha2": 0.1,
            "alpha3": 0.2,
            "alpha4": 0.5,
            "alpha5": 1.0,
            "alpha6": 1.0,
            "alpha7": 1.0,
            "lambda1": 0.2,
            "lambda_sla_b": 1.0,
            "lambda_sla_p": 1.0,
            "omega1": 0.5,
            "omega2": 0.3,
            "omega3": 0.2,
            "phi_min": 0.3,
            "b_alpha1": -5.0,
            "b_alpha2": -7.0,
            "p_beta1": -0.2,
            "p_beta2": -0.1,
        }
        if reward_weights is not None:
            default_weights.update(reward_weights)
        self.reward_weights = default_weights

        # Optional fixed split manifest
        manifest_data = None
        if self.split_manifest and os.path.exists(self.split_manifest):
            with open(self.split_manifest, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)

        # Federated learning task configuration
        task_lower = curr_fl_task.lower()
        if "mnist" in task_lower:
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = "err_rate"
            self.n_test_samples = 1000
            self.datanumber = (
                np.random.RandomState(42).randint(100, 1000, self.num_agents) / 5
            ).astype(int)
            self.in_size = 784
            self.out_size = 10
            self.numberofneuron = 128
            self.iter_iters = 5
            self.batch_size_train = 16
            self.train_set, self.test_set = utils.load_mnist(
                self.data_dir, download=not self.offline
            )
            self.fl_model = "fnn"
            self.iter_epochs = 1
            self.indice_type = 1

            if is_noniid:
                print(
                    f"Non-IID data generation (MNIST, Dirichlet alpha={self.dirichlet_alpha})"
                )
                if manifest_data is not None and "client_indices" in manifest_data:
                    self.train_set = [
                        torch.utils.data.Subset(self.train_set, idxs)
                        for idxs in manifest_data["client_indices"]
                    ]
                    self.datanumber = np.array(
                        [len(idxs) for idxs in manifest_data["client_indices"]],
                        dtype=int,
                    )
                else:
                    train_set = self.train_set
                    train_datas, train_labels, _ = data_partition_dir(
                        train_set,
                        self.datanumber,
                        10,
                        alpha=self.dirichlet_alpha,
                        seed=123,
                    )
                    train_sets = []
                    for user in range(self.num_agents):
                        d_indices = torch.arange(
                            int(sum(self.datanumber[:user])),
                            int(sum(self.datanumber[: user + 1])),
                        )
                        subset = torch.utils.data.Subset(train_set, d_indices)
                        subset.dataset.data[subset.indices] = train_datas[user]
                        subset.dataset.targets[subset.indices] = train_labels[user]
                        train_sets.append(subset)
                    self.train_set = train_sets

        elif "cifar10" in task_lower:
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = "acc"
            self.n_test_samples = 1000
            self.datanumber = (
                np.random.RandomState(42).randint(100, 4000, self.num_agents) / 5
            ).astype(int)
            self.in_size = 3
            self.out_size = 10
            self.numberofneuron = 50
            self.iter_iters = 5
            self.batch_size_train = 32
            self.train_set, self.test_set = utils.load_cifar10(
                self.data_dir, download=not self.offline
            )
            self.fl_model = "cnn"
            self.iter_epochs = 1
            self.indice_type = 1

        elif "tmd" in task_lower:
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = "acc"
            self.n_test_samples = 1000
            self.in_size = 13
            self.out_size = 5
            self.numberofneuron = 128
            self.iter_iters = 5
            self.batch_size_train = 32
            self.fl_model = "gru"
            self.iter_epochs = 1

            class TMDDataset(torch.utils.data.Dataset):
                def __init__(self, x, y):
                    self.data = (
                        torch.tensor(x, dtype=torch.float32).unsqueeze(1)
                        if not torch.is_tensor(x)
                        else x.float()
                    )
                    self.targets = (
                        torch.tensor(y, dtype=torch.int64)
                        if not torch.is_tensor(y)
                        else y.long()
                    )

                def __len__(self):
                    return len(self.data)

                def __getitem__(self, idx):
                    return self.data[idx], self.targets[idx]

            tmd_path = os.path.join(self.data_dir, "TMD", "tmd_dict.pickle")
            if not os.path.exists(tmd_path):
                raise FileNotFoundError(
                    f"Missing TMD pickle at {tmd_path}. Run scripts/prepare_data.py to prepare it."
                )
            with open(tmd_path, "rb") as f:
                data_all = pickle.load(f)

            dataset = TMDDataset(data_all["train_x"], data_all["train_y"])
            client_datasets = []
            remaining_indices = np.arange(len(dataset))
            remaining_targets = np.asarray(data_all["train_y"])
            for i in range(self.num_agents):
                if i < self.num_agents - 1:
                    split_size = len(dataset) // self.num_agents
                    idx, remaining_indices, _, remaining_targets = train_test_split(
                        remaining_indices,
                        remaining_targets,
                        test_size=len(remaining_indices) - split_size,
                        stratify=remaining_targets,
                        random_state=42 + i,
                    )
                else:
                    idx = remaining_indices
                client_datasets.append(torch.utils.data.Subset(dataset, idx))

            self.train_set = torch.utils.data.ConcatDataset(client_datasets)
            self.test_set = TMDDataset(data_all["test_x"], data_all["test_y"])
            self.n_test_samples = min(self.n_test_samples, len(self.test_set))
            self.datanumber = np.array(
                [len(ds) for ds in client_datasets], dtype=int
            )
            self.indice_type = 2
        else:
            raise ValueError(f"Unsupported FL task: {curr_fl_task}")

        self.last_error_rate = 1.0 if self.final_metric == "err_rate" else 0.0
        self.nets, self.global_net = None, None
        self.success_mat = np.zeros((iteration, self.num_agents), dtype=np.int64)
        self.reset()

    def reset(self):
        self.nets, self.global_net = init_learning_models(
            nuser=self.num_agents,
            isize=self.in_size,
            hsize=self.numberofneuron,
            osize=self.out_size,
            lrate=self.learning_rate,
            lossfunc=self.loss_function,
            optimizer=self.optim_function,
            initfunc=self.init_func,
            seed=1234,
            fl_model=self.fl_model,
            device=self.device,
        )
        self.success_mat = np.zeros_like(self.success_mat)
        self.residual_energies = np.full(self.num_agents, self.max_energy, dtype=np.float64)

        # 6D State: [delay, residual_energy, uplink_g, downlink_h, delta_acc, gradient_norm]
        self.state = np.zeros((self.num_agents, self.state_dim), dtype=np.float64)
        self.state[:, 1] = self.residual_energies
        self.state[:, 2] = self.uplink_channel_gain[0, : self.num_agents]
        self.state[:, 3] = self.downlink_channel_gain[0, : self.num_agents]
        self.state[:, 4] = 0.0
        self.state[:, 5] = self.init_gradient_norm

        rng = np.random.RandomState(self.seed)
        self.last_state_bandwidth = rng.uniform(
            self.min_bandwidth, self.max_bandwidth, self.num_agents
        )
        self.last_state_power = rng.uniform(
            self.min_power, self.max_power, self.num_agents
        )
        self.last_state_accuracy = np.zeros(self.num_agents, dtype=np.float64)
        self.last_state_gradient_norm = np.full(
            self.num_agents, self.init_gradient_norm, dtype=np.float64
        )
        self.last_error_rate = 1.0 if self.final_metric == "err_rate" else 0.0
        self.last_step_info = {}
        return self.state.copy()

    def compute_wireless_metrics(self, bandwidth, power, g_up, h_down, data_size, cpu_freq):
        """
        Compute local training & wireless transmission delay and energy using Shannon capacity:
            R_up   = B * log2(1 + P * g / (N0 * B))
            T_up   = S_up / R_up
            E_up   = P * T_up = (P * S_up) / R_up
            R_down = B * log2(1 + P_server * h / (N0 * B))
            T_down = S_down / R_down
        """
        bw = float(np.maximum(bandwidth, 1e-6))
        pwr = float(np.maximum(power, 1e-9))
        freq = float(np.maximum(cpu_freq, 1e-6))

        snr_up = (pwr * float(g_up)) / (self.Gaussian_noise * bw)
        rate_up = bw * np.log2(np.maximum(1.0 + 1e-12, 1.0 + snr_up))
        time_up = self.upload_data_size / rate_up
        energy_up = (pwr * self.upload_data_size) / rate_up

        snr_down = (self.server_trans_power * float(h_down)) / (self.Gaussian_noise * bw)
        rate_down = bw * np.log2(np.maximum(1.0 + 1e-12, 1.0 + snr_down))
        time_down = self.download_data_size / rate_down

        time_train = (
            self.number_of_local_epochs * self.cpu_cycles * float(data_size) / freq
        )
        energy_cmp = (
            self.number_of_local_epochs
            * self.capacitance_coefficient
            * self.cpu_cycles
            * float(data_size)
            * (freq ** 2)
        )

        delay = time_train + time_down + time_up
        energy = energy_cmp + energy_up
        return {
            "time_train": float(time_train),
            "time_down": float(time_down),
            "time_up": float(time_up),
            "delay": float(delay),
            "energy_cmp": float(energy_cmp),
            "energy_up": float(energy_up),
            "energy": float(energy),
            "rate_up": float(rate_up),
            "rate_down": float(rate_down),
            "snr_up": float(snr_up),
            "snr_down": float(snr_down),
        }

    def compute_client_capability(self, time_train, bandwidth, residual_energy):
        """
        Compute composite client capability Phi_i using residual energy (not round consumption).
        """
        w = self.reward_weights
        f_compute = 1.0 / (1.0 + float(time_train))
        f_bandwidth = float(bandwidth) / self.max_bandwidth
        f_energy = np.clip(float(residual_energy) / self.max_energy, 0.0, 1.0)
        phi = w["omega1"] * f_compute + w["omega2"] * f_bandwidth + w["omega3"] * f_energy
        return float(phi), {"f_compute": f_compute, "f_bandwidth": f_bandwidth, "f_energy": f_energy}

    def compute_reward_components(
        self,
        delays,
        energies,
        residual_energies,
        bandwidths,
        powers,
        raw_bandwidths,
        raw_powers,
        last_bandwidths,
        last_powers,
        g_up,
        accuracies,
        delta_acc,
        gradient_change,
    ):
        """
        Compute Eq. (39) composite reward components R1..R7 and two SLA violation penalty terms.
        """
        w = self.reward_weights
        delays = np.asarray(delays, dtype=np.float64)
        energies = np.asarray(energies, dtype=np.float64)
        residual_energies = np.asarray(residual_energies, dtype=np.float64)
        bandwidths = np.asarray(bandwidths, dtype=np.float64)
        powers = np.asarray(powers, dtype=np.float64)
        last_bandwidths = np.asarray(last_bandwidths, dtype=np.float64)
        last_powers = np.asarray(last_powers, dtype=np.float64)
        g_up = np.asarray(g_up, dtype=np.float64)
        accuracies = np.asarray(accuracies, dtype=np.float64)
        delta_acc = np.asarray(delta_acc, dtype=np.float64)
        gradient_change = np.asarray(gradient_change, dtype=np.float64)

        safe_energies = energies + 1e-6
        safe_delays = delays + 1e-6

        # R1: convergence stability and latency penalty
        r1 = -(np.abs(delta_acc) + w["lambda1"] * safe_delays)

        # R2: gradient oscillation suppression
        snr_up = (powers * g_up) / (self.Gaussian_noise * np.maximum(bandwidths, 1e-6))
        r2_comm = w["lambda1"] * np.log2(np.maximum(1.0 + 1e-12, 1.0 + snr_up))
        r2 = -(gradient_change + r2_comm)

        # R3: resource utilization smoothness (power & bandwidth switching penalty)
        r3 = -(
            np.abs(powers - last_powers)
            + np.abs(bandwidths - last_bandwidths) / self.bandwidth_base_number
        )

        # R4: training fairness across clients (negative variance of accuracy change)
        r4 = np.full(self.num_agents, -float(np.var(delta_acc)), dtype=np.float64)

        # R5: system reliability based on remaining (residual) energy
        r5 = np.where(residual_energies < self.max_energy * 0.1, -1.0, 0.0)

        # R6: energy efficiency of accuracy
        r6 = accuracies / safe_energies

        # R7: delay efficiency of accuracy
        r7 = accuracies / safe_delays

        # Two SLA violation rate terms
        bandwidth_sla_rate = calculate_sla_violation_rate(
            y_pred=raw_bandwidths, alpha=self.min_bandwidth, beta=self.max_bandwidth
        )
        power_sla_rate = calculate_sla_violation_rate(
            y_pred=raw_powers, alpha=self.min_power, beta=self.max_power
        )

        rewards = (
            w["alpha1"] * r1
            + w["alpha2"] * r2
            + w["alpha3"] * r3
            + w["alpha4"] * r4
            + w["alpha5"] * r5
            + w["alpha6"] * r6
            + w["alpha7"] * r7
            - w["lambda_sla_b"] * bandwidth_sla_rate
            - w["lambda_sla_p"] * power_sla_rate
        )

        return {
            "r1": r1,
            "r2": r2,
            "r3": r3,
            "r4": r4,
            "r5": r5,
            "r6": r6,
            "r7": r7,
            "bandwidth_sla_rate": float(bandwidth_sla_rate),
            "power_sla_rate": float(power_sla_rate),
            "rewards": rewards,
        }

    def step(self, t, actions, writer=None, episode=None):
        w = self.reward_weights
        t_idx = int(t) % self.uplink_channel_gain.shape[0]
        next_states = np.zeros((self.num_agents, self.state_dim), dtype=np.float64)

        bandwidthes = np.zeros(self.num_agents, dtype=np.float64)
        powers = np.zeros(self.num_agents, dtype=np.float64)
        raw_bandwidths = np.zeros(self.num_agents, dtype=np.float64)
        raw_powers = np.zeros(self.num_agents, dtype=np.float64)
        delays = np.zeros(self.num_agents, dtype=np.float64)
        energies = np.zeros(self.num_agents, dtype=np.float64)
        residual_energies = np.zeros(self.num_agents, dtype=np.float64)
        selected_flags = np.zeros(self.num_agents, dtype=np.int64)
        is_selected_cnt = np.zeros(self.num_agents, dtype=np.float64)
        g_up_vec = self.uplink_channel_gain[t_idx, : self.num_agents]
        h_down_vec = self.downlink_channel_gain[t_idx, : self.num_agents]

        prev_bandwidths = self.last_state_bandwidth.copy()
        prev_powers = self.last_state_power.copy()
        depleted_clients = 0

        for i, action in enumerate(actions):
            act_bandwidth_norm, act_power_norm, act_beta_prob = action

            # Map normalized actions [0, 1] to physical units B (Hz), P (W), beta in {0, 1}
            raw_b = float(act_bandwidth_norm) * self.max_bandwidth
            raw_p = float(act_power_norm) * self.max_power
            raw_bandwidths[i] = raw_b
            raw_powers[i] = raw_p

            # State-feedback adjustment using delta_acc (state[i, 4]) and gradient_norm (state[i, 5])
            adj_b = (
                (w["b_alpha1"] * self.state[i, 4] + w["b_alpha2"] * self.state[i, 5])
                * self.bandwidth_base_number
                / 100.0
            )
            bandwidth = float(np.clip(raw_b + adj_b, self.min_bandwidth, self.max_bandwidth))
            power = float(
                np.clip(
                    raw_p + w["p_beta1"] * self.state[i, 4] + w["p_beta2"] * self.state[i, 5],
                    self.min_power,
                    self.max_power,
                )
            )
            bandwidthes[i] = bandwidth
            powers[i] = power

            # Compute corrected wireless delay & energy metrics
            metrics = self.compute_wireless_metrics(
                bandwidth=bandwidth,
                power=power,
                g_up=g_up_vec[i],
                h_down=h_down_vec[i],
                data_size=self.data_set[t_idx, i],
                cpu_freq=self.cpu_freq[i],
            )
            delay = metrics["delay"]
            energy = metrics["energy"]
            res_energy = max(0.0, float(self.residual_energies[i]) - energy)

            delays[i] = delay
            energies[i] = energy
            residual_energies[i] = res_energy

            # Client capability check using residual energy
            phi_i, _ = self.compute_client_capability(
                time_train=metrics["time_train"],
                bandwidth=bandwidth,
                residual_energy=res_energy,
            )
            selected_capability = 1 if phi_i >= w["phi_min"] else 0
            beta_action = 1 if float(act_beta_prob) >= 0.5 else 0
            client_selection_final = (
                1 if (beta_action == 1 and selected_capability == 1 and res_energy > 0.0) else 0
            )

            selected_flags[i] = client_selection_final
            if client_selection_final == 1:
                is_selected_cnt[i] = 1.0
                self.residual_energies[i] = res_energy
            else:
                # Non-selected clients do not expend local training/upload energy
                residual_energies[i] = float(self.residual_energies[i])

            if self.residual_energies[i] <= 0.0:
                depleted_clients += 1

            if writer is not None:
                writer.add_scalar(f"Delay/ep_{episode}_agent_{i}", delay, t + 1)
                writer.add_scalar(f"Energy/ep_{episode}_agent_{i}", energy, t + 1)
                writer.add_scalar(f"ResidualEnergy/ep_{episode}_agent_{i}", residual_energies[i], t + 1)

            self.last_state_bandwidth[i] = bandwidth
            self.last_state_power[i] = power

            # Next channel state uses t+1 if available
            next_t_idx = (t_idx + 1) % self.uplink_channel_gain.shape[0]
            next_states[i, 0] = delay
            next_states[i, 1] = residual_energies[i]
            next_states[i, 2] = self.uplink_channel_gain[next_t_idx, i]
            next_states[i, 3] = self.downlink_channel_gain[next_t_idx, i]

        # Federated local training for selected clients
        self.nets, self.success_mat[t], accuracies, gradient_norms = train_local_models(
            qvals=selected_flags,
            usvec=self.success_mat[t],
            dnums=self.datanumber,
            bsize=self.batch_size_train,
            data=self.train_set,
            lnets=self.nets,
            gnet=self.global_net,
            epochs=self.number_of_local_epochs,
            first_iter=(t == 0),
            init_gradient_norm=self.init_gradient_norm,
            test_loader=None,
            indice_type=self.indice_type,
            device=self.device,
        )

        # Weighted FedAvg global aggregation
        self.global_net, aflag = aggregate_global_model(
            self.success_mat[t], self.datanumber, self.nets, self.global_net
        )

        # Broadcast updated global model to all clients
        global_state = copy.deepcopy(self.global_net.model.state_dict())
        for i in range(len(self.nets)):
            self.nets[i].model.load_state_dict(copy.deepcopy(global_state))

        if aflag:
            metric_val = float(
                predict_by_global_model(
                    gnet=self.global_net,
                    data=self.test_set,
                    targets=self.test_set.targets,
                    metric=self.final_metric,
                    nsamples=self.n_test_samples,
                    device=self.device,
                )
            )
        else:
            metric_val = float(self.last_error_rate)

        if writer is not None:
            for i, acc in enumerate(accuracies):
                writer.add_scalar(f"Acc/ep_{episode}_agent_{i}", acc, t + 1)

        accuracies_arr = np.asarray(accuracies, dtype=np.float64)
        gradient_norms_arr = np.asarray(gradient_norms, dtype=np.float64)
        delta_acc = accuracies_arr - self.last_state_accuracy
        gradient_change = np.abs(gradient_norms_arr - self.last_state_gradient_norm)

        # Composite reward (Eq. 39)
        reward_info = self.compute_reward_components(
            delays=delays,
            energies=energies,
            residual_energies=residual_energies,
            bandwidths=bandwidthes,
            powers=powers,
            raw_bandwidths=raw_bandwidths,
            raw_powers=raw_powers,
            last_bandwidths=prev_bandwidths,
            last_powers=prev_powers,
            g_up=g_up_vec,
            accuracies=accuracies_arr,
            delta_acc=delta_acc,
            gradient_change=gradient_change,
        )
        rewards = reward_info["rewards"]

        # Complete 6D state: dim 4 = delta_acc, dim 5 = gradient_norm
        next_states[:, 4] = delta_acc
        next_states[:, 5] = gradient_norms_arr

        self.last_state_accuracy = accuracies_arr
        self.last_state_gradient_norm = gradient_norms_arr

        is_done = bool(depleted_clients == self.num_agents)
        self.state = next_states
        self.last_error_rate = metric_val

        self.last_step_info = {
            "round": int(t + 1),
            "metric_name": self.final_metric,
            "metric_value": metric_val,
            "reward_sum": float(np.sum(rewards)),
            "avg_delay": float(np.mean(delays)),
            "avg_energy": float(np.mean(energies)),
            "total_energy": float(np.sum(energies)),
            "avg_residual_energy": float(np.mean(residual_energies)),
            "avg_bandwidth": float(np.mean(bandwidthes)),
            "avg_power": float(np.mean(powers)),
            "selected_count": int(np.sum(selected_flags)),
            "bandwidth_sla_rate": reward_info["bandwidth_sla_rate"],
            "power_sla_rate": reward_info["power_sla_rate"],
            "delays": delays,
            "energies": energies,
            "residual_energies": residual_energies,
            "bandwidths": bandwidthes,
            "powers": powers,
            "selected_flags": selected_flags,
            "reward_components": reward_info,
        }

        return (
            self.state.copy(),
            rewards,
            metric_val,
            bandwidthes.tolist(),
            powers.tolist(),
            is_selected_cnt,
            is_done,
        )
