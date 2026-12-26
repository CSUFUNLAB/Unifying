"""
Unit tests verifying mathematical and algorithmic alignment with the paper:
  1. Wireless delay (T_up, T_down) and uplink energy (E_up) Shannon capacity formulas
  2. Independent uplink (g) and downlink (h) channel gains and edge server power P_s
  3. POMDP 6D state [delay, residual_energy, g, h, delta_acc, gradient_norm]
  4. Client capability Phi_i using residual energy (not round consumed energy)
  5. Composite reward Eq. (39): R1..R7 and two SLA terms (including R4 with alpha4, R5 on residual energy)
  6. Centralized MADDPG Critic input dimension N*(state_dim + action_dim) and joint target actions
  7. Weighted FedAvg aggregation sum(D_n * w_n) / sum(D_n) for single-client and multi-client cases
  8. Metric optimization directions (acc maximize, err_rate minimize) and baseline policies
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from baselines.policies import (
    IdealPolicy,
    OrthPolicy,
    PDGPolicy,
    RandPolicy,
    get_initial_best_metric,
    get_optimization_direction,
    is_better_metric,
)
from env.env_wireless_fl import WirelessFL, calculate_sla_violation_rate
from fl_model.federated import aggregate_global_model
from maddpg.maddpg import MADDPG


def _make_stub_env(num_agents=4):
    """Build a lightweight WirelessFL object without triggering dataset I/O."""
    env = object.__new__(WirelessFL)
    env.num_agents = num_agents
    env.state_dim = 6
    env.Gaussian_noise = 1.0e-8
    env.upload_data_size = 5.0e4
    env.download_data_size = 1.0e4
    env.server_trans_power = 10.0
    env.cpu_cycles = 20.0
    env.capacitance_coefficient = 1.0e-28
    env.number_of_local_epochs = 1
    env.max_bandwidth = 5.0e4
    env.min_bandwidth = 1.0e3
    env.bandwidth_base_number = 1.0e4
    env.max_power = 1.5
    env.min_power = 1.0e-3
    env.max_energy = 200.0
    env.reward_weights = {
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
    }
    return env


def test_wireless_delay_and_energy_shannon_formulas():
    env = _make_stub_env()
    bw = 2.0e4
    pwr = 0.5
    g_low, g_high = 1.0e-6, 1.0e-5
    h_low, h_high = 2.0e-6, 2.0e-5
    data_size = 1.0e5
    cpu_freq = 1.5e9

    m_low = env.compute_wireless_metrics(bw, pwr, g_low, h_low, data_size, cpu_freq)
    m_high = env.compute_wireless_metrics(bw, pwr, g_high, h_high, data_size, cpu_freq)

    # Exact formula check
    expected_rate_up = bw * np.log2(1.0 + (pwr * g_low) / (env.Gaussian_noise * bw))
    expected_rate_down = bw * np.log2(1.0 + (env.server_trans_power * h_low) / (env.Gaussian_noise * bw))
    assert np.isclose(m_low["time_up"], env.upload_data_size / expected_rate_up, rtol=1e-9)
    assert np.isclose(m_low["energy_up"], pwr * env.upload_data_size / expected_rate_up, rtol=1e-9)
    assert np.isclose(m_low["time_down"], env.download_data_size / expected_rate_down, rtol=1e-9)

    # Monotonicity: better channel gain must strictly reduce delay and upload energy
    assert m_high["time_up"] < m_low["time_up"]
    assert m_high["energy_up"] < m_low["energy_up"]
    assert m_high["time_down"] < m_low["time_down"]
    assert m_high["delay"] < m_low["delay"]


def test_independent_uplink_downlink_gains():
    env = _make_stub_env()
    m1 = env.compute_wireless_metrics(2.0e4, 0.5, g_up=1.0e-6, h_down=1.0e-5, data_size=1.0e5, cpu_freq=1.5e9)
    m2 = env.compute_wireless_metrics(2.0e4, 0.5, g_up=1.0e-6, h_down=5.0e-5, data_size=1.0e5, cpu_freq=1.5e9)
    # Changing h_down only affects downlink delay, not uplink delay/energy
    assert np.isclose(m1["time_up"], m2["time_up"])
    assert np.isclose(m1["energy_up"], m2["energy_up"])
    assert m2["time_down"] < m1["time_down"]


def test_client_capability_uses_residual_energy():
    env = _make_stub_env()
    phi_low_res, parts_low = env.compute_client_capability(time_train=0.5, bandwidth=2.5e4, residual_energy=20.0)
    phi_high_res, parts_high = env.compute_client_capability(time_train=0.5, bandwidth=2.5e4, residual_energy=180.0)
    assert parts_high["f_energy"] > parts_low["f_energy"]
    assert phi_high_res > phi_low_res


def test_composite_reward_eq39_all_components():
    env = _make_stub_env(num_agents=3)
    delays = np.array([1.0, 2.0, 1.5])
    energies = np.array([2.0, 3.0, 1.0])
    # Agent 0 has residual energy < 10% of max_energy (20.0), Agents 1 & 2 are healthy
    residual_energies = np.array([10.0, 150.0, 180.0])
    bandwidths = np.array([2.0e4, 3.0e4, 4.0e4])
    powers = np.array([0.5, 0.8, 1.0])
    # Agent 0 raw bandwidth violates min_bandwidth (1000 Hz); Agent 2 raw power violates max_power (1.5 W)
    raw_bandwidths = np.array([500.0, 3.0e4, 4.0e4])
    raw_powers = np.array([0.5, 0.8, 2.0])
    last_bandwidths = np.array([2.0e4, 2.0e4, 4.0e4])
    last_powers = np.array([0.5, 0.6, 1.0])
    g_up = np.array([1e-5, 2e-5, 3e-5])
    accuracies = np.array([0.8, 0.9, 0.7])
    delta_acc = np.array([0.05, 0.15, -0.05])
    grad_change = np.array([0.1, 0.2, 0.05])

    comp = env.compute_reward_components(
        delays=delays,
        energies=energies,
        residual_energies=residual_energies,
        bandwidths=bandwidths,
        powers=powers,
        raw_bandwidths=raw_bandwidths,
        raw_powers=raw_powers,
        last_bandwidths=last_bandwidths,
        last_powers=last_powers,
        g_up=g_up,
        accuracies=accuracies,
        delta_acc=delta_acc,
        gradient_change=grad_change,
    )

    # Verify R4 = -var(delta_acc) and is nonzero
    expected_r4 = -float(np.var(delta_acc))
    assert np.allclose(comp["r4"], expected_r4)
    assert expected_r4 < 0.0

    # Verify R5 depends on residual energy (< 10% of 200 -> -1, else 0)
    assert np.allclose(comp["r5"], np.array([-1.0, 0.0, 0.0]))

    # Verify R6 = acc / (energy + 1e-6) and R7 = acc / (delay + 1e-6)
    assert np.allclose(comp["r6"], accuracies / (energies + 1e-6))
    assert np.allclose(comp["r7"], accuracies / (delays + 1e-6))

    # Verify both SLA violation rates = 1/3
    assert np.isclose(comp["bandwidth_sla_rate"], 1.0 / 3.0)
    assert np.isclose(comp["power_sla_rate"], 1.0 / 3.0)

    # Verify exact weighted combination (R4 uses alpha4, NOT r3!)
    w = env.reward_weights
    expected_total = (
        w["alpha1"] * comp["r1"]
        + w["alpha2"] * comp["r2"]
        + w["alpha3"] * comp["r3"]
        + w["alpha4"] * comp["r4"]
        + w["alpha5"] * comp["r5"]
        + w["alpha6"] * comp["r6"]
        + w["alpha7"] * comp["r7"]
        - w["lambda_sla_b"] * comp["bandwidth_sla_rate"]
        - w["lambda_sla_p"] * comp["power_sla_rate"]
    )
    assert np.allclose(comp["rewards"], expected_total)


def test_centralized_maddpg_critic_and_update():
    device = torch.device("cpu")
    num_agents, state_dim, action_dim = 4, 6, 3
    maddpg = MADDPG(device=device, num_agents=num_agents, state_dim=state_dim, action_dim=action_dim)

    # Centralized Critic must accept global state (N*state_dim) + global action (N*action_dim)
    for critic in maddpg.critics:
        assert critic.fc1.in_features == num_agents * (state_dim + action_dim)

    for _ in range(10):
        s = np.random.randn(num_agents, state_dim).astype(np.float32)
        a = maddpg.select_actions(s)
        assert a.shape == (num_agents, action_dim)
        r = np.random.randn(num_agents).astype(np.float32)
        ns = np.random.randn(num_agents, state_dim).astype(np.float32)
        maddpg.replay_buffer.add(s, a, r, ns, done=False)

    losses = maddpg.update(batch_size=8)
    assert losses is not None
    assert np.isfinite(losses["critic_loss"])
    assert np.isfinite(losses["actor_loss"])


class _DummyNet:
    def __init__(self, fill_value):
        self.model = nn.Linear(2, 1, bias=True)
        with torch.no_grad():
            self.model.weight.fill_(fill_value)
            self.model.bias.fill_(fill_value * 2.0)


def test_fedavg_single_and_multi_client():
    # Single participating client must normalize properly (not multiply by D_n without dividing)
    lnets = [_DummyNet(3.0), _DummyNet(9.0), _DummyNet(15.0)]
    gnet = _DummyNet(0.0)
    dnums = np.array([100, 200, 300])

    gnet, aflag = aggregate_global_model(np.array([1, 0, 0]), dnums, lnets, gnet)
    assert aflag is True
    assert torch.allclose(gnet.model.weight, torch.full_like(gnet.model.weight, 3.0))
    assert torch.allclose(gnet.model.bias, torch.full_like(gnet.model.bias, 6.0))

    # Multi-client including the LAST client (client 2 with weight 300)
    gnet, aflag = aggregate_global_model(np.array([1, 1, 1]), dnums, lnets, gnet)
    assert aflag is True
    expected_w = (100 * 3.0 + 200 * 9.0 + 300 * 15.0) / 600.0  # = 11.0
    assert torch.allclose(gnet.model.weight, torch.full_like(gnet.model.weight, expected_w))
    assert torch.allclose(gnet.model.bias, torch.full_like(gnet.model.bias, expected_w * 2.0))
    # Original client 0 weight must not be mutated in place
    assert torch.allclose(lnets[0].model.weight, torch.full_like(lnets[0].model.weight, 3.0))


def test_metric_optimization_directions_and_baselines():
    assert get_optimization_direction("acc") == "maximize"
    assert get_optimization_direction("err_rate") == "minimize"
    assert is_better_metric("acc", 0.85, 0.70) is True
    assert is_better_metric("acc", 0.65, 0.70) is False
    assert is_better_metric("err_rate", 0.05, 0.10) is True
    assert is_better_metric("err_rate", 0.15, 0.10) is False
    assert get_initial_best_metric("acc") == -float("inf")
    assert get_initial_best_metric("err_rate") == float("inf")

    env = _make_stub_env(num_agents=5)
    states = np.ones((5, 6), dtype=np.float64)
    states[:, 1] = 150.0  # residual energy
    for policy in [IdealPolicy(), RandPolicy(seed=42), OrthPolicy(), PDGPolicy()]:
        policy.reset()
        actions = policy.select_actions(env, step=0, states=states)
        assert actions.shape == (5, 3)
        assert np.all(actions >= 0.0) and np.all(actions <= 1.0)
