import numpy as np


def get_optimization_direction(metric_name):
    """Return 'maximize' for accuracy metrics and 'minimize' for error/RMSE metrics."""
    name = str(metric_name).lower()
    if name == "acc":
        return "maximize"
    if name in ("err_rate", "rmse", "loss"):
        return "minimize"
    raise ValueError(f"Unknown metric name: {metric_name}")


def get_initial_best_metric(metric_name):
    """Return initial worst sentinel value matching optimization direction."""
    direction = get_optimization_direction(metric_name)
    return -float("inf") if direction == "maximize" else float("inf")


def is_better_metric(metric_name, candidate, current_best):
    """Return True iff candidate improves upon current_best in the metric's direction."""
    direction = get_optimization_direction(metric_name)
    if direction == "maximize":
        return float(candidate) > float(current_best)
    return float(candidate) < float(current_best)


class BasePolicy:
    """Common interface for Unifying (MADDPG) and paper baseline policies."""

    name = "base"

    def reset(self):
        pass

    def select_actions(self, env, step, states):
        """Return array of shape (num_agents, 3) with normalized [B_norm, P_norm, beta_prob] in [0, 1]."""
        raise NotImplementedError


class IdealPolicy(BasePolicy):
    """
    Ideal baseline: oracle upper bound allocating full bandwidth and full transmission power
    to all clients with remaining energy so every eligible client participates in FedAvg.
    """

    name = "ideal"

    def select_actions(self, env, step, states):
        actions = np.zeros((env.num_agents, 3), dtype=np.float32)
        for i in range(env.num_agents):
            has_energy = states[i, 1] > 0.0
            actions[i, 0] = 1.0  # max bandwidth
            actions[i, 1] = 1.0  # max power
            actions[i, 2] = 1.0 if has_energy else 0.0
        return actions


class RandPolicy(BasePolicy):
    """
    Rand baseline: uniform random bandwidth, transmission power, and client selection.
    """

    name = "rand"

    def __init__(self, seed=42, select_prob=0.5):
        self.seed = int(seed)
        self.select_prob = float(select_prob)
        self.rng = np.random.RandomState(self.seed)

    def reset(self):
        self.rng = np.random.RandomState(self.seed)

    def select_actions(self, env, step, states):
        min_b_norm = env.min_bandwidth / env.max_bandwidth
        min_p_norm = env.min_power / env.max_power
        b_norm = self.rng.uniform(min_b_norm, 1.0, size=env.num_agents)
        p_norm = self.rng.uniform(min_p_norm, 1.0, size=env.num_agents)
        beta = (self.rng.rand(env.num_agents) < self.select_prob).astype(np.float32)
        beta[states[:, 1] <= 0.0] = 0.0
        return np.stack([b_norm, p_norm, beta], axis=1).astype(np.float32)


class OrthPolicy(BasePolicy):
    """
    Orth baseline: orthogonal (OFDMA-style) equal resource allocation among top-K clients
    ranked by uplink channel gain and residual energy.
    """

    name = "orth"

    def __init__(self, select_ratio=0.5, power_fraction=0.6):
        self.select_ratio = float(select_ratio)
        self.power_fraction = float(power_fraction)

    def select_actions(self, env, step, states):
        num_agents = env.num_agents
        k_select = max(1, int(round(num_agents * self.select_ratio)))

        # Rank clients by uplink channel gain g weighted by normalized residual energy
        g_up = states[:, 2]
        e_norm = np.clip(states[:, 1] / env.max_energy, 0.0, 1.0)
        scores = g_up * e_norm
        selected_indices = np.argsort(-scores)[:k_select]

        # Equal orthogonal bandwidth share clipped to valid normalized range
        b_share_norm = float(
            np.clip(1.0 / max(1, k_select), env.min_bandwidth / env.max_bandwidth, 1.0)
        )
        p_norm = float(
            np.clip(self.power_fraction, env.min_power / env.max_power, 1.0)
        )

        actions = np.zeros((num_agents, 3), dtype=np.float32)
        actions[:, 0] = env.min_bandwidth / env.max_bandwidth
        actions[:, 1] = env.min_power / env.max_power
        actions[:, 2] = 0.0

        for idx in selected_indices:
            if states[idx, 1] > 0.0:
                actions[idx, 0] = b_share_norm
                actions[idx, 1] = p_norm
                actions[idx, 2] = 1.0
        return actions


class PDGPolicy(BasePolicy):
    """
    PDG (Primal-Dual Greedy) baseline:
    Maintains per-client dual energy multipliers mu_n updated via subgradient ascent on
    residual energy deficit, and greedily allocates bandwidth, power, and client selection
    to maximize channel-gain-weighted utility minus dual energy cost.
    """

    name = "pdg"

    def __init__(self, dual_lr=0.05, target_energy_ratio=0.2, select_ratio=0.6):
        self.dual_lr = float(dual_lr)
        self.target_energy_ratio = float(target_energy_ratio)
        self.select_ratio = float(select_ratio)
        self.dual_vars = None

    def reset(self):
        self.dual_vars = None

    def select_actions(self, env, step, states):
        num_agents = env.num_agents
        if self.dual_vars is None or len(self.dual_vars) != num_agents:
            self.dual_vars = np.zeros(num_agents, dtype=np.float64)

        e_ratio = np.clip(states[:, 1] / env.max_energy, 0.0, 1.0)
        g_up = np.maximum(states[:, 2], 1e-12)
        h_down = np.maximum(states[:, 3], 1e-12)
        grad_norm = np.maximum(states[:, 5], 1e-6)

        # Dual update for residual energy constraint
        energy_deficit = np.maximum(0.0, self.target_energy_ratio - e_ratio)
        self.dual_vars = np.maximum(0.0, self.dual_vars + self.dual_lr * energy_deficit)

        # Primal score combining channel quality, gradient importance, and dual energy penalty
        g_norm = g_up / (np.mean(g_up) + 1e-12)
        h_norm = h_down / (np.mean(h_down) + 1e-12)
        primal_score = 0.5 * (g_norm + h_norm) * np.log1p(grad_norm) - self.dual_vars

        k_select = max(1, int(round(num_agents * self.select_ratio)))
        selected_indices = set(np.argsort(-primal_score)[:k_select].tolist())

        min_b_norm = env.min_bandwidth / env.max_bandwidth
        min_p_norm = env.min_power / env.max_power

        # Water-filling style bandwidth & dual-damped power allocation
        pos_scores = np.maximum(primal_score, 0.05)
        b_weights = pos_scores / (np.max(pos_scores) + 1e-12)

        actions = np.zeros((num_agents, 3), dtype=np.float32)
        for i in range(num_agents):
            if i in selected_indices and states[i, 1] > 0.0:
                b_norm = float(np.clip(min_b_norm + (1.0 - min_b_norm) * b_weights[i], min_b_norm, 1.0))
                p_norm = float(
                    np.clip(
                        (1.0 / (1.0 + self.dual_vars[i])) * e_ratio[i],
                        min_p_norm,
                        1.0,
                    )
                )
                actions[i, 0] = b_norm
                actions[i, 1] = p_norm
                actions[i, 2] = 1.0
            else:
                actions[i, 0] = min_b_norm
                actions[i, 1] = min_p_norm
                actions[i, 2] = 0.0
        return actions


class MADDPGPolicy(BasePolicy):
    """Wrapper around trained MADDPG actors for unified evaluation."""

    name = "unifying"

    def __init__(self, maddpg):
        self.maddpg = maddpg

    def select_actions(self, env, step, states):
        return self.maddpg.select_actions(states, noise_std=0.0)


def build_policy(method, maddpg=None, seed=42):
    m = str(method).lower()
    if m in ("unifying", "maddpg"):
        if maddpg is None:
            raise ValueError("MADDPG instance is required for method='unifying'.")
        return MADDPGPolicy(maddpg)
    if m == "ideal":
        return IdealPolicy()
    if m == "rand":
        return RandPolicy(seed=seed)
    if m == "orth":
        return OrthPolicy()
    if m == "pdg":
        return PDGPolicy()
    raise ValueError(f"Unsupported method '{method}'. Expected one of: unifying, ideal, rand, orth, pdg.")
