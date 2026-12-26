import argparse


class hyper_parameters:

    def parse_args_maddpg(self):
        parser = argparse.ArgumentParser("Unifying Framework Hyper Parameters")
        parser.add_argument("--n_index", type=int, default=40, help="number of clients")
        parser.add_argument(
            "--curr_fl_task",
            type=str,
            default="mnist",
            help="type of FL task: mnist, cifar10, tmd",
        )
        parser.add_argument("--num_episodes", type=int, default=150, help="number of episodes")
        parser.add_argument("--max_steps", type=int, default=100, help="number of communication rounds per episode")
        parser.add_argument("--maddpg_batch_size", type=int, default=64, help="MADDPG replay batch size")
        parser.add_argument(
            "--chkpt_dir",
            type=str,
            default="pth/unifying",
            help="model checkpoint directory",
        )
        parser.add_argument(
            "--state_dim",
            type=int,
            default=6,
            help="POMDP state dimension: [delay, residual_energy, uplink_g, downlink_h, delta_acc, gradient_norm]",
        )
        parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging")
        parser.add_argument("--is_noniid", action="store_true", help="Use Non-IID Dirichlet data partition")
        parser.add_argument(
            "--dirichlet_alpha",
            type=float,
            default=1.0,
            help="Dirichlet concentration parameter alpha for Non-IID partitioning",
        )
        parser.add_argument("--gpu_id", type=int, default=0, help="GPU device id")
        parser.add_argument("--seed", type=int, default=42, help="Global random seed")
        parser.add_argument(
            "--server_tx_power",
            type=float,
            default=10.0,
            help="Edge server downlink transmission power in Watts (default 10.0 W = 40 dBm)",
        )
        parser.add_argument(
            "--data_dir",
            type=str,
            default="data",
            help="Root directory containing datasets and channel data",
        )
        parser.add_argument(
            "--output_dir",
            type=str,
            default="results",
            help="Root directory for CSV outputs",
        )
        parser.add_argument(
            "--offline",
            action="store_true",
            help="Disable online dataset downloads and require local data files",
        )
        parser.add_argument(
            "--split_manifest",
            type=str,
            default=None,
            help="Optional path to a fixed JSON client data split manifest",
        )
        return parser.parse_args()
