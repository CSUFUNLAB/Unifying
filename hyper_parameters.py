import argparse


class hyper_parameters:

    def parse_args_maddpg(self):
        parser = argparse.ArgumentParser("Unifying Framworks Hyper Parasmeters")
        parser.add_argument("--n_index", type=int, default=40, help="number of clients")
        parser.add_argument("--curr_fl_task", type=str, default='mnist', help="type of fl mission")
        parser.add_argument("--num_episodes", type=int, default=150, help="number of episodes")
        parser.add_argument("--max_steps", type=int, default=100, help="number of steps")
        parser.add_argument("--maddpg_batch_size", type=int, default=64, help="maddpg learn batch_size")
        parser.add_argument("--chkpt_dir", type=str, default='pth/unifying', help="model save/load chkpt_dir eg':pth'")
        parser.add_argument("--state_dim", type=int, default=5, help="state dimension")
        parser.add_argument('--tensorboard', action='store_true', help="Set True if using TensorBoard")
        parser.add_argument('--is_noniid', action='store_true', help="Set True if using non-iid data")
        parser.add_argument("--gpu_id", type=int, default=0, help="gpu id, 0, 1for choose")
        # parser.add_argument("--alpha", type=float, default=0.001, help="ActorNetwork learning rate")
        # parser.add_argument("--beta", type=float, default=0.001, help="CriticNetwork learning rate") 
        # parser.add_argument("--actor_states_dims", type=list, default=[789 for _ in range(n_agents)],
        #                     help="所有agents的输入ActorNetwork的维度 eg:[3, 3] 其中有2个agent的获取动作的状态信息维度分别为 3 3")
        # parser.add_argument("--actor_fc1", type=int, default=64, help="ActorNetwork linear 1 output dims")
        # parser.add_argument("--actor_fc2", type=int, default=32, help="ActorNetwork linear 2 output dims")
        # parser.add_argument("--actor_fc3", type=int, default=32, help="ActorNetwork linear 3 output dims")
        # parser.add_argument("--critic_fc1", type=int, default=64, help="CriticNetwork linear 1 output dims")
        # parser.add_argument("--critic_fc2", type=int, default=32, help="CriticNetwork linear 2 output dims")
        # parser.add_argument("--critic_fc3", type=int, default=32, help="CriticNetwork linear 3 output dims")
        # parser.add_argument("--n_actions", type=int, default=[11 for _ in range(n_agents)],  # 10分类+1功率分配
        #                     help="所有agents的动作空间维度 eg:[2,3] 有两个agent动作空间为 2 3")
        # parser.add_argument("--n_agents", type=int, default=n_agents, help="number of agents")
        # parser.add_argument("--chkpt_dir", type=str, default='model/maddpg/',
        #                     help="model save/load chkpt_dir eg':model/maddpg/'")
        # parser.add_argument("--gamma", type=float, default=0.95,
        #                     help="attenuation factor gamma gamma 需要仔细考虑 因为需要不同的 gamma 影响不同")
        # parser.add_argument("--tau", type=float, default=0.01, help="soft update parameters")
        # parser.add_argument("--buffer_max_size", type=int, default=1024, help="经验池最大数据容量")
        # parser.add_argument("--buffer_batch_size", type=int, default=1024, help="maddpg learn batch_size")
        # parser.add_argument("--buffer_state_dims", type=int, default=5, help="maddpg learn batch_size")

        return parser.parse_args()
