import os
import random
from datetime import datetime
import numpy as np
import torch
import scipy.io as scio
from tensorboardX import SummaryWriter
from tqdm import tqdm

from env.env_wireless_fl import WirelessFL
from fl_model.federated import predict_by_global_model
from hyper_parameters import hyper_parameters
from maddpg.maddpg import MADDPG


# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Training Loop
def train(args):
    writer = None
    # 以当前时间为名创建一个子目录 用来区分不同的日志文件
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    if args.tensorboard:
        writer_path = f'writer/{args.curr_fl_task}/{args.n_index}/{current_time}'
        print(f"TensorBoard logs will be saved to: {writer_path}")
        # 创建 writer
        if not os.path.exists(writer_path):
            os.makedirs(writer_path)
        writer = SummaryWriter(log_dir=writer_path)

    args.chkpt_dir = f'{args.chkpt_dir}/{args.curr_fl_task}/{args.n_index}/{current_time}'

    datafile = './data/original_data/original_data_1000_'f'{args.n_index}''_uniform.mat'
    data = scio.loadmat(datafile)
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 指定时间生成时间戳
    # specific_time = "2025-01-10 09:55:21"
    # dt = datetime.strptime(specific_time, "%Y-%m-%d %H:%M:%S")
    # specific_seed = int(dt.timestamp())  # 转为时间戳
    # print(f"Using specific timestamp seed: {specific_seed}")
    set_seed(42)

    env = WirelessFL(device=device, data=data, num_agents=args.n_index, state_dim=args.state_dim, max_bandwidth=5.0e4,
                     min_bandwidth=1.0e3,
                     max_power=1.5, min_power=1.0e-03, max_energy=2.0e2, iteration=args.max_steps,
                     curr_fl_task=args.curr_fl_task, is_noniid=args.is_noniid)
    maddpg = MADDPG(device=device, num_agents=args.n_index,
                    state_dim=args.state_dim, action_dim=3)
    best_error_rate = 1.0
    for episode in range(args.num_episodes):
        states = env.reset()
        episode_rewards = np.zeros(env.num_agents)
        is_selected_cnt_episode = np.zeros(env.num_agents)
        # print(f"Episode {episode + 1}")
        for step in tqdm(range(args.max_steps)):
            # print(f"Episode {episode + 1}, Step {step + 1}")
            actions = [maddpg.actors[i](torch.tensor(states[i], dtype=torch.float32).to(
                device)).detach().cpu().numpy() for i in range(env.num_agents)]
            next_states, rewards, error_rate, bandwidthes, powers, is_selected_cnt, done = env.step(
                step, actions, writer, episode)
            for i in range(env.num_agents):
                maddpg.replay_buffer.add(
                    (states[i], actions[i], rewards[i], next_states[i]))
                episode_rewards[i] += rewards[i]

            states = next_states
            print('is_selected_cnt=', is_selected_cnt)
            is_selected_cnt_episode += is_selected_cnt
            # print(f"Episode: {episode}, Step: {step + 1}, Rewards: {np.sum(rewards)}, Error Rate: {error_rate}, Bandwidth: {np.average(bandwidthes)}, Power: {np.average(powers)}")
            if args.tensorboard:
                writer.add_scalar(
                    f'Rewards/ep_{episode}', np.sum(rewards), step + 1)
                for i in range(env.num_agents):
                    writer.add_scalar(
                        f'Bandwidth/ep_{episode}_agent_{i}', bandwidthes[i], step + 1)
                    writer.add_scalar(
                        f'Power/ep_{episode}_agent_{i}', powers[i], step + 1)

            if len(maddpg.replay_buffer.buffer) > args.maddpg_batch_size:
                maddpg.update(args.maddpg_batch_size)

            if done:
                break

        print(f'episode,= {episode} selected cnt = {is_selected_cnt_episode}')

        reward_record = np.sum(episode_rewards)
        error_rate = predict_by_global_model(gnet=env.global_net,
                                             data=env.test_set,
                                             targets=env.test_set.targets,
                                             metric=env.final_metric,
                                             nsamples=env.n_test_samples,
                                             device=device)
        if best_error_rate > error_rate:
            best_error_rate = error_rate
            if not os.path.exists(args.chkpt_dir):
                os.makedirs(args.chkpt_dir)
            maddpg.save_checkpoint(args.chkpt_dir)

        if args.tensorboard:
            writer.add_scalar('TotalRewards', reward_record, episode + 1)
            writer.add_scalar('Error_rate_acc', error_rate, episode + 1)

        print('Ep: {} sum_eward: {}, {} : {}'.format(
            episode + 1, reward_record, env.final_metric, error_rate))
        print('========================================================================')


if __name__ == "__main__":
    hyper_paras = hyper_parameters()
    parse_args = hyper_paras.parse_args_maddpg()
    train(parse_args)
