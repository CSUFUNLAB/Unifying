import pickle
import copy
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from fl_model import utils
from fl_model.federated import init_learning_models, train_local_models, aggregate_global_model, \
    predict_by_global_model, add_ni_noise, data_partition_dir
from fl_model.mnist_model import MNISTModel
from util.utils import determine_place, load_data


def generate_constrained_random_numbers(num_agents, total_sum, min_val=100, max_val=None):
    # 如果没有指定 max_val，默认设置为 min_val + (total_sum / num_agents) * 2（避免过大）
    if max_val is None:
        max_val = min_val + int((total_sum / num_agents) * 2)

    # 生成 Dirichlet 分布的随机数（总和=1）
    weights = np.random.RandomState(42).dirichlet(np.ones(num_agents))

    # 计算每个数的初始值（在 [min_val, max_val) 范围内）
    numbers = min_val + (max_val - min_val) * weights

    # 调整总和为 total_sum
    current_sum = np.sum(numbers)
    numbers = (numbers / current_sum) * total_sum

    # 四舍五入并转换为整数
    numbers = np.round(numbers).astype(int)

    # 修正总和误差（可能差 ±1）
    diff = total_sum - np.sum(numbers)
    if diff != 0:
        numbers[-1] += diff  # 在最后一个数上调整

    # 确保所有数 >= min_val
    for i in range(num_agents):
        if numbers[i] < min_val:
            numbers[i] = min_val

    return numbers


def calculate_sla_violation_rate(y_pred, alpha, beta):
    """
    计算SLA违反率

    参数:
    y_pred -- 预测值，形状为 (D_n,) 的数组，其中 D_n 是样本数
    alpha -- SLA的下限 [
    beta -- SLA的上限 ]

    返回:
    SLA违反率 ν_k,n
    """
    # 计算是否违反SLA的指示函数
    violation_indicator = np.logical_or(
        y_pred < alpha, y_pred > beta).astype(int)

    # 计算违反率
    sla_violation_rate = np.sum(violation_indicator) / len(y_pred)

    return sla_violation_rate


class WirelessFL:
    def __init__(self, device, data, num_agents, state_dim, max_bandwidth, min_bandwidth, max_power, min_power,
                 max_energy, iteration=100, curr_fl_task='', is_noniid=False):
        self.trans_power = np.array(
            data['All_clients_transmission_power_info'])
        self.server_trans_power = 100 * self.trans_power
        self.Gaussian_noise = 1.0e-08
        self.upload_data_size = 5.0e4
        self.download_data_size = 1.0e4
        self.channel_gain = np.array(data['G'])
        # self.bandwidth = np.array(data['All_clients_bandwidth_info'])
        self.data_set = np.array(list(data['All_clients_dataset_info']))
        self.cpu_freq = np.array(data['f'])[0]  # unit: Hz
        self.cpu_cycles = 20
        self.capacitance_coefficient = 1.0e-28
        self.number_of_local_epochs = 1
        self.state = None
        self.last_state_bandwidth = None
        self.num_agents = num_agents
        self.max_bandwidth = max_bandwidth
        self.min_bandwidth = min_bandwidth
        self.bandwidth_base_number = determine_place(self.max_bandwidth)
        self.max_power = max_power
        self.min_power = min_power
        self.last_state_power = None
        self.last_state_accuracy = None
        self.last_state_gradient_norm = None
        self.init_gradient_norm = 1
        self.last_error_rate = np.random.rand(1)
        self.max_energy = max_energy

        # [delay, energy, self.channel_gain[t, i], client_selection, accuracy_change, gradient_magnitude, new_accuracy]
        self.state_dim = state_dim

        # Federated Learning Data
        self.device = device
        # self.train_data, self.test_data = load_data()
        # self.client_datasets = self.split_data()
        # self.global_model = None

        # FL configuration
        if 'mnist' in curr_fl_task.lower():
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = 'err_rate'
            self.n_test_samples = 1000
            # self.train_set.data.shape=torch.Size([60000, 28, 28])
            self.datanumber = (np.random.RandomState(42).randint(
                100, 1000, self.num_agents) / 5).astype(int)
            # self.datanumber = np.array([(60000//self.num_agents) for _ in range(self.num_agents)])
            self.in_size = 784
            self.out_size = 10
            self.numberofneuron = 128
            self.iter_iters = 5
            self.batch_size_train = 16
            self.train_set, self.test_set = utils.load_mnist('data/')
            self.fl_model = 'fnn'
            self.iter_epochs = 1
            # indice_type = 2 表示事先切分好Client的数据 indice_type = 1 表示按照datanumber进行划分Client数据集
            self.indice_type = 1

            if is_noniid:
                print('Non-IID data generation (MNIST)')
                dnum_sim = (np.random.RandomState(42).randint(
                    100, 1000, num_agents) * 5).astype(int)
                k_weights_noise = np.log(dnum_sim.max() / dnum_sim) + 1
                k_weights_noise = k_weights_noise / k_weights_noise.sum()

                niid_type = 'dir'  # {dir, gaus}
                if niid_type == 'gaus':
                    p_list = [500]  # [0, 100, 500, 1000]
                elif niid_type == 'dir':
                    p_list = [1]  # , 0.75, 0.5]
                else:
                    raise
                # # process local data: add noise to make it non-iid

                for p_niid in p_list:
                    # print(p_niid)
                    # load datasets and manipulate noise
                    train_set = self.train_set
                    train_sets = []
                    for user in range(num_agents):
                        d_indices = torch.arange(
                            sum(self.datanumber[:user]), sum(self.datanumber[:user + 1]))
                        train_sets.append(
                            torch.utils.data.Subset(train_set, d_indices))

                    # add noise
                    if niid_type == 'gaus':
                        train_sets = add_ni_noise(
                            train_sets, self.datanumber, p_niid, k_weights_noise, seed=123)
                    elif niid_type == 'dir':
                        train_datas, train_labels, statistic = data_partition_dir(
                            train_set, self.datanumber, 10, alpha=p_niid, seed=123
                        )
                        for u in range(num_agents):
                            train_sets[u].dataset.data[train_sets[u].indices] = train_datas[u]
                            train_sets[u].dataset.targets[train_sets[u].indices] = train_labels[u]
                    self.train_set = train_sets

        elif 'cifar10' in curr_fl_task.lower():
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = 'acc'
            self.n_test_samples = 1000
            self.datanumber = (np.random.RandomState(42).randint(
                100, 4000, self.num_agents) / 5).astype(int)
            self.in_size = 3
            self.out_size = 10
            self.numberofneuron = 50
            self.iter_iters = 5
            self.batch_size_train = 32
            self.train_set, self.test_set = utils.load_cifar10('data/')
            self.fl_model = 'cnn'
            self.iter_epochs = 1
            # indice_type = 2 表示事先切分好Client的数据 indice_type = 1 表示按照datanumber进行划分Client数据集
            self.indice_type = 1
        elif 'airq' in curr_fl_task.lower():
            self.learning_rate = 8e-4
            self.loss_function = nn.MSELoss
            self.optim_function = torch.optim.Adam
            self.init_func = None
            self.final_metric = 'rmse'
            self.n_test_samples = 1000
            self.datanumber = (np.random.RandomState(42).randint(
                100, 1000, self.num_agents) / 5).astype(int)
            self.in_size = 8
            self.out_size = 1
            self.numberofneuron = 50
            self.iter_iters = 5
            self.batch_size_train = 40
            self.fl_model = 'fnn'
            self.iter_epochs = 1

            class AirQualityDataset(torch.utils.data.Dataset):
                """Face Landmarks dataset."""

                def __init__(self, x, y):
                    """
                    Args:
                        csv_file (string): Path to the csv file with annotations.
                        root_dir (string): Directory with all the images.
                        transform (callable, optional): Optional transform to be applied
                            on a sample.
                    """
                    self.data = x
                    self.targets = y

                def __len__(self):
                    return len(self.data)

                def __getitem__(self, idx):
                    return self.data[idx], self.targets[idx]

            data_all = pickle.load(
                open('./datasets/AirQualityUCI_proccessed.p', 'rb'))
            self.train_set = AirQualityDataset(
                data_all['X_train'], data_all['y_train'])  # training data
            self.test_set = AirQualityDataset(
                data_all['X_test'], data_all['y_test'])  # test data
            # indice_type = 2 表示事先切分好Client的数据 indice_type = 1 表示按照datanumber进行划分Client数据集
            self.indice_type = 2
        elif 'tmd' in curr_fl_task.lower():
            self.learning_rate = 1e-3
            self.loss_function = nn.CrossEntropyLoss
            self.optim_function = torch.optim.Adam
            self.init_func = utils.initnw
            self.final_metric = 'acc'
            self.n_test_samples = 1000
            self.in_size = 13
            self.out_size = 5
            self.numberofneuron = 128
            self.iter_iters = 5
            self.batch_size_train = 32
            self.fl_model = 'gru'
            self.iter_epochs = 1

            class TMDDataset(torch.utils.data.Dataset):
                """Face Landmarks dataset."""

                def __init__(self, x, y):
                    """
                    Args:
                        csv_file (string): Path to the csv file with annotations.
                        root_dir (string): Directory with all the images.
                        transform (callable, optional): Optional transform to be applied
                            on a sample.
                    """
                    self.data = torch.tensor(x, dtype=torch.float32).unsqueeze(
                        1) if not torch.is_tensor(x) else x.float()
                    self.targets = torch.tensor(
                        y, dtype=torch.int64) if not torch.is_tensor(y) else y.int()

                def __len__(self):
                    return len(self.data)

                def __getitem__(self, idx):
                    return self.data[idx], self.targets[idx]

            data_all = pickle.load(open('data/TMD/tmd_dict.pickle', 'rb'))

            # self.train_set = TMDDataset(data_all['train_x'], data_all['train_y'])  # training data
            dataset = TMDDataset(
                data_all['train_x'], data_all['train_y'])  # training data
            # 分层抽样划分（严格IID）
            client_datasets = []
            remaining_indices = np.arange(len(dataset))
            remaining_targets = data_all['train_y']
            for i in range(self.num_agents):
                if i < self.num_agents - 1:
                    # 计算当前客户端应分到的样本数
                    split_size = len(dataset) // self.num_agents
                    # 分层抽样（stratify=remaining_targets保证分布一致）
                    idx, remaining_indices, _, remaining_targets = train_test_split(
                        remaining_indices,
                        remaining_targets,
                        test_size=len(remaining_indices) - split_size,
                        stratify=remaining_targets
                    )
                else:
                    # 最后一个客户端取剩余数据
                    idx = remaining_indices
                client_datasets.append(torch.utils.data.Subset(dataset, idx))
            # 验证客户端分布
            # for i, client_data in enumerate(client_datasets):
            #     client_labels = [dataset.targets[idx] for idx in client_data.indices]
            #     label_dist = np.bincount(client_labels, minlength=5)
            #     print(f"Client {i}: size={len(client_data)}, labels={label_dist}")

            self.train_set = torch.utils.data.ConcatDataset(client_datasets)

            self.test_set = TMDDataset(
                data_all['test_x'], data_all['test_y'])  # test data
            # TODO init_tmd
            # self.datanumber = (np.random.RandomState(42).randint(100, 1000, self.num_agents) / 5).astype(int)
            # self.datanumber = np.array([(len(self.train_set)//self.num_agents) for _ in range(self.num_agents)])
            self.datanumber = np.array(
                [(len(self.train_set) // self.num_agents) for _ in range(self.num_agents)])
            # self.datanumber = generate_constrained_random_numbers(self.num_agents, total_sum=4125, min_val=50, max_val=1000)
            # indice_type = 2 表示事先切分好Client的数据 indice_type = 1 表示按照datanumber进行划分Client数据集
            self.indice_type = 2
        else:
            raise
        self.nets, self.global_net = None, None
        self.success_mat = np.zeros((iteration, self.num_agents))
        self.reset()

    def split_data(self):
        # Split training data among clients
        client_datasets = random_split(self.train_data, [len(
            self.train_data) // self.num_agents] * self.num_agents)
        return client_datasets

    def reset(self):
        # Initialize global model
        # self.global_model = MNISTModel(self.device)
        self.nets, self.global_net = init_learning_models(nuser=self.num_agents,
                                                          isize=self.in_size,
                                                          hsize=self.numberofneuron,
                                                          osize=self.out_size,
                                                          lrate=self.learning_rate,
                                                          lossfunc=self.loss_function,
                                                          optimizer=self.optim_function,
                                                          initfunc=self.init_func,
                                                          seed=1234,
                                                          fl_model=self.fl_model,
                                                          device=self.device
                                                          )
        # Initialize state: [delay, energy, self.channel_gain[t, i], accuracy_change, gradient_magnitude]
        self.state = np.zeros((self.num_agents, self.state_dim))
        self.state[:, 1] = self.max_energy  # Initialize energy
        self.last_state_bandwidth = np.random.uniform(self.min_bandwidth, self.max_bandwidth, self.num_agents)
        self.last_state_power = np.random.uniform(self.min_power, self.max_power, self.num_agents)
        self.last_state_accuracy = np.ones(self.num_agents)
        self.last_state_gradient_norm = self.init_gradient_norm * np.ones(self.num_agents)
        return self.state

    def local_train(self, client_id):
        dataset = self.client_datasets[client_id]
        dataloader = DataLoader(dataset, batch_size=128,
                                shuffle=True, pin_memory=True)
        model = MNISTModel(self.device)
        model.load_state_dict(self.global_model.state_dict())
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        loss_fn = nn.CrossEntropyLoss()

        # Simulate multiple rounds of local training
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        gradient_norms = []  # Store norms for each batch across all epochs

        for epoch in range(self.number_of_local_epochs):  # Outer loop for epochs
            epoch_loss = 0  # Track loss for the current epoch
            epoch_correct = 0  # Track correct predictions for the current epoch
            epoch_samples = 0  # Track total samples for the current epoch

            for data, target in dataloader:  # Inner loop for batches
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                loss.backward()

                # Calculate gradient norm for this batch
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(
                            2)  # L2 norm of the gradient
                        total_norm += param_norm.item() ** 2
                # Append batch-wise gradient norm
                gradient_norms.append(total_norm ** 0.5)

                optimizer.step()

                # Accumulate statistics for this batch
                epoch_loss += loss.item()
                epoch_correct += (output.argmax(dim=1) == target).sum().item()
                epoch_samples += target.size(0)

            # Print epoch-wise stats (optional)
            # print(f"Client: {client_id}, Epoch {epoch + 1}/{self.number_of_local_epochs}: Loss={epoch_loss / epoch_samples:.4f}, Accuracy={epoch_correct / epoch_samples:.4f}")

            # Accumulate global stats
            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

        # Calculate final stats across all epochs
        final_accuracy = total_correct / total_samples  # Overall accuracy
        # Average gradient norm across all batches
        avg_gradient_norm = np.mean(gradient_norms)

        return model.state_dict(), final_accuracy, avg_gradient_norm

    def aggregate_models(self, client_models):
        global_dict = self.global_model.state_dict()
        # Only aggregate models for selected clients
        client_ids = client_models.keys()  # Get keys from client_models
        for key in global_dict.keys():
            global_dict[key] = torch.stack(
                [client_models[client][key] for client in client_ids]).mean(0)
        self.global_model.load_state_dict(global_dict)

    def test_fl_performance(self):
        self.global_model.eval()
        test_loader = DataLoader(self.test_data, batch_size=32, shuffle=True)
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                correct += (output.argmax(dim=1) == target).sum().item()
                total += target.size(0)
        return 1 - correct / total

    def step(self, t, actions, writer=None, episode=None):
        next_states = []
        # alpha1, alpha2, alpha3, alpha4, alpha5 = 0.2, 0.2, 0.2, 0.2, 0.2
        alpha1, alpha2, alpha3, alpha4, alpha5 = 1.0, -0.1, -0.2, -0.5, -1.0
        lambda1 = 0.2
        b_alpha1, b_alpha2 = -5, -7
        p_beta1, p_beta2 = -0.2, -0.1
        Phi_min = 10
        omega1, omega2, omega3 = 0.5, 0.3, 0.2  # 权重参数（根据实际情况调整）
        bandwidthes = []
        powers = []
        all_client_is_done = 0
        is_selected_cnt = np.zeros(self.num_agents)
        agent_info = {}
        for i, action in enumerate(actions):
            act_bandwidth, act_power, client_selection = action

            # [delay, energy, self.channel_gain[t, i], accuracy_change, gradient_magnitude]
            # State transition based on the POMDP design
            act_bandwidth *= self.bandwidth_base_number
            # accuracy_change, gradient_magnitude
            act_bandwidth_number = (b_alpha1 * self.state[i][3] + b_alpha2 * self.state[i][
                4]) * self.bandwidth_base_number / 100
            # if act_bandwidth_number != 0:
            #     print(f'act_bandwidth_number is not zero,is={act_bandwidth_number}')
            bandwidth = act_bandwidth + act_bandwidth_number
            bandwidth = np.clip(bandwidth, self.min_bandwidth, self.max_bandwidth)

            bandwidth_state = act_bandwidth
            bandwidth_state = np.clip(bandwidth_state, self.min_bandwidth, self.max_bandwidth)
            bandwidthes.append(bandwidth_state)
            # if bandwidth_state != bandwidth:
            #     print('bandwidth has changed')

            # accuracy_change, gradient_magnitude
            power = act_power + p_beta1 * self.state[i][3] + p_beta2 * self.state[i][4]
            power = np.clip(power, self.min_power, self.max_power)

            power_state = act_power
            power_state = np.clip(power_state, self.min_power, self.max_power)
            powers.append(power_state)

            # if power != power_state:
            #     print('power has changed')

            signal_to_noise_ratio = (power * self.channel_gain[t, i]) / (self.Gaussian_noise * bandwidth)
            log_input = np.maximum(1e-9, 1 + signal_to_noise_ratio)  # 确保 log_input > 0

            total_energy = self.max_energy
            energy_cmp = self.number_of_local_epochs * self.capacitance_coefficient * \
                         self.cpu_cycles * \
                         self.data_set[t, i] * (self.cpu_freq[i] ** 2)  # 公式4、5
            # energy_up = (power * self.upload_data_size) / self.bandwidth[t, i] * np.log2(1 + (power *
            # self.channel_gain[t, i]) / (self.Gaussian_noise * self.bandwidth[t, i]))  # 公式10
            energy_up = (power * self.upload_data_size) / bandwidth * np.log2(log_input)  # 计算公式10（能量消耗）
            energy = (energy_cmp + energy_up)

            residual_energy = total_energy - energy
            # print(f"Client {i + 1},energy: {energy}, Residual Energy: {residual_energy}, energy_up: {energy_up},
            # energy_cmp: {energy_cmp}")

            time_train = self.number_of_local_epochs * self.cpu_cycles * self.data_set[t, i] / self.cpu_freq[i]  # 公式3
            snr_server = (self.server_trans_power[t, i] * self.channel_gain[t, i]) / (
                    self.Gaussian_noise * bandwidth)
            time_down = self.download_data_size / bandwidth * np.log2(np.maximum(1e-9, 1 + snr_server))  # 公式8、7
            # time_up = self.upload_data_size / self.bandwidth[t, i] * np.log2(1 + (power * self.channel_gain[t,
            # i]) / (self.Gaussian_noise * self.bandwidth[t, i]))  # 公式9、6
            time_up = self.upload_data_size / bandwidth * np.log2(log_input)  # 计算公式9/6（上传时间）
            delay = time_train + time_down + time_up

            if writer is not None:
                writer.add_scalar(f'Delay/ep_{episode}_agent_{i}', delay, t + 1)
                writer.add_scalar(
                    f'Energy/ep_{episode}_agent_{i}', energy, t + 1)
            # print(f"Client {i + 1}, Delay: {delay},bandwidth:{bandwidth},  time_train: {time_train}, time_down: {
            # time_down}, time_up: {time_up}")

            # 计算selected_i
            f_compute = 1 / time_train  # 计算能力函数
            f_bandwidth = bandwidth / self.max_bandwidth  # 带宽函数
            f_energy = energy / self.max_energy  # 能耗函数
            # 计算综合能力 Φ_i
            Phi_i = omega1 * f_compute + omega2 * f_bandwidth + omega3 * f_energy
            # 根据阈值计算 Selected_i
            selected_i = 1 if Phi_i >= Phi_min else 0

            selection_flag = 0 if client_selection > 0.5 else 1  # todo test <=0.5表示选中 >0.5表示没被选中
            client_selection_final = selection_flag and selected_i

            agent_info.setdefault('client_selected_final', [])
            if agent_info['client_selected_final']:
                if client_selection_final:
                    is_selected_cnt[i] += 1
                    agent_info['client_selected_final'].append(client_selection)
                else:
                    agent_info['client_selected_final'].append(0)
            else:
                if client_selection_final:
                    is_selected_cnt[i] += 1
                    agent_info['client_selected_final'] = [client_selection]
                else:
                    agent_info['client_selected_final'] = [0]

            r2_part = lambda1 * np.log2(
                np.maximum(1e-9, 1 + ((power * self.channel_gain[t, i]) / self.Gaussian_noise)))  # 梯度震荡抑制
            agent_info.setdefault('r2_part', [])
            if agent_info['r2_part']:
                agent_info['r2_part'].append(r2_part)
            else:
                agent_info['r2_part'] = [r2_part]

            r3 = -(abs(act_power - self.last_state_power[i]) + abs(
                act_bandwidth - self.last_state_bandwidth[i]) / self.bandwidth_base_number)  # 资源利用效率
            agent_info.setdefault('r3', [])
            if agent_info['r3']:
                agent_info['r3'].append(r3)
            else:
                agent_info['r3'] = [r3]

            r4 = -np.var(self.state[:, 3])  # 训练公平性
            agent_info.setdefault('r4', [])
            if agent_info['r4']:
                agent_info['r4'].append(r4)
            else:
                agent_info['r4'] = [r4]

            r5 = -1 if energy < self.max_energy * 0.1 else 0  # 系统可靠性
            agent_info.setdefault('r5', [])
            if agent_info['r5']:
                agent_info['r5'].append(r5)
            else:
                agent_info['r5'] = [r5]

            # 确保 energy 和 delay 不为零
            safe_energy = energy + 1e-6
            safe_delay = delay + 1e-6

            agent_info.setdefault('energy', [])
            if agent_info['energy']:
                agent_info['energy'].append(safe_energy)
            else:
                agent_info['energy'] = [safe_energy]

            agent_info.setdefault('delay', [])
            if agent_info['delay']:
                agent_info['delay'].append(safe_delay)
            else:
                agent_info['delay'] = [safe_delay]

            if residual_energy <= 0:
                all_client_is_done += 1

            self.last_state_power[i] = power_state
            self.last_state_bandwidth[i] = bandwidth_state

            next_state = [delay, energy, self.channel_gain[t, i], 0, 0]
            next_states.append(next_state)

        # test_indices = np.arange(1000)
        # test_loader = torch.utils.data.DataLoader(
        #     torch.utils.data.Subset(self.test_set, test_indices), batch_size=1000, shuffle=False
        # ) # this is for test when coding
        # FL
        # TODO train_local_models
        self.nets, self.success_mat[t], accuracies, gradient_norms = train_local_models(
            qvals=agent_info['client_selected_final'],
            usvec=self.success_mat[t],
            dnums=self.datanumber,
            bsize=self.batch_size_train,
            data=self.train_set,
            lnets=self.nets,
            gnet=self.global_net,
            epochs=self.number_of_local_epochs,
            # it_per_ep=self.iter_iters,
            first_iter=t == 0,
            init_gradient_norm=self.init_gradient_norm,
            test_loader=None,
            indice_type=self.indice_type,
            device=self.device
        )
        # calculate the global model
        self.global_net, aflag = aggregate_global_model(self.success_mat[t], self.datanumber, self.nets,
                                                        self.global_net)

        # TODO 下发 global model 给每个客户端
        for i in range(len(self.nets)):
            self.nets[i] = copy.deepcopy(self.global_net)

        if aflag:
            # calculate the prediction errors at iteration i
            error_rate = predict_by_global_model(gnet=self.global_net,
                                                 data=self.test_set,
                                                 targets=self.test_set.targets,
                                                 metric=self.final_metric,
                                                 nsamples=self.n_test_samples,
                                                 device=self.device)

            print(f'{self.final_metric}:', error_rate)

        else:
            error_rate = self.last_error_rate

        if writer is not None:
            for i, acc in enumerate(accuracies):
                writer.add_scalar(f'Acc/ep_{episode}_agent_{i}', acc, t + 1)

        # rewards
        accuracies = np.array(accuracies)
        gradient_norms = np.array(gradient_norms)
        accuracy_change = abs(accuracies - self.last_state_accuracy)
        gradient_magnitude = abs(
            gradient_norms - self.last_state_gradient_norm)

        accuracy_term = accuracies / np.array(agent_info['energy'])
        delay_term = accuracies / np.array(agent_info['delay'])

        r1 = -(accuracy_change + lambda1 * np.array(agent_info['delay']))

        r2 = -(gradient_magnitude + agent_info['r2_part'])
        # SLA违反率
        bandwidth_sla_rate = calculate_sla_violation_rate(y_pred=self.bandwidth_base_number * np.array(
            [tuple_v[0] for tuple_v in actions]), alpha=self.min_bandwidth, beta=self.max_bandwidth)
        power_sla_rate = calculate_sla_violation_rate(y_pred=np.array(
            [tuple_v[1] for tuple_v in actions]), alpha=self.min_power, beta=self.max_power)
        # print(f'bandwidth_sla_rate={bandwidth_sla_rate}, power_sla_rate={power_sla_rate}')
        rewards = (alpha1 * r1 + alpha2 * r2 + alpha3 * np.array(agent_info['r3']) + alpha4 * np.array(
            agent_info['r3']) + alpha5 * np.array(
            agent_info['r5'])) + accuracy_term + delay_term - bandwidth_sla_rate - power_sla_rate

        # update state
        next_states = np.array(next_states)
        next_states[:, 3] = accuracy_term
        next_states[:, 4] = gradient_magnitude

        # update last state accuracy and gradient magnitude
        self.last_state_accuracy = accuracies
        self.last_state_gradient_norm = gradient_norms

        # check if all clients are done
        is_done = all_client_is_done == self.num_agents
        # if is_done:
        #     print(f"Training is done at step {t}")
        self.state = next_states
        self.last_error_rate = error_rate
        return self.state, rewards, error_rate, bandwidthes, powers, is_selected_cnt, is_done
