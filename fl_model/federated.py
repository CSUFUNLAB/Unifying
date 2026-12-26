import numpy as np
import torch
from torch import nn
import fl_model.sysmodels as sysm
import fl_model.utils as utils


def init_learning_models(nuser, isize, hsize, osize, lrate=1e-3,
                         lossfunc=nn.CrossEntropyLoss, optimizer=torch.optim.Adam, initfunc=None, seed=None, **kwargs):
    nets = []
    # initialize the neural network of each user and global
    for user in range(nuser + 1):
        net = sysm.patternnet(isize, hsize, osize,
                              learning_rate=lrate,
                              criterion=lossfunc,
                              optimizer=optimizer,
                              initFunc=initfunc,
                              seed=seed,
                              name_string=f'net{user}' if user < nuser else 'global',
                              fl_model=kwargs['fl_model'],
                              device=kwargs['device']
                              )
        nets.append(net)
    lnets, gnet = nets[:-1], nets[-1]
    return lnets, gnet


def train_local_models(qvals, usvec, dnums, bsize, data, lnets, gnet, epochs=1, it_per_ep=None, first_iter=False, init_gradient_norm=10, test_loader=None, indice_type=1, device=None):
    accs = []
    gradient_norms = []
    if indice_type == 2:
        indices = sliding_window_indices(total_length=len(data), window_size=2000, num_windows=len(usvec))

    for user in range(len(usvec)):
        # Binary selection indicator: 1 means selected, 0 means not selected
        if int(qvals[user]) == 0:
            accs.append(0.0)
            gradient_norms.append(float(init_gradient_norm))
            continue

        # Train each neural network:
        # Since each user is associated with a packet error rate, we randomly choose a value
        # If this value is larger than the packet error rate, then this user will join this FL iteration.
        if first_iter or np.random.rand(1) > 0:
            # if True:
            usvec[user] = 1  # join fl
            if isinstance(data, list):
                data_user = data[user]
            else:
                if indice_type == 2:
                    d_indices = torch.tensor(indices[user], dtype=torch.int64)
                else:
                    d_indices = torch.arange(sum(dnums[:user]), sum(dnums[:user + 1]))
                data_user = torch.utils.data.Subset(data, d_indices)
            train_loader = torch.utils.data.DataLoader(data_user, batch_size=bsize, shuffle=True)
            # Change each user' local FL model to global FL model
            lnets[user].model.load_state_dict(gnet.model.state_dict())

            # train local FL model of each user and record weights
            lnets[user], acc, gradient_norm = utils.train(
                lnets[user], train_loader, epochs=epochs, itmax=it_per_ep, test_loader=test_loader, device=device)

            # if user == 0:
            #     lnets[user].model.eval()
            #     with torch.no_grad():
            #         correct = 0
            #         total = 0
            #         for batch_X, batch_y in test_loader:
            #             outputs = lnets[user].model(batch_X)
            #             _, predicted = torch.max(outputs.data, 1)
            #             total += batch_y.size(0)
            #             correct += (predicted == batch_y).sum().item()
            #
            #         accuracy = 100 * correct / total
            #
            #         print(f"Test Accuracy: {accuracy:.2f}%")

            accs.append(acc)
            gradient_norms.append(gradient_norm)
        else:
            accs.append(0)
            gradient_norms.append(init_gradient_norm)
    return lnets, usvec, accs, gradient_norms


def aggregate_global_model(usvec, kweights, lnets, gnet):
    """
    Weighted FedAvg global model aggregation:
        w_global = sum_{n in S} D_n * w_n / sum_{n in S} D_n
    Includes all participating clients (including single-client and last-client cases)
    without mutating client model parameters in place.
    """
    finalb = np.where(np.asarray(usvec) > 0)[0]
    n_users = len(finalb)
    aflag = False

    if n_users > 0:
        weights = np.asarray([kweights[fj] for fj in finalb], dtype=np.float64)
        total_weight = float(weights.sum())
        if total_weight <= 0.0:
            return gnet, False

        ref_state = lnets[finalb[0]].model.state_dict()
        state_dict_new = {}
        for key, val in ref_state.items():
            if torch.is_floating_point(val):
                acc = torch.zeros_like(val, dtype=torch.float64)
                for fj, w in zip(finalb, weights):
                    param = lnets[fj].model.state_dict()[key].detach().to(torch.float64)
                    acc += param * (w / total_weight)
                state_dict_new[key] = acc.to(dtype=val.dtype)
            else:
                state_dict_new[key] = val.clone()

        gnet.model.load_state_dict(state_dict_new)
        aflag = True

    return gnet, aflag


def aggregate_global_model_2(device_select, lnets, gnet):
    # 将选中的用户的模型参数进行平均 device_select=[0,1,0,0,1,1,1,0,0,0]
    # number of users joining the curr iter
    finalb = np.where(device_select)[0]
    n_users = len(finalb)
    aflag = False
    if n_users > 0:
        state_dict_new = lnets[finalb[0]].model.state_dict()
        for jj, fj in enumerate(finalb):
            state_dict_curr = lnets[fj].model.state_dict()
            for key in state_dict_new:
                if jj == 0:
                    state_dict_new[key] = state_dict_curr[key] * 1
                else:
                    state_dict_new[key] += state_dict_curr[key]
        for key in state_dict_new:
            state_dict_new[key] /= n_users
        gnet.model.load_state_dict(state_dict_new)
        aflag = True
    return gnet, aflag


def predict_by_global_model(gnet, data, targets, metric, nsamples=1000, device=None):
    if isinstance(targets, list):
        targets = torch.tensor(targets).to(device)
    else:
        targets = targets.to(device)
    test_indices = np.arange(nsamples)
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(data, test_indices), batch_size=nsamples, shuffle=False
    )
    if metric == 'err_rate':
        pred = utils.predict(gnet.model, test_loader, 'pred', device=device)
        test_indices_ = targets[test_indices]
        diff = (pred - test_indices_).cpu().numpy()
        err = (diff != 0).mean()
    elif metric == 'rmse':
        pred = utils.predict(gnet.model, test_loader, 'logits', device=device)
        diff = (pred - targets[test_indices]).cpu().numpy()
        err = (diff ** 2).mean() ** .5
    elif metric == 'acc':
        pred = utils.predict(gnet.model, test_loader, 'pred', device=device)
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        indices_ = targets[test_indices]
        diff = (pred - indices_).cpu().numpy()
        err = (diff == 0).mean()
    else:
        raise
    return err


"""
Non-IID Fed Learning
"""


def data_partition_dir(dataset, dnumbers, num_classes, alpha=0.1, least_samples=10, seed=42):
    # https://github.com/IBM/probabilistic-federated-neural-matching/blob/master/experiment.py

    num_clients = len(dnumbers)
    num_total = sum(dnumbers)

    X = [[] for _ in range(num_clients)]
    y = [[] for _ in range(num_clients)]
    statistic = [[] for _ in range(num_clients)]

    dataset_content, dataset_label = dataset.data, dataset.targets

    dataidx_map = {}

    min_size = 0
    K = num_classes
    N = len(dataset_label)

    cnt = 0
    while min_size < least_samples:
        idx_batch = [[] for _ in range(num_clients)]
        for k in range(K):
            idx_k = np.where(dataset_label == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.RandomState(
                seed + cnt).dirichlet(np.repeat(alpha, num_clients))
            cnt += 1
            proportions = np.array([p * (len(idx_j) < N / num_clients)
                                    for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) *
                           len(idx_k)).astype(int)[:-1]
            idx_batch = [idx_j + idx.tolist() for idx_j,
            idx in zip(idx_batch, np.split(idx_k, proportions))]
            min_size = min([len(idx_j) for idx_j in idx_batch])

    for j in range(num_clients):
        # dataidx_map[j] = idx_batch[j]
        dataidx_map[j] = np.random.RandomState(
            seed + j).permutation(idx_batch[j])[:dnumbers[j]]

    # assign data
    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client] == i))))
    return X, y, statistic


def add_ni_noise(dss, dnums, scaler, sdvals=None, seed=0):
    # add normal noise to local workers
    if sdvals is None:
        sdvals = np.arange(1., len(dnums) + 1.)
    for u, sv in enumerate(sdvals):
        if isinstance(dss, list):
            data = dss[u].dataset.data[dss[u].indices].float()
            noise = scaler * sv * torch.normal(
                0, 1, data.shape, generator=torch.manual_seed(seed + u)
            )
            data = torch.clip(data + noise, min=data.min(), max=data.max())
            dss[u].dataset.data[dss[u].indices] = data.to(
                dss[u].dataset.data.dtype)  # don't need to worry about range (uint8)
        else:
            d_idx = torch.arange(sum(dnums[:u]), sum(dnums[:u + 1]))
            data = dss.data[d_idx].float()
            noise = scaler * sv * torch.normal(
                0, 1, data.shape, generator=torch.manual_seed(seed + u)
            )  # normal noise
            data = torch.clip(data + noise, min=data.min(), max=data.max())
            dss.data[d_idx] = data.to(dss.data.dtype)
    return dss


def sliding_window_indices(total_length=4125, window_size=2000, num_windows=40):
    indices = []
    for i in range(num_windows):
        start = i * (window_size // 2) % total_length  # 滑动步长为窗口大小的一半
        end = start + window_size
        if end > total_length:
            # 如果超出长度，循环取
            window = list(range(start, total_length)) + list(range(0, end - total_length))
        else:
            window = list(range(start, end))
        indices.append(window)
    return indices
