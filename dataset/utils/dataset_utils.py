import os

import ujson
import numpy as np

_BATCH_SIZE = 4


def check(config_path, train_path, test_path, num_clients,
          niid=False, balance=True, partition=None):
    """Return True if a matching dataset split already exists on disk."""
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = ujson.load(f)
        if (config["num_clients"] == num_clients
                and config["non_iid"] == niid
                and config["balance"] == balance
                and config["partition"] == partition
                and config["batch_size"] == _BATCH_SIZE):
            print("Dataset already generated.")
            return True

    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    return False


def separate_data(data, num_clients, num_classes,
                  niid=False, balance=False, partition=None,
                  class_per_client=None, alpha=0.1):
    """Distribute data samples across clients.

    Supports three partitioning strategies:
    - 'pat': pathological (class-based, each client gets class_per_client classes)
    - 'dir': Dirichlet distribution (smooth non-IID)
    - 'exdir': extreme Dirichlet (stronger heterogeneity)
    """
    dataset_content, dataset_label = data
    X = [[] for _ in range(num_clients)]
    y = [[] for _ in range(num_clients)]
    statistic = [[] for _ in range(num_clients)]

    train_ratio = 0.8
    least_samples = int(min(
        _BATCH_SIZE / (1 - train_ratio),
        len(dataset_label) / num_clients / 2
    ))
    dataidx_map = {}

    if not niid:
        partition = "pat"
        class_per_client = num_classes

    if partition == "pat":
        idxs = np.arange(len(dataset_label))
        idx_for_each_class = [idxs[dataset_label == i] for i in range(num_classes)]
        class_num_per_client = [class_per_client] * num_clients

        for i in range(num_classes):
            selected = [c for c in range(num_clients) if class_num_per_client[c] > 0]
            if not selected:
                break
            selected = selected[:int(np.ceil(num_clients / num_classes * class_per_client))]
            n_all = len(idx_for_each_class[i])
            n_sel = len(selected)
            num_per = n_all / n_sel
            if balance:
                counts = [int(num_per)] * (n_sel - 1)
            else:
                counts = np.random.randint(
                    max(num_per / 10, least_samples / num_classes), num_per, n_sel - 1
                ).tolist()
            counts.append(n_all - sum(counts))
            idx = 0
            for client, cnt in zip(selected, counts):
                chunk = idx_for_each_class[i][idx:idx + cnt]
                dataidx_map[client] = (
                    np.append(dataidx_map[client], chunk, axis=0)
                    if client in dataidx_map else chunk
                )
                idx += cnt
                class_num_per_client[client] -= 1

    elif partition == "dir":
        N = len(dataset_label)
        try_cnt = 0
        min_size = 0
        while min_size < least_samples:
            if try_cnt > 0:
                print(f"Retry allocation (attempt {try_cnt + 1}): min size {min_size} < {least_samples}")
            idx_batch = [[] for _ in range(num_clients)]
            for k in range(40, 140):
                idx_k = np.where(dataset_label == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                proportions = np.array([
                    p * (len(idx_j) < N / num_clients)
                    for p, idx_j in zip(proportions, idx_batch)
                ])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [
                    idx_j + idx.tolist()
                    for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))
                ]
                min_size = min(len(b) for b in idx_batch)
            try_cnt += 1
        for j in range(num_clients):
            dataidx_map[j] = idx_batch[j]

    elif partition == "exdir":
        C = class_per_client
        min_require_size_per_label = max(C * num_clients // num_classes // 2, 1)
        clientidx_map = {}
        min_size_per_label = 0
        while min_size_per_label < min_require_size_per_label:
            for k in range(num_classes):
                clientidx_map[k] = []
            for i in range(num_clients):
                for k in np.random.choice(num_classes, C, replace=False):
                    clientidx_map[k].append(i)
            min_size_per_label = min(len(clientidx_map[k]) for k in range(num_classes))

        N = len(dataset_label)
        min_size = 0
        while min_size < 10:
            idx_batch = [[] for _ in range(num_clients)]
            for k in range(num_classes):
                idx_k = np.where(dataset_label == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                proportions = np.array([
                    p * (len(idx_j) < N / num_clients and j in clientidx_map[k])
                    for j, (p, idx_j) in enumerate(zip(proportions, idx_batch))
                ])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                if proportions[-1] != len(idx_k):
                    for w in range(clientidx_map[k][-1], num_clients - 1):
                        proportions[w] = len(idx_k)
                idx_batch = [
                    idx_j + idx.tolist()
                    for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))
                ]
                min_size = min(len(b) for b in idx_batch)
        for j in range(num_clients):
            np.random.shuffle(idx_batch[j])
            dataidx_map[j] = idx_batch[j]

    else:
        raise NotImplementedError(f"Partition strategy '{partition}' is not implemented.")

    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]
        for label in np.unique(y[client]):
            statistic[client].append((int(label), int(np.sum(y[client] == label))))
        print(f"Client {client} | samples={len(X[client])} | labels={np.unique(y[client])}")

    return X, y, statistic


def save_file(config_path, train_path, test_path, train_data, test_data,
              num_clients, num_classes, train_statistic, test_statistic,
              niid=False, balance=True, partition=None):
    config = {
        "num_clients": num_clients,
        "num_classes": num_classes,
        "non_iid": niid,
        "balance": balance,
        "partition": partition,
        "batch_size": _BATCH_SIZE,
        "label_distribution": (train_statistic, test_statistic),
    }
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    for idx, d in enumerate(train_data):
        with open(os.path.join(train_path, f"{idx}.npz"), "wb") as f:
            np.savez_compressed(f, data=d)
    for idx, d in enumerate(test_data):
        with open(os.path.join(test_path, f"{idx}.npz"), "wb") as f:
            np.savez_compressed(f, data=d)
    with open(config_path, "w") as f:
        ujson.dump(config, f)
    print("Dataset saved.")
