import os
import json
import re

import numpy as np
import scipy.io as sio

from dataset.utils.dataset_utils import check, separate_data, save_file


def _locations_to_locname(location):
    p_name, v_name, source_name = re.match(r".+?p(.+?)/v(.+?)/source(.+?)", location).groups()
    return f"p{p_name}_v{v_name}_source{source_name}"


def get_vipl_locations(vipl_root, train_mode="train"):
    """Load VIPL-HR sample paths using 5-fold split (fold1=test, folds2-5=train)."""
    fold_split_dir = os.path.join(vipl_root, "VIPL_fold")
    fold_list = []
    for i in range(1, 6):
        mat = sio.loadmat(os.path.join(fold_split_dir, f"fold{i}.mat"))
        fold_list.append(mat[f"fold{i}"].reshape(-1))

    fold = np.concatenate(fold_list[1:]) if train_mode == "train" else fold_list[0]
    p_lists = sorted([f"p{i}" for i in fold])

    # Corrupted samples: missing waveform or frames
    corrupted = {
        os.path.join(vipl_root, "p32/v7/source3"),
        os.path.join(vipl_root, "p45/v1/source2"),
        os.path.join(vipl_root, "p19/v2/source2"),
    }

    locations = []
    for p_name in p_lists:
        p_root = os.path.join(vipl_root, p_name)
        for v_name in sorted(os.listdir(p_root)):
            v_root = os.path.join(p_root, v_name)
            source_lists = sorted(
                [s for s in os.listdir(v_root) if s != "source4"]
            )
            for source_name in source_lists:
                loc = os.path.join(v_root, source_name)
                if loc not in corrupted:
                    locations.append(loc)
    return locations


def generate_dataset(data_root, vipl_root, alpha, num_clients, partition="dir"):
    """Partition VIPL-HR for label-skew federated learning.

    Args:
        data_root: Output directory for generated splits.
        vipl_root: Root directory of preprocessed VIPL-HR dataset.
        alpha: Dirichlet concentration parameter (smaller = more heterogeneous).
        num_clients: Number of federated clients.
        partition: Partitioning strategy ('dir' or 'pat').
    """
    dir_path = os.path.join(data_root, f"nc_{num_clients}alpha_{alpha}_label_skew")
    os.makedirs(dir_path, exist_ok=True)

    config_path = os.path.join(dir_path, "config.json")
    train_path = os.path.join(dir_path, "train") + "/"
    test_path = os.path.join(dir_path, "test") + "/"

    trainset = get_vipl_locations(vipl_root, "train")
    testset = get_vipl_locations(vipl_root, "test")
    video_2_HR = json.load(open(os.path.join(vipl_root, "loc_hr_pairs.json")))

    if check(config_path, train_path, test_path, num_clients, niid=True, balance=False, partition=partition):
        return

    def collect(locations):
        locs, hrs = [], []
        for loc in locations:
            locs.append(loc)
            hrs.append(video_2_HR[_locations_to_locname(loc)])
        return np.array(locs), np.array(hrs)

    train_locs, train_hrs = collect(trainset)
    test_locs, test_hrs = collect(testset)

    num_classes = len(set(train_hrs))
    print(f"Number of HR classes: {num_classes}")

    train_X, train_y, train_stat = separate_data(
        (train_locs, train_hrs), num_clients, num_classes,
        niid=True, balance=False, partition=partition, alpha=alpha,
    )
    test_X, test_y, test_stat = separate_data(
        (test_locs, test_hrs), num_clients, num_classes,
        niid=True, balance=False, partition=partition, alpha=alpha,
    )

    train_data = [{"x": np.array(x), "y": np.array(y)} for x, y in zip(train_X, train_y)]
    test_data = [{"x": np.array(x), "y": np.array(y)} for x, y in zip(test_X, test_y)]

    save_file(config_path, train_path, test_path, train_data, test_data,
              num_clients, num_classes, train_stat, test_stat,
              niid=True, balance=False, partition=partition)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Output directory for splits")
    parser.add_argument("--vipl_root", type=str, required=True, help="VIPL-HR preprocessed root")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--partition", type=str, default="dir", choices=["dir", "pat"])
    args = parser.parse_args()
    generate_dataset(args.data_root, args.vipl_root, args.alpha, args.num_clients, args.partition)
