import os
import numpy as np

from dataset.utils.dataset_utils import check, save_file


def get_vipl_locations(vipl_root, train_mode="train"):
    import re, scipy.io as sio
    fold_split_dir = os.path.join(vipl_root, "VIPL_fold")
    fold_list = []
    for i in range(1, 6):
        mat = sio.loadmat(os.path.join(fold_split_dir, f"fold{i}.mat"))
        fold_list.append(mat[f"fold{i}"].reshape(-1))
    fold = np.concatenate(fold_list[1:]) if train_mode == "train" else fold_list[0]
    p_lists = sorted([f"p{i}" for i in fold])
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
            for source_name in sorted(s for s in os.listdir(v_root) if s != "source4"):
                loc = os.path.join(v_root, source_name)
                if loc not in corrupted:
                    locations.append(loc)
    return locations


def get_ubfc_locations(ubfc_root, train_mode="train"):
    """UBFC-rPPG: exclude subjects with corrupted HR labels."""
    invalid = {"subject11", "subject18", "subject20", "subject24"}
    subjects = sorted(s for s in os.listdir(ubfc_root) if s not in invalid)
    subjects = subjects[:30] if train_mode == "train" else subjects[30:]
    return [os.path.join(ubfc_root, s) for s in subjects]


def get_pure_locations(pure_root, train_mode="train"):
    train_sessions = {
        "06-01", "06-03", "06-04", "06-05", "06-06",
        "08-01", "08-02", "08-03", "08-04", "08-05", "08-06",
        "05-01", "05-02", "05-03", "05-04", "05-05", "05-06",
        "01-01", "01-02", "01-03", "01-04", "01-05", "01-06",
        "04-01", "04-02", "04-03", "04-04", "04-05", "04-06",
        "09-01", "09-02", "09-03", "09-04", "09-05", "09-06",
        "07-01", "07-02", "07-03", "07-04", "07-05", "07-06",
    }
    all_dates = sorted(os.listdir(pure_root))
    if train_mode == "train":
        dates = [d for d in all_dates if d in train_sessions]
    else:
        dates = [d for d in all_dates if d not in train_sessions]
    return [os.path.join(pure_root, d) for d in dates]


def get_cohface_locations(cohface_root, train_mode="train"):
    proto_file = os.path.join(cohface_root, "protocols", "all",
                              "train.txt" if train_mode == "train" else "test.txt")
    # Corrupted COHFACE samples
    corrupted = {("11", "2"), ("3", "2"), ("3", "3"), ("6", "2")}
    locations = []
    with open(proto_file) as f:
        for line in f:
            px, v_src = line.strip().split("/")[:2]
            if (px, v_src) not in corrupted:
                locations.append(os.path.join(cohface_root, px, v_src))
    return locations


def get_buaa_locations(buaa_root, train_mode="train"):
    """BUAA-VIDUE: skip low-light conditions (lux < 10)."""
    sub_list = sorted(os.listdir(buaa_root))
    sub_list = sub_list[:10] if train_mode == "train" else sub_list[10:]
    locations = []
    for sub in sub_list:
        sub_path = os.path.join(buaa_root, sub)
        for lux in sorted(os.listdir(sub_path)):
            if float(lux.split()[1]) >= 10:
                locations.append(os.path.join(sub_path, lux))
    return locations


# Map single-character dataset codes to loader functions and root-dir arg names
_DATASET_LOADERS = {
    "V": ("vipl_root", get_vipl_locations),
    "U": ("ubfc_root", get_ubfc_locations),
    "P": ("pure_root", get_pure_locations),
    "C": ("cohface_root", get_cohface_locations),
    "B": ("buaa_root", get_buaa_locations),
}


def generate_dataset(data_root, dataset_roots, client_name):
    """Partition multiple real-world rPPG datasets for domain-shift federated learning.

    Args:
        data_root: Output directory for generated splits.
        dataset_roots: Dict mapping dataset-code to its preprocessed root path,
                       e.g. {"V": "/data/VIPL", "U": "/data/UBFC"}.
        client_name: String of dataset codes, one per client, e.g. "VUPCB".
    """
    num_clients = len(client_name)
    dir_path = os.path.join(data_root, f"{client_name}_real_world")
    os.makedirs(dir_path, exist_ok=True)

    config_path = os.path.join(dir_path, "config.json")
    train_path = os.path.join(dir_path, "train") + "/"
    test_path = os.path.join(dir_path, "test") + "/"

    if check(config_path, train_path, test_path, num_clients, True, False, "domain"):
        return

    train_data, test_data = [], []
    for code in client_name:
        if code not in _DATASET_LOADERS:
            raise ValueError(f"Unknown dataset code '{code}'. Valid: {list(_DATASET_LOADERS)}")
        root_key, loader_fn = _DATASET_LOADERS[code]
        root = dataset_roots[root_key]
        train_data.append({"x": np.array(loader_fn(root, "train"))})
        test_data.append({"x": np.array(loader_fn(root, "test"))})

    save_file(config_path, train_path, test_path, train_data, test_data,
              num_clients, 140, None, None, True, False, "domain")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Output directory for splits")
    parser.add_argument("--client_name", type=str, default="VUPCB",
                        help="Dataset codes per client, e.g. 'VUPCB'")
    parser.add_argument("--vipl_root", type=str, default="")
    parser.add_argument("--ubfc_root", type=str, default="")
    parser.add_argument("--pure_root", type=str, default="")
    parser.add_argument("--cohface_root", type=str, default="")
    parser.add_argument("--buaa_root", type=str, default="")
    args = parser.parse_args()
    dataset_roots = {
        "vipl_root": args.vipl_root,
        "ubfc_root": args.ubfc_root,
        "pure_root": args.pure_root,
        "cohface_root": args.cohface_root,
        "buaa_root": args.buaa_root,
    }
    generate_dataset(args.data_root, dataset_roots, args.client_name)
