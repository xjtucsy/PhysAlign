import os
import time

import numpy as np
import torch

from tqdm import tqdm
from dataset.rppg_datasets.rppg_datasets import GENERAL_DATASET
from system.utils.metrics import (
    cal_psd_hr, pearson_correlation_coefficient, CrossEntropyKL, build_model
)


class Client:
    def __init__(self, args, id, logger, save_path):
        torch.manual_seed(0)
        self.args = args
        self.id = id
        self.device = args.device
        self.dataset = args.dataset
        self.num_frames = args.num_frames
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_epochs = args.local_epochs
        self.num_clients = args.num_clients
        self.alpha = args.alpha
        self.mode = args.mode
        self.data_root = args.data_root
        self.logger = logger
        self.save_path = save_path

        self.model = build_model(args).to(self.device)
        self.loss = CrossEntropyKL()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, weight_decay=5e-5
        )
        self.learning_rate_decay = args.learning_rate_decay
        self.learning_rate_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=10, gamma=args.learning_rate_decay_gamma
        )

        self.train_samples = 0
        self.train_time_cost = {"num_rounds": 0, "total_cost": 0.0}
        self.send_time_cost = {"num_rounds": 0, "total_cost": 0.0}

    def _dataset_dir(self, split):
        if self.mode == "label_skew":
            return os.path.join(
                self.data_root,
                f"nc_{self.num_clients}alpha_{self.alpha}_label_skew",
                split,
            )
        elif self.mode == "real_world":
            return os.path.join(self.data_root, f"{self.dataset}_real_world", split)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def load_train_data(self, batch_size=None):
        dataset = GENERAL_DATASET(
            npz_data_path=os.path.join(self._dataset_dir("train"), f"{self.id}.npz"),
            train="train", T=self.num_frames, w=128, h=128,
        )
        self.train_samples = len(dataset)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def load_test_data(self):
        dataset = GENERAL_DATASET(
            npz_data_path=os.path.join(self._dataset_dir("test"), f"{self.id}.npz"),
            train="test", T=self.num_frames, w=128, h=128,
        )
        return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    def set_parameters(self, model):
        for new_p, old_p in zip(model.parameters(), self.model.parameters()):
            old_p.data = new_p.data.clone()

    def test_metrics(self):
        loader = self.load_test_data()
        self.model.eval()
        hr_pred, hr_gt = [], []

        with torch.no_grad():
            for sample in loader:
                inputs = sample["video"].to(self.device)
                clip_average_HR = sample["clip_avg_hr"].to(self.device)
                frame_rate = sample["frame_rate"][0]

                hr_gt.append(clip_average_HR[0].item())
                outputs = self.model({"input_clip": inputs})
                psd = cal_psd_hr(outputs["rPPG"][0], frame_rate, return_type="psd")
                hr_pred.append(psd.view(-1).max(0)[1].cpu().item() + 40)

        hr_gt = np.array(hr_gt)
        hr_pred = np.array(hr_pred)
        mae = np.mean(np.abs(hr_gt - hr_pred))
        rmse = np.sqrt(np.mean((hr_gt - hr_pred) ** 2))
        sd = np.std(hr_gt - hr_pred)
        r = pearson_correlation_coefficient(hr_gt, hr_pred)
        return len(hr_gt), mae, rmse, sd, r

    def save_item(self, item, item_name):
        folder = os.path.join(self.save_path, f"client_{self.id}_pts")
        os.makedirs(folder, exist_ok=True)
        torch.save(item, os.path.join(folder, f"epoch_{item_name}.pth"))
