import copy
import time
import os

import numpy as np
import torch

from system.clients.client_base import Client
from system.utils.metrics import build_model


class Server:
    def __init__(self, args, logger, save_path):
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.global_model = build_model(args).to(args.device)
        self.num_clients = args.num_clients
        self.mode = args.mode
        self.logger = logger
        self.save_path = save_path

        self.clients: list[Client] = []
        self.uploaded_weights = []
        self.uploaded_models = []

    def set_clients(self, client_class):
        for i in range(self.num_clients):
            client = client_class(self.args, i, self.logger, self.save_path)
            self.clients.append(client)

    def send_models(self):
        for client in self.clients:
            start = time.time()
            client.set_parameters(self.global_model)
            client.send_time_cost["num_rounds"] += 1
            client.send_time_cost["total_cost"] += 2 * (time.time() - start)

    def receive_models(self):
        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = sum(c.train_samples for c in self.clients)
        for client in self.clients:
            self.uploaded_weights.append(client.train_samples / tot_samples)
            self.uploaded_models.append(client.model)

    def aggregate_parameters(self):
        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            for sp, cp in zip(self.global_model.parameters(), client_model.parameters()):
                sp.data += cp.data.clone() * w

    def save_global_model(self, round_num):
        folder = os.path.join(self.save_path, "sever_pt")
        os.makedirs(folder, exist_ok=True)
        torch.save(
            self.global_model.state_dict(),
            os.path.join(folder, f"epoch_{round_num}.pth"),
        )

    def test_metrics(self):
        ids, num_samples, tot_mae, tot_rmse, tot_sd, tot_r = [], [], [], [], [], []
        for c in self.clients:
            ns, mae, rmse, sd, r = c.test_metrics()
            ids.append(c.id)
            num_samples.append(ns)
            tot_mae.append(mae)
            tot_rmse.append(rmse)
            tot_sd.append(sd)
            tot_r.append(r)
            self.logger.info(f"Client [{c.id}] MAE={mae:.4f} RMSE={rmse:.4f} SD={sd:.4f} R={r:.4f}")
        return ids, num_samples, tot_mae, tot_rmse, tot_sd, tot_r

    def evaluate(self):
        stats = self.test_metrics()
        ids, num_samples, maes, rmses, sds, rs = stats
        total = sum(num_samples)
        avg_mae = sum(maes) / total
        avg_rmse = sum(rmses) / total
        avg_sd = sum(sds) / total
        avg_r = sum(rs) / total
        self.logger.info(f"Global | MAE={avg_mae:.4f} RMSE={avg_rmse:.4f} SD={avg_sd:.4f} R={avg_r:.4f}")
        print(f"[Eval] MAE={avg_mae:.4f}  RMSE={avg_rmse:.4f}  SD={avg_sd:.4f}  R={avg_r:.4f}")
