import time

from tqdm import tqdm

from system.clients.client_base import Client
from system.utils.metrics import AvgrageMeter


class ClientPhysAlign(Client):
    def __init__(self, args, id, logger, save_path):
        super().__init__(args, id, logger, save_path)

    def train(self, global_epoch):
        loader = self.load_train_data(batch_size=self.batch_size)
        self.model.train()
        start = time.time()

        fre_loss_meter = AvgrageMeter()
        kl_loss_meter = AvgrageMeter()
        mae_meter = AvgrageMeter()

        for epoch in range(self.local_epochs):
            with tqdm(enumerate(loader), total=len(loader)) as pbar:
                for iter_idx, sample in pbar:
                    inputs = sample["video"].to(self.device)
                    ecg = sample["ecg"].to(self.device)
                    clip_average_HR = sample["clip_avg_hr"].to(self.device)
                    frame_rate = sample["frame_rate"][0]

                    self.optimizer.zero_grad()
                    outputs = self.model({"input_clip": inputs})
                    rPPG = outputs["rPPG"]

                    fre_loss, kl_loss, train_mae = self.loss(rPPG, clip_average_HR, frame_rate)
                    fre_loss_meter.update(fre_loss.item(), self.batch_size)
                    kl_loss_meter.update(kl_loss.item(), self.batch_size)
                    mae_meter.update(train_mae, self.batch_size)

                    fre_loss.backward()
                    self.optimizer.step()

                    lr = self.optimizer.param_groups[0]["lr"]
                    desc = (
                        f"client={self.id:03d} epoch={epoch} iter={iter_idx:04d} "
                        f"lr={lr:.5f} fre={fre_loss_meter.avg:.4f} "
                        f"kl={kl_loss_meter.avg:.4f} mae={mae_meter.avg:.4f}"
                    )
                    if iter_idx > 0 and iter_idx % max(1, len(loader) // 10) == 0:
                        self.logger.info(desc)
                    pbar.set_description(desc)

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start

        self.save_item(self.model.state_dict(), str(global_epoch))
