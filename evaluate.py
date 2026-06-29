import os
import argparse

import numpy as np
import torch
from tqdm import tqdm

from dataset.rppg_datasets.rppg_datasets import GENERAL_DATASET
from system.utils.metrics import cal_psd_hr, build_model


def load_test_data(dataset_dir, client_id):
    dataset = GENERAL_DATASET(
        npz_data_path=os.path.join(dataset_dir, f"{client_id}.npz"),
        train="test", T=-1, w=128, h=128,
    )
    return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)


def eval_video(dataloader, model_path, args, device):
    """Video-level evaluation: split each video into 3 clips and average predictions."""
    hr_gt, hr_pred = [], []

    with torch.no_grad():
        for sample in tqdm(dataloader):
            inputs = sample["video"].to(device)
            ecg = sample["ecg"].to(device)
            frame_rate = sample["frame_rate"][0]

            num_clips = 3
            input_len = inputs.shape[2]
            input_len = input_len - input_len % (num_clips * 32)
            clip_len = input_len // num_clips
            inputs = inputs[:, :, :input_len, :, :]
            ecg = ecg[:, :input_len]
            args.num_frames = clip_len

            model = build_model(args).to(device)
            model.load_state_dict(torch.load(model_path, weights_only=True))
            model.eval()

            psd_gt_total = 0
            psd_pred_total = 0
            for idx in range(num_clips):
                inputs_clip = inputs[:, :, idx * clip_len:(idx + 1) * clip_len, :, :]
                ecg_clip = ecg[:, idx * clip_len:(idx + 1) * clip_len]

                psd_gt = cal_psd_hr(ecg_clip, 30, return_type="psd")
                psd_gt_total += psd_gt.view(-1).max(0)[1].cpu() + 40

                outputs = model({"input_clip": inputs_clip, "epoch": 0})
                psd_pred = cal_psd_hr(outputs["rPPG"][0], frame_rate, return_type="psd")
                psd_pred_total += psd_pred.view(-1).max(0)[1].cpu() + 40

            hr_pred.append(psd_pred_total / num_clips)
            hr_gt.append(psd_gt_total / num_clips)

    hr_gt = np.array(hr_gt)
    hr_pred = np.array(hr_pred)
    mae = np.mean(np.abs(hr_gt - hr_pred))
    rmse = np.sqrt(np.mean((hr_gt - hr_pred) ** 2))
    r = np.corrcoef(hr_gt, hr_pred)[0][1]
    sd = np.std(hr_gt - hr_pred)
    return mae, rmse, r, sd


def main(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt_root = os.path.join(args.ckpt_dir, "sever_pt")

    if args.load_ckpt == -1:
        load_ckpt = len(os.listdir(ckpt_root)) - 1
    else:
        load_ckpt = args.load_ckpt

    if args.mode == "label_skew":
        test_dir = os.path.join(
            args.data_root, f"nc_{args.num_clients}alpha_{args.alpha}_label_skew", "test"
        )
    elif args.mode == "real_world":
        test_dir = os.path.join(args.data_root, f"{args.dataset}_real_world", "test")
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    num_clients = len([f for f in os.listdir(test_dir) if f.endswith(".npz")])
    test_loaders = [load_test_data(test_dir, i) for i in range(num_clients)]

    model_path = os.path.join(ckpt_root, f"epoch_{load_ckpt}.pth")
    print(f"Evaluating checkpoint: {model_path}")

    tot_mae, tot_rmse, tot_sd, tot_r = [], [], [], []
    for idx, loader in enumerate(test_loaders):
        mae, rmse, r, sd = eval_video(loader, model_path, args, device)
        tot_mae.append(mae)
        tot_rmse.append(rmse)
        tot_r.append(r)
        tot_sd.append(sd)
        print(f"Client [{idx}] | MAE: {mae:.2f}  RMSE: {rmse:.2f}  SD: {sd:.2f}  R: {r:.4f}")

    print("-" * 50)
    print(f"Avg MAE:  {np.mean(tot_mae):.2f}")
    print(f"Avg RMSE: {np.mean(tot_rmse):.2f}")
    print(f"Avg SD:   {np.mean(tot_sd):.2f}")
    print(f"Avg R:    {np.mean(tot_r):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained PhysAlign model")
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Path to the checkpoint directory (contains sever_pt/)")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of dataset splits")
    parser.add_argument("--load_ckpt", type=int, default=-1, help="Epoch to load (-1 = last)")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--mode", type=str, default="real_world", choices=["label_skew", "real_world"])
    parser.add_argument("--dataset", type=str, default="VUPCB")
    parser.add_argument("--model", type=str, default="ViT",
                        choices=["ViT", "PhysNet", "ResNet", "FactorizePhys", "RhythmFormer", "RhythmMamba", "PhysMamba"])
    parser.add_argument("--num_frames", type=int, default=160)
    args = parser.parse_args()
    main(args)
