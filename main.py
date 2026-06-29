import os
import time
import argparse
import warnings
import logging

import numpy as np
import torch

from system.servers.server_physalign import PhysAlign


warnings.simplefilter("ignore")
torch.manual_seed(0)


def run(args, logger, save_path):
    print(f"Creating server and clients for model: {args.model}")
    start = time.time()

    if args.algorithm == "PhysAlign":
        server = PhysAlign(args, logger, save_path, resume_path=args.resume_path)
    else:
        raise NotImplementedError(f"Algorithm '{args.algorithm}' is not implemented.")

    server.train()

    elapsed = time.time() - start
    print(f"\nTotal training time: {round(elapsed, 2)}s.")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhysAlign: Federated Learning for rPPG")

    parser.add_argument("--goal", "-go", type=str, default="exp", help="Experiment name")
    parser.add_argument("--device", "-dev", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--device_id", "-did", type=str, default="0", help="CUDA device ID")
    parser.add_argument("--dataset", "-data", type=str, default="VIPL",
                        help="Dataset name. Use 'VIPL' for label_skew mode or e.g. 'VUPCB' for real_world mode.")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory for preprocessed dataset splits (npz files).")
    parser.add_argument("--save_path", type=str, default="./checkpoints",
                        help="Directory to save model checkpoints.")
    parser.add_argument("--num_frames", type=int, default=160, help="Number of frames per video clip")
    parser.add_argument("--model", "-m", type=str, default="ViT",
                        choices=["ViT", "PhysNet", "ResNet", "FactorizePhys", "RhythmFormer", "RhythmMamba", "PhysMamba"])
    parser.add_argument("--batch_size", "-lbs", type=int, default=4)
    parser.add_argument("--local_learning_rate", "-lr", type=float, default=1e-4)
    parser.add_argument("--learning_rate_decay", action="store_true", default=False)
    parser.add_argument("--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument("--global_rounds", "-gr", type=int, default=200, help="Number of federated rounds")
    parser.add_argument("--local_epochs", "-ls", type=int, default=1, help="Local training epochs per round")
    parser.add_argument("--algorithm", "-algo", type=str, default="PhysAlign")
    parser.add_argument("--num_clients", "-nc", type=int, default=5, help="Total number of clients")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Dirichlet alpha for label_skew heterogeneity (smaller = more skewed)")
    parser.add_argument("--mode", type=str, default="label_skew",
                        choices=["label_skew", "real_world"],
                        help="Data heterogeneity mode")
    parser.add_argument("--batch_num_per_client", "-bnpc", type=int, default=2)
    parser.add_argument("--resume_path", "-rp", type=str, default="",
                        help="Path to checkpoint directory to resume training from")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Falling back to CPU.")
        args.device = "cpu"

    run_date = time.strftime("%m%d_%H%M", time.localtime())
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{args.model}_{args.dataset}_{args.num_frames}_{run_date}.log")
    logging.basicConfig(filename=log_file, format="%(message)s", filemode="a")
    logger = logging.getLogger(log_file)
    logger.setLevel(logging.INFO)

    save_path = os.path.join(args.save_path, run_date, "ckpt")
    os.makedirs(save_path, exist_ok=True)

    print("=" * 50)
    for arg in vars(args):
        print(f"  {arg} = {getattr(args, arg)}")
    print("=" * 50)

    run(args, logger, save_path)
