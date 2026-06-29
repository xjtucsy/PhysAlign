import math
import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Variable
import torch.nn.functional as F

from system.models.resnet import resnet18
from system.models.ViT import ViT
from system.models.PhysNet import PhysNet_padding_ED_peak
from system.models.FactorizePhys import FactorizePhys
from system.models.RhythmFormer import RhythmFormer
from system.models.RhythmMamba import RhythmMamba
from system.models.PhysMamba import PhysMamba


class AvgrageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


def pearson_correlation_coefficient(preds, labels):
    N = preds.shape[0]
    sum_x = np.sum(preds)
    sum_y = np.sum(labels)
    sum_xy = np.sum(preds * labels)
    sum_x2 = np.sum(preds ** 2)
    sum_y2 = np.sum(labels ** 2)
    denom = np.sqrt((N * sum_x2 - sum_x ** 2) * (N * sum_y2 - sum_y ** 2))
    if denom == 0:
        return 0.0
    return (N * sum_xy - sum_x * sum_y) / denom


def cal_psd_hr(output, Fs, return_type):
    """Compute power spectral density over the physiological HR range [40, 150] bpm."""
    cur_device = output.device

    def compute_complex_absolute(output, k, N):
        two_pi_n_over_N = (2 * math.pi * torch.arange(0, N, dtype=torch.float) / N).to(cur_device)
        hanning = torch.from_numpy(np.hanning(N)).float().view(1, -1).to(cur_device)
        k = k.float().to(cur_device)

        out = output.view(1, -1) * hanning
        out = out.view(1, 1, -1).float()
        k = k.view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        return (
            torch.sum(out * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2
            + torch.sum(out * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        )

    output = output.view(1, -1)
    N = output.size(1)
    bpm_range = torch.arange(40, 150, dtype=torch.float)
    k = (bpm_range / 60.0) / (Fs / N)

    complex_absolute = compute_complex_absolute(output, k, N)
    complex_absolute = complex_absolute / complex_absolute.sum()
    complex_absolute = complex_absolute.view(-1)
    max_idx = complex_absolute.max(0)[1].float()

    if return_type == "psd":
        return complex_absolute
    return max_idx + 40


def _normal_sampling(mean, label_k, std):
    return math.exp(-(label_k - mean) ** 2 / (2 * std ** 2)) / (math.sqrt(2 * math.pi) * std)


def _kl_loss(inputs: torch.Tensor, labels: torch.Tensor):
    criterion = nn.KLDivLoss(reduction="none")
    loss = criterion(torch.log(inputs), labels)
    return loss.sum()


class CrossEntropyKL:
    """Frequency-domain loss combining cross-entropy on PSD and KL divergence."""

    def _compute_complex_absolute(self, output: torch.Tensor, k: torch.Tensor, N: int):
        device = output.device
        two_pi_n_over_N = Variable(
            2 * math.pi * torch.arange(0, N, dtype=torch.float) / N, requires_grad=True
        ).to(device)
        hanning = Variable(
            torch.from_numpy(np.hanning(N)).float().view(1, -1), requires_grad=True
        ).to(device)

        out = output.view(1, -1) * hanning
        out = out.view(1, 1, -1).float()
        k = k.float().to(device).view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        return (
            torch.sum(out * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2
            + torch.sum(out * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        )

    def _complex_absolute(self, output: torch.Tensor, Fs: float, bpm_range):
        output = output.view(1, -1)
        N = output.size(1)
        k = (bpm_range / 60.0) / (Fs / N)
        ca = self._compute_complex_absolute(output, k, N)
        return ca / ca.sum()

    def _per_sample_loss(self, rppg: torch.Tensor, target_hr: torch.Tensor, Fs, std=1.0):
        device = rppg.device
        target_dist = [_normal_sampling(int(target_hr), i, std) for i in range(110)]
        target_dist = [max(v, 1e-15) for v in target_dist]
        target_dist = torch.tensor(target_dist).to(device)

        bpm_range = torch.arange(40, 150, dtype=torch.float).to(device)
        ca = self._complex_absolute(rppg.view(1, -1), Fs, bpm_range)
        fre_dist = F.softmax(ca.view(-1), dim=0)
        kl = _kl_loss(fre_dist, target_dist)

        max_idx = ca.view(-1).max(0)[1].float()
        ce = F.cross_entropy(ca, target_hr.view(1).long())
        mae = abs(target_hr[0].item() - max_idx.item())
        return kl, ce, mae

    def __call__(self, rPPG: torch.Tensor, clip_average_HR: torch.Tensor, frame_rate=30):
        B = rPPG.shape[0]
        fre_loss, kl_loss, train_mae = 0.0, 0.0, 0.0
        for i in range(B):
            kl, ce, mae = self._per_sample_loss(rPPG[i], clip_average_HR[i] - 40, frame_rate)
            fre_loss += ce
            kl_loss += kl
            train_mae += mae
        return fre_loss / B, kl_loss / B, train_mae / B


def build_model(args):
    if args.model == "PhysNet":
        return PhysNet_padding_ED_peak(frames=args.num_frames)
    elif args.model == "ViT":
        return ViT(
            image_size=(args.num_frames, 128, 128), patches=(4, 4, 4),
            dim=64, ff_dim=144, num_heads=4, num_layers=12,
            dropout_rate=0.1, theta=0.7,
        )
    elif args.model == "ResNet":
        return resnet18(num_frames=args.num_frames)
    elif args.model == "FactorizePhys":
        return FactorizePhys(frames=args.num_frames, md_config={}, device=torch.device("cuda"), debug=False)
    elif args.model == "RhythmFormer":
        return RhythmFormer(frame=args.num_frames)
    elif args.model == "RhythmMamba":
        return RhythmMamba()
    elif args.model == "PhysMamba":
        return PhysMamba(theta=0.5, drop_rate1=0.25, drop_rate2=0.5, frames=args.num_frames)
    else:
        raise NotImplementedError(f"Model '{args.model}' is not implemented.")
