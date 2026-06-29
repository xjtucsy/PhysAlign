import os
import math

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.rppg_datasets import transforms


def cal_hr(wave: torch.Tensor, Fs: float) -> torch.Tensor:
    """Estimate heart rate from rPPG signal via power spectral density peak."""
    def compute_complex_absolute(output, k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).float().view(1, -1)
        out = output.view(1, -1) * hanning
        out = out.view(1, 1, -1).float()
        k = k.float().view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        return (
            torch.sum(out * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2
            + torch.sum(out * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        )

    output = wave.view(1, -1)
    N = output.size(1)
    bpm_range = torch.arange(40, 150, dtype=torch.float)
    k = (bpm_range / 60.0) / (Fs / N)
    ca = compute_complex_absolute(output, k, N)
    ca = ca / ca.sum()
    return ca.view(-1).max(0)[1].float() + 40


class BaseDataset(Dataset):
    def __init__(self, train="train", T=-1, w=128, h=128):
        self.train = train
        self.T = T
        self.w = w
        self.h = h
        self.data_list = []
        self.aug = ""
        self.speed_slow = 0.6
        self.speed_fast = 1.4
        self.get_data_list()
        self._set_augmentations()

    def get_data_list(self):
        raise NotImplementedError

    def _set_augmentations(self):
        self.aug_flip = False
        self.aug_illum = False
        self.aug_gauss = False
        self.aug_speed = False
        self.aug_resizedcrop = False
        self.aug_reverse = False
        if self.train in ("train", "train_all"):
            self.aug_flip = "f" in self.aug
            self.aug_illum = "i" in self.aug
            self.aug_gauss = "g" in self.aug
            self.aug_speed = "s" in self.aug
            self.aug_resizedcrop = "c" in self.aug

    def _apply_transformations(self, clip, idcs):
        speed = 1.0
        if self.aug_speed and np.random.rand() < 0.5:
            clip, idcs, speed = transforms.augment_speed(
                clip, idcs, self.T, self.speed_slow, self.speed_fast
            )
        else:
            clip = clip[idcs].transpose(3, 0, 1, 2)  # (T,H,W,C) -> (C,T,H,W)

        if self.aug_flip:
            clip = transforms.augment_horizontal_flip(clip)
        if self.aug_reverse:
            clip = transforms.augment_time_reversal(clip)
        if self.aug_illum:
            clip = transforms.augment_illumination_noise(clip)
        if self.aug_gauss:
            clip = transforms.augment_gaussian_noise(clip)
        if self.aug_resizedcrop:
            clip = transforms.random_resized_crop(clip)

        clip = np.clip(clip, 0, 255) / 255.0
        clip = torch.from_numpy(clip).float()
        return clip, idcs, speed

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        sample = self.data_list[index]
        start_idx = sample["start_idx"]
        video_length = sample["video_length"]
        exist_gt_hr = False

        hdf5_path = os.path.join(sample["location"], "sample.hdf5")
        if self.T == -1 and "test" in self.train:
            with h5py.File(hdf5_path, "r") as f:
                video_x = np.array(f["video_data"]).transpose(1, 2, 3, 0)
                ecg = np.array(f["ecg_data"])
                if "gt_hr" in f:
                    gt_hr = np.array(f["gt_hr"])
                    exist_gt_hr = True
        elif start_idx + int(self.T * 1.5) > video_length:
            with h5py.File(hdf5_path, "r") as f:
                video_x = np.array(
                    f["video_data"][:, start_idx:start_idx + self.T]
                ).transpose(1, 2, 3, 0)
                ecg = np.array(f["ecg_data"][start_idx:start_idx + self.T])
        else:
            end = start_idx + int(self.T * 1.5)
            with h5py.File(hdf5_path, "r") as f:
                video_x = np.array(f["video_data"][:, start_idx:end]).transpose(1, 2, 3, 0)
                ecg = np.array(f["ecg_data"][start_idx:end])

        idcs = np.arange(0, self.T, dtype=int) if self.T != -1 else np.arange(len(video_x), dtype=int)
        video_aug, speed_idcs, speed = self._apply_transformations(video_x, idcs)

        if speed != 1.0:
            orig_x = np.arange(int(speed_idcs[0]), int(speed_idcs[-1]) + 1, dtype=int)
            wave = np.interp(speed_idcs, orig_x, ecg[orig_x])
        else:
            wave = ecg[idcs]

        if [self.h, self.w] != list(video_aug.shape[2:4]):
            video_aug = torch.nn.functional.interpolate(
                video_aug, size=(self.h, self.w), mode="bilinear", align_corners=False
            )

        wave = wave - wave.mean()
        if np.abs(wave).max() < 0.1:
            print(f"Warning: near-zero wave at {sample['location']}")
        wave = wave / (np.abs(wave).max() + 1e-8)
        wave = torch.from_numpy(wave).float()

        return {
            "video": video_aug,
            "ecg": wave,
            "clip_avg_hr": gt_hr if exist_gt_hr else cal_hr(wave, 30),
            "frame_rate": 30,
        }


class GENERAL_DATASET(BaseDataset):
    """Dataset backed by per-client .npz index files pointing to HDF5 video samples."""

    def __init__(self, npz_data_path="", train="train", T=-1, w=128, h=128):
        self.npz_data_path = npz_data_path
        super().__init__(train, T, w, h)

    def get_data_list(self):
        video_locations = np.load(self.npz_data_path, allow_pickle=True)["data"].tolist()["x"]
        for loc in video_locations:
            with h5py.File(os.path.join(loc, "sample.hdf5"), "r") as f:
                video_length = f["video_data"].shape[1]
            sample_num = video_length // self.T if self.T != -1 else 1
            for i in range(sample_num):
                self.data_list.append({
                    "location": loc,
                    "start_idx": i * self.T,
                    "video_length": video_length,
                })
