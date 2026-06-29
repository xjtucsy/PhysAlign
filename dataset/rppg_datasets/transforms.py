import numpy as np
import torch
import torch.nn.functional as F


def resample_clip(video, length):
    video = np.transpose(video, (3, 0, 1, 2)).astype(float)
    video = interpolate_clip(video, length)
    return np.transpose(video, (1, 2, 3, 0))


def prepare_clip(clip):
    return np.transpose(clip, (3, 0, 1, 2)).astype(np.float64)


def interpolate_clip(clip, length):
    """Trilinear interpolation of a (C,T,H,W) numpy array to a new temporal length."""
    C, T, H, W = clip.shape
    t = torch.from_numpy(clip[np.newaxis])
    t = F.interpolate(t, (length, H, W), mode="trilinear", align_corners=True)
    return t[0].numpy()


def resize_clip(clip, length):
    """Resize spatial dimensions of a (C,T,H,W) clip."""
    T = clip.shape[1]
    t = torch.from_numpy(np.ascontiguousarray(clip[np.newaxis]))
    t = F.interpolate(t, (T, length, length), mode="trilinear", align_corners=False)
    return t[0].numpy()


def augment_speed(clip, idcs, frames_per_clip, speed_slow, speed_fast):
    """Randomly resample clip to a different playback speed."""
    vid_len = len(clip)
    within_bounds = False
    while not within_bounds:
        speed_c = np.random.uniform(speed_slow, speed_fast)
        min_idx = idcs[0].astype(int)
        max_idx = np.round(frames_per_clip * speed_c + min_idx).astype(int)
        if max_idx < vid_len:
            within_bounds = True
    speed_c = (max_idx - min_idx) / frames_per_clip
    clip = clip[min_idx:max_idx]
    clip = prepare_clip(clip)
    interped_clip = interpolate_clip(clip, frames_per_clip)
    interped_idcs = np.linspace(min_idx, max_idx - 1, frames_per_clip)
    return interped_clip, interped_idcs, speed_c


def random_resized_crop(clip, crop_scale_lims=(0.5, 1.0)):
    """Randomly crop a subregion and resize back to original spatial size."""
    C, T, H, W = clip.shape
    crop_scale = np.random.uniform(crop_scale_lims[0], crop_scale_lims[1])
    crop_length = np.round(crop_scale * H).astype(int)
    x1 = np.random.randint(0, H - crop_length + 1)
    y1 = x1
    cropped = clip[:, :, y1:y1 + crop_length, x1:x1 + crop_length]
    return resize_clip(cropped, H)


def augment_gaussian_noise(clip):
    return clip + np.random.normal(0, 2, clip.shape)


def augment_illumination_noise(clip):
    return clip + np.random.normal(0, 10)


def augment_time_reversal(clip):
    if np.random.rand() > 0.5:
        clip = np.flip(clip, 1)
    return clip


def augment_horizontal_flip(clip):
    if np.random.rand() > 0.5:
        clip = np.flip(clip, 3)
    return clip
