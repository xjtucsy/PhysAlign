# PhysAlign

PhysAlign is a federated learning framework for remote photoplethysmography (rPPG), enabling privacy-preserving heart rate estimation from facial videos across heterogeneous client data distributions.

The framework implements the **PhysAlign** algorithm — a personalized federated learning approach that aggregates rPPG models across distributed clients while preserving local domain characteristics. It supports two real-world heterogeneity scenarios and seven state-of-the-art model architectures.

---

## Features

- **Federated Learning**: PhysAlign algorithm with FedAvg-style aggregation weighted by client sample counts
- **Two data heterogeneity modes**:
  - `label_skew`: Single dataset (VIPL-HR) partitioned by Dirichlet distribution
  - `real_world`: Multiple datasets (VIPL, UBFC, PURE, COHFACE, BUAA), one per client
- **Seven rPPG model backbones**: ViT, PhysNet, ResNet, FactorizePhys, RhythmFormer, RhythmMamba, PhysMamba
- **Frequency-domain loss**: Cross-entropy on power spectral density (PSD) over the 40–150 bpm range
- **Evaluation metrics**: MAE, RMSE, SD, Pearson correlation (R)

---

## Project Structure

```
PhysAlign/
├── main.py                        # Training entry point
├── evaluate.py                    # Video-level evaluation
├── requirements.txt
├── dataset/
│   ├── generate_label_skew.py     # Prepare label-skew splits (VIPL-HR)
│   ├── generate_real_world.py     # Prepare real-world multi-dataset splits
│   ├── rppg_datasets/
│   │   ├── rppg_datasets.py       # Dataset loader (GENERAL_DATASET)
│   │   └── transforms.py          # Video augmentations
│   └── utils/
│       └── dataset_utils.py       # Data partitioning utilities
├── system/
│   ├── servers/
│   │   ├── server_base.py         # Base federated server
│   │   └── server_physalign.py    # PhysAlign server (training loop)
│   ├── clients/
│   │   ├── client_base.py         # Base client (data loading, evaluation)
│   │   └── client_physalign.py    # PhysAlign client (local training)
│   ├── models/
│   │   ├── ViT.py                 # Vision Transformer
│   │   ├── PhysNet.py             # PhysNet (Yu et al., BMVC 2019)
│   │   ├── resnet.py              # 3D ResNet-18
│   │   ├── RhythmFormer.py        # RhythmFormer
│   │   ├── RhythmMamba.py         # RhythmMamba
│   │   ├── PhysMamba.py           # PhysMamba (dual-path)
│   │   ├── FactorizePhys.py       # FactorizePhys (NeurIPS 2024)
│   │   ├── FSAM.py                # Matrix factorization attention module
│   │   ├── transformer_layer.py   # Shared transformer components
│   │   └── mamba/                 # Mamba SSM (third-party, MIT license)
│   └── utils/
│       └── metrics.py             # Loss functions, PSD computation, metrics
└── logs/                          # Training logs
```

---

## Installation

```bash
git clone https://github.com/your-org/PhysAlign.git
cd PhysAlign
pip install -r requirements.txt
```

Python 3.9+ and CUDA 11.8+ are recommended.

---

## Data Preparation

All datasets must be preprocessed into per-sample HDF5 files with the following structure:

```
<dataset_root>/<subject>/<session>/sample.hdf5
    video_data:  (C, T, H, W)  uint8, face-cropped frames
    ecg_data:    (T,)           float, normalized BVP/rPPG reference signal
    gt_hr:       ()             float, ground truth heart rate in bpm (optional)
```

### Label-skew mode (VIPL-HR only)

VIPL-HR also requires a `VIPL_fold/` directory containing `fold1.mat`–`fold5.mat` (5-fold cross-validation splits) and a `loc_hr_pairs.json` mapping sample paths to HR labels.

```bash
python dataset/generate_label_skew.py \
    --data_root /path/to/splits \
    --vipl_root /path/to/VIPL \
    --alpha 0.1 \
    --num_clients 5
```

### Real-world mode (multi-dataset)

```bash
python dataset/generate_real_world.py \
    --data_root /path/to/splits \
    --client_name VUPCB \
    --vipl_root   /path/to/VIPL \
    --ubfc_root   /path/to/UBFC \
    --pure_root   /path/to/PURE \
    --cohface_root /path/to/COHFACE \
    --buaa_root   /path/to/BUAA
```

Each character in `--client_name` maps to one client:
`V`=VIPL, `U`=UBFC, `P`=PURE, `C`=COHFACE, `B`=BUAA.

---

## Training

```bash
python main.py \
    --model ViT \
    --mode label_skew \
    --data_root /path/to/splits \
    --save_path ./checkpoints \
    --num_clients 5 \
    --alpha 0.1 \
    --global_rounds 200 \
    --batch_size 4 \
    --local_learning_rate 1e-4 \
    --num_frames 160 \
    --device_id 0
```

For real-world mode:

```bash
python main.py \
    --model ViT \
    --mode real_world \
    --dataset VUPCB \
    --data_root /path/to/splits \
    --save_path ./checkpoints \
    --num_clients 5 \
    --global_rounds 200
```

Checkpoints are saved to `<save_path>/<timestamp>/ckpt/sever_pt/epoch_N.pth`.

---

## Evaluation

```bash
python evaluate.py \
    --ckpt_dir ./checkpoints/<timestamp>/ckpt \
    --data_root /path/to/splits \
    --mode real_world \
    --dataset VUPCB \
    --model ViT \
    --load_ckpt 200
```

Use `--load_ckpt -1` to automatically select the last checkpoint.

---

## Supported Models

| Model | Description | Reference |
|---|---|---|
| `ViT` | Video Vision Transformer with 3D Conv attention | — |
| `PhysNet` | Spatio-temporal CNN baseline | Yu et al., BMVC 2019 |
| `ResNet` | 3D ResNet-18 adapted for rPPG | He et al., CVPR 2016 |
| `RhythmFormer` | Hierarchical temporal periodic transformer | — |
| `RhythmMamba` | Mamba SSM with multi-temporal parallelization | — |
| `PhysMamba` | Dual-path slow-fast Mamba architecture | — |
| `FactorizePhys` | Matrix factorization attention | Joshi et al., NeurIPS 2024 |

---

## Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `ViT` | Model architecture |
| `--mode` | `label_skew` | Data heterogeneity mode |
| `--num_clients` | `5` | Number of federated clients |
| `--alpha` | `0.1` | Dirichlet concentration (label_skew only) |
| `--global_rounds` | `200` | Federated training rounds |
| `--num_frames` | `160` | Frames per video clip (at 30 fps) |
| `--local_learning_rate` | `1e-4` | Adam learning rate |
| `--batch_size` | `4` | Local batch size per client |

---

## License

The core PhysAlign code is released under the MIT License.

PhysNet code is adapted from [Yu et al., BMVC 2019](https://github.com/ZitongYu/PhysNet) under MIT License.

FactorizePhys code is adapted from [Joshi et al., NeurIPS 2024](https://github.com/ubicomplab/FactorizePhys) — please check their repository for licensing terms.

The Mamba SSM implementation in `system/models/mamba/` is from [alxndrTL/mamba.py](https://github.com/alxndrTL/mamba.py) under MIT License.

---

## Citation

If you use PhysAlign in your research, please cite the relevant model papers listed in the table above.
