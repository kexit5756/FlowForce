# FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching

[![arXiv](https://img.shields.io/badge/arXiv-2612.05279-b31b1b.svg)](https://arxiv.org/abs/2612.05279v2) [![Venue listed by authors](https://img.shields.io/badge/AAAI-2027%20%28author%20listing%29-blue)](https://github.com/QIFENGA/FlowForce#citation)

## 论文复现与改进

**[课程报告 report.md](report.md)**　[相关工作综述](related_work.md)　[文献检索 Agent](agent/SKILL.md)　[实验数据](course/)　[答辩 PPT](course/slides/FlowForce-course.pptx)

同一段前臂肌电对应的手掌和指尖受力可能不同。FlowForce 用条件流匹配学习多区域接触力的联合分布，用平均速度头把一次随机采样压缩到一步。本项目使用作者发布的三套 EMA 权重，在合成信号上验证一步生成、训练梯度和重复采样。真实 PiMForce 测试集精度见论文，尚未独立复测。

在同一窗口重复采样时，[改进后的推理程序](flowcache/sample.py)只计算一次条件向量。180 组配对实验的所有输出值和结束时的随机数状态均一致。在本机 CPU 上，纯肌电模型生成 100 个单步样本的中位耗时从 122.088 ms 降至 13.689 ms。只生成一个单步样本时，原程序略快。

[![三种输入下生成 100 个样本的时间对比](course/timing.png)](report.md)

[选题表摘要](course/summary.txt) · [标注创新点的流程图](course/pipeline.png) · [六页论文图解](course/reading/output/pdf/FlowForce.pdf) · [中文精读](course/reading/README.md) · [运行截图](course/run-cache.png) · [课程核对表](course/checklist.md)

---

## Original project

**Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching**


FlowForce is a conditional flow-matching method that predicts per-region hand contact force from forearm surface EMG (sEMG). One sEMG observation can fit several force outcomes, so FlowForce learns the conditional force distribution instead of a single regression target. It trains an sEMG encoder (CA-EMGNet) and a velocity network jointly. A mean-velocity head lets inference run in a **single forward pass** ($K{=}1$), and every prediction is still a stochastic sample.

<p align="center">
  <img src="assets/method.png" width="100%" alt="FlowForce overview">
</p>

<p align="left"><em><b>(a)</b> Raw sEMG → STFT → CA-EMGNet → condition <i>c</i>; the velocity network produces the force in a single mean-velocity update. <b>(b)</b> Training: instantaneous velocity <i>v</i> and mean velocity <i>u</i> are both supervised toward V* = ε − F, with a stop-gradient JVP consistency term on <i>u</i>. <b>(c)</b> Network architecture.</em></p>

This repository contains the code for **D1 (PiMForce benchmark)**: training, multi-seed evaluation, and leave-one-subject-out (LOSO) transfer. It supports sEMG-only, sEMG + joint angles, and sEMG + 3D pose inputs.

## Main Results

All FlowForce numbers use single-step inference ($K{=}1$), training seed 123, and the EMA checkpoint. Each is the mean ± std over **100 inference seeds** from one fixed checkpoint. NRMSE = 100 · RMSE / 2.5 (%). R² is pooled over all test frames (%).

### Primary evaluation

| Dataset | Method | Additional input | NRMSE (%) ↓ | R² (%) ↑ |
|---|---|---|---|---|
| **D1** PiMForce<br>8-ch, 9 regions, 21 subjects | EMGNet (sEMG) | — | 7.96 | 83.94 |
| | PiMForce (sEMG + Angles) | Camera + pose est. | 7.57 | 85.48 |
| | PiMForce (sEMG + 3D Pose) | Camera + pose est. | 7.47 | 85.86 |
| | **FlowForce (sEMG)** | — | **7.07** ± 0.01 | **87.31** ± 0.02 |
| **D2** SIGGRAPH Asia 2022<br>8-ch, 5 regions, 9 subjects | EMGNet | — | 3.87 | 85.55 |
| | **FlowForce** | — | **3.21** ± 0.001 | **90.07** ± 0.01 |
| **D3** Reach & Grasp<br>64-ch, 8 regions, 10 subjects | EMGNet | — | 6.58 | 82.92 |
| | **FlowForce** | — | **6.00** ± 0.004 | **85.78** ± 0.02 |

### Multimodal input on D1

| Method | NRMSE (%) ↓ | R² (%) ↑ |
|---|---|---|
| PiMForce (sEMG + Angles) | 7.57 | 85.48 |
| PiMForce (sEMG + 3D Pose) | 7.47 | 85.86 |
| FlowForce (sEMG) | 7.07 ± 0.005 | 87.31 ± 0.02 |
| FlowForce (sEMG + Angles) | 6.58 ± 0.003 | 89.01 ± 0.01 |
| **FlowForce (sEMG + 3D Pose)** | **6.47** ± 0.006 | **89.39** ± 0.02 |

### Cross-subject transfer (held-subject fine-tuning, mean ± std across folds)

| Dataset | Method | NRMSE (%) ↓ | R² (%) ↑ |
|---|---|---|---|
| **D1** (21 folds) | EMGNet (sEMG) | 7.54 ± 1.07 | 84.19 ± 4.81 |
| | PiMForce (sEMG + Angles) | 6.88 ± 1.02 | 87.04 ± 3.08 |
| | PiMForce (sEMG + 3D Pose) | 7.04 ± 1.02 | 86.10 ± 4.68 |
| | FlowForce (sEMG) | 7.25 ± 1.30 | 85.71 ± 3.70 |
| | FlowForce (sEMG + 3D Pose) | 6.78 ± 1.13 | 87.44 ± 3.09 |
| | **FlowForce (sEMG + Angles)** | **6.70** ± 1.14 | **87.73** ± 3.02 |
| **D2** (9 folds) | EMGNet | 3.67 ± 0.74 | 85.66 ± 4.49 |
| | **FlowForce (sEMG)** | **3.27** ± 0.79 | **88.72** ± 3.72 |

## Installation

Tested with Python 3.9, PyTorch 2.2.1, and CUDA 12.1.

```bash
conda create -n flowforce python=3.9 -y
conda activate flowforce
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy pyyaml
```

## Data Preparation

1. Download the PiMForce dataset (21 participants × 3 sessions) from the [official PiMForce release](https://www.dropbox.com/scl/fo/m7qye1l3ii6hlwgzlajyv/ADhaUZvH2eDJ3ggmGAlN5k0?rlkey=eyt5gs66uimhiw3dismnylamw&e=1&st=rnrefyzz&dl=0).
2. Convert it to the runtime layout below: flatten `User{u}/Session{s}` into `Session{1..63}` with `sid = 3·(u−1) + s`, and save one set of arrays per action `fid ∈ {0, …, 21}`. Sessions with `sid % 3 != 0` are used for training (42 sessions). Sessions with `sid % 3 == 0` are used for testing (21 sessions, one per subject).

3. Point the configs at your data. Set both paths in the YAML you will use:

```yaml
train_data_path: /path/to/DATA_ROOT
eval_data_path:  /path/to/DATA_ROOT
```

## Pretrained Checkpoints

| Config | Checkpoint | Input |
|---|---|---|
| `configs/emg.yaml` | `work_dir/iMF_emg/IMF_EMG.pth` | sEMG |
| `configs/emg_angles.yaml` | `work_dir/iMF_emg_angles/IMF_EMGAngles.pth` | sEMG + joint angles |
| `configs/emg_3d.yaml` | `work_dir/iMF_emg_3d/IMF_EMG3D.pth` | sEMG + 3D pose |

Each checkpoint stores `state_dict` (raw weights) and `ema_state_dict` (EMA weights). `evaluate.py` loads the **EMA weights** automatically when they are present.

## Quick Start: Evaluate a Checkpoint

Run all commands from the repository root.

```bash
# Paper protocol: K=1, 100 inference seeds → mean ± std
python evaluate.py \
    --config configs/emg.yaml \
    --ckpt   work_dir/iMF_emg/IMF_EMG.pth \
    --K 1 --num-seeds 100 --label flowforce_emg

# Fast check: a single seed
python evaluate.py \
    --config configs/emg.yaml \
    --ckpt   work_dir/iMF_emg/IMF_EMG.pth \
    --K 1 --num-seeds 1
```

## Training

```bash
# sEMG only (main result)
python train.py --config configs/emg.yaml        --model-path work_dir/my_emg

# sEMG + joint angles
python train.py --config configs/emg_angles.yaml --model-path work_dir/my_emg_angles

# sEMG + 3D pose (requires a CUDA GPU)
python train.py --config configs/emg_3d.yaml     --model-path work_dir/my_emg_3d
```

## Evaluation

```bash
python evaluate.py --config configs/emg.yaml \
    --ckpt work_dir/my_emg/optimal_ema_IMF_EMG.pth --K 1 --num-seeds 100
```

## Cross-Subject Transfer (LOSO)

Each fold holds out one of the 21 users:

1. **Pretrain** on the other 20 users (60 sessions) for 200 epochs.
2. **Fine-tune** on the held-out user's first 2 sessions (default: 20 epochs, lr = 1e-5).
3. **Evaluate** on the held-out user's 3rd session with 100 inference seeds.

```bash
# All 21 folds, sEMG only
python train_loso.py --config configs/emg.yaml --output-dir work_dir/loso_emg

# Multimodal: use the matching config
python train_loso.py --config configs/emg_angles.yaml --output-dir work_dir/loso_emg_angles
python train_loso.py --config configs/emg_3d.yaml     --output-dir work_dir/loso_emg_3d
```


## Citation

```bibtex
@inproceedings{xu2027flowforce,
  title     = {FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching},
  author    = {Xu, Han and Zhu, Yu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
