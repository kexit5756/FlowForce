import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import (
    EMGDataset,
    build_augment,
    load_test_windows,
    CrossSubjectMixupCollate,
    collate_default,
)
from .seed import set_seed
from .logger import TrainingLogger, resolve_log_paths


TOTAL_SESSION = 64
DEFAULT_DATA_ROOT = "/data/FlowForce/data1_Neurips2024/Dataset"


class EvalFileDataset(Dataset):
    """Iterates per-recording eval bundles. Each item is one ``(sid, fid)``
    recording; ``emg``/``force``/``force_class`` are window stacks materialized
    on-the-fly from the compact per-recording files (see
    :func:`data.dataset.load_test_windows`).
    """

    def __init__(self, root_dir, hop_length_test: int = 8):
        self.root_dir = root_dir
        self.hop_length_test = int(hop_length_test)
        self.items = []
        session_ids = list(range(3, TOTAL_SESSION, 3))
        file_ids = list(range(0, 22))
        for session_idx, sid in enumerate(session_ids):
            for file_idx, fid in enumerate(file_ids):
                if not os.path.exists(os.path.join(root_dir, f"Session{sid}", f"force_{fid}.npy")):
                    continue
                self.items.append({
                    'session_idx': session_idx,
                    'file_idx': file_idx,
                    'sid': sid,
                    'fid': fid,
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        emg, force, fc = load_test_windows(
            self.root_dir, item['sid'], item['fid'], hop_length_test=self.hop_length_test,
        )
        return (
            torch.from_numpy(emg),
            torch.from_numpy(force),
            torch.from_numpy(fc),
            item['session_idx'],
            item['file_idx'],
            item['sid'],
            item['fid'],
        )


def setup_experiment(args):
    """Initialize seed, paths, and logger. ``args`` is an argparse-like Namespace.

    Resolves ``args.cuda`` based on availability, seeds RNGs, ensures the
    checkpoint directory exists, validates dataset paths, and returns a
    ready-to-use TrainingLogger.
    """
    args.cuda = torch.cuda.is_available()
    set_seed(args.seed, cuda=args.cuda)

    if args.model_path is None:
        args.model_path = os.path.join(os.getcwd(), r'Checkpoints')
    args.data_path = getattr(args, 'eval_data_path', None) or DEFAULT_DATA_ROOT
    args.dataset_path = getattr(args, 'train_data_path', None) or DEFAULT_DATA_ROOT
    args.log_file, args.metrics_file = resolve_log_paths(
        args.model_path, getattr(args, 'log_file', None), getattr(args, 'metrics_file', None),
    )

    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    if not os.path.exists(args.data_path) or not os.path.exists(args.dataset_path):
        raise Exception("Dataset not found!")

    logger = TrainingLogger(args.log_file, args.metrics_file)
    logger.log_line('Training started')
    logger.log_line('Checkpoints: {}'.format(args.model_path))
    logger.log_line('Train data: {}'.format(args.dataset_path))
    logger.log_line('Eval data: {}'.format(args.data_path))
    return logger


def _build_augment_from_args(args):
    # `augment_enabled` defaults True so a freshly-loaded YAML without the field
    # still runs with augmentation. Set it to False (or drop the `augment:`
    # block) to disable.
    if not getattr(args, 'augment_enabled', True):
        return None
    return build_augment(getattr(args, 'augment', None))


_TRAIN_LOADER_KWARGS = {
    'num_workers': 8,
    'pin_memory': True,
    'persistent_workers': True,
    'prefetch_factor': 4,
}


def _build_mixup_collate(args):
    """Return a mixup collate_fn from the YAML ``mixup:`` block, or None."""
    if not getattr(args, 'mixup_enabled', False):
        return None
    cfg = getattr(args, 'mixup', None) or {}
    return CrossSubjectMixupCollate(
        alpha=float(cfg.get('alpha', 0.2)),
        p_mixup=float(cfg.get('p_mixup', 0.5)),
        cross_session_only=bool(cfg.get('cross_session_only', True)),
    )


def emg_dataloader(args):
    kwargs = dict(_TRAIN_LOADER_KWARGS) if args.cuda else {}
    dataset = EMGDataset(
        args.dataset_path,
        augment=_build_augment_from_args(args),
        preload=getattr(args, 'preload_data', False),
    )
    collate = _build_mixup_collate(args) or collate_default
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=collate, **kwargs,
    )


def eval_dataloader(args):
    kwargs = {'num_workers': 4, 'pin_memory': True, 'prefetch_factor': 2} if args.cuda else {'num_workers': 0}
    hop = getattr(args, "hop_length_test", 8)
    dataset = EvalFileDataset(args.data_path, hop_length_test=hop)
    return DataLoader(dataset, batch_size=1, shuffle=False, **kwargs)


def build_train_loader(args, cond_mode: str):
    """Supports emg_only / emg_angles / emg_3d — the dataset already emits the
    stacked (sEMG + 20 pose) window, so the loader is identical across modes;
    the backbone decides which channels condition the denoiser."""
    from nets.cond_encoder import COND_MODES

    if cond_mode not in COND_MODES:
        raise ValueError(
            f"cond_mode must be one of {COND_MODES}; got {cond_mode!r}"
        )
    return emg_dataloader(args)


def maybe_freeze_encoder(model, freeze_encoder=False):
    if not freeze_encoder:
        return
    backbone = getattr(model, 'backbone', None)
    encoder = getattr(backbone, 'encoder', None) if backbone is not None else None
    if encoder is None:
        return
    for param in encoder.parameters():
        param.requires_grad = False


def compute_force_metrics(force_pred_session_all, force_gt_session_all):
    err2 = (force_pred_session_all - force_gt_session_all) ** 2
    gt_mean = force_gt_session_all.mean()
    nrmse = 100.0 * np.sqrt(err2.mean()) / 2.5
    nrmse_filewise = 100.0 * np.sqrt(err2.mean((0, 2, 3))) / 2.5
    r2 = 100.0 * (1.0 - err2.sum() / ((force_gt_session_all - gt_mean) ** 2).sum())
    r2_filewise = 100.0 * (
        1.0 - err2.sum((0, 2, 3)) / ((force_gt_session_all - gt_mean) ** 2).sum((0, 2, 3))
    )
    nrmse_sessionwise = 100.0 * np.sqrt(err2.mean((1, 2, 3))) / 2.5
    sess_gt_mean = force_gt_session_all.mean(axis=(1, 2, 3), keepdims=True)
    sess_sst = ((force_gt_session_all - sess_gt_mean) ** 2).sum((1, 2, 3))
    r2_sessionwise = 100.0 * (1.0 - err2.sum((1, 2, 3)) / sess_sst)
    return nrmse, nrmse_filewise, r2, r2_filewise, nrmse_sessionwise, r2_sessionwise


def session_mean_std(vec):
    """Sample mean/std across sessions (ddof=1) for a length-N vector."""
    arr = np.asarray(vec, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def find_latest_checkpoint(model_path, suffix):
    if not os.path.isdir(model_path):
        return None
    candidates = []
    for filename in os.listdir(model_path):
        if not (filename.startswith('checkpoint-all-model') and filename.endswith(suffix)):
            continue
        epoch_str = filename[len('checkpoint-all-model'):-len(suffix)]
        try:
            epoch = int(epoch_str)
        except ValueError:
            continue
        candidates.append((epoch, os.path.join(model_path, filename)))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if not isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
        print(f"[load_checkpoint] Loaded raw state_dict from {os.path.basename(checkpoint_path)}")
        return 0
    if 'ema_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['ema_state_dict'])
        print(f"[load_checkpoint] Loaded ema_state_dict from {os.path.basename(checkpoint_path)} "
              f"(epoch {checkpoint.get('epoch', '?')})")
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print(f"[load_checkpoint] WARNING: no ema_state_dict found, loaded state_dict from "
              f"{os.path.basename(checkpoint_path)} (epoch {checkpoint.get('epoch', '?')})")
    else:
        raise KeyError(f"Checkpoint {checkpoint_path} has neither 'ema_state_dict' nor 'state_dict'. "
                       f"Keys: {list(checkpoint.keys())}")
    return int(checkpoint.get('epoch', 0))
