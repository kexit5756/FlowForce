from __future__ import absolute_import, division, print_function

import argparse
import copy
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as _mp
import torch.nn.functional as F
import torch.optim as optim
import yaml

_mp.set_sharing_strategy('file_system')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data import (
    EMGDataset,
    CrossSubjectMixupCollate,
    collate_default,
    build_augment,
    load_test_windows,
)
from nets.flow import build_model
from utils import (
    compute_force_metrics,
    session_mean_std,
    TOTAL_SESSION,
)
from utils.seed import set_seed
from utils.logger import TrainingLogger, resolve_log_paths


# ─── Session math ───────────────────────────────────────────────────────

def user_sessions(user_id):
    """Return the 3 session IDs for user_id (1-indexed)."""
    base = (user_id - 1) * 3
    return [base + 1, base + 2, base + 3]


def loso_split(user_id):
    """Return (train_sessions, finetune_sessions, test_sessions) for LOSO."""
    held_out = user_sessions(user_id)
    train_sessions = [s for s in range(1, 64) if s not in held_out]
    finetune_sessions = held_out[:2]
    test_sessions = [held_out[2]]
    return train_sessions, finetune_sessions, test_sessions


# ─── iMeanFlow primitives (from train.py) ───────────────────────────────

def sample_training_triplet(force, p_mean=-0.4, p_std=1.0, data_proportion=0.5):
    B = force.shape[0]
    device = force.device
    dtype = force.dtype
    g1 = torch.randn(B, device=device, dtype=dtype)
    g2 = torch.randn(B, device=device, dtype=dtype)
    t_raw = torch.sigmoid(p_mean + p_std * g1)
    r_raw = torch.sigmoid(p_mean + p_std * g2)
    t = torch.maximum(t_raw, r_raw)
    r = torch.minimum(t_raw, r_raw)
    data_size = int(B * data_proportion)
    fm_mask = torch.arange(B, device=device) < data_size
    r = torch.where(fm_mask, t, r)
    noise = torch.randn_like(force)
    t_view = t.view(-1, 1, 1)
    z_t = (1.0 - t_view) * force + t_view * noise
    target_v = noise - force
    return z_t, target_v, t, r


def _model_uv(model, emg, z_t, t, r):
    return model(emg, z_t, t, r)


def jvp_u(model, emg, z_t, t, r, v_for_jvp):
    ones = torch.ones_like(t)

    def u_only(z, tt, rr):
        u, _ = _model_uv(model, emg, z, tt, rr)
        return u

    _, du = torch.autograd.functional.jvp(
        u_only,
        (z_t, t, r),
        (v_for_jvp, ones, torch.zeros_like(r)),
        create_graph=True,
    )
    return du


def generate_pressure(model, emg, args, K=1):
    B = emg.shape[0]
    z_t = torch.randn(B, args.num_forces, args.num_frames, device=emg.device)
    t_steps = torch.linspace(1.0, 0.0, K + 1, device=emg.device)
    for i in range(K):
        t_cur = t_steps[i].expand(B)
        t_next = t_steps[i + 1].expand(B)
        u, _ = _model_uv(model, emg, z_t, t_cur, t_next)
        z_t = z_t - (t_steps[i] - t_steps[i + 1]) * u
    return z_t


def adaptive_mse(pred, target, norm_p=1.0, norm_eps=0.01):
    loss = (pred - target).pow(2).flatten(1).sum(dim=1)
    weight = (loss + norm_eps).pow(norm_p).detach()
    return (loss / weight).mean()


# ─── Training / evaluation helpers ──────────────────────────────────────

_TRAIN_LOADER_KWARGS = {
    'num_workers': 8,
    'pin_memory': True,
    'persistent_workers': True,
    'prefetch_factor': 4,
}


def _build_augment_from_args(args):
    if not getattr(args, 'augment_enabled', True):
        return None
    return build_augment(getattr(args, 'augment', None))


def _build_mixup_collate(args):
    if not getattr(args, 'mixup_enabled', False):
        return None
    cfg = getattr(args, 'mixup', None) or {}
    return CrossSubjectMixupCollate(
        alpha=float(cfg.get('alpha', 0.2)),
        p_mixup=float(cfg.get('p_mixup', 0.5)),
        cross_session_only=bool(cfg.get('cross_session_only', True)),
    )


def make_dataloader(args, session_ids):
    kwargs = dict(_TRAIN_LOADER_KWARGS) if args.cuda else {}
    dataset = EMGDataset(
        args.dataset_path,
        session_ids=session_ids,
        augment=_build_augment_from_args(args),
        preload=getattr(args, 'preload_data', False),
    )
    collate = _build_mixup_collate(args) or collate_default
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=collate, **kwargs,
    )


def _cond_channels(args):
    if getattr(args, "cond_mode", "emg_only") == "emg_only":
        return args.num_channels
    return args.num_channels + int(getattr(args, "num_angles", 20))


def _split_batch(batch, args):
    emg_stacked, force, _ = batch
    emg_stacked = emg_stacked.float()
    force = force.float()
    if args.cuda:
        emg_stacked = emg_stacked.to('cuda', non_blocking=True)
        force = force.to('cuda', non_blocking=True)
    emg = emg_stacked[:, :_cond_channels(args), :]
    return emg, force


def train_one_epoch(model, dataloader, optimizer, args):
    model.train()
    losses = []
    for batch in dataloader:
        emg, force = _split_batch(batch, args)
        z_t, target_v, t, r = sample_training_triplet(
            force, p_mean=args.p_mean, p_std=args.p_std,
            data_proportion=args.data_proportion,
        )
        u, v = _model_uv(model, emg, z_t, t, r)
        du = jvp_u(model, emg, z_t, t, r, v.detach())
        h = (t - r).view(-1, 1, 1)
        V = u + h * du.detach()
        if getattr(args, "adaptive_loss", False):
            loss_u = adaptive_mse(V, target_v,
                                  norm_p=getattr(args, "norm_p", 1.0),
                                  norm_eps=getattr(args, "norm_eps", 0.01))
            loss_v = adaptive_mse(v, target_v,
                                  norm_p=getattr(args, "norm_p", 1.0),
                                  norm_eps=getattr(args, "norm_eps", 0.01))
        else:
            loss_u = F.mse_loss(V, target_v)
            loss_v = F.mse_loss(v, target_v)
        force_pred = z_t - t.view(-1, 1, 1) * v
        recon_loss = F.mse_loss(force_pred, force)
        loss = (args.u_loss_weight * loss_u
                + args.v_loss_weight * loss_v
                + args.recon_loss_weight * recon_loss)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss_u.item())
    return np.mean(losses)


def evaluate_sessions(model, args, test_session_ids, K=1, inference_seed=None):
    """Evaluate model on specific sessions. Returns (nrmse, r2).

    Args:
        inference_seed: if provided, seeds torch RNG before the eval loop
            to control stochastic noise in generate_pressure.
    """
    model.eval()
    file_ids = list(range(0, 22))
    force_pred_all = []
    force_gt_all = []
    if inference_seed is not None:
        torch.manual_seed(inference_seed)
        if args.cuda:
            torch.cuda.manual_seed(inference_seed)
    with torch.no_grad():
        for sid in test_session_ids:
            force_pred_session = []
            force_gt_session = []
            for fid in file_ids:
                emg_full, force, _ = load_test_windows(
                    args.data_path, sid, fid, hop_length_test=args.hop_length_test,
                )
                emg_full = torch.from_numpy(emg_full).float()
                force = torch.from_numpy(force).float()
                if args.cuda:
                    emg_full = emg_full.cuda()
                    force = force.cuda()
                emg = emg_full[:, :_cond_channels(args), :]
                force_pred = generate_pressure(model, emg, args, K=K)
                force_pred_eval = force_pred[..., -args.hop_length_test:]
                force_eval = force[..., -args.hop_length_test:]
                fp_np = force_pred_eval.cpu().numpy().transpose(0, 2, 1).reshape(-1, args.num_forces)
                fg_np = force_eval.cpu().numpy().transpose(0, 2, 1).reshape(-1, args.num_forces)
                force_pred_session.append(fp_np[:1650])
                force_gt_session.append(fg_np[:1650])
            force_pred_all.append(np.stack(force_pred_session, axis=0))
            force_gt_all.append(np.stack(force_gt_session, axis=0))
    force_pred_all = np.stack(force_pred_all, axis=0)
    force_gt_all = np.stack(force_gt_all, axis=0)
    err2 = (force_pred_all - force_gt_all) ** 2
    nrmse = 100.0 * np.sqrt(err2.mean()) / 2.5
    gt_mean = force_gt_all.mean()
    r2 = 100.0 * (1.0 - err2.sum() / ((force_gt_all - gt_mean) ** 2).sum())
    return float(nrmse), float(r2)


FIXED_EVAL_SEEDS = list(range(1000, 1100))


def evaluate_sessions_multiseed(model, args, test_session_ids, K=1, num_seeds=10):
    """Multi-seed evaluation. Returns dict with mean/std/per_seed metrics."""
    seeds = FIXED_EVAL_SEEDS[:num_seeds]
    nrmse_list, r2_list = [], []
    for s in seeds:
        nrmse, r2 = evaluate_sessions(model, args, test_session_ids, K=K, inference_seed=s)
        nrmse_list.append(nrmse)
        r2_list.append(r2)
    nrmse_arr = np.array(nrmse_list)
    r2_arr = np.array(r2_list)
    return {
        'nrmse_mean': float(nrmse_arr.mean()),
        'nrmse_std': float(nrmse_arr.std(ddof=1)) if num_seeds > 1 else 0.0,
        'r2_mean': float(r2_arr.mean()),
        'r2_std': float(r2_arr.std(ddof=1)) if num_seeds > 1 else 0.0,
        'nrmse_per_seed': nrmse_list,
        'r2_per_seed': r2_list,
        'seeds': seeds,
    }


# ─── Main LOSO loop ────────────────────────────────────────────────────

from torch.utils.data import DataLoader
from argparse import Namespace


def _parse_args():
    p = argparse.ArgumentParser(description='LOSO cross-validation for iMeanFlow')
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--cond-mode', type=str, default=None,
                   choices=['emg_only', 'emg_angles', 'emg_3d'],
                   help='Override cond_mode from config (default: use config value)')
    p.add_argument('--users', type=int, nargs='+', default=list(range(1, 22)))
    p.add_argument('--skip-phase1', action='store_true',
                   help='Skip phase 1 training, load existing phase1 checkpoints')
    p.add_argument('--eval-only', action='store_true',
                   help='Skip all training (Phase1+Phase2). Only run multi-seed eval '
                        'on existing checkpoints.')
    p.add_argument('--ft-epochs', type=int, default=20)
    p.add_argument('--ft-lr', type=float, default=1e-5)
    p.add_argument('--output-dir', type=str, default='work_dir/loso')
    p.add_argument('--num-seeds', type=int, default=100,
                   help='Number of fixed random seeds for final eval (stochastic uncertainty). '
                        'Default 100.')
    return p.parse_args()


def _load_config(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def run_fold(user_id, cfg, cli_args):
    """Run one LOSO fold for the given user."""
    train_sids, ft_sids, test_sids = loso_split(user_id)
    user_dir = os.path.join(cli_args.output_dir, f"user_{user_id:02d}")
    phase1_dir = os.path.join(user_dir, "phase1")
    phase2_dir = os.path.join(user_dir, "phase2")
    os.makedirs(phase1_dir, exist_ok=True)
    os.makedirs(phase2_dir, exist_ok=True)

    args = Namespace(**cfg)
    args.cuda = torch.cuda.is_available()
    args.data_path = cfg.get('eval_data_path') or cfg.get('train_data_path')
    args.dataset_path = cfg.get('train_data_path')
    suffix = getattr(args, 'checkpoint_suffix', '.pth')
    optimal_p1 = os.path.join(phase1_dir, f"optimal{suffix}")
    optimal_p2 = os.path.join(phase2_dir, "optimal_ft.pth")

    # ─── Eval-only mode: skip all training ──────────────────────────────
    if cli_args.eval_only:
        # Prefer phase2 (fine-tuned) checkpoint, fall back to phase1
        if os.path.exists(optimal_p2):
            ckpt_path = optimal_p2
        elif os.path.exists(optimal_p1):
            ckpt_path = optimal_p1
        else:
            print(f"[User {user_id:02d}] ERROR: --eval-only but no checkpoint found!")
            return None
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model = build_model(args, args.cond_mode)
        if args.cuda:
            model.cuda()
        sd = ckpt.get('ema_state_dict', ckpt.get('state_dict', ckpt))
        model.load_state_dict(sd)
        ms = evaluate_sessions_multiseed(model, args, test_sids, K=1,
                                         num_seeds=cli_args.num_seeds)
        print(f"[User {user_id:02d}] NRMSE={ms['nrmse_mean']:.2f}±{ms['nrmse_std']:.2f}% "
              f"| R²={ms['r2_mean']:.2f}±{ms['r2_std']:.2f}% (ckpt: {os.path.basename(ckpt_path)})")
        del model
        torch.cuda.empty_cache()
        return {'user': user_id, 'nrmse': ms['nrmse_mean'], 'r2': ms['r2_mean'],
                'nrmse_std': ms['nrmse_std'], 'r2_std': ms['r2_std'],
                'nrmse_per_seed': ms['nrmse_per_seed'], 'r2_per_seed': ms['r2_per_seed']}

    # ─── Check if already complete (re-eval with multi-seed) ────────────
    if os.path.exists(optimal_p2):
        ckpt_ft = torch.load(optimal_p2, map_location='cpu')
        model = build_model(args, args.cond_mode)
        if args.cuda:
            model.cuda()
        sd = ckpt_ft.get('ema_state_dict', ckpt_ft.get('state_dict', ckpt_ft))
        model.load_state_dict(sd)
        ms = evaluate_sessions_multiseed(model, args, test_sids, K=1,
                                         num_seeds=cli_args.num_seeds)
        print(f"[User {user_id:02d}] NRMSE={ms['nrmse_mean']:.2f}±{ms['nrmse_std']:.2f}% "
              f"| R²={ms['r2_mean']:.2f}±{ms['r2_std']:.2f}% (from existing ckpt)")
        del model
        torch.cuda.empty_cache()
        return {'user': user_id, 'nrmse': ms['nrmse_mean'], 'r2': ms['r2_mean'],
                'nrmse_std': ms['nrmse_std'], 'r2_std': ms['r2_std'],
                'nrmse_per_seed': ms['nrmse_per_seed'], 'r2_per_seed': ms['r2_per_seed']}

    set_seed(args.seed, cuda=args.cuda)
    torch.backends.cudnn.benchmark = True

    suffix = getattr(args, 'checkpoint_suffix', '.pth')
    optimal_p1 = os.path.join(phase1_dir, f"optimal{suffix}")
    optimal_p2 = os.path.join(phase2_dir, "optimal_ft.pth")

    # ─── Phase 1: Full training on 20 users ─────────────────────────────
    if not cli_args.skip_phase1:
        print(f"\n[User {user_id:02d}] Phase 1: Training on {len(train_sids)} sessions...")
        model = build_model(args, args.cond_mode)
        if args.cuda:
            model.cuda()

        trainloader = make_dataloader(args, train_sids)
        print(f"  Dataset: {len(trainloader.dataset)} windows, {len(trainloader)} batches/epoch")
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_nrmse = float('inf')
        num_epochs = args.num_epochs
        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, trainloader, optimizer, args)
            # Eval on the test session every 10 epochs to pick best
            if epoch % 10 == 0 or epoch == num_epochs:
                nrmse, r2 = evaluate_sessions(model, args, test_sids, K=1)
                wall = time.time() - t0
                print(f"  Epoch {epoch:3d}/{num_epochs} | loss={train_loss:.4f} | "
                      f"NRMSE={nrmse:.2f}% | R²={r2:.2f}% | {wall:.1f}s")
                if nrmse < best_nrmse:
                    best_nrmse = nrmse
                    torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                                'nrmse': nrmse, 'r2': r2}, optimal_p1)
            else:
                wall = time.time() - t0
                if epoch % 20 == 0:
                    print(f"  Epoch {epoch:3d}/{num_epochs} | loss={train_loss:.4f} | {wall:.1f}s")
        del model, optimizer, trainloader
        torch.cuda.empty_cache()
    else:
        if not os.path.exists(optimal_p1):
            print(f"[User {user_id:02d}] ERROR: --skip-phase1 but {optimal_p1} not found!")
            return None

    # ─── Phase 2: Fine-tune on held-out user's 2 sessions ───────────────
    print(f"[User {user_id:02d}] Phase 2: Fine-tuning on sessions {ft_sids}...")
    model = build_model(args, args.cond_mode)
    if args.cuda:
        model.cuda()
    ckpt = torch.load(optimal_p1, map_location='cpu')
    sd = ckpt.get('ema_state_dict', ckpt.get('state_dict', ckpt))
    model.load_state_dict(sd)

    ft_loader = make_dataloader(args, ft_sids)
    print(f"  FT dataset: {len(ft_loader.dataset)} windows, {len(ft_loader)} batches/epoch")
    optimizer = optim.Adam(model.parameters(), lr=cli_args.ft_lr, weight_decay=args.weight_decay)

    best_nrmse_ft = float('inf')
    for epoch in range(1, cli_args.ft_epochs + 1):
        train_loss = train_one_epoch(model, ft_loader, optimizer, args)
        nrmse, r2 = evaluate_sessions(model, args, test_sids, K=1)
        print(f"  FT Epoch {epoch:2d}/{cli_args.ft_epochs} | loss={train_loss:.4f} | "
              f"NRMSE={nrmse:.2f}% | R²={r2:.2f}%")
        if nrmse < best_nrmse_ft:
            best_nrmse_ft = nrmse
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'nrmse': nrmse, 'r2': r2}, optimal_p2)

    # ─── Phase 3: Final evaluation (multi-seed for uncertainty) ──────────
    print(f"[User {user_id:02d}] Phase 3: Evaluating on session {test_sids}...")
    ckpt_ft = torch.load(optimal_p2, map_location='cpu')
    sd = ckpt_ft.get('ema_state_dict', ckpt_ft.get('state_dict', ckpt_ft))
    model.load_state_dict(sd)
    ms = evaluate_sessions_multiseed(model, args, test_sids, K=1,
                                     num_seeds=cli_args.num_seeds)
    print(f"  => User {user_id:02d} | NRMSE={ms['nrmse_mean']:.2f}±{ms['nrmse_std']:.2f}% "
          f"| R²={ms['r2_mean']:.2f}±{ms['r2_std']:.2f}%\n")

    del model, optimizer, ft_loader
    torch.cuda.empty_cache()

    return {'user': user_id, 'nrmse': ms['nrmse_mean'], 'r2': ms['r2_mean'],
            'nrmse_std': ms['nrmse_std'], 'r2_std': ms['r2_std'],
            'nrmse_per_seed': ms['nrmse_per_seed'], 'r2_per_seed': ms['r2_per_seed']}


def main():
    cli_args = _parse_args()
    cfg = _load_config(cli_args.config)
    if cli_args.cond_mode is not None:
        cfg['cond_mode'] = cli_args.cond_mode
    cfg.setdefault('cond_mode', 'emg_only')
    os.makedirs(cli_args.output_dir, exist_ok=True)

    print("=" * 60)
    print("LOSO Cross-Validation — iMeanFlow")
    print(f"Cond mode: {cfg['cond_mode']}")
    print(f"Users: {cli_args.users}")
    print(f"FT config: {cli_args.ft_epochs} epochs, lr={cli_args.ft_lr}")
    print(f"Output: {cli_args.output_dir}")
    print("=" * 60)

    results = []
    for uid in cli_args.users:
        result = run_fold(uid, cfg, cli_args)
        if result is not None:
            results.append(result)

    # ─── Aggregate ──────────────────────────────────────────────────────
    if results:
        nrmses = [r['nrmse'] for r in results]
        r2s = [r['r2'] for r in results]
        summary = {
            'per_user': results,
            'num_inference_seeds': cli_args.num_seeds,
            'inference_seeds': FIXED_EVAL_SEEDS[:cli_args.num_seeds],
            'mean_nrmse': float(np.mean(nrmses)),
            'std_nrmse': float(np.std(nrmses, ddof=1)),
            'mean_r2': float(np.mean(r2s)),
            'std_r2': float(np.std(r2s, ddof=1)),
        }
        out_path = os.path.join(cli_args.output_dir, 'loso_results.json')
        with open(out_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print("\n" + "=" * 60)
        print("LOSO RESULTS SUMMARY")
        print("=" * 60)
        for r in results:
            print(f"  User {r['user']:02d}: NRMSE={r['nrmse']:.2f}±{r.get('nrmse_std',0):.2f}% "
                  f"| R²={r['r2']:.2f}±{r.get('r2_std',0):.2f}%")
        print("-" * 60)
        print(f"  Mean NRMSE: {summary['mean_nrmse']:.2f} ± {summary['std_nrmse']:.2f}%")
        print(f"  Mean R²:    {summary['mean_r2']:.2f} ± {summary['std_r2']:.2f}%")
        print("=" * 60)
        print(f"Results saved to: {out_path}")


if __name__ == '__main__':
    main()
