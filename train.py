from __future__ import absolute_import, division, print_function

import argparse
import copy
import csv
import os
import shutil
import sys
import time
from argparse import Namespace

import numpy as np
import torch
import torch.multiprocessing as _mp
import torch.nn.functional as F
import torch.optim as optim
import yaml

_mp.set_sharing_strategy('file_system')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nets.flow import build_model
from utils import (
    compute_force_metrics,
    session_mean_std,
    build_train_loader,
    eval_dataloader,
    find_latest_checkpoint,
    load_checkpoint,
    maybe_freeze_encoder,
    progress_interval_steps,
    setup_experiment,
    TOTAL_SESSION,
)


# ---------------- config plumbing ----------------

def _parse_cli_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Unified iMeanFlow training driver (only_emg only).',
    )
    p.add_argument('--config', type=str, required=True,
                   help='Path to a configs/only_emg/*.yaml file')
    p.add_argument('--model-path', type=str, default=None,
                   help='Override the YAML model_path (checkpoint/log directory)')
    p.add_argument('--resume-from', type=str, default=None,
                   help='Path to a specific checkpoint to resume from')
    return p.parse_args()


def _load_config_to_namespace(config_path: str, overrides: dict) -> Namespace:
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg.setdefault('model_path', None)
    cfg.setdefault('train_data_path', None)
    cfg.setdefault('eval_data_path', None)
    cfg.setdefault('log_file', None)
    cfg.setdefault('metrics_file', None)
    cfg.setdefault('resume_from', None)
    return Namespace(**cfg)


# ---------------- iMeanFlow primitives ----------------

def sample_training_triplet(force, p_mean=-0.4, p_std=1.0, data_proportion=0.5):
    """Sample (t, r) for iMeanFlow training, following the canonical reference."""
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
    # 式 (1) 在真实力和标准高斯噪声之间插值。t=0 是力，t=1 是噪声。
    z_t = (1.0 - t_view) * force + t_view * noise
    # 式 (2) 沿插值路径求导得到监督目标，符号与生成方向相反。
    target_v = noise - force
    return z_t, target_v, t, r


def _model_uv(model, emg, z_t, t, r):
    return model(emg, z_t, t, r)


def jvp_u(model, emg, z_t, t, r, v_for_jvp):
    ones = torch.ones_like(t)

    def u_only(z, tt, rr):
        u, _ = _model_uv(model, emg, z, tt, rr)
        return u

    # 式 (4) 对 (z,t,r) 沿 (v,1,0) 做 JVP，固定区间左端点 r。
    _, du = torch.autograd.functional.jvp(
        u_only,
        (z_t, t, r),
        (v_for_jvp, ones, torch.zeros_like(r)),
        create_graph=True,
    )
    return du


def generate_pressure(model, emg, args, K=1):
    """K-step iMeanFlow sampling on a uniform partition of [0, 1]."""
    B = emg.shape[0]
    z_t = torch.randn(B, args.num_forces, args.num_frames, device=emg.device)
    t_steps = torch.linspace(1.0, 0.0, K + 1, device=emg.device)
    for i in range(K):
        t_cur = t_steps[i].expand(B)
        t_next = t_steps[i + 1].expand(B)
        u, _ = _model_uv(model, emg, z_t, t_cur, t_next)
        # 式 (6) 反向更新。K=1 时只用区间平均速度 u，初值决定随机样本。
        z_t = z_t - (t_steps[i] - t_steps[i + 1]) * u
    return z_t


# ---------------- conditioning extraction ----------------

def _cond_channels(args):
    """Channels to hand the model: 8 sEMG for emg_only, full 28 (sEMG+pose) for
    the fused modes so the backbone can split sEMG vs the 20 MANUS angles."""
    if getattr(args, "cond_mode", "emg_only") == "emg_only":
        return args.num_channels
    return args.num_channels + int(getattr(args, "num_angles", 20))


def _split_batch(batch, args, cuda):
    """Move a training batch onto cuda and return (emg, force)."""
    emg_stacked, force, _ = batch
    emg_stacked = emg_stacked.float()
    force = force.float()
    if cuda:
        emg_stacked = emg_stacked.to('cuda', non_blocking=True)
        force = force.to('cuda', non_blocking=True)
    emg = emg_stacked[:, :_cond_channels(args), :]
    return emg, force


def _split_eval_batch(batch, args, cuda):
    """Unpack the per-recording eval bundle to (emg, force, ids)."""
    emg_full, force, _, session_idx, file_idx, sid, fid = batch
    session_idx = int(session_idx.item())
    file_idx = int(file_idx.item())
    sid = int(sid.item())
    fid = int(fid.item())

    emg_full = emg_full.squeeze(0).float()
    force = force.squeeze(0).float()
    if cuda:
        emg_full = emg_full.cuda()
        force = force.cuda()

    emg = emg_full[:, :_cond_channels(args), :]
    return emg, force, session_idx, file_idx, sid, fid


# ---------------- train / evaluate ----------------

def adaptive_mse(pred, target, norm_p=1.0, norm_eps=0.01):
    """Official iMeanFlow-style per-sample adaptive weighted MSE."""
    loss = (pred - target).pow(2).flatten(1).sum(dim=1)
    weight = (loss + norm_eps).pow(norm_p).detach()
    return (loss / weight).mean()


def _build_scheduler(optimizer, args, steps_per_epoch):
    warmup_epochs = int(getattr(args, "warmup_epochs", 0))
    if warmup_epochs <= 0:
        return None
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        return min(1.0, float(step + 1) / float(warmup_steps))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(model, dataloader, optimizer, scheduler, args, logger, epoch,
          ema_model=None, ema_step=0):
    model.train()
    losses = []
    aux_losses = []
    total_steps = len(dataloader)
    log_every = progress_interval_steps(total_steps, args.progress_interval)
    train_start_time = time.time()

    for step, batch in enumerate(dataloader, 1):
        emg, force = _split_batch(batch, args, cuda=args.cuda)
        z_t, target_v, t, r = sample_training_triplet(
            force, p_mean=args.p_mean, p_std=args.p_std, data_proportion=args.data_proportion,
        )
        u, v = _model_uv(model, emg, z_t, t, r)
        du = jvp_u(model, emg, z_t, t, r, v.detach())
        h = (t - r).view(-1, 1, 1)
        # 式 (5) 只截断总导数的梯度，u 仍参与反向传播。h=0 时变成直接速度监督。
        V = u + h * du.detach()
        # 式 (2)、(5) 的实现还可按样本误差自适应加权，纯肌电配置默认开启。
        if getattr(args, "adaptive_loss", False):
            loss_u = adaptive_mse(
                V, target_v,
                norm_p=getattr(args, "norm_p", 1.0),
                norm_eps=getattr(args, "norm_eps", 0.01),
            )
            loss_v = adaptive_mse(
                v, target_v,
                norm_p=getattr(args, "norm_p", 1.0),
                norm_eps=getattr(args, "norm_eps", 0.01),
            )
        else:
            loss_u = F.mse_loss(V, target_v)
            loss_v = F.mse_loss(v, target_v)
        # 式 (7) 的有限模型类比。这里用瞬时速度还原力，默认重建损失权重为零。
        force_pred = z_t - t.view(-1, 1, 1) * v
        recon_loss = F.mse_loss(force_pred, force)
        loss = (
            args.u_loss_weight * loss_u
            + args.v_loss_weight * loss_v
            + args.recon_loss_weight * recon_loss
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if ema_model is not None:
            ema_step += 1
            update_ema(ema_model, model, decay=ema_decay_for_step(args, ema_step))

        losses.append(loss_u.item())
        aux_losses.append(loss_v.item())

        if step % log_every == 0 or step == total_steps:
            logger.log_progress(
                epoch,
                float(step) / total_steps,
                step,
                total_steps,
                np.mean(losses),
                np.mean(aux_losses),
                time.time() - train_start_time,
            )
    return np.mean(losses), np.mean(aux_losses), ema_step


def evaluate(model, args, logger=None, epoch=None):
    eval_K = [int(k) for k in getattr(args, 'eval_K', [1])]
    session_ids = list(range(3, TOTAL_SESSION, 3))
    file_ids = list(range(0, 22))
    dataloader = eval_dataloader(args)
    model.eval()
    per_K = {K: {
        'losses_u': [],
        'losses_v': [],
        'force_pred_session': [[] for _ in session_ids],
        'force_gt_session': [[] for _ in session_ids],
    } for K in eval_K}
    total_eval_files = len(session_ids) * len(file_ids)
    eval_file_idx = 0
    with torch.no_grad():
        current_session_idx = None
        for batch in dataloader:
            emg, force, session_idx, file_idx, sid, fid = _split_eval_batch(
                batch, args, cuda=args.cuda,
            )
            eval_file_idx += 1
            if logger is not None and epoch is not None and current_session_idx != session_idx:
                current_session_idx = session_idx
                logger.log_line(
                    'Epoch {:d} | Eval session {:d}/{:d} | Session ID {}'.format(
                        epoch, session_idx + 1, len(session_ids), sid,
                    )
                )

            for K in eval_K:
                force_pred = generate_pressure(model, emg, args, K=K)
                force_pred_eval = force_pred[..., -args.hop_length_test:]
                force_eval = force[..., -args.hop_length_test:]
                bucket = per_K[K]
                bucket['losses_u'].append(F.mse_loss(force_pred_eval, force_eval).item())
                bucket['losses_v'].append(F.l1_loss(force_pred_eval, force_eval).item())
                force_pred_np = force_pred_eval.cpu().numpy().transpose(0, 2, 1).reshape(-1, args.num_forces)
                force_np = force_eval.cpu().numpy().transpose(0, 2, 1).reshape(-1, args.num_forces)
                bucket['force_pred_session'][session_idx].append(force_pred_np[:1650])
                bucket['force_gt_session'][session_idx].append(force_np[:1650])

            if logger is not None and epoch is not None and (file_idx + 1 == len(file_ids) or (file_idx + 1) % 5 == 0):
                logger.log_line(
                    'Epoch {:d} | Eval progress {}/{} files | Current session {} file {}'.format(
                        epoch, eval_file_idx, total_eval_files, sid, fid,
                    )
                )

    metrics_by_K = {}
    for K in eval_K:
        bucket = per_K[K]
        force_pred_session_all = np.stack(
            [np.stack(bucket['force_pred_session'][s], axis=0) for s in range(len(session_ids))], axis=0,
        )
        force_gt_session_all = np.stack(
            [np.stack(bucket['force_gt_session'][s], axis=0) for s in range(len(session_ids))], axis=0,
        )
        nrmse, nrmse_filewise, r2, r2_filewise, nrmse_sessionwise, r2_sessionwise = compute_force_metrics(
            force_pred_session_all, force_gt_session_all,
        )
        metrics_by_K[K] = (
            float(np.mean(bucket['losses_u'])),
            float(np.mean(bucket['losses_v'])),
            nrmse,
            nrmse_filewise,
            r2,
            r2_filewise,
            nrmse_sessionwise,
            r2_sessionwise,
        )
    return metrics_by_K


def _append_ema_k_metrics(args, epoch, metrics_by_K):
    path = os.path.join(args.model_path, "k_metrics_ema.csv")
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["epoch", "K", "test_u_loss", "test_v_loss", "nrmse", "r2"])
        for K in sorted(metrics_by_K):
            loss_u, loss_v, nrmse, _nrmse_filewise, r2, _r2_filewise, _nrmse_sess, _r2_sess = metrics_by_K[K]
            writer.writerow([
                epoch,
                K,
                f"{loss_u:.6f}",
                f"{loss_v:.6f}",
                f"{nrmse:.4f}",
                f"{r2:.4f}",
            ])


def requires_grad(model, flag=False):
    for param in model.parameters():
        param.requires_grad = flag


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    ema_buffers = dict(ema_model.named_buffers())
    for name, buffer in model.named_buffers():
        if name not in ema_buffers:
            continue
        if torch.is_floating_point(ema_buffers[name]):
            ema_buffers[name].mul_(decay).add_(buffer.detach(), alpha=1.0 - decay)
        else:
            ema_buffers[name].copy_(buffer)


def build_ema_model(model, args):
    if not getattr(args, "ema_enabled", False):
        return None
    ema_model = copy.deepcopy(model)
    requires_grad(ema_model, False)
    ema_model.eval()
    update_ema(ema_model, model, decay=0.0)
    return ema_model


def ema_decay_for_step(args, step):
    decay = float(getattr(args, "ema_decay", 0.9999))
    if not getattr(args, "ema_warmup", True):
        return decay
    # MeanFlow-style warmup keeps early EMA responsive while converging to decay.
    return min(decay, (1.0 + step) / (10.0 + step))


# ---------------- entry point ----------------

def main():
    cli = _parse_cli_args()
    args = _load_config_to_namespace(
        cli.config,
        overrides={'model_path': cli.model_path, 'resume_from': cli.resume_from},
    )
    cond_mode = args.cond_mode

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    logger = setup_experiment(args)
    logger.log_line('Config file: {}'.format(cli.config))
    logger.log_line('Cond mode: {}'.format(cond_mode))

    config_copy_path = os.path.join(args.model_path, 'config.yaml')
    if os.path.abspath(cli.config) != os.path.abspath(config_copy_path):
        shutil.copy(cli.config, config_copy_path)

    model = build_model(args, cond_mode)
    maybe_freeze_encoder(model, args.freeze_encoder)
    if args.cuda:
        model.cuda()
    ema_model = build_ema_model(model, args)
    if ema_model is not None:
        logger.log_line('EMA enabled (decay={}, warmup={})'.format(
            getattr(args, "ema_decay", 0.9999), getattr(args, "ema_warmup", True)))

    start_epoch = 1
    resume_path = args.resume_from or find_latest_checkpoint(args.model_path, args.checkpoint_suffix)
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location='cpu')
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        if ema_model is not None and isinstance(checkpoint, dict) and 'ema_state_dict' in checkpoint:
            ema_model.load_state_dict(checkpoint['ema_state_dict'])
        last_epoch = int(checkpoint.get('epoch', 0)) if isinstance(checkpoint, dict) else 0
        start_epoch = last_epoch + 1 if last_epoch > 0 else 1
        logger.log_line('Resumed model from {}'.format(resume_path))
        logger.log_line('Starting from epoch {}'.format(start_epoch))

    trainloader = build_train_loader(args, cond_mode)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = _build_scheduler(optimizer, args, len(trainloader))

    best_nrmse = float('inf')
    best_ema_nrmse = float('inf')
    ema_step = max(0, start_epoch - 1) * len(trainloader)
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.num_epochs + 1):
        epoch_start_time = time.time()
        loss_u_train, loss_v_train, ema_step = train(
            model, trainloader, optimizer, scheduler, args, logger, epoch,
            ema_model=ema_model, ema_step=ema_step,
        )
        logger.log_line('Epoch {:d} | Eval started'.format(epoch))
        metrics_by_K = evaluate(model, args, logger=logger, epoch=epoch)
        eval_Ks = sorted(metrics_by_K.keys())
        primary_K = eval_Ks[0]
        for K in eval_Ks:
            (loss_u_test, loss_v_test,
             nrmse_test, nrmse_filewise_test, r2_test, r2_filewise_test,
             nrmse_sess_test, r2_sess_test) = metrics_by_K[K]
            nrmse_sess_mean, nrmse_sess_std = session_mean_std(nrmse_sess_test)
            r2_sess_mean, r2_sess_std = session_mean_std(r2_sess_test)
            logger.log_line('Epoch {:d} | K={} eval'.format(epoch, K))
            if K == primary_K:
                logger.log_epoch_summary(
                    epoch,
                    time.time() - epoch_start_time,
                    loss_u_train,
                    loss_v_train,
                    loss_u_test,
                    loss_v_test,
                    nrmse_test,
                    nrmse_filewise_test,
                    r2_test,
                    r2_filewise_test,
                    np,
                    nrmse_sess_mean,
                    nrmse_sess_std,
                    r2_sess_mean,
                    r2_sess_std,
                )
            else:
                logger.log_line(
                    'Epoch {:d} | K={} | Test U loss: {:.4f} | Test V loss: {:.4f} | '
                    'NRMSE(%): {:.2f} | R2(%): {:.2f} | '
                    'NRMSE(sess mean±std): {:.2f}±{:.2f} | R2(sess mean±std): {:.2f}±{:.2f}'.format(
                        epoch, K, loss_u_test, loss_v_test, nrmse_test, r2_test,
                        nrmse_sess_mean, nrmse_sess_std, r2_sess_mean, r2_sess_std,
                    )
                )
                logger.log_line('Epoch {:d} | K={} action-wise NRMSE(%): {}'.format(
                    epoch, K, np.array2string(nrmse_filewise_test, precision=2, separator=', ')))
                logger.log_line('Epoch {:d} | K={} action-wise R2(%): {}'.format(
                    epoch, K, np.array2string(r2_filewise_test, precision=2, separator=', ')))
        ema_metrics_by_K = None
        if ema_model is not None:
            logger.log_line('Epoch {:d} | EMA eval started'.format(epoch))
            ema_metrics_by_K = evaluate(ema_model, args, logger=logger, epoch=epoch)
            _append_ema_k_metrics(args, epoch, ema_metrics_by_K)
            for K in sorted(ema_metrics_by_K):
                (loss_u_test, loss_v_test,
                 nrmse_test, _nrmse_filewise, r2_test, _r2_filewise,
                 nrmse_sess_test, r2_sess_test) = ema_metrics_by_K[K]
                nrmse_sess_mean, nrmse_sess_std = session_mean_std(nrmse_sess_test)
                r2_sess_mean, r2_sess_std = session_mean_std(r2_sess_test)
                logger.log_line(
                    'Epoch {:d} | EMA K={} | Test U loss: {:.4f} | Test V loss: {:.4f} | '
                    'NRMSE(%): {:.2f} | R2(%): {:.2f} | '
                    'NRMSE(sess mean±std): {:.2f}±{:.2f} | R2(sess mean±std): {:.2f}±{:.2f}'.format(
                        epoch, K, loss_u_test, loss_v_test, nrmse_test, r2_test,
                        nrmse_sess_mean, nrmse_sess_std, r2_sess_mean, r2_sess_std,
                    )
                )
        info = {'epoch': epoch, 'state_dict': model.state_dict()}
        if ema_model is not None:
            info['ema_state_dict'] = ema_model.state_dict()

        primary_nrmse = float(metrics_by_K[primary_K][2])
        if primary_nrmse < best_nrmse:
            best_nrmse = primary_nrmse
            optimal_path = os.path.join(
                args.model_path, 'optimal{}'.format(args.checkpoint_suffix),
            )
            torch.save({**info, 'nrmse': primary_nrmse, 'K': primary_K}, optimal_path)
            logger.log_line('Epoch {:d} | optimal checkpoint updated (NRMSE={:.2f}%)'.format(
                epoch, primary_nrmse))
        if ema_metrics_by_K is not None:
            primary_ema_nrmse = float(ema_metrics_by_K[primary_K][2])
            if primary_ema_nrmse < best_ema_nrmse:
                best_ema_nrmse = primary_ema_nrmse
                optimal_ema_path = os.path.join(
                    args.model_path, 'optimal_ema{}'.format(args.checkpoint_suffix),
                )
                torch.save({**info, 'nrmse': primary_ema_nrmse, 'K': primary_K}, optimal_ema_path)
                logger.log_line('Epoch {:d} | optimal EMA checkpoint updated (NRMSE={:.2f}%)'.format(
                    epoch, primary_ema_nrmse))
        last_epoch = epoch

    final_path = os.path.join(
        args.model_path, 'final{}'.format(args.checkpoint_suffix),
    )
    final_info = {'epoch': last_epoch, 'state_dict': model.state_dict()}
    if ema_model is not None:
        final_info['ema_state_dict'] = ema_model.state_dict()
    torch.save(final_info, final_path)
    logger.log_line('final checkpoint written (epoch {:d})'.format(last_epoch))


if __name__ == '__main__':
    main()
