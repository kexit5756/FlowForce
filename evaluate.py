from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys
from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nets.flow import build_model
from utils import (
    load_checkpoint,
    set_seed,
    TrainingLogger,
    resolve_log_paths,
    eval_dataloader,
    session_mean_std,
    TOTAL_SESSION,
)

from train import _split_eval_batch, generate_pressure


def _parse_cli_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Standalone iMeanFlow evaluator (only_emg)')
    p.add_argument('--config', type=str, required=True, help='YAML config used at training')
    p.add_argument('--ckpt', type=str, required=True, help='Checkpoint .pth to evaluate')
    p.add_argument('--K', type=int, nargs='+', default=None,
                   help='Override eval_K from YAML (e.g. --K 1 2 4)')
    p.add_argument('--eval-data-path', type=str, default=None,
                   help='Override eval_data_path from YAML')
    p.add_argument('--hop-length-test', type=int, default=None,
                   help='Override hop_length_test from YAML')
    p.add_argument('--label', type=str, default=None,
                   help='Optional display label (defaults to basename(ckpt))')
    p.add_argument('--out-dir', type=str, default=None,
                   help='Directory to save metrics + raw predictions. '
                        'Defaults to <ckpt-dir>/eval_results/<label>/.')
    p.add_argument('--save-arrays', action='store_true', default=True,
                   help='Save raw (S,F,1650,9) prediction/gt tensors as predictions.npz '
                        '(default: on).')
    p.add_argument('--no-save-arrays', dest='save_arrays', action='store_false')
    p.add_argument('--num-seeds', type=int, default=100,
                   help='Number of random seeds for stochastic inference. '
                        'Reports mean+-std of NRMSE/R2 across seeds. (default: 100)')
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
    return Namespace(**cfg)


def _slugify(label: str) -> str:
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in label).strip('_')


def _evaluate_with_arrays(model, args, logger, epoch, inference_seed=None):
    """Run the eval loop and additionally return raw per-(session,file,frame,dim) tensors.

    Mirrors train.evaluate() but also stacks the per-file predictions/GTs into
    (S, F, 1650, num_forces) arrays per K, so downstream code can compute
    per-session / per-(session,file) metrics without changing the training loop.

    Args:
        inference_seed: if provided, seeds torch RNG before sampling to control
            the stochastic noise in generate_pressure. Different seeds produce
            different predictions from the same model.
    """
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
    # Reset RNG right before sampling so the initial noise fed to
    # generate_pressure is deterministic for this seed.
    seed = inference_seed if inference_seed is not None else args.seed
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)
    with torch.no_grad():
        current_session_idx = None
        for batch in dataloader:
            emg, force, session_idx, file_idx, sid, fid = _split_eval_batch(
                batch, args, cuda=args.cuda,
            )
            eval_file_idx += 1
            if current_session_idx != session_idx:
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

            if file_idx + 1 == len(file_ids) or (file_idx + 1) % 5 == 0:
                logger.log_line(
                    'Epoch {:d} | Eval progress {}/{} files | Current session {} file {}'.format(
                        epoch, eval_file_idx, total_eval_files, sid, fid,
                    )
                )

    results = {}
    for K in eval_K:
        bucket = per_K[K]
        force_pred_all = np.stack(
            [np.stack(bucket['force_pred_session'][s], axis=0) for s in range(len(session_ids))], axis=0,
        )
        force_gt_all = np.stack(
            [np.stack(bucket['force_gt_session'][s], axis=0) for s in range(len(session_ids))], axis=0,
        )
        err2 = (force_pred_all - force_gt_all) ** 2
        # 附录 S2 写作逐区域中心化。此处保留原作者全局均值，另用 course/check_metrics.py 对照。
        gt_mean = force_gt_all.mean()
        dev2 = (force_gt_all - gt_mean) ** 2

        # 附录 S1 的归一化上限为 2.5，下面两项均以百分数报告。
        nrmse = 100.0 * np.sqrt(err2.mean()) / 2.5
        r2 = 100.0 * (1.0 - err2.sum() / dev2.sum())
        nrmse_file = 100.0 * np.sqrt(err2.mean((0, 2, 3))) / 2.5
        r2_file = 100.0 * (1.0 - err2.sum((0, 2, 3)) / dev2.sum((0, 2, 3)))
        nrmse_sess = 100.0 * np.sqrt(err2.mean((1, 2, 3))) / 2.5
        sess_gt_mean = force_gt_all.mean(axis=(1, 2, 3), keepdims=True)
        sess_sst = ((force_gt_all - sess_gt_mean) ** 2).sum((1, 2, 3))
        r2_sess = 100.0 * (1.0 - err2.sum((1, 2, 3)) / sess_sst)
        nrmse_sess_file = 100.0 * np.sqrt(err2.mean((2, 3))) / 2.5
        sf_gt_mean = force_gt_all.mean(axis=(2, 3), keepdims=True)
        sf_sst = ((force_gt_all - sf_gt_mean) ** 2).sum((2, 3))
        with np.errstate(divide='ignore', invalid='ignore'):
            r2_sess_file = 100.0 * (1.0 - err2.sum((2, 3)) / sf_sst)

        nrmse_sess_mean, nrmse_sess_std = session_mean_std(nrmse_sess)
        r2_sess_mean, r2_sess_std = session_mean_std(r2_sess)

        results[K] = {
            'loss_u': float(np.mean(bucket['losses_u'])),
            'loss_v': float(np.mean(bucket['losses_v'])),
            'NRMSE': float(nrmse),
            'R2': float(r2),
            'NRMSE_sess_mean': nrmse_sess_mean,
            'NRMSE_sess_std': nrmse_sess_std,
            'R2_sess_mean': r2_sess_mean,
            'R2_sess_std': r2_sess_std,
            'NRMSE_filewise': nrmse_file,
            'R2_filewise': r2_file,
            'NRMSE_sessionwise': nrmse_sess,
            'R2_sessionwise': r2_sess,
            'NRMSE_session_file': nrmse_sess_file,
            'R2_session_file': r2_sess_file,
            '_force_pred': force_pred_all,
            '_force_gt': force_gt_all,
        }
    results['_session_ids'] = np.array(session_ids, dtype=np.int32)
    results['_file_ids'] = np.array(file_ids, dtype=np.int32)
    return results


def _dump_metrics(out_dir, K, res, session_ids, file_ids, label, ckpt_path, ckpt_epoch,
                  data_path, save_arrays, logger):
    k_dir = os.path.join(out_dir, 'K{}'.format(K))
    os.makedirs(k_dir, exist_ok=True)

    summary = {
        'label': label,
        'K': int(K),
        'ckpt': os.path.abspath(ckpt_path),
        'ckpt_epoch': ckpt_epoch,
        'data_path': data_path,
        'session_ids': [int(s) for s in session_ids],
        'file_ids': [int(f) for f in file_ids],
        'overall': {
            'loss_u': res['loss_u'],
            'loss_v': res['loss_v'],
            'NRMSE': res['NRMSE'],
            'R2': res['R2'],
            'NRMSE_sess_mean': res['NRMSE_sess_mean'],
            'NRMSE_sess_std': res['NRMSE_sess_std'],
            'R2_sess_mean': res['R2_sess_mean'],
            'R2_sess_std': res['R2_sess_std'],
        },
        'per_session': [
            {
                'session_id': int(sid),
                'NRMSE': float(res['NRMSE_sessionwise'][i]),
                'R2': float(res['R2_sessionwise'][i]),
            }
            for i, sid in enumerate(session_ids)
        ],
        'per_file': [
            {
                'file_id': int(fid),
                'NRMSE': float(res['NRMSE_filewise'][j]),
                'R2': float(res['R2_filewise'][j]),
            }
            for j, fid in enumerate(file_ids)
        ],
        'per_session_file': {
            'shape': [len(session_ids), len(file_ids)],
            'NRMSE': res['NRMSE_session_file'].tolist(),
            'R2': res['R2_session_file'].tolist(),
        },
    }

    metrics_path = os.path.join(k_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.log_line('K={} metrics -> {}'.format(K, metrics_path))

    csv_path = os.path.join(k_dir, 'per_session.csv')
    with open(csv_path, 'w') as f:
        f.write('session_id,NRMSE,R2\n')
        for row in summary['per_session']:
            f.write('{},{:.6f},{:.6f}\n'.format(row['session_id'], row['NRMSE'], row['R2']))
    logger.log_line('K={} per-session csv -> {}'.format(K, csv_path))

    file_csv_path = os.path.join(k_dir, 'per_file.csv')
    with open(file_csv_path, 'w') as f:
        f.write('file_id,NRMSE,R2\n')
        for row in summary['per_file']:
            f.write('{},{:.6f},{:.6f}\n'.format(row['file_id'], row['NRMSE'], row['R2']))
    logger.log_line('K={} per-file csv -> {}'.format(K, file_csv_path))

    if save_arrays:
        arr_path = os.path.join(k_dir, 'predictions.npz')
        np.savez_compressed(
            arr_path,
            force_pred=res['_force_pred'].astype(np.float32),
            force_gt=res['_force_gt'].astype(np.float32),
            session_ids=np.asarray(session_ids, dtype=np.int32),
            file_ids=np.asarray(file_ids, dtype=np.int32),
        )
        logger.log_line('K={} raw predictions -> {}  (shape {})'.format(
            K, arr_path, res['_force_pred'].shape,
        ))


def main():
    cli = _parse_cli_args()
    overrides = {
        'eval_data_path': cli.eval_data_path,
        'hop_length_test': cli.hop_length_test,
    }
    if cli.K is not None:
        overrides['eval_K'] = cli.K
    args = _load_config_to_namespace(cli.config, overrides=overrides)

    args.cuda = torch.cuda.is_available()
    set_seed(args.seed, cuda=args.cuda)
    args.model_path = os.path.dirname(os.path.abspath(cli.ckpt))
    args.data_path = args.eval_data_path or '/data/FlowForce/data1_Neurips2024/Dataset'
    if not os.path.exists(args.data_path):
        raise Exception(f"eval dataset not found at {args.data_path}")
    log_path, metrics_path = resolve_log_paths(args.model_path, None, None)
    args.log_file, args.metrics_file = log_path, metrics_path
    logger = TrainingLogger(log_path, metrics_path)
    logger.log_line('Standalone eval started')
    logger.log_line('Config: {}'.format(cli.config))
    logger.log_line('Checkpoint: {}'.format(cli.ckpt))
    logger.log_line('Cond mode: {}'.format(args.cond_mode))

    model = build_model(args, args.cond_mode)
    last_epoch = load_checkpoint(model, cli.ckpt)
    if args.cuda:
        model.cuda()

    epoch = last_epoch or 0
    num_seeds = max(1, cli.num_seeds)
    # Fixed 100 seeds (1000-1099) for reproducibility across all FlowForce evaluations
    FIXED_EVAL_SEEDS = list(range(1000, 1100))
    inference_seeds = FIXED_EVAL_SEEDS[:num_seeds]

    if num_seeds > 1:
        logger.log_line('Multi-seed eval: {} seeds {}'.format(num_seeds, inference_seeds))

    all_seed_results = []
    for seed_idx, inf_seed in enumerate(inference_seeds):
        if num_seeds > 1:
            logger.log_line('--- Seed {}/{}: inference_seed={} ---'.format(
                seed_idx + 1, num_seeds, inf_seed))
        results = _evaluate_with_arrays(model, args, logger=logger, epoch=epoch,
                                        inference_seed=inf_seed)
        all_seed_results.append(results)

    label = cli.label or os.path.splitext(os.path.basename(cli.ckpt))[0]
    label_slug = _slugify(label)
    out_dir = cli.out_dir or os.path.join(args.model_path, 'eval_results', label_slug)
    os.makedirs(out_dir, exist_ok=True)

    session_ids = all_seed_results[0]['_session_ids'].tolist()
    file_ids = all_seed_results[0]['_file_ids'].tolist()
    eval_Ks = sorted(k for k in all_seed_results[0].keys() if isinstance(k, int))

    if num_seeds == 1:
        # Single-seed: behave as before
        results = all_seed_results[0]
        for K in eval_Ks:
            res = results[K]
            logger.log_line(
                'EVAL | K={} | U loss: {:.4f} | V loss: {:.4f} | '
                'NRMSE(%): {:.2f} | R2(%): {:.2f} | '
                'NRMSE(sess mean+-std): {:.2f}+-{:.2f} | R2(sess mean+-std): {:.2f}+-{:.2f}'.format(
                    K, res['loss_u'], res['loss_v'],
                    res['NRMSE'], res['R2'],
                    res['NRMSE_sess_mean'], res['NRMSE_sess_std'],
                    res['R2_sess_mean'], res['R2_sess_std'],
                )
            )
            logger.log_line('K={} action-wise NRMSE(%): {}'.format(
                K, np.array2string(res['NRMSE_filewise'], precision=2, separator=', ')))
            logger.log_line('K={} action-wise R2(%): {}'.format(
                K, np.array2string(res['R2_filewise'], precision=2, separator=', ')))

            _dump_metrics(
                out_dir, K, res, session_ids, file_ids,
                label=label, ckpt_path=cli.ckpt, ckpt_epoch=last_epoch,
                data_path=args.data_path, save_arrays=cli.save_arrays,
                logger=logger,
            )
    else:
        # Multi-seed: aggregate across seeds and report mean+-std
        for K in eval_Ks:
            nrmse_vals = [r[K]['NRMSE'] for r in all_seed_results]
            r2_vals = [r[K]['R2'] for r in all_seed_results]
            nrmse_arr = np.array(nrmse_vals)
            r2_arr = np.array(r2_vals)
            nrmse_mean = float(nrmse_arr.mean())
            nrmse_std = float(nrmse_arr.std(ddof=1)) if len(nrmse_arr) > 1 else 0.0
            r2_mean = float(r2_arr.mean())
            r2_std = float(r2_arr.std(ddof=1)) if len(r2_arr) > 1 else 0.0

            logger.log_line(
                '=== MULTI-SEED SUMMARY | K={} | {} seeds ==='.format(K, num_seeds))
            logger.log_line(
                '  NRMSE(%): {:.4f} +- {:.4f}  (per-seed: {})'.format(
                    nrmse_mean, nrmse_std,
                    np.array2string(nrmse_arr, precision=4, separator=', ')))
            logger.log_line(
                '  R2(%):    {:.4f} +- {:.4f}  (per-seed: {})'.format(
                    r2_mean, r2_std,
                    np.array2string(r2_arr, precision=4, separator=', ')))

            # Also aggregate per-file metrics
            nrmse_file_all = np.stack([r[K]['NRMSE_filewise'] for r in all_seed_results], axis=0)
            r2_file_all = np.stack([r[K]['R2_filewise'] for r in all_seed_results], axis=0)
            logger.log_line('  Per-action NRMSE mean: {}'.format(
                np.array2string(nrmse_file_all.mean(axis=0), precision=2, separator=', ')))
            logger.log_line('  Per-action NRMSE std:  {}'.format(
                np.array2string(nrmse_file_all.std(axis=0, ddof=1), precision=4, separator=', ')))
            logger.log_line('  Per-action R2 mean:    {}'.format(
                np.array2string(r2_file_all.mean(axis=0), precision=2, separator=', ')))
            logger.log_line('  Per-action R2 std:     {}'.format(
                np.array2string(r2_file_all.std(axis=0, ddof=1), precision=4, separator=', ')))

            # Save multi-seed summary
            k_dir = os.path.join(out_dir, 'K{}'.format(K))
            os.makedirs(k_dir, exist_ok=True)
            summary = {
                'label': label,
                'K': int(K),
                'num_seeds': num_seeds,
                'inference_seeds': inference_seeds,
                'ckpt': os.path.abspath(cli.ckpt),
                'ckpt_epoch': last_epoch,
                'data_path': args.data_path,
                'overall': {
                    'NRMSE_mean': nrmse_mean,
                    'NRMSE_std': nrmse_std,
                    'R2_mean': r2_mean,
                    'R2_std': r2_std,
                    'NRMSE_per_seed': nrmse_vals,
                    'R2_per_seed': r2_vals,
                },
                'per_file': {
                    'file_ids': file_ids,
                    'NRMSE_mean': nrmse_file_all.mean(axis=0).tolist(),
                    'NRMSE_std': nrmse_file_all.std(axis=0, ddof=1).tolist(),
                    'R2_mean': r2_file_all.mean(axis=0).tolist(),
                    'R2_std': r2_file_all.std(axis=0, ddof=1).tolist(),
                },
            }
            metrics_path = os.path.join(k_dir, 'metrics_multiseed.json')
            with open(metrics_path, 'w') as f:
                json.dump(summary, f, indent=2)
            logger.log_line('  Saved -> {}'.format(metrics_path))

        # Also save full per-seed results for the first K (for downstream plotting)
        if cli.save_arrays and eval_Ks:
            K0 = eval_Ks[0]
            k_dir = os.path.join(out_dir, 'K{}'.format(K0))
            for seed_idx, (inf_seed, res) in enumerate(
                    zip(inference_seeds, all_seed_results)):
                arr_path = os.path.join(k_dir, 'predictions_seed{}.npz'.format(inf_seed))
                np.savez_compressed(
                    arr_path,
                    force_pred=res[K0]['_force_pred'].astype(np.float32),
                    force_gt=res[K0]['_force_gt'].astype(np.float32),
                    session_ids=np.asarray(session_ids, dtype=np.int32),
                    file_ids=np.asarray(file_ids, dtype=np.int32),
                )
            logger.log_line('Saved {} prediction arrays under {}'.format(
                num_seeds, k_dir))


if __name__ == '__main__':
    main()
