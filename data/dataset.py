from __future__ import annotations

import os
from collections import OrderedDict
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


NUM_EMG = 8
NUM_ANGLES = 20
NUM_FORCES = 9
NUM_FRAMES = 32
HOP_LENGTH = 32          # STFT hop (EMG samples per STFT frame)
TIME_LENGTH = 1248       # EMG samples per training window
EMG_SAMPLE_RATE = 2000   # Hz, used only for baseline-drift augmentation
FILE_IDS = list(range(0, 22))
TOTAL_SESSIONS = 64


class Augment:
    """Biologically-plausible augmentations for sEMG + hand-pose windows.

    Operates on numpy arrays ``(8, 1248)`` / ``(20, 1248)`` in-place style. Each
    augmentation is gated independently: set the relevant field to ``None`` (or
    its probability to 0) to disable just that one without affecting the rest.

    Notes on biological plausibility:
      * EMG noise/gain/drift mimic real per-electrode noise floor and skin-
        contact variation — common practice in sEMG literature.
      * Pose jitter (1-2 deg) matches the noise floor of consumer hand-tracking
        gloves (MANUS).
      * We deliberately do NOT do time reversal, left/right mirror, channel
        permutation, or finger swap — none are bio-plausible for this task.
    """

    def __init__(self,
                 emg_noise_sigma_rms: float | None = 0.02,
                 emg_gain_range: tuple[float, float] | None = (0.9, 1.1),
                 emg_drift_freq_hz: tuple[float, float] | None = (0.5, 2.0),
                 emg_drift_amp_rms: float = 0.03,
                 p_chan_dropout: float = 0.05,
                 pose_sigma_deg: float | None = 1.5,
                 rng: np.random.Generator | None = None):
        self.emg_noise_sigma_rms = emg_noise_sigma_rms
        self.emg_gain_range = emg_gain_range
        self.emg_drift_freq_hz = emg_drift_freq_hz
        self.emg_drift_amp_rms = emg_drift_amp_rms
        self.p_chan_dropout = p_chan_dropout
        self.pose_sigma_deg = pose_sigma_deg
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, emg: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        C_emg, T = emg.shape

        # Per-channel RMS, reused across noise/drift terms so the relative scale
        # tracks the actual signal energy in this window.
        rms = np.sqrt((emg * emg).mean(axis=1, keepdims=True)) + 1e-8

        if self.emg_noise_sigma_rms is not None and self.emg_noise_sigma_rms > 0:
            noise = self.rng.standard_normal(emg.shape).astype(np.float32)
            emg = emg + noise * (self.emg_noise_sigma_rms * rms).astype(np.float32)

        if self.emg_gain_range is not None:
            lo, hi = self.emg_gain_range
            gain = self.rng.uniform(lo, hi, size=(C_emg, 1)).astype(np.float32)
            emg = emg * gain

        if self.emg_drift_freq_hz is not None and self.emg_drift_amp_rms > 0:
            f_lo, f_hi = self.emg_drift_freq_hz
            f_hz = self.rng.uniform(f_lo, f_hi, size=(C_emg, 1)).astype(np.float32)
            phase = self.rng.uniform(0.0, 2.0 * np.pi, size=(C_emg, 1)).astype(np.float32)
            t = (np.arange(T, dtype=np.float32) / EMG_SAMPLE_RATE)[None, :]
            drift = np.sin(2.0 * np.pi * f_hz * t + phase)
            emg = emg + drift * (self.emg_drift_amp_rms * rms).astype(np.float32)

        if self.p_chan_dropout > 0 and self.rng.random() < self.p_chan_dropout:
            ch = int(self.rng.integers(0, C_emg))
            emg[ch] = 0.0

        if self.pose_sigma_deg is not None and self.pose_sigma_deg > 0:
            sigma_rad = np.float32(np.deg2rad(self.pose_sigma_deg))
            pose = pose + self.rng.standard_normal(pose.shape).astype(np.float32) * sigma_rad

        return emg.astype(np.float32, copy=False), pose.astype(np.float32, copy=False)


def build_augment(cfg: dict | None) -> Augment | None:
    """Materialize an ``Augment`` from the YAML ``augment:`` block.

    Returns ``None`` for an empty / missing block — caller is expected to gate
    on ``augment_enabled`` before calling. To turn off a specific aug, set its
    scalar / range field to ``null``; the rest keep running.
    """
    if not cfg:
        return None
    gain = cfg.get("emg_gain_range")
    drift = cfg.get("emg_drift_freq_hz")
    return Augment(
        emg_noise_sigma_rms=cfg.get("emg_noise_sigma_rms"),
        emg_gain_range=tuple(gain) if gain is not None else None,
        emg_drift_freq_hz=tuple(drift) if drift is not None else None,
        emg_drift_amp_rms=float(cfg.get("emg_drift_amp_rms", 0.0)),
        p_chan_dropout=float(cfg.get("p_chan_dropout", 0.0)),
        pose_sigma_deg=cfg.get("pose_sigma_deg"),
    )


def default_train_sessions() -> list[int]:
    """v1 train/test split: sessions whose id is NOT divisible by 3.

    Matches ``processing_ours.py`` (``s % 3 != 0``) and the iMF_ELF YAML
    ``train_session_pred`` lambda. Session 0 is excluded because the data
    pipeline starts at Session 1.
    """
    return [s for s in range(1, TOTAL_SESSIONS) if s % 3 != 0]


def default_test_sessions() -> list[int]:
    return [s for s in range(1, TOTAL_SESSIONS) if s % 3 == 0]


def _list_recordings(root_dir: str, session_ids: Iterable[int]) -> list[tuple[int, int, int]]:
    """Discover ``(sid, fid, T_frames)`` triples that exist on disk."""
    out: list[tuple[int, int, int]] = []
    for sid in session_ids:
        sess = os.path.join(root_dir, f"Session{sid}")
        if not os.path.isdir(sess):
            continue
        for fid in FILE_IDS:
            force_p = os.path.join(sess, f"force_{fid}.npy")
            if not os.path.exists(force_p):
                continue
            T_frames = int(np.load(force_p, mmap_mode="r").shape[1])
            out.append((sid, fid, T_frames))
    return out


class EMGDataset(Dataset):
    """Drop-in replacement for the legacy flat-array ``EMGDataset``.

    Returns ``(emg_stacked, force, force_class)`` with shapes
    ``(28, 1248)`` / ``(9, 32)`` / ``(9, 32)``. Channels 0..7 of
    ``emg_stacked`` are sEMG; channels 8..27 are MANUS pose. This matches the
    slicing in every v1 ``main_*.py`` (e.g. ``emg[:, :args.num_channels, :]``
    and ``emg[:, args.num_channels:args.num_channels+args.num_angles, :]``).

    Args:
        root_dir: directory containing ``Session{sid}/`` per-recording files.
        session_ids: which sessions to draw windows from. Defaults to v1's
            train split (sessions with ``s % 3 != 0``).
        hop_frames: stride between window starts in STFT-frame units. v1's
            preprocessor used ``hop_length_train=4``; we match that.
        force_dtype: returned dtype for ``force`` (defaults to float32; v1's
            old loader returned float64, callers cast to ``.float()`` later).
    """

    def __init__(self,
                 root_dir: str,
                 session_ids: Sequence[int] | None = None,
                 hop_frames: int = 4,
                 force_dtype=np.float32,
                 augment: Augment | None = None,
                 cache_max: int = 32,
                 preload: bool = False):
        super().__init__()
        self.root_dir = root_dir
        self.hop_frames = int(hop_frames)
        self.force_dtype = force_dtype
        self.augment = augment
        self.cache_max = int(cache_max)
        self.preload = bool(preload)

        sids = list(session_ids) if session_ids is not None else default_train_sessions()
        recordings = _list_recordings(root_dir, sids)

        self.index: list[tuple[int, int, int]] = []
        self._t_frames: dict[tuple[int, int], int] = {}
        for sid, fid, T_frames in recordings:
            self._t_frames[(sid, fid)] = T_frames
            for start in range(0, T_frames - NUM_FRAMES + 1, self.hop_frames):
                self.index.append((sid, fid, start))

        self._cache: OrderedDict[tuple[int, int], tuple[np.ndarray, ...]] | None = None
        self._rng: np.random.Generator | None = None

        # Optional full-RAM preload: read every recording eagerly (no mmap) so
        # __getitem__ becomes pure slice + augment. Forked DataLoader workers
        # share these arrays via copy-on-write, so 46GB stays resident once
        # rather than per-worker. Trades RAM for GPU utilisation.
        self._preloaded: dict[tuple[int, int], tuple[np.ndarray, ...]] | None = None
        if self.preload:
            import time
            t0 = time.perf_counter()
            n_bytes = 0
            store: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
            for sid, fid, _T in recordings:
                base = os.path.join(root_dir, f"Session{sid}")
                arrs = (
                    np.load(os.path.join(base, f"emg_{fid}.npy")),
                    np.load(os.path.join(base, f"pose_{fid}.npy")),
                    np.load(os.path.join(base, f"force_{fid}.npy")),
                    np.load(os.path.join(base, f"force_class_{fid}.npy")),
                )
                store[(sid, fid)] = arrs
                n_bytes += sum(a.nbytes for a in arrs)
            self._preloaded = store
            print(
                f"[EMGDataset] preloaded {len(store)} recordings, "
                f"{n_bytes / 1e9:.2f} GB in {time.perf_counter() - t0:.1f}s"
            )

    def __len__(self) -> int:
        return len(self.index)

    def _open(self, sid: int, fid: int) -> tuple[np.ndarray, ...]:
        if self._preloaded is not None:
            return self._preloaded[(sid, fid)]
        if self._cache is None:
            self._cache = OrderedDict()
        key = (sid, fid)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        base = os.path.join(self.root_dir, f"Session{sid}")
        val = (
            np.load(os.path.join(base, f"emg_{fid}.npy"), mmap_mode="r"),
            np.load(os.path.join(base, f"pose_{fid}.npy"), mmap_mode="r"),
            np.load(os.path.join(base, f"force_{fid}.npy"), mmap_mode="r"),
            np.load(os.path.join(base, f"force_class_{fid}.npy"), mmap_mode="r"),
        )
        self._cache[key] = val
        while len(self._cache) > self.cache_max:
            self._cache.popitem(last=False)
        return val

    def _worker_rng(self) -> np.random.Generator:
        # Lazy per-worker RNG seeded by torch's worker seed so each DataLoader
        # worker has an independent stream that's still deterministic per
        # (epoch, worker_id). Re-binds augment.rng on first call inside a worker.
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else None
            self._rng = np.random.default_rng(seed)
            if self.augment is not None:
                self.augment.rng = self._rng
        return self._rng

    def _read_window(self, sid: int, fid: int, start: int):
        emg, pose, force, fc = self._open(sid, fid)
        emg_s = start * HOP_LENGTH
        # `.copy()` detaches from the underlying mmap so torch.from_numpy gets
        # a writable buffer (mmap views are read-only and trigger a warning).
        emg_win = np.array(emg[:, emg_s:emg_s + TIME_LENGTH], dtype=np.float32)       # (8, 1248)
        pose_win = np.array(pose[:, emg_s:emg_s + TIME_LENGTH], dtype=np.float32)     # (20, 1248)
        force_win = np.array(force[:, start:start + NUM_FRAMES], dtype=self.force_dtype)
        fc_win = np.array(fc[:, start:start + NUM_FRAMES], dtype=np.int64)
        if self.augment is not None:
            self._worker_rng()        # bind augment.rng to this worker on first call
            emg_win, pose_win = self.augment(emg_win, pose_win)
        return emg_win, pose_win, force_win, fc_win

    def __getitem__(self, idx: int):
        sid, fid, start = self.index[idx]
        emg_win, pose_win, force_win, fc_win = self._read_window(sid, fid, start)
        emg_stacked = np.concatenate([emg_win, pose_win], axis=0)                    # (28, 1248)
        return (
            torch.from_numpy(emg_stacked),
            torch.from_numpy(force_win),
            torch.from_numpy(fc_win),
            int(sid),
        )


def load_test_windows(data_path: str, sid: int, fid: int,
                      hop_length_test: int = 8):
    """Materialize the per-recording windowed eval arrays the v1 main scripts
    used to load directly from ``emg_test_{fid}.npy`` / ``force_test_{fid}.npy``
    / ``force_class_test_{fid}.npy``. Returns numpy arrays with the legacy
    shapes:

        emg_full     (W, 28, 1248)   float32   # EMG + pose stacked on channel axis
        force        (W, 9, 32)      float32
        force_class  (W, 9, 32)      int64

    ``W = (T_frames - NUM_FRAMES) // hop_length_test + 1``. Callers iterate
    over ``W`` along axis 0 just as they did with the pre-sliced files.
    """
    sess = os.path.join(data_path, f"Session{sid}")
    emg = np.load(os.path.join(sess, f"emg_{fid}.npy"))           # (8, T_raw)   f32
    pose = np.load(os.path.join(sess, f"pose_{fid}.npy"))         # (20, T_raw)  f32
    force = np.load(os.path.join(sess, f"force_{fid}.npy"))       # (9, T_frm)   f32
    fc = np.load(os.path.join(sess, f"force_class_{fid}.npy"))    # (9, T_frm)   u8

    T_frames = force.shape[1]
    starts = list(range(0, T_frames - NUM_FRAMES + 1, hop_length_test))
    if not starts:
        raise RuntimeError(
            f"no test windows for Session{sid}/file{fid}: T_frames={T_frames} < {NUM_FRAMES}"
        )

    emg_w = np.stack(
        [emg[:, s * HOP_LENGTH:s * HOP_LENGTH + TIME_LENGTH] for s in starts], axis=0
    ).astype(np.float32, copy=False)                              # (W, 8, 1248)
    pose_w = np.stack(
        [pose[:, s * HOP_LENGTH:s * HOP_LENGTH + TIME_LENGTH] for s in starts], axis=0
    ).astype(np.float32, copy=False)                              # (W, 20, 1248)
    emg_full = np.concatenate([emg_w, pose_w], axis=1)            # (W, 28, 1248)

    force_w = np.stack([force[:, s:s + NUM_FRAMES] for s in starts], axis=0).astype(np.float32, copy=False)
    fc_w = np.stack([fc[:, s:s + NUM_FRAMES] for s in starts], axis=0).astype(np.int64, copy=False)
    return emg_full, force_w, fc_w


class CrossSubjectMixupCollate:
    """Batch-level cross-subject mixup for EMGDataset.

    Pairs each sample i with sample perm[i] in the batch, then blends
    ``(emg, force)`` linearly by lam ~ Beta(alpha, alpha). Only fires when
    ``sid_i != sid_perm[i]`` AND a per-sample Bernoulli(p_mixup) gate is on;
    otherwise sample i passes through clean. ``force_class`` is left untouched
    (the training loop discards it anyway).

    Expected item shape from EMGDataset: ``(emg (28, 1248), force (9, 32),
    fc (9, 32), sid: int)``. Returns 3-tuple ``(emg_stacked, force, fc)`` so
    downstream ``_split_batch`` sees the legacy contract.
    """

    def __init__(self, alpha: float = 0.2, p_mixup: float = 0.5,
                 cross_session_only: bool = True):
        if alpha <= 0:
            raise ValueError(f"mixup alpha must be > 0, got {alpha}")
        if not 0.0 <= p_mixup <= 1.0:
            raise ValueError(f"p_mixup must be in [0, 1], got {p_mixup}")
        self.alpha = float(alpha)
        self.p_mixup = float(p_mixup)
        self.cross_session_only = bool(cross_session_only)

    def __call__(self, batch):
        emgs = torch.stack([b[0] for b in batch], dim=0).float()   # (B, 28, 1248)
        forces = torch.stack([b[1] for b in batch], dim=0).float() # (B, 9, 32)
        fcs = torch.stack([b[2] for b in batch], dim=0)            # (B, 9, 32)
        sids = torch.tensor([b[3] for b in batch], dtype=torch.long)  # (B,)

        B = emgs.shape[0]
        perm = torch.randperm(B)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B,)).to(emgs.dtype)
        gate = torch.rand(B) < self.p_mixup
        if self.cross_session_only:
            gate = gate & (sids != sids[perm])
        lam = torch.where(gate, lam, torch.ones_like(lam))         # inactive samples: lam=1 -> clean
        lam_emg = lam.view(B, 1, 1)
        lam_force = lam.view(B, 1, 1)
        emgs_mixed = lam_emg * emgs + (1.0 - lam_emg) * emgs[perm]
        forces_mixed = lam_force * forces + (1.0 - lam_force) * forces[perm]
        return emgs_mixed, forces_mixed, fcs


def collate_default(batch):
    """Fallback collate that drops sid to keep the legacy 3-tuple contract."""
    emgs = torch.stack([b[0] for b in batch], dim=0)
    forces = torch.stack([b[1] for b in batch], dim=0)
    fcs = torch.stack([b[2] for b in batch], dim=0)
    return emgs, forces, fcs
