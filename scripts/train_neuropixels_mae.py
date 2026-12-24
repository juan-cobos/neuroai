#!/usr/bin/env python3
"""Standalone Axial Masked Autoencoder (MAE) training script for Siegle2021Survey.

Loads Allen Brain Observatory Neuropixels sessions directly into memory with
`pynwb` (no neuralset / no synthetic dataset), queried to `natural_scenes`
image presentations:
  1. Direct `pynwb` loading of QC-passing units and `natural_scenes` image
     presentations (`frame >= 0`) from selected sessions.
  2. Per-session firing-rate binning (`bin_size=0.01s` -> 100 Hz) + per-unit
     z-scoring kept in RAM for fast window slicing.
  3. Uniform random unit subsampling (`num_sampled_patches=64`) without
     replacement, with zero-padding + `unit_mask` when a session has < 64 units.
  4. Non-overlapping time patching (`T >= 16`, default `duration=4.0s` with
     `patch_size=25` -> `T=16` patches of 250 ms = 16 consecutive image scenes).
  5. Continuous `TimeInSeconds` positional embeddings only (no spatial embeddings).
  6. Per-unit-safe random masking (`mask_ratio=0.75`, guaranteeing >= 1 visible
     time patch per valid unit).
  7. Axial Transformer blocks:
       - Temporal self-attention within each unit: (B * U, T, D)
       - Spatial/population self-attention across units per time step: (B * T, U, D)
         with NO spatial embeddings -> strictly permutation-equivariant over units.
  8. UBM-style discrete target objective:
       - Per-patch target normalization + EMA `ResidualQuantizer` (k-means init,
         `num_quantizers=4`, `codebook_size=512`, frozen after `freeze_after_steps`).
       - `CodeCrossEntropyLoss` (`label_smoothing=0.1`, normalized by `log(K)` so
         random chance = 1.0) + auxiliary `log_std` regression head.

Examples
--------
Train on the first 2 brain_observatory_1.1 sessions:
    python scripts/train_neuropixels_mae.py --data-path /home/juan/Datasets --max-sessions 2 --verify

Train on specific session IDs:
    python scripts/train_neuropixels_mae.py --data-path /home/juan/Datasets --sessions 715093703 719161530 --epochs 20

"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pynwb
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# 1. Direct PyNWB in-memory dataset (queried to image stimuli & sessions)
# ---------------------------------------------------------------------------


def resolve_download_dir(data_path: Path) -> Path:
    """Resolve `<data_path>/Siegle2021Survey/download` or `<data_path>` directly."""
    candidate = data_path / "Siegle2021Survey" / "download"
    if (candidate / "sessions.csv").exists():
        return candidate
    if (data_path / "sessions.csv").exists():
        return data_path
    raise FileNotFoundError(
        f"Could not find sessions.csv under {candidate} or {data_path}.",
    )


def select_session_ids(
    download_dir: Path,
    sessions: list[str] | None = None,
    max_sessions: int | None = None,
) -> list[str]:
    """Select brain_observatory_1.1 session IDs (which contain natural_scenes images)."""
    meta = pd.read_csv(download_dir / "sessions.csv")
    # Only brain_observatory_1.1 sessions contain natural_scenes image presentations
    meta = meta[meta["session_type"] == "brain_observatory_1.1"]

    if sessions:
        wanted = {str(s) for s in sessions}
        ids = [str(sid) for sid in meta["id"] if str(sid) in wanted]
        missing = wanted - set(ids)
        if missing:
            raise ValueError(
                f"Session IDs not found in brain_observatory_1.1: {sorted(missing)}",
            )
    else:
        ids = [str(sid) for sid in meta["id"]]

    # Keep only sessions whose NWB file is downloaded locally
    available = [
        sid
        for sid in ids
        if (download_dir / f"session_{sid}" / f"session_{sid}.nwb").exists()
    ]
    if not available:
        raise FileNotFoundError(
            f"No downloaded session NWB files found under {download_dir}.",
        )
    if max_sessions is not None:
        available = available[:max_sessions]
    return available


def load_session_in_memory(
    nwb_path: Path,
    *,
    bin_size: float = 0.01,
    duration: float = 4.0,
    start_offset: float = 0.0,
    amplitude_cutoff: float = 0.1,
    presence_ratio: float = 0.95,
    isi_violations: float = 0.5,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Load QC units and natural-scene image windows from one NWB file into RAM.

    Returns
    -------
    rates : np.ndarray of shape (n_units, n_bins), float16
        Z-scored firing rates (Hz) spanning the natural-scenes stimulus interval.
    window_starts : list[int]
        Start bin index in `rates` for each valid image-anchored window.
    frames : list[int]
        Natural scene image index (0-117) for each window's anchor presentation.

    """
    with pynwb.NWBHDF5IO(str(nwb_path), "r") as io:
        nwb = io.read()

        if "natural_scenes_presentations" not in nwb.intervals:
            raise ValueError(f"{nwb_path.name} has no natural_scenes_presentations.")

        scenes = nwb.intervals["natural_scenes_presentations"].to_dataframe()
        # Exclude blank screen (frame == -1) and invalid intervals
        scenes = scenes[
            (scenes["frame"] >= 0) & (scenes["stop_time"] >= scenes["start_time"])
        ].sort_values("start_time")

        if scenes.empty:
            raise ValueError(f"{nwb_path.name} has no valid natural_scenes events.")

        units = nwb.units.to_dataframe()
        units = units[
            (units["quality"] == "good")
            & (units["amplitude_cutoff"] <= amplitude_cutoff)
            & (units["presence_ratio"] >= presence_ratio)
            & (units["isi_violations"] <= isi_violations)
        ]
        if units.empty:
            raise ValueError(f"{nwb_path.name} has no QC-passing units.")

        win_bins = round(duration / bin_size)
        t_min = scenes["start_time"].min() + start_offset
        t_max = scenes["start_time"].max() + start_offset + duration
        n_bins = math.ceil((t_max - t_min) / bin_size) + 1

        # Bin spikes into firing rates (Hz) over [t_min, t_max]
        rates = np.zeros((len(units), n_bins), dtype=np.float32)
        for i, st in enumerate(units["spike_times"]):
            idx = np.floor((st - t_min) / bin_size)
            valid = (idx >= 0) & (idx < n_bins)
            if valid.any():
                rates[i] = np.bincount(idx[valid], minlength=n_bins)
        rates /= bin_size

    # Per-unit z-score across the session's natural-scenes span
    mean = rates.mean(axis=1, keepdims=True)
    std = rates.std(axis=1, keepdims=True) + 1e-5
    rates = ((rates - mean) / std).astype(np.float16)

    window_starts: list[int] = []
    frames: list[int] = []
    for start_t, frame in zip(scenes["start_time"], scenes["frame"], strict=True):
        b0 = round((float(start_t) + start_offset - t_min) / bin_size)
        if b0 >= 0 and b0 + win_bins <= n_bins:
            window_starts.append(b0)
            frames.append(int(frame))

    return rates, window_starts, frames


class NeuropixelsImageDataset(Dataset):
    """In-memory dataset of firing-rate windows anchored on natural_scenes images."""

    def __init__(
        self,
        sessions_data: dict[str, np.ndarray],
        index: list[tuple[str, int, int]],
        win_bins: int,
    ) -> None:
        self.sessions_data = sessions_data
        self.index = index  # list of (session_id, start_bin, frame_id)
        self.win_bins = win_bins

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sid, b0, frame = self.index[idx]
        arr = self.sessions_data[sid][:, b0 : b0 + self.win_bins]
        return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)), frame


def load_image_datasets(
    data_path: Path,
    *,
    sessions: list[str] | None,
    max_sessions: int | None,
    bin_size: float,
    duration: float,
    start_offset: float,
    val_ratio: float = 0.2,
    seed: int = 33,
) -> tuple[NeuropixelsImageDataset, NeuropixelsImageDataset]:
    """Load selected sessions into memory and split into train/val datasets.

    Splits by session when >= 2 sessions are loaded, or by stimulus window when
    only 1 session is loaded.
    """
    download_dir = resolve_download_dir(data_path)
    session_ids = select_session_ids(
        download_dir,
        sessions=sessions,
        max_sessions=max_sessions,
    )
    win_bins = round(duration / bin_size)

    sessions_data: dict[str, np.ndarray] = {}
    per_session_index: dict[str, list[tuple[str, int, int]]] = {}

    for sid in session_ids:
        nwb_path = download_dir / f"session_{sid}" / f"session_{sid}.nwb"
        print(f"Loading session {sid} from {nwb_path} ...")
        rates, starts, frames = load_session_in_memory(
            nwb_path,
            bin_size=bin_size,
            duration=duration,
            start_offset=start_offset,
        )
        sessions_data[sid] = rates
        per_session_index[sid] = [
            (sid, b0, fr) for b0, fr in zip(starts, frames, strict=True)
        ]
        print(
            f"  session {sid}: {rates.shape[0]} QC units, "
            f"{len(starts)} image-anchored windows ({rates.nbytes / 1e6:.1f} MB in RAM)",
        )

    rng = np.random.default_rng(seed)
    if len(session_ids) >= 2:
        n_val = max(1, round(len(session_ids) * val_ratio))
        perm = rng.permutation(len(session_ids))
        val_sids = {session_ids[i] for i in perm[:n_val]}
        train_sids = [sid for sid in session_ids if sid not in val_sids]
        val_sids_list = [sid for sid in session_ids if sid in val_sids]
        train_index = [item for sid in train_sids for item in per_session_index[sid]]
        val_index = [item for sid in val_sids_list for item in per_session_index[sid]]
        print(f"Split by session: train={train_sids}, val={val_sids_list}")
    else:
        all_items = per_session_index[session_ids[0]]
        perm = rng.permutation(len(all_items))
        n_val = max(1, round(len(all_items) * val_ratio))
        val_index = [all_items[i] for i in perm[:n_val]]
        train_index = [all_items[i] for i in perm[n_val:]]
        print(
            f"Single session ({session_ids[0]}): split by window "
            f"(train={len(train_index)}, val={len(val_index)})",
        )

    return (
        NeuropixelsImageDataset(sessions_data, train_index, win_bins),
        NeuropixelsImageDataset(sessions_data, val_index, win_bins),
    )


# ---------------------------------------------------------------------------
# 2. Uniform random unit sampling (from scratch)
# ---------------------------------------------------------------------------


def sample_units(
    x: torch.Tensor,
    num_sampled_patches: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniformly random sample up to `num_sampled_patches` units from `(U_raw, T_raw)`."""
    u_raw, t_raw = x.shape
    target_u = num_sampled_patches
    k = min(u_raw, target_u)

    idx = torch.randperm(u_raw, device=x.device)[:k]
    sampled = torch.zeros((target_u, t_raw), dtype=x.dtype, device=x.device)
    sampled[:k] = x[idx]
    unit_mask = torch.zeros(target_u, dtype=torch.bool, device=x.device)
    unit_mask[:k] = True
    return sampled, unit_mask


def make_unit_sampling_collate(num_sampled_patches: int):
    """Collate variable-unit windows into `(B, U, T_raw)` + `unit_mask (B, U)`."""

    def collate(batch: list[tuple[torch.Tensor, int]]) -> dict[str, torch.Tensor]:
        xs = []
        masks = []
        frames = []
        for raw_x, frame in batch:
            sampled, mask = sample_units(
                raw_x,
                num_sampled_patches=num_sampled_patches,
            )
            xs.append(sampled)
            masks.append(mask)
            frames.append(frame)
        return {
            "input": torch.stack(xs, dim=0),  # (B, U, T_raw)
            "unit_mask": torch.stack(masks, dim=0),  # (B, U)
            "frame": torch.tensor(frames, dtype=torch.long),  # (B,)
        }

    return collate


# ---------------------------------------------------------------------------
# 3. TimeInSeconds positional embedding (no spatial embedding)
# ---------------------------------------------------------------------------


class TimeInSecondsEmbedding(nn.Module):
    """Continuous sinusoidal time embedding in physical seconds.

    Produces `(T, dim)` from patch-center timestamps `t_sec`, broadcast across
    all units so no spatial/unit-index information is injected.
    """

    def __init__(
        self,
        dim: int,
        base: float = 640.0,
        max_frequency: float = 10.0,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim must be even for sin/cos time embedding, got {dim}")
        self.dim = dim
        half = dim // 2
        exponents = torch.linspace(0.0, 1.0, half)
        freqs = max_frequency * (base ** (-exponents))
        self.register_buffer("omega", 2.0 * math.pi * freqs, persistent=False)

    def forward(self, n_patches: int, patch_duration_sec: float) -> torch.Tensor:
        """Return `(n_patches, dim)` evaluated at each patch's center timestamp."""
        centers = (
            torch.arange(n_patches, device=self.omega.device, dtype=self.omega.dtype)
            + 0.5
        ) * patch_duration_sec
        angles = centers[:, None] * self.omega[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


# ---------------------------------------------------------------------------
# 4. Per-unit-safe random masking
# ---------------------------------------------------------------------------


def sample_unit_time_mask(
    unit_mask: torch.Tensor,
    n_time_patches: int,
    mask_ratio: float,
) -> torch.Tensor:
    """Sample boolean mask `(B, U, T)` with True = masked, False = visible.

    Guarantees:
      - Padded units (`~unit_mask`) are never masked.
      - Every valid unit keeps at least 1 visible time patch and masks at least 1
        time patch, so temporal self-attention always has unit-specific context
        even without spatial embeddings.
    """
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
    if n_time_patches < 2:
        raise ValueError(
            f"Need at least 2 time patches for masking, got {n_time_patches}",
        )

    B, U = unit_mask.shape
    n_mask = round(n_time_patches * mask_ratio)
    n_mask = max(1, min(n_mask, n_time_patches - 1))

    scores = torch.rand(B, U, n_time_patches, device=unit_mask.device)
    ranks = scores.argsort(dim=-1).argsort(dim=-1)
    hidden = ranks < n_mask
    return hidden & unit_mask[:, :, None]


# ---------------------------------------------------------------------------
# 5. EMA Residual Vector Quantizer & CodeCrossEntropyLoss (UBM-style)
# ---------------------------------------------------------------------------


def _kmeans_init(x: torch.Tensor, k: int, n_iters: int = 10) -> torch.Tensor:
    """Initialize `k` centroids from `(N, D)` samples via Lloyd's k-means."""
    n, _ = x.shape
    if n >= k:
        perm = torch.randperm(n, device=x.device)[:k]
        centroids = x[perm].clone()
    else:
        reps = (k + n - 1) // n
        centroids = x.repeat(reps, 1)[:k].clone()
        centroids = centroids + 1e-4 * torch.randn_like(centroids)

    for _ in range(n_iters):
        dists = torch.cdist(x, centroids)
        assign = dists.argmin(dim=-1)
        counts = torch.bincount(assign, minlength=k).float()
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, x)
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(-1)
    return centroids


class ResidualQuantizer(nn.Module):
    """Online EMA Residual Vector Quantizer (RVQ) for continuous patch targets.

    Matches UBM's single-stage pretraining quantizer:
      - Initializes each residual level with k-means on the first training batch.
      - Updates codebooks via EMA (`decay=0.99`) until `freeze_after_steps`.
      - Returns discrete code indices `(N, num_quantizers)` for `CodeCrossEntropyLoss`.
    """

    def __init__(
        self,
        patch_size: int,
        num_quantizers: int = 4,
        codebook_size: int = 512,
        decay: float = 0.99,
        freeze_after_steps: int = 1000,
        kmeans_samples: int = 8192,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.decay = decay
        self.freeze_after_steps = freeze_after_steps
        self.kmeans_samples = kmeans_samples

        self.register_buffer(
            "codebooks",
            torch.zeros(num_quantizers, codebook_size, patch_size),
        )
        self.register_buffer(
            "cluster_size",
            torch.ones(num_quantizers, codebook_size),
        )
        self.register_buffer(
            "embed_avg",
            torch.zeros(num_quantizers, codebook_size, patch_size),
        )
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("step", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _init_from_batch(self, x: torch.Tensor) -> None:
        if x.shape[0] > self.kmeans_samples:
            idx = torch.randperm(x.shape[0], device=x.device)[: self.kmeans_samples]
            residual = x[idx].float()
        else:
            residual = x.float().clone()

        for q in range(self.num_quantizers):
            centroids = _kmeans_init(residual, self.codebook_size)
            self.codebooks[q].copy_(centroids)
            self.embed_avg[q].copy_(centroids)
            self.cluster_size[q].fill_(1.0)
            codes = torch.cdist(residual, centroids).argmin(dim=-1)
            residual = residual - centroids[codes]
        self.initialized.fill_(True)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, *, update: bool = True) -> torch.Tensor:
        """Quantize `(N, patch_size)` targets -> discrete codes `(N, num_quantizers)`."""
        x_f = x.detach().float()
        if not bool(self.initialized):
            self._init_from_batch(x_f)

        residual = x_f
        all_codes = []
        do_update = update and (int(self.step) < self.freeze_after_steps)

        for q in range(self.num_quantizers):
            cb = self.codebooks[q]  # (K, P)
            dists = (
                residual.pow(2).sum(dim=-1, keepdim=True)
                + cb.pow(2).sum(dim=-1).unsqueeze(0)
                - 2.0 * (residual @ cb.t())
            )
            codes = dists.argmin(dim=-1)  # (N,)
            all_codes.append(codes)

            if do_update:
                counts = torch.bincount(codes, minlength=self.codebook_size).float()
                sums = torch.zeros_like(cb)
                sums.index_add_(0, codes, residual)

                self.cluster_size[q].mul_(self.decay).add_(
                    counts,
                    alpha=1.0 - self.decay,
                )
                self.embed_avg[q].mul_(self.decay).add_(sums, alpha=1.0 - self.decay)

                n_total = self.cluster_size[q].sum()
                smoothed = (
                    (self.cluster_size[q] + 1e-5)
                    / (n_total + self.codebook_size * 1e-5)
                    * n_total
                )
                self.codebooks[q].copy_(self.embed_avg[q] / smoothed.unsqueeze(-1))

            residual = residual - self.codebooks[q][codes]

        if do_update:
            self.step.add_(1)

        return torch.stack(all_codes, dim=-1)  # (N, Q)


class CodeCrossEntropyLoss(nn.Module):
    """Cross-entropy loss over RVQ discrete codes, averaged across quantizer levels."""

    def __init__(
        self,
        codebook_size: int = 512,
        label_smoothing: float = 0.1,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.label_smoothing = label_smoothing
        self.scale = 1.0 / math.log(codebook_size) if normalize else 1.0

    def forward(self, logits: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy for logits `(N, Q, K)` and integer codes `(N, Q)`."""
        ce = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            codes.reshape(-1),
            label_smoothing=self.label_smoothing,
        )
        return ce * self.scale


# ---------------------------------------------------------------------------
# 6. Axial Transformer Block & Axial MAE Model
# ---------------------------------------------------------------------------


class AxialTransformerBlock(nn.Module):
    """Factored temporal + spatial self-attention block on `(B, U, T, D)`.

    1. Temporal attention within each unit: `(B * U, T, D)`
    2. Spatial/population attention across units at each time step: `(B * T, U, D)`
       (no spatial positional embedding -> strictly permutation-equivariant in `U`)
    3. Pointwise MLP
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.attn_t = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_s = nn.LayerNorm(dim)
        self.attn_s = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, unit_mask: torch.Tensor) -> torch.Tensor:
        B, U, T, D = x.shape

        # 1) Temporal attention per unit: (B * U, T, D)
        xt = self.norm_t(x).reshape(B * U, T, D)
        xt, _ = self.attn_t(xt, xt, xt, need_weights=False)
        x = x + xt.reshape(B, U, T, D)

        # 2) Spatial/population attention across units per time step: (B * T, U, D)
        xs = self.norm_s(x).transpose(1, 2).reshape(B * T, U, D)
        pad_mask = (~unit_mask)[:, None, :].expand(B, T, U).reshape(B * T, U)
        xs, _ = self.attn_s(
            xs,
            xs,
            xs,
            key_padding_mask=pad_mask,
            need_weights=False,
        )
        x = x + xs.reshape(B, T, U, D).transpose(1, 2)

        # 3) Pointwise FFN + zero out padded units
        x = x + self.ff(self.norm_ff(x))
        return x * unit_mask[:, :, None, None]


class AxialNeuropixelsMAE(nn.Module):
    """Masked Autoencoder for Neuropixels firing rates with axial attention.

    - Time embeddings only (`TimeInSecondsEmbedding`), no spatial embeddings.
    - Strictly permutation-equivariant at the token level `(B, U, T, D)`.
    - Strictly permutation-invariant after unit pooling `(B, T, D)`.
    """

    def __init__(
        self,
        patch_size: int = 25,
        sfreq: float = 100.0,
        dim: int = 192,
        depth: int = 4,
        heads: int = 6,
        ff_mult: int = 4,
        dropout: float = 0.0,
        mask_ratio: float = 0.75,
        num_quantizers: int = 4,
        codebook_size: int = 512,
        label_smoothing: float = 0.1,
        target_normalization: bool = True,
        regressed_log_std_weight: float = 1.0,
        freeze_quantizer_after: int = 1000,
        min_time_patches: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.sfreq = sfreq
        self.dim = dim
        self.mask_ratio = mask_ratio
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.target_normalization = target_normalization
        self.regressed_log_std_weight = regressed_log_std_weight
        self.min_time_patches = min_time_patches

        self.patch_proj = nn.Linear(patch_size, dim)
        self.time_embed = TimeInSecondsEmbedding(dim=dim, base=640.0, max_frequency=10.0)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.blocks = nn.ModuleList(
            [
                AxialTransformerBlock(
                    dim=dim,
                    heads=heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                )
                for _ in range(depth)
            ],
        )
        self.norm = nn.LayerNorm(dim)
        self.code_head = nn.Linear(dim, num_quantizers * codebook_size)
        self.log_std_head = nn.Linear(dim, 1) if regressed_log_std_weight > 0.0 else None
        self.quantizer = ResidualQuantizer(
            patch_size=patch_size,
            num_quantizers=num_quantizers,
            codebook_size=codebook_size,
            freeze_after_steps=freeze_quantizer_after,
        )
        self.code_loss = CodeCrossEntropyLoss(
            codebook_size=codebook_size,
            label_smoothing=label_smoothing,
            normalize=True,
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Split `(B, U, T_raw)` into non-overlapping time patches `(B, U, T, patch_size)`."""
        B, U, t_raw = x.shape
        n_patches = t_raw // self.patch_size
        if n_patches < self.min_time_patches:
            raise ValueError(
                f"Expected at least {self.min_time_patches} time patches, got {n_patches} "
                f"(t_raw={t_raw}, patch_size={self.patch_size}).",
            )
        x = x[:, :, : n_patches * self.patch_size]
        return x.reshape(B, U, n_patches, self.patch_size)

    def _run_backbone(
        self,
        tokens: torch.Tensor,
        unit_mask: torch.Tensor,
    ) -> torch.Tensor:
        n_patches = tokens.shape[2]
        t_emb = self.time_embed(
            n_patches,
            patch_duration_sec=self.patch_size / self.sfreq,
        ).to(tokens.dtype)
        h = (tokens + t_emb[None, None, :, :]) * unit_mask[:, :, None, None]
        for block in self.blocks:
            h = block(h, unit_mask)
        return self.norm(h) * unit_mask[:, :, None, None]

    def encode(
        self,
        x: torch.Tensor,
        unit_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode unmasked input `(B, U, T_raw)` into `(unit_tokens, pooled_tokens)`."""
        patches = self.patchify(x)
        tokens = self.patch_proj(patches)
        unit_tokens = self._run_backbone(tokens, unit_mask)
        denom = unit_mask.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        pooled_tokens = unit_tokens.sum(dim=1) / denom
        return unit_tokens, pooled_tokens

    def forward(
        self,
        x: torch.Tensor,
        unit_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run one masked code-prediction step and return `(loss, metrics)`."""
        patches = self.patchify(x)  # (B, U, T, P)
        n_patches = patches.shape[2]

        hidden = sample_unit_time_mask(unit_mask, n_patches, self.mask_ratio)
        tokens = self.patch_proj(patches)
        tokens = torch.where(hidden[..., None], self.mask_token.to(tokens.dtype), tokens)

        encoded = self._run_backbone(tokens, unit_mask)  # (B, U, T, D)
        encoded_masked = encoded[hidden]  # (N_masked, D)
        target_masked = patches[hidden]  # (N_masked, P)

        # Per-patch normalization + log_std target (as in UBM)
        patch_std = target_masked.std(dim=-1, keepdim=True, unbiased=False).clamp(
            min=1e-5,
        )
        log_std_target = patch_std.log().squeeze(-1)  # (N_masked,)
        if self.target_normalization:
            patch_mean = target_masked.mean(dim=-1, keepdim=True)
            quant_input = (target_masked - patch_mean) / patch_std
        else:
            quant_input = target_masked

        # Quantize targets into discrete RVQ codes -> (N_masked, Q)
        target_codes = self.quantizer(quant_input, update=self.training)

        # Predict code logits -> (N_masked, Q, K) and compute CodeCrossEntropyLoss
        logits = self.code_head(encoded_masked).reshape(
            -1,
            self.num_quantizers,
            self.codebook_size,
        )
        ce_loss = self.code_loss(logits, target_codes)

        # Optional auxiliary log_std regression (standardized by batch variance)
        if self.log_std_head is not None:
            pred_log_std = self.log_std_head(encoded_masked).squeeze(-1)
            stat_var = log_std_target.var(unbiased=False).clamp(min=1e-5)
            stat_loss = F.mse_loss(pred_log_std, log_std_target) / stat_var
            loss = ce_loss + self.regressed_log_std_weight * stat_loss
        else:
            stat_loss = torch.tensor(0.0, device=x.device)
            loss = ce_loss

        with torch.no_grad():
            acc = float((logits.argmax(dim=-1) == target_codes).float().mean().item())
            metrics = {
                "loss": float(loss.item()),
                "ce_loss": float(ce_loss.item()),
                "stat_loss": float(stat_loss.item()),
                "code_acc": acc,
            }
        return loss, metrics


# ---------------------------------------------------------------------------
# 6. Verification & training loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def verify_invariants(
    model: AxialNeuropixelsMAE,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Verify permutation equivariance/invariance and per-unit masking guarantees."""
    model.eval()
    x = batch["input"].to(device)
    unit_mask = batch["unit_mask"].to(device)
    B, U, T_raw = x.shape
    T = T_raw // model.patch_size

    hidden = sample_unit_time_mask(unit_mask, T, model.mask_ratio)
    assert not hidden[~unit_mask].any(), "Padded units must never be masked"
    visible_per_valid_unit = (~hidden)[unit_mask].sum(dim=-1)
    assert int(visible_per_valid_unit.min()) >= 1, (
        "Every valid unit must have >= 1 visible patch"
    )

    perm = torch.randperm(U, device=device)
    inv_perm = torch.argsort(perm)

    unit_tok, pooled = model.encode(x, unit_mask)
    unit_tok_p, pooled_p = model.encode(x[:, perm], unit_mask[:, perm])

    equiv_err = (unit_tok - unit_tok_p[:, inv_perm]).abs().max().item()
    invar_err = (pooled - pooled_p).abs().max().item()
    print(
        f"[verify] B={B}, U={U}, T={T} (patch_size={model.patch_size}) | "
        f"equiv_err={equiv_err:.2e}, invar_err={invar_err:.2e} | "
        f"min_visible_per_unit={int(visible_per_valid_unit.min())}",
    )
    assert equiv_err < 1e-4, f"Expected permutation equivariance, got {equiv_err}"
    assert invar_err < 1e-4, f"Expected permutation invariance, got {invar_err}"


def run_epoch(
    model: AxialNeuropixelsMAE,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    totals = {"loss": 0.0, "ce_loss": 0.0, "stat_loss": 0.0, "code_acc": 0.0}
    n_batches = 0
    for batch in loader:
        if max_batches is not None and n_batches >= max_batches:
            break
        x = batch["input"].to(device)
        unit_mask = batch["unit_mask"].to(device)

        with torch.set_grad_enabled(is_train):
            loss, metrics = model(x, unit_mask)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        for k in totals:
            totals[k] += metrics[k]
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone Axial MAE trainer loading Siegle2021Survey directly via pynwb",
    )
    p.add_argument(
        "--data-path",
        type=Path,
        default=Path("/home/juan/Datasets"),
        help="Root dataset path (containing Siegle2021Survey/download/) or the download dir itself",
    )
    p.add_argument(
        "--sessions",
        nargs="+",
        default=None,
        help="Specific session IDs to load (e.g. --sessions 715093703 719161530)",
    )
    p.add_argument(
        "--max-sessions",
        type=int,
        default=2,
        help="Max downloaded brain_observatory_1.1 sessions to load (ignored if --sessions is set)",
    )
    p.add_argument(
        "--bin-size",
        type=float,
        default=0.01,
        help="Spike bin size in seconds (default 0.01s = 100 Hz)",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Window duration in seconds (default 4.0s -> 400 bins at 100 Hz)",
    )
    p.add_argument(
        "--start-offset",
        type=float,
        default=0.0,
        help="Offset in seconds relative to each image presentation start_time",
    )
    p.add_argument(
        "--patch-size",
        type=int,
        default=25,
        help="Time bins per patch (400 // 25 = 16 patches of 250 ms)",
    )
    p.add_argument(
        "--num-sampled-patches",
        type=int,
        default=64,
        help="Max uniformly sampled units per window",
    )
    p.add_argument(
        "--mask-ratio",
        type=float,
        default=0.75,
        help="Fraction of patches masked",
    )
    p.add_argument("--num-quantizers", type=int, default=4, help="RVQ levels")
    p.add_argument(
        "--codebook-size",
        type=int,
        default=512,
        help="RVQ codebook size per level",
    )
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Cross-entropy label smoothing",
    )
    p.add_argument(
        "--log-std-weight",
        type=float,
        default=1.0,
        help="Auxiliary log_std MSE weight (0 to disable)",
    )
    p.add_argument("--dim", type=int, default=192, help="Model embedding dimension")
    p.add_argument(
        "--depth",
        type=int,
        default=4,
        help="Number of axial transformer blocks",
    )
    p.add_argument("--heads", type=int, default=6, help="Attention heads")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size")
    p.add_argument("--epochs", type=int, default=10, help="Training epochs")
    p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches per epoch (for quick smoke tests)",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on",
    )
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Run permutation invariance & masking checks before training",
    )
    p.add_argument("--seed", type=int, default=33, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    sfreq = 1.0 / args.bin_size

    train_ds, val_ds = load_image_datasets(
        args.data_path,
        sessions=args.sessions,
        max_sessions=None if args.sessions else args.max_sessions,
        bin_size=args.bin_size,
        duration=args.duration,
        start_offset=args.start_offset,
        seed=args.seed,
    )

    collate_fn = make_unit_sampling_collate(args.num_sampled_patches)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    n_time_patches = round(args.duration / args.bin_size) // args.patch_size
    print(
        f"Device={device} | sfreq={sfreq:.1f}Hz | duration={args.duration}s | "
        f"T={n_time_patches} patches (patch_size={args.patch_size}) | "
        f"U={args.num_sampled_patches} sampled units | mask_ratio={args.mask_ratio}",
    )

    model = AxialNeuropixelsMAE(
        patch_size=args.patch_size,
        sfreq=sfreq,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        mask_ratio=args.mask_ratio,
        num_quantizers=args.num_quantizers,
        codebook_size=args.codebook_size,
        label_smoothing=args.label_smoothing,
        regressed_log_std_weight=args.log_std_weight,
        min_time_patches=16,
    ).to(device)
    print(
        f"AxialNeuropixelsMAE parameters: {sum(p.numel() for p in model.parameters()):,}",
    )

    if args.verify:
        first_batch = next(iter(train_loader))
        verify_invariants(model, first_batch, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )

    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            max_batches=args.max_batches,
        )
        val_m = run_epoch(
            model,
            val_loader,
            device,
            optimizer=None,
            max_batches=args.max_batches,
        )
        scheduler.step()
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={train_m['loss']:.4f} "
            f"(ce={train_m['ce_loss']:.4f}, stat={train_m['stat_loss']:.4f}, acc={train_m['code_acc']:.3f}) | "
            f"val loss={val_m['loss']:.4f} "
            f"(ce={val_m['ce_loss']:.4f}, stat={val_m['stat_loss']:.4f}, acc={val_m['code_acc']:.3f})",
        )


if __name__ == "__main__":
    main()
