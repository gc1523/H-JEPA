#!/usr/bin/env python
"""Encode every frame of an HDF5 dataset once with a frozen checkpoint and save the top-level
latents, with the normalised actions and episode layout, as one .pt file.

The encoders of the released FourRoom and AntMaze checkpoints see a single frame at every level
(window_size 1), so a frame's latent does not depend on where segments are cut.

A level-1 encoder that also reads proprioception (AntMaze's FusionEncoder) gets it built from the
file as in training: the columns listed under data.dataset.keys_to_merge of --train-config,
normalised with the checkpoint's normalizer.pt.

Usage (from h_jepa/): python scripts/cache_latents.py --ckpt <object.ckpt> --data <file.h5> --out <file.pt>
         [--train-config config/train/base/ant.yaml] [--dtype float16]
"""

import argparse
import os
import queue
import re
import socket
import sys
import threading
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the compression used by the datasets)
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import IMAGENET_STATS, get_column_normalizer_from_artifact, load_normalizer_artifact  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def merged_column(f: h5py.File, spec, rows: slice) -> np.ndarray:
    """Rows of the column that keys_to_merge builds from ``spec``, concatenated on the last axis
    as stable_worldmodel's HDF5Dataset.merge_col does (a string matches keys by regex; a dict
    takes key with optional start/end)."""
    parts = []
    for item in spec if isinstance(spec, list) else [spec]:
        if isinstance(item, str):
            keys = [k for k in f.keys() if re.match(item, k)]
            if not keys:
                raise KeyError(f"no column matches merge source {item!r}")
            parts.extend(f[k][rows] for k in keys)
        else:
            data = f[item["key"]][rows]
            parts.append(data[..., item.get("start"):item.get("end")])
    return np.concatenate(parts, axis=-1)


def read_batches(path: Path, n: int, batch: int, out: queue.Queue, proprio=None) -> None:
    """proprio: None, or (merge spec or None to read the column itself, column name, normaliser)."""
    try:
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
            for start in range(0, n, batch):
                rows = slice(start, min(start + batch, n))
                pixels = torch.from_numpy(f["pixels"][rows])
                if proprio is None:
                    out.put((start, pixels, None))
                    continue
                spec, column, normalise = proprio
                raw = f[column][rows] if spec is None else merged_column(f, spec, rows)
                out.put((start, pixels, normalise(torch.from_numpy(raw))))
        out.put(None)
    except BaseException as e:  # hand the error to the main thread
        out.put(e)


@torch.no_grad()
def encode_frames(model, pixels: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
    """(N, H, W, 3) uint8 frames [and (N, P) normalised proprio] -> (N, D) top-level latents."""
    mean, std = (pixels.new_tensor(IMAGENET_STATS[k], dtype=torch.float32).view(1, 3, 1, 1) for k in ("mean", "std"))
    x = (pixels.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    encoder = model.jepas[0].encoder
    if proprio is None:
        z = encoder(x)
    else:  # FusionEncoder: one time step per frame, as JEPA.encode passes it
        z = encoder.encode_info({"pixels": x[:, None], encoder.proprio_key: proprio[:, None]}, key="pixels")["embed"]
    for jepa in model.jepas[1:]:
        z = jepa.encoder(z, allow_cls_token=False)
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--episodes", type=int, help="only the first N episodes (for tests)")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float32", help="storage type of the latents")
    parser.add_argument("--train-config", type=Path,
                        help="training config whose data.dataset.keys_to_merge builds the proprio column "
                             "(needed if the level-1 encoder reads proprio)")
    args = parser.parse_args()
    if args.out.exists():
        print(f"{args.out} exists, nothing to do")
        return

    model = torch.load(args.ckpt, map_location="cpu", weights_only=False).cuda().eval()
    if any(jepa.temporal_window_size != 1 for jepa in model.jepas):
        raise ValueError("a level encodes more than one frame, so latents cannot be cached per frame")
    normalizer = load_normalizer_artifact(args.ckpt.parent / "normalizer.pt")
    stats = normalizer["stats"]["action"]
    proprio = None
    encoder = model.jepas[0].encoder
    if hasattr(encoder, "proprio_encoder"):
        if args.train_config is None:
            raise ValueError("the level-1 encoder reads proprio: pass --train-config (e.g. config/train/base/ant.yaml)")
        from omegaconf import OmegaConf
        merge = OmegaConf.to_container(OmegaConf.load(args.train_config)).get("data", {}).get("dataset", {}) \
            .get("keys_to_merge") or {}
        column = encoder.proprio_key
        # Normalised with the stats stored with the checkpoint, as the planner does.
        proprio = (merge.get(column), column, get_column_normalizer_from_artifact(normalizer, column, column).fn)
        print(f"proprio '{column}' from {merge.get(column) or column}", flush=True)

    with h5py.File(args.data, "r") as f:
        lengths, offsets = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
        if args.episodes:
            lengths, offsets = lengths[:args.episodes], offsets[:args.episodes]
        n = int(offsets[-1] + lengths[-1])
        if f["pixels"].ndim != 4 or f["pixels"].shape[-1] != 3:
            raise ValueError(f"expected (N, H, W, 3) pixels, got {f['pixels'].shape}")
        # The last action of every episode is NaN; it becomes 0 as in training and is never used.
        actions = np.nan_to_num((f["action"][:n] - stats["mean"]) / stats["std"], nan=0.0).astype(np.float32)
        extra = {k: torch.from_numpy(f[k][:n].astype(np.float32)) for k in ("xy", "distractor0_xy") if k in f}

    batches: queue.Queue = queue.Queue(maxsize=8)
    threading.Thread(target=read_batches, args=(args.data, n, args.batch, batches, proprio), daemon=True).start()
    latents, t0 = None, time.time()
    while (item := batches.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        start, pixels, state = item
        state = None if state is None else state.cuda(non_blocking=True)
        z = encode_frames(model, pixels.cuda(non_blocking=True), state).float().cpu()
        if latents is None:
            latents = torch.empty(n, z.size(1), dtype=DTYPES[args.dtype])
        latents[start:start + len(z)] = z
        if (start // args.batch) % 200 == 0:
            done = start + len(z)
            print(f"{done}/{n} frames, {done / (time.time() - t0):.0f} frames/s", flush=True)
    if not torch.isfinite(latents).all():
        raise ValueError("non-finite latents")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A folder per process, so that two jobs building the same cache cannot write into one file. The
    # file keeps its final name: torch.save records it inside the archive.
    tmp_dir = args.out.parent / f".{args.out.stem}.tmp.{socket.gethostname()}.{os.getpid()}"
    tmp_dir.mkdir()
    tmp = tmp_dir / args.out.name
    torch.save({"latents": latents, "actions": torch.from_numpy(actions), "ep_len": torch.from_numpy(lengths),
                "ep_offset": torch.from_numpy(offsets), "ckpt": str(args.ckpt), "data": str(args.data), **extra}, tmp)
    tmp.rename(args.out)
    tmp_dir.rmdir()
    print(f"saved {tuple(latents.shape)} {args.dtype} latents to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
