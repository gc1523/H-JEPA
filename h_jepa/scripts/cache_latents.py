#!/usr/bin/env python
"""Encode every frame of an HDF5 dataset once with a frozen checkpoint and save the top-level
latents, with the normalised actions and episode layout, as one .pt file.

The encoders of the released FourRoom and AntMaze checkpoints see a single frame at every level
(window_size 1), so a frame's latent does not depend on where segments are cut.

Usage (from h_jepa/): python scripts/cache_latents.py --ckpt <object.ckpt> --data <file.h5> --out <file.pt>
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the compression used by the datasets)
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import IMAGENET_STATS, load_normalizer_artifact  # noqa: E402


def read_batches(path: Path, n: int, batch: int, out: queue.Queue) -> None:
    try:
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
            for start in range(0, n, batch):
                out.put((start, torch.from_numpy(f["pixels"][start:min(start + batch, n)])))
        out.put(None)
    except BaseException as e:  # hand the error to the main thread
        out.put(e)


@torch.no_grad()
def encode_frames(model, pixels: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 frames -> (N, D) top-level latents."""
    mean, std = (pixels.new_tensor(IMAGENET_STATS[k], dtype=torch.float32).view(1, 3, 1, 1) for k in ("mean", "std"))
    z = model.jepas[0].encoder((pixels.permute(0, 3, 1, 2).float() / 255.0 - mean) / std)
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
    args = parser.parse_args()
    if args.out.exists():
        print(f"{args.out} exists, nothing to do")
        return

    model = torch.load(args.ckpt, map_location="cpu", weights_only=False).cuda().eval()
    if any(jepa.temporal_window_size != 1 for jepa in model.jepas):
        raise ValueError("a level encodes more than one frame, so latents cannot be cached per frame")
    stats = load_normalizer_artifact(args.ckpt.parent / "normalizer.pt")["stats"]["action"]

    with h5py.File(args.data, "r") as f:
        lengths, offsets = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
        if args.episodes:
            lengths, offsets = lengths[:args.episodes], offsets[:args.episodes]
        n = int(offsets[-1] + lengths[-1])
        # The last action of every episode is NaN; it becomes 0 as in training and is never used.
        actions = np.nan_to_num((f["action"][:n] - stats["mean"]) / stats["std"], nan=0.0).astype(np.float32)
        extra = {k: torch.from_numpy(f[k][:n].astype(np.float32)) for k in ("xy", "distractor0_xy") if k in f}

    batches: queue.Queue = queue.Queue(maxsize=8)
    threading.Thread(target=read_batches, args=(args.data, n, args.batch, batches), daemon=True).start()
    latents, t0 = None, time.time()
    while (item := batches.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        start, pixels = item
        z = encode_frames(model, pixels.cuda(non_blocking=True)).float().cpu()
        if latents is None:
            latents = torch.empty(n, z.size(1))
        latents[start:start + len(z)] = z
        if (start // args.batch) % 200 == 0:
            done = start + len(z)
            print(f"{done}/{n} frames, {done / (time.time() - t0):.0f} frames/s", flush=True)
    if not torch.isfinite(latents).all():
        raise ValueError("non-finite latents")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    torch.save({"latents": latents, "actions": torch.from_numpy(actions), "ep_len": torch.from_numpy(lengths),
                "ep_offset": torch.from_numpy(offsets), "ckpt": str(args.ckpt), "data": str(args.data), **extra}, tmp)
    tmp.rename(args.out)
    print(f"saved {tuple(latents.shape)} latents to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
