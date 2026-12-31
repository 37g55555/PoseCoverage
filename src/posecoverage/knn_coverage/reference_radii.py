"""Compute same-clip-excluded reference k-NN radii with exact GPU Flat search."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import faiss
import numpy as np


K = 4
JOINTS = 22
BATCH = 2048


def manifest_hash(directory: Path) -> str:
    return hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_radii(directory: Path, frames: int) -> np.ndarray:
    """Require a completed radius cache for the current reference manifest."""
    metadata_path = directory / "reference_radii.json"
    array_path = directory / "reference_radii.npy"
    if not metadata_path.is_file() or not array_path.is_file():
        raise ValueError("Reference k=4 radii are missing; run knn_coverage.py compare")
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("manifest_sha256") != manifest_hash(directory)
            or metadata.get("frames") != frames or metadata.get("k") != K
            or metadata.get("same_clip_excluded") is not True
            or metadata.get("array_sha256") != file_hash(array_path)):
        raise ValueError("Reference radii do not match the index; rerun knn_coverage.py compare")
    radii = np.load(array_path, mmap_mode="r")
    if radii.shape != (frames,) or radii.dtype != np.float32 or not np.isfinite(radii).all():
        raise ValueError("Invalid reference radii; rerun knn_coverage.py compare")
    return radii


def shard_candidates(gpu_index, cpu_index, queries: np.ndarray,
                     row_starts: np.ndarray, row_ends: np.ndarray,
                     shard_start: int) -> np.ndarray:
    """Return the four exact nearest distances outside each query's source clip."""
    count = cpu_index.ntotal
    distances, ids = gpu_index.search(queries, min(K, count))
    found = np.full((len(queries), K), np.inf, np.float32)
    found[:, :distances.shape[1]] = np.where(ids >= 0, distances, np.inf)
    shard_end = shard_start + count
    overlapping = np.flatnonzero((row_starts < shard_end) & (row_ends > shard_start))
    unresolved = overlapping
    fetch = min(count, K * 8)
    while len(unresolved) and fetch >= K and fetch <= min(count, 2048):
        distances, ids = gpu_index.search(queries[unresolved], fetch)
        global_ids = ids.astype(np.int64) + shard_start
        valid = ((ids >= 0) & ((global_ids < row_starts[unresolved, None])
                              | (global_ids >= row_ends[unresolved, None])))
        candidates = np.where(valid, distances, np.inf)
        best = np.partition(candidates, K - 1, axis=1)[:, :K]
        found[unresolved] = best
        unresolved = unresolved[~np.isfinite(best[:, K - 1])]
        fetch = min(count, fetch * 2)
        if fetch == count and len(unresolved):
            break
    for i in unresolved:
        lo = max(0, int(row_starts[i]) - shard_start)
        hi = min(count, int(row_ends[i]) - shard_start)
        excluded = faiss.IDSelectorNot(faiss.IDSelectorRange(lo, hi))
        exact, ids = cpu_index.search(queries[i:i + 1], K,
                                      params=faiss.SearchParameters(sel=excluded))
        found[i] = np.where(ids[0] >= 0, exact[0], np.inf)
    return found


def compute_radii(directory: Path, manifest: dict, batch: int = BATCH) -> None:
    """Resume exact GPU search over every reference pose and every Flat shard."""
    if batch <= 0:
        raise ValueError("Batch size must be positive")
    frames = int(manifest["frames"])
    try:
        load_radii(directory, frames)
    except ValueError:
        pass
    else:
        print(f"Reused exact k={K} radii for {frames:,} reference poses", flush=True)
        return
    if not hasattr(faiss, "StandardGpuResources"):
        raise RuntimeError("GPU FAISS is required for reference radii; install requirements-gpu.txt")
    signature = manifest_hash(directory)
    shards = manifest["index"]["shards"]
    def check_shards() -> None:
        for shard in shards:
            stat = (directory / shard["file"]).stat()
            if shard["signature"] != dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns):
                raise ValueError(f"Reference shard changed during radius calculation: {shard['file']}")

    check_shards()
    starts = np.asarray([row["start"] for row in manifest["rows"]], np.int64)
    ends = starts + np.asarray([row["frames"] for row in manifest["rows"]], np.int64)
    partial = directory / "reference_radii.partial.npy"
    state_path = directory / "reference_radii.state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if (state.get("manifest_sha256") == signature and partial.is_file()
            and state.get("k") == K):
        best = np.load(partial, mmap_mode="r+")
        if best.shape != (frames, K) or best.dtype != np.float32:
            raise ValueError("Invalid partial radius cache; remove it before retrying")
        first_shard = int(state["completed_shards"])
    else:
        best = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                         shape=(frames, K))
        best[:] = np.inf
        best.flush()
        first_shard = 0
    resources = faiss.StandardGpuResources()
    for target_number in range(first_shard, len(shards)):
        target = shards[target_number]
        cpu_index = faiss.read_index(str(directory / target["file"]))
        if cpu_index.ntotal != target["frames"] or not isinstance(cpu_index, faiss.IndexFlatL2):
            raise ValueError(f"Invalid reference shard: {target['file']}")
        gpu_index = faiss.index_cpu_to_gpu(resources, 0, cpu_index)
        for query_number, query_shard in enumerate(shards, 1):
            if query_shard["file"] == target["file"]:
                query_index = cpu_index
            else:
                query_index = faiss.read_index(str(directory / query_shard["file"]))
            for local in range(0, query_index.ntotal, batch):
                size = min(batch, query_index.ntotal - local)
                vectors = query_index.reconstruct_n(local, size)
                offset = query_shard["start"] + local
                row_ids = np.searchsorted(starts, np.arange(offset, offset + size),
                                            side="right") - 1
                candidate = shard_candidates(gpu_index, cpu_index, vectors,
                                             starts[row_ids], ends[row_ids], target["start"])
                best[offset:offset + size] = np.sort(
                    np.concatenate((best[offset:offset + size], candidate), axis=1),
                    axis=1)[:, :K]
            if query_number % 5 == 0 or query_number == len(shards):
                print(f"Radius target shard {target_number + 1}/{len(shards)}; "
                      f"query shard {query_number}/{len(shards)}", flush=True)
            if query_index is not cpu_index:
                del query_index
        del gpu_index, cpu_index
        best.flush()
        pending_state = directory / "reference_radii.state.pending.json"
        pending_state.write_text(json.dumps(dict(manifest_sha256=signature, k=K,
                                                 completed_shards=target_number + 1)))
        os.replace(pending_state, state_path)
    if not np.isfinite(best[:, K - 1]).all():
        raise ValueError("Too few reference poses outside a source clip for k=4")
    if manifest_hash(directory) != signature:
        raise ValueError("Reference index changed during radius calculation; rerun compare")
    check_shards()
    pending_array = directory / "reference_radii.pending.npy"
    radii = np.lib.format.open_memmap(pending_array, mode="w+", dtype=np.float32,
                                      shape=(frames,))
    for start in range(0, frames, 1_000_000):
        end = min(start + 1_000_000, frames)
        radii[start:end] = np.sqrt(np.maximum(best[start:end, K - 1], 0)) / math.sqrt(JOINTS)
    radii.flush()
    array_sha256 = file_hash(pending_array)
    os.replace(pending_array, directory / "reference_radii.npy")
    pending_meta = directory / "reference_radii.pending.json"
    pending_meta.write_text(json.dumps(dict(manifest_sha256=signature, frames=frames,
                                            k=K, same_clip_excluded=True,
                                            method="exact_gpu_flat",
                                            array_sha256=array_sha256), indent=2))
    os.replace(pending_meta, directory / "reference_radii.json")
    partial.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    print(f"Saved exact k={K} radii for {frames:,} reference poses", flush=True)
