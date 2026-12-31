"""Build pose indexes, compute reference radii, and compare BVH coverage.

Coverage is a geometric k=4 support test; cross-rig semantic validity
requires separate verification. New BVH sessions can update saved results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from zipfile import ZipFile
from pathlib import Path

import faiss
import numpy as np
from reference_radii import compute_radii, load_radii


FEATURE_VERSION = 1
INDEX_VERSION = 5
SOURCE_DIM = 64
DIM = 66
KS = (4,)
DISTANCE_DIVISOR = math.sqrt(22)


class FullCompareRequired(ValueError):
    """Existing comparison inputs changed; incremental reuse is unsafe."""


def load_clip(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["feature"], np.float32)
        meta = json.loads(str(data["metadata"]))
    if (raw.ndim != 2 or raw.shape[1] != SOURCE_DIM or not len(raw)
            or not np.isfinite(raw).all()):
        raise ValueError(f"Invalid (T,{SOURCE_DIM}) features: {path}")
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"Outdated pose features; reprocess {path}")
    return raw, meta


def load_clip_info(path: Path) -> tuple[int, dict]:
    """Read feature shape and metadata without decompressing pose frames."""
    with ZipFile(path) as archive:
        with archive.open("feature.npy") as stream:
            version = np.lib.format.read_magic(stream)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}.get(version)
            if reader is None:
                raise ValueError(f"Unsupported pose feature header {version}: {path}")
            shape, _, dtype = reader(stream)
        with archive.open("metadata.npy") as stream:
            meta = json.loads(str(np.lib.format.read_array(stream, allow_pickle=False)))
    if len(shape) != 2 or shape[1] != SOURCE_DIM or shape[0] <= 0 or not np.issubdtype(dtype, np.floating):
        raise ValueError(f"Invalid pose feature shape or dtype: {path}")
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"Outdated pose features; reprocess {path}")
    return shape[0], meta


def projected_pose(raw: np.ndarray) -> np.ndarray:
    """22 joints relative to the pelvis's ground projection, in normalization heights."""
    out = np.empty((len(raw), 22, 3), np.float32)
    out[:, 0] = 0
    out[:, 1:] = raw[:, :63].reshape(-1, 21, 3)
    out[:, :, 2] += raw[:, -1, None]
    return np.ascontiguousarray(out.reshape(-1, DIM))


def rows_from_files(paths: list[Path], dataset_kind: str):
    rows, total, target_fps = [], 0, None
    for path in paths:
        frames, meta = load_clip_info(path)
        dataset = meta["dataset"]
        if dataset_kind == "reference" and not (
                dataset.startswith("AMASS_") or dataset == "BONES_SEED_Uniform"):
            raise ValueError(f"Expected AMASS or BONES-SEED reference features: {path}")
        if dataset_kind == "BVH" and dataset != "ours_BVH":
            raise ValueError(f"Expected BVH features: {path}")
        file_fps = float(meta["target_fps"])
        if target_fps is None:
            target_fps = file_fps
        elif target_fps != file_fps:
            raise ValueError(f"Mixed target fps: {path}")
        rows.append(dict(feature_file=str(path.resolve()), source=meta["source"],
                         dataset=dataset, start=total, frames=frames,
                         source_fps=float(meta["source_fps"]),
                         sampled_fps=float(meta["sampled_fps"])))
        total += frames
    if not rows:
        raise ValueError("No feature files")
    return rows, total, target_fps



SHARD_FRAMES = 1_000_000
IVF_THRESHOLD = 50_000
STRICT_GAP_P99 = 0.005
STRICT_TOP100_OVERLAP = 99
MIN_ID_RECALL = 0.99


class ReferenceShards:
    """Exact flat reference indexes loaded one shard at a time."""

    def __init__(self, directory: Path, shards: list[dict]):
        self.directory = directory
        self.shards = shards
        self.ntotal = sum(shard["frames"] for shard in shards)

    def iter_shards(self):
        for shard in self.shards:
            index = faiss.read_index(str(self.directory / shard["file"]))
            if index.ntotal != shard["frames"] or not isinstance(index, faiss.IndexFlatL2):
                raise ValueError(f"Invalid exact reference shard: {shard['file']}")
            yield shard["start"], index

def make_bvh_index(rows: list[dict], count: int, seed: int):
    """Build BVH IVF-Flat without vector quantization; small collections use exact Flat."""
    if count < 2:
        raise ValueError("Need at least two BVH poses")
    if count <= IVF_THRESHOLD:
        index = faiss.IndexFlatL2(DIM)
        exact_index = index
    else:
        exact_index = faiss.IndexFlatL2(DIM)
        nlist = min(4096, max(64, round(math.sqrt(count))), max(1, count // 40))
        _, _, training = sample_rows(rows, count, min(count, max(100_000, 40 * nlist)), seed)
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(DIM), DIM, nlist, faiss.METRIC_L2)
        index.train(training)
        index.nprobe = min(32, nlist)
    for row in rows:
        raw, _ = load_clip(Path(row["feature_file"]))
        vectors = projected_pose(raw)
        index.add(vectors)
        if exact_index is not index:
            exact_index.add(vectors)
    return index, exact_index


def validation_queries(rows: list[dict], seed: int):
    """Sample clipwise poses across AMASS and BONES-SEED for ranking validation."""
    rng = np.random.default_rng(seed)
    amass = [i for i, row in enumerate(rows) if row["dataset"].startswith("AMASS_")]
    bones = [i for i, row in enumerate(rows) if row["dataset"].startswith("BONES_SEED_")]
    if amass and bones:
        chosen = np.concatenate((rng.choice(amass, min(150, len(amass)), replace=False),
                                 rng.choice(bones, min(150, len(bones)), replace=False)))
    else:
        chosen = rng.choice(len(rows), min(300, len(rows)), replace=False)
    vectors = []
    for row_id in chosen:
        row = rows[int(row_id)]
        raw, _ = load_clip(Path(row["feature_file"]))
        ids = np.linspace(0, len(raw) - 1, 32, dtype=int)
        vectors.append(projected_pose(raw[ids]))
    return np.ascontiguousarray(np.concatenate(vectors)), len(chosen)


def validate_bvh_index(index, exact_index, queries: np.ndarray, clips: int) -> dict:
    """Choose the fastest probe count meeting the strict sampled result criteria."""
    if not isinstance(index, faiss.IndexIVFFlat):
        return dict(exact=True, type="flat")
    exact_d, exact_ids = exact_index.search(queries, 1)
    exact = np.sqrt(np.maximum(exact_d[:, 0], 0))
    exact_scores = np.quantile(exact.reshape(clips, 32), .99, axis=1)
    top_count = min(100, clips)
    top_exact = set(np.argsort(exact_scores)[-top_count:])
    attempts = []
    for probe in sorted(set(min(index.nlist, p) for p in (16, 32, 64, 128, index.nlist))):
        started = time.perf_counter()
        distances, ids = index.search(
            queries, 1, params=faiss.SearchParametersIVF(nprobe=probe))
        search_seconds = time.perf_counter() - started
        approximate = np.sqrt(np.maximum(distances[:, 0], 0))
        relative = (approximate - exact) / np.maximum(exact, 1e-6)
        scores = np.quantile(approximate.reshape(clips, 32), .99, axis=1)
        top = set(np.argsort(scores)[-top_count:])
        result = dict(nprobe=probe, exact=(probe == index.nlist),
                      search_seconds=search_seconds,
                      gap_relative_error_p99=float(np.quantile(relative, .99)),
                      gap_relative_error_max=float(relative.max()),
                      nearest_id_recall=float(np.mean(ids[:, 0] == exact_ids[:, 0])),
                      top100_overlap=len(top & top_exact),
                      top_count=top_count)
        result["passes_recommended"] = (
            result["gap_relative_error_p99"] <= .01
            and result["top100_overlap"] >= math.ceil(.95 * top_count))
        result["passes_strict"] = (
            result["gap_relative_error_p99"] <= STRICT_GAP_P99
            and result["top100_overlap"] >= math.ceil(STRICT_TOP100_OVERLAP * top_count / 100)
            and result["nearest_id_recall"] >= MIN_ID_RECALL)
        attempts.append(result)
        if result["passes_strict"]:
            index.nprobe = probe
            print(f"BVH search validated: nprobe={probe}, top-{top_count} overlap="
                  f"{result['top100_overlap']}, GAP p99 relative error="
                  f"{result['gap_relative_error_p99']:.5f}", flush=True)
            return dict(type="ivf_flat", validation_clips=clips,
                        validation_queries=len(queries), selected=result,
                        attempts=attempts)
    raise AssertionError("All-list IVF search must satisfy exact validation")


def validated_gpu_search(index, queries: np.ndarray, clips: int):
    """Use GPU search only when it reproduces the selected CPU index on sample poses."""
    if not hasattr(faiss, "StandardGpuResources"):
        return index, dict(used=False, reason="GPU FAISS unavailable"), None
    try:
        resources = faiss.StandardGpuResources()
        gpu = faiss.index_cpu_to_gpu(resources, 0, index)
    except RuntimeError as exc:
        return index, dict(used=False, reason=str(exc)), None
    cpu_d, cpu_ids = index.search(queries, 1)
    gpu_d, gpu_ids = gpu.search(queries, 1)
    cpu_gap = np.sqrt(np.maximum(cpu_d[:, 0], 0))
    gpu_gap = np.sqrt(np.maximum(gpu_d[:, 0], 0))
    relative = np.abs(gpu_gap - cpu_gap) / np.maximum(cpu_gap, 1e-6)
    cpu_scores = np.quantile(cpu_gap.reshape(clips, 32), .99, axis=1)
    gpu_scores = np.quantile(gpu_gap.reshape(clips, 32), .99, axis=1)
    top_count = min(100, clips)
    overlap = len(set(np.argsort(cpu_scores)[-top_count:])
                  & set(np.argsort(gpu_scores)[-top_count:]))
    quality = dict(sample_queries=len(queries), gap_relative_error_p99=float(np.quantile(relative, .99)),
                   gap_relative_error_max=float(relative.max()),
                   nearest_id_recall=float(np.mean(cpu_ids[:, 0] == gpu_ids[:, 0])),
                   top100_overlap=overlap, top_count=top_count)
    quality["used"] = (quality["gap_relative_error_p99"] <= STRICT_GAP_P99
                       and quality["nearest_id_recall"] >= MIN_ID_RECALL
                       and overlap >= math.ceil(STRICT_TOP100_OVERLAP * top_count / 100))
    if quality["used"]:
        print(f"GPU BVH search validated on {len(queries):,} poses", flush=True)
        return gpu, quality, resources
    print("GPU BVH search did not match CPU validation; using CPU search", flush=True)
    return index, quality, None


def build(input_dirs: list[Path], output_dir: Path, force: bool = False):
    roots = [path.resolve() for path in input_dirs]
    for i, root in enumerate(roots):
        if any(root == other or root in other.parents or other in root.parents
               for other in roots[:i]):
            raise ValueError(f"Reference input directories overlap: {input_dirs[i]}")
    paths = []
    for input_dir in input_dirs:
        found = sorted(input_dir.rglob("*_poses.npz"))
        if not found:
            raise ValueError(f"No reference pose features in {input_dir}")
        paths.extend(found)
    current_files = {str(path.resolve()) for path in paths}
    if len(current_files) != len(paths):
        raise ValueError("Duplicate reference feature files")

    previous = None
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        try:
            previous = json.loads(manifest_path.read_text())
            previous_files = {row["feature_file"] for row in previous["rows"]}
            if len(previous_files) != len(previous["rows"]):
                raise ValueError("Duplicate feature paths in the reference manifest")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("Cannot reuse the existing reference manifest; "
                             "run build --force with every desired input directory") from exc
        missing = [path for path in previous_files if not Path(path).is_file()]
        if missing:
            raise ValueError(f"{len(missing)} indexed reference files are missing; "
                             "run build --force with every desired input directory")
    incremental = False
    if previous is not None:
        try:
            old_rows = previous["rows"]
            old_shards = previous["index"]["shards"]
            compatible = (
                previous["feature_version"] == FEATURE_VERSION
                and previous["index_version"] == INDEX_VERSION
                and previous["index"]["type"] == "flat_shards"
                and previous["index"]["exact"]
                and len(previous_files) == len(old_rows)
                and all("signature" in row for row in old_rows)
                and all("signature" in shard for shard in old_shards))
            row_start = shard_start = 0
            for row in old_rows:
                compatible &= row["start"] == row_start
                row_start += row["frames"]
            for shard in old_shards:
                shard_file = output_dir / shard["file"]
                compatible &= (shard["start"] == shard_start
                               and shard["frames"] > 0
                               and shard_file.is_file()
                               and shard["signature"] == input_signature(shard_file))
                shard_start += shard["frames"]
            compatible &= row_start == shard_start == previous["frames"]
            if compatible:
                compatible &= all(
                    row["signature"] == input_signature(Path(row["feature_file"]))
                    for row in old_rows)
        except (OSError, KeyError, TypeError, ValueError):
            compatible = False
        if compatible:
            new_paths = [path for path in paths
                         if str(path.resolve()) not in previous_files]
            if not new_paths:
                print(f"Reference inputs unchanged; reused {len(old_rows)} clips "
                      f"and {len(old_shards)} shards", flush=True)
                return
            new_rows, new_total, fps = rows_from_files(new_paths, "reference")
            if fps != previous["target_fps"]:
                raise ValueError("New reference target fps differs from the existing index")
            new_rows = snapshot_rows(new_rows)
            for row in new_rows:
                row["start"] += previous["frames"]
            rows = old_rows + new_rows
            total = previous["frames"] + new_total
            shards = list(old_shards)
            start = previous["frames"]
            work_rows = new_rows
            incremental = True
        else:
            print("Existing reference inputs or index changed; rebuilding all shards",
                  flush=True)

    if not incremental:
        if previous is not None:
            new_paths = [path for path in paths
                         if str(path.resolve()) not in previous_files]
            full_paths = [Path(row["feature_file"]) for row in previous["rows"]] + new_paths
        else:
            full_paths = paths
        rows, total, fps = rows_from_files(full_paths, "reference")
        if total < 2:
            raise ValueError("Need at least two reference poses")
        rows = snapshot_rows(rows)
        shards = []
        start = 0
        work_rows = rows
    output_dir.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatL2(DIM)
    run_id = uuid.uuid4().hex[:12]

    def save_shard():
        nonlocal index, start
        name = f"reference_{run_id}_{len(shards):05d}.faiss"
        pending = output_dir / (name + ".tmp")
        faiss.write_index(index, str(pending))
        os.replace(pending, output_dir / name)
        shards.append(dict(file=name, start=start, frames=index.ntotal,
                           signature=input_signature(output_dir / name)))
        start += index.ntotal
        index = faiss.IndexFlatL2(DIM)

    for i, row in enumerate(work_rows, 1):
        raw, _ = load_clip(Path(row["feature_file"]))
        vectors = projected_pose(raw)
        offset = 0
        while offset < len(vectors):
            count = min(SHARD_FRAMES - index.ntotal, len(vectors) - offset)
            index.add(vectors[offset:offset + count])
            offset += count
            if index.ntotal == SHARD_FRAMES:
                save_shard()
        if i % 500 == 0 or i == len(work_rows):
            print(f"Indexed {i}/{len(work_rows)} new reference clips", flush=True)
    if index.ntotal:
        save_shard()
    if any(row["signature"] != input_signature(Path(row["feature_file"]))
           for row in rows):
        raise ValueError("Reference features changed during build; rerun build")
    manifest = dict(feature_version=FEATURE_VERSION, index_version=INDEX_VERSION,
                    representation="ground_projected_22_joints_normalized_height",
                    target_fps=fps, rows=rows, frames=total,
                    index=dict(type="flat_shards", exact=True, shards=shards),
                    datasets=sorted({row["dataset"] for row in rows}))
    pending = output_dir / "manifest.pending.json"
    pending.write_text(json.dumps(manifest, indent=2))
    os.replace(pending, manifest_path)
    current_shards = {shard["file"] for shard in shards}
    for obsolete in output_dir.glob("reference_*.faiss"):
        if obsolete.name not in current_shards:
            obsolete.unlink()
    print(json.dumps(dict(clips=len(rows), frames=total, shards=len(shards),
                          reused_clips=len(rows) - len(work_rows),
                          added_clips=len(work_rows),
                          mode="append" if incremental else "full"), indent=2))



def sample_rows(rows: list[dict], total: int, count: int, seed: int):
    rng = np.random.default_rng(seed)
    frame_ids = rng.choice(total, min(count, total), replace=False)
    starts = np.asarray([row["start"] for row in rows])
    row_ids = np.searchsorted(starts, frame_ids, side="right") - 1
    vectors = np.empty((len(frame_ids), DIM), np.float32)
    for row_id in np.unique(row_ids):
        mask = row_ids == row_id
        row = rows[int(row_id)]
        raw, _ = load_clip(Path(row["feature_file"]))
        vectors[mask] = projected_pose(raw[frame_ids[mask] - row["start"]])
    return frame_ids, row_ids, np.ascontiguousarray(vectors)



def local_radii(index, query: np.ndarray, row_ids: np.ndarray,
                rows: list[dict]) -> np.ndarray:
    radii = np.empty((len(query), len(KS)), np.float32)
    for i, (vector, row_id) in enumerate(zip(query, row_ids)):
        row = rows[int(row_id)]
        excluded = faiss.IDSelectorNot(faiss.IDSelectorRange(
            row["start"], row["start"] + row["frames"]))
        d, ids = index.search(vector[None], max(KS),
                              params=faiss.SearchParameters(sel=excluded))
        if ids[0, -1] < 0:
            raise ValueError("Too few poses outside one clip for k=4")
        radii[i] = np.sqrt(np.maximum(d[0, np.asarray(KS) - 1], 0)) / DISTANCE_DIVISOR
    return radii


def diagnostic(index, rows, frame_ids, row_ids, query, cross_distances):
    radii = local_radii(index, query, row_ids, rows)
    covered = cross_distances[frame_ids, None] <= radii + 1e-6
    return dict(sample_frames=len(frame_ids), same_clip_excluded=True,
                local_radius_median={str(k): float(np.median(radii[:, j])) for j, k in enumerate(KS)},
                covered_fraction={str(k): float(np.mean(covered[:, j])) for j, k in enumerate(KS)})


def forward_search(rows, target_index, total: int, batch: int):
    distances = np.empty(total, np.float32)
    nearest = np.empty(total, np.int32)
    for i, row in enumerate(rows, 1):
        raw, _ = load_clip(Path(row["feature_file"]))
        for local in range(0, len(raw), batch):
            end = min(local + batch, len(raw))
            d, ids = target_index.search(projected_pose(raw[local:end]), 1)
            start = row["start"] + local
            distances[start:start + end - local] = np.sqrt(np.maximum(d[:, 0], 0)) / DISTANCE_DIVISOR
            nearest[start:start + end - local] = ids[:, 0]
        if i % 500 == 0 or i == len(rows):
            print(f"Compared {i}/{len(rows)} reference clips", flush=True)
    return distances, nearest



def reverse_search_rows(rows: list[dict], reference: ReferenceShards,
                        total: int, batch: int):
    distances = np.full(total, np.inf, np.float32)
    for shard_i, (_, index) in enumerate(reference.iter_shards(), 1):
        for row in rows:
            raw, _ = load_clip(Path(row["feature_file"]))
            for local in range(0, len(raw), batch):
                end = min(local + batch, len(raw))
                d, _ = index.search(projected_pose(raw[local:end]), 1)
                start = row["start"] + local
                current = np.sqrt(np.maximum(d[:, 0], 0)) / DISTANCE_DIVISOR
                np.minimum(distances[start:start + end - local], current,
                           out=distances[start:start + end - local])
        print(f"Reverse searched shard {shard_i}/{len(reference.shards)}", flush=True)
    return distances


def input_signature(path: Path) -> dict:
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def reference_signature(reference_dir: Path) -> dict:
    manifest_path = reference_dir / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                shards={shard["file"]: input_signature(reference_dir / shard["file"])
                        for shard in manifest["index"]["shards"]})


def snapshot_rows(rows: list[dict]) -> list[dict]:
    return [dict(row, signature=input_signature(Path(row["feature_file"]))) for row in rows]


def load_reference(reference_dir: Path):
    manifest = json.loads((reference_dir / "manifest.json").read_text())
    if (manifest.get("feature_version") != FEATURE_VERSION
            or manifest.get("index_version") != INDEX_VERSION):
        raise ValueError("Outdated reference index; rerun build")
    if manifest["index"].get("type") != "flat_shards":
        raise ValueError("Reference index is not exact; rerun build")
    index = ReferenceShards(reference_dir, manifest["index"]["shards"])
    if index.ntotal != manifest["frames"]:
        raise ValueError("Reference shards and manifest frame counts differ")
    return manifest, index


def save_comparison(output_dir: Path, distances: np.ndarray, nearest: np.ndarray,
                    covered: np.ndarray, ours_rows: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_npz = output_dir / "distances.pending.npz"
    arrays = dict(reference_to_ours=distances, reference_nearest_ours=nearest,
                  reference_covered_k4=covered)
    np.savez_compressed(temporary_npz, **arrays)
    temporary_ours = output_dir / "ours_manifest.pending.json"
    temporary_ours.write_text(json.dumps(dict(rows=snapshot_rows(ours_rows)), indent=2))
    temporary_summary = output_dir / "summary.pending.json"
    temporary_summary.write_text(json.dumps(summary, indent=2))
    os.replace(temporary_npz, output_dir / "distances.npz")
    os.replace(temporary_ours, output_dir / "ours_manifest.json")
    # The viewer uses summary.json as the completion marker.
    os.replace(temporary_summary, output_dir / "summary.json")


def save_summary(output_dir: Path, summary: dict) -> None:
    pending = output_dir / "summary.pending.json"
    pending.write_text(json.dumps(summary, indent=2))
    os.replace(pending, output_dir / "summary.json")


def coverage_stats(covered: np.ndarray) -> dict:
    covered_count = int(covered.sum())
    return dict(frames=len(covered), covered_frames=covered_count,
                uncovered_frames=len(covered) - covered_count,
                covered_fraction=covered_count / len(covered),
                same_clip_excluded=True)


def required_radii(reference_dir: Path, frames: int) -> tuple[np.ndarray, str]:
    """Load the complete radius cache required by coverage analysis."""
    radii = load_radii(reference_dir, frames)
    metadata = json.loads((reference_dir / "reference_radii.json").read_text())
    return radii, metadata["array_sha256"]


def result_summary(manifest: dict, ours_rows: list[dict], distances: np.ndarray,
                   covered: np.ndarray, excluded: list[str], reference_sig: dict,
                   radii_sha256: str,
                   ours_dist: np.ndarray | None = None, ours_diag: dict | None = None,
                   ref_quality: dict | None = None, ours_quality: dict | None = None,
                   analysis_status: str = "complete") -> dict:
    summary = dict(analysis_status=analysis_status,
                reference_frames=len(distances), ours_frames=sum(row["frames"] for row in ours_rows),
                reference_clips=len(manifest["rows"]), ours_clips=len(ours_rows),
                excluded_ours=excluded, target_fps=manifest["target_fps"], ks=list(KS),
                representation=manifest["representation"],
                distance_unit="RMS joint displacement / normalization height",
                reference_datasets=manifest["datasets"], reference_signature=reference_sig,
                reference_radii_sha256=radii_sha256,
                primary_result="Per-pose k=4 coverage, nearest BVH distance and nearest pose in distances.npz",
                semantically_calibrated_coverage=False,
                interpretation="Full-frame k=4 support test; cross-rig semantic validity is uncalibrated.",
                reference_to_ours_quantiles=np.quantile(distances, [.1, .5, .9, .99, 1]).tolist(),
                ours_to_reference_quantiles=(np.quantile(ours_dist, [.1, .5, .9, .99, 1]).tolist()
                                             if ours_dist is not None else None),
                diagnostic_ours_to_reference=ours_diag,
                reference_index_validation=ref_quality,
                ours_index_validation=ours_quality,
                reference_coverage_k4=coverage_stats(covered))
    return summary



def compare(reference_dir: Path, ours_input: Path, output_dir: Path, exclude_names: list[str],
            batch: int, diagnostic_queries: int, seed: int, with_reverse: bool = False):
    if min(batch, diagnostic_queries) <= 0:
        raise ValueError("Batch and diagnostic query count must be positive")
    manifest, ref_index = load_reference(reference_dir)
    paths = (sorted(p for p in ours_input.rglob("*.npz") if p.name not in exclude_names)
             if ours_input.is_dir() else
             ([] if ours_input.name in exclude_names else [ours_input]))
    if not paths:
        raise ValueError(f"No BVH features to compare in {ours_input}")
    ours_rows, ours_total, fps = rows_from_files(paths, "BVH")
    if fps != manifest["target_fps"]:
        raise ValueError("Reference and BVH target fps differ")
    compute_radii(reference_dir, manifest)
    radii, radii_sha256 = required_radii(reference_dir, manifest["frames"])
    ref_signature = reference_signature(reference_dir)
    ours_index, exact_index = make_bvh_index(ours_rows, ours_total, seed)
    queries, clips = validation_queries(manifest["rows"], seed)
    ours_quality = validate_bvh_index(ours_index, exact_index, queries, clips)
    if exact_index is not ours_index:
        del exact_index
    search_index, gpu_quality, gpu_resources = validated_gpu_search(
        ours_index, queries, clips)
    ours_quality["gpu_search"] = gpu_quality
    distances, nearest = forward_search(manifest["rows"], search_index, manifest["frames"], batch)
    covered = distances <= radii + 1e-6
    primary_summary = result_summary(manifest, ours_rows, distances, covered, exclude_names,
                                     ref_signature, radii_sha256, ours_quality=ours_quality,
                                     analysis_status="primary_ready")
    save_comparison(output_dir, distances, nearest, covered, ours_rows, primary_summary)
    print("Reference-to-BVH results saved with k=4 coverage", flush=True)
    ours_dist = ours_diag = ref_quality = None
    if with_reverse:
        print("Computing optional BVH-to-reference search", flush=True)
        ours_ids, ours_sample_rows, ours_sample = sample_rows(
            ours_rows, ours_total, diagnostic_queries, seed + 1)
        ref_quality = dict(exact=True)
        ours_dist = reverse_search_rows(ours_rows, ref_index, ours_total, batch)
        if len(ours_rows) > 1:
            ours_diag = diagnostic(ours_index, ours_rows,
                                   ours_ids[:diagnostic_queries],
                                   ours_sample_rows[:diagnostic_queries],
                                   ours_sample[:diagnostic_queries], ours_dist)
    summary = result_summary(manifest, ours_rows, distances, covered, exclude_names,
                             ref_signature, radii_sha256,
                             ours_dist, ours_diag, ref_quality, ours_quality)
    save_summary(output_dir, summary)
    print(json.dumps(dict(reference_frames=len(distances), ours_frames=ours_total,
                          reference_to_ours_quantiles=summary["reference_to_ours_quantiles"],
                          reverse_computed=with_reverse), indent=2))


def remap_ids(ids: np.ndarray, source_rows: list[dict], target_by_file: dict[str, dict]) -> np.ndarray:
    starts = np.asarray([row["start"] for row in source_rows], dtype=np.int64)
    row_ids = np.searchsorted(starts, ids, side="right") - 1
    mapped = np.empty(len(ids), dtype=np.int32)
    for row_id in np.unique(row_ids):
        row = source_rows[int(row_id)]
        target = target_by_file[row["feature_file"]]
        mask = row_ids == row_id
        mapped[mask] = ids[mask] - row["start"] + target["start"]
    return mapped


def update(reference_dir: Path, ours_input: Path, new_input: Path | None, output_dir: Path,
           batch: int, seed: int) -> None:
    if batch <= 0:
        raise ValueError("Batch size must be positive")
    if not (output_dir / "summary.json").is_file():
        raise FullCompareRequired("No completed comparison exists")
    manifest, _ = load_reference(reference_dir)
    radii, radii_sha256 = required_radii(reference_dir, manifest["frames"])
    ref_signature = reference_signature(reference_dir)
    old_summary = json.loads((output_dir / "summary.json").read_text())
    if old_summary.get("analysis_status") != "complete":
        raise FullCompareRequired("Previous comparison is incomplete")
    if (old_summary["reference_frames"] != manifest["frames"]
            or old_summary["reference_clips"] != len(manifest["rows"])
            or old_summary["target_fps"] != manifest["target_fps"]):
        raise FullCompareRequired("Reference frame count or FPS changed")
    if old_summary.get("reference_signature") != ref_signature:
        raise FullCompareRequired("Reference index changed")
    if old_summary.get("reference_radii_sha256") != radii_sha256:
        raise FullCompareRequired("Reference radii changed")
    excluded = old_summary["excluded_ours"]
    all_paths = sorted(p for p in ours_input.rglob("*.npz") if p.name not in excluded)
    saved_rows_path = output_dir / "ours_manifest.json"
    if not saved_rows_path.is_file():
        raise FullCompareRequired("Previous comparison lacks BVH file records")
    old_rows = json.loads(saved_rows_path.read_text())["rows"]
    old_files = {row["feature_file"] for row in old_rows}
    if new_input is None:
        new_paths = [p for p in all_paths if str(p.resolve()) not in old_files]
    else:
        if not new_input.exists():
            raise ValueError(f"BVH session or file not found: {new_input}")
        new_root = new_input.resolve()
        if new_root.is_dir():
            selected = [p for p in all_paths if new_root in p.resolve().parents]
        else:
            selected = [p for p in all_paths if p.resolve() == new_root]
        if not selected:
            raise ValueError(f"No BVH features found under {new_input}")
        new_paths = [p for p in selected if str(p.resolve()) not in old_files]
    new_files = {str(p.resolve()) for p in new_paths}
    included_paths = [p for p in all_paths
                      if str(p.resolve()) in old_files or str(p.resolve()) in new_files]
    if len({str(p.resolve()) for p in included_paths}) != len(included_paths):
        raise ValueError("Duplicate BVH feature paths")
    old_paths = [p for p in included_paths if str(p.resolve()) in old_files]
    if old_files != {str(p.resolve()) for p in old_paths}:
        raise FullCompareRequired("Previously compared BVH files are missing")
    for row in old_rows:
        if row["signature"] != input_signature(Path(row["feature_file"])):
            raise FullCompareRequired(f"Existing BVH feature changed: {row['feature_file']}")
    old_total = sum(row["frames"] for row in old_rows)
    if old_total != old_summary["ours_frames"]:
        raise FullCompareRequired("Previous BVH frame count differs")
    if not new_paths:
        print("No new BVH features; existing results reused", flush=True)
        return
    new_rows, new_total, fps = rows_from_files(new_paths, "BVH")
    if fps != manifest["target_fps"]:
        raise ValueError("New BVH and reference target fps differ")
    row_by_file = {row["feature_file"]: row for row in old_rows + new_rows}
    combined = []
    start = 0
    for path in included_paths:
        row = dict(row_by_file[str(path.resolve())])
        row["start"] = start
        start += row["frames"]
        combined.append(row)
    combined_by_file = {row["feature_file"]: row for row in combined}
    with np.load(output_dir / "distances.npz") as saved:
        old_dist = saved["reference_to_ours"].copy()
        old_ids = saved["reference_nearest_ours"].copy()
    if len(old_dist) != manifest["frames"] or np.any(old_ids < 0) or np.any(old_ids >= old_total):
        raise FullCompareRequired("Previous nearest-pose arrays are inconsistent")
    new_index, exact_index = make_bvh_index(new_rows, new_total, seed)
    queries, clips = validation_queries(manifest["rows"], seed)
    new_quality = validate_bvh_index(new_index, exact_index, queries, clips)
    if exact_index is not new_index:
        del exact_index
    search_index, gpu_quality, gpu_resources = validated_gpu_search(
        new_index, queries, clips)
    new_quality["gpu_search"] = gpu_quality
    new_dist, new_ids = forward_search(manifest["rows"], search_index, manifest["frames"], batch)
    improved = new_dist < old_dist
    distances = np.where(improved, new_dist, old_dist)
    covered = distances <= radii + 1e-6
    nearest = remap_ids(old_ids, old_rows, combined_by_file)
    nearest[improved] = remap_ids(new_ids[improved], new_rows, combined_by_file)
    summary = result_summary(manifest, combined, distances, covered, excluded,
                             ref_signature, radii_sha256, ours_quality=new_quality)
    save_comparison(output_dir, distances, nearest, covered, combined, summary)
    print(f"Updated {int(improved.sum()):,}/{len(improved):,} reference frames; results saved", flush=True)
    print(json.dumps(dict(new_bvh_clips=len(new_rows), improved_reference_frames=int(improved.sum()),
                          reference_coverage_k4=summary["reference_coverage_k4"]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build the reference pose index")
    b.add_argument("--input", type=Path, action="append", required=True,
                   help="Preprocessed reference directory; repeat for multiple datasets")
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--force", action="store_true", help="Replace the index using only supplied --input directories")
    c = sub.add_parser("compare", help="Compare BVH poses and calculate k=4 coverage")
    u = sub.add_parser("update", help="Update per-pose coverage using new BVH files")
    for p in (c, u):
        p.add_argument("--reference", type=Path, required=True)
        p.add_argument("--ours", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    for p in (c, u):
        p.add_argument("--batch", type=int, default=4096)
    c.add_argument("--diagnostic-queries", type=int, default=256,
                   help="Sampled queries for optional reverse diagnostics")
    c.add_argument("--exclude-ours", action="append", default=[], metavar="FILENAME")
    c.add_argument("--with-reverse", action="store_true", help="Also compute full BVH-to-reference diagnostics")
    u.add_argument("--add", type=Path, help="Process only new features in this BVH session")
    for p in (c, u):
        p.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.command == "build":
        build(args.input, args.output, args.force)
    elif args.command == "compare":
        compare(args.reference, args.ours, args.output, args.exclude_ours,
                args.batch, args.diagnostic_queries, args.seed, args.with_reverse)
    else:
        try:
            update(args.reference, args.ours, args.add, args.output,
                   args.batch, args.seed)
        except FullCompareRequired as exc:
            print(f"Update stopped: {exc}. Run compare to recompute coverage.",
                  file=sys.stderr)
            raise SystemExit(2) from None


if __name__ == "__main__":
    main()
