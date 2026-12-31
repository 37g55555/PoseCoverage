"""Preprocess BONES-SEED SOMA Uniform BVH motions into PoseCoverage features."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from preprocess import (FEATURE_VERSION, bvh_fk, bvh_header, features,
                        read_bvh, write_feature)


SOMA_NAMES = (
    "Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin",
    "Spine2", "LeftFoot", "RightFoot", "Chest", "LeftToeBase", "RightToeBase",
    "Neck1", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)


def soma_uniform_height(base_rig: Path) -> float:
    """Shared rig's neutral head-to-floor span, in metres."""
    nodes, values, _ = read_bvh(base_rig, np.array([0]))
    names = [n["name"] for n in nodes]
    chosen = [names.index(n) for n in ("HeadEnd", "LeftToeEnd", "RightToeEnd")]
    world = bvh_fk(nodes, values, chosen, replace_child_position=True)
    height = float((world[0, 0, 1] - min(world[0, 1, 1], world[0, 2, 1])) / 100)
    if not np.isfinite(height) or not 1.3 <= height <= 2.2:
        raise ValueError(f"Implausible SOMA rig height: {height} m")
    return height


def soma_world(path: Path, target_fps: float):
    source_fps, source_frames = bvh_header(path, target_fps)
    nodes, values, source_frames = read_bvh(path, source_frames)
    names = [n["name"] for n in nodes]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate SOMA joint names: {path}")
    chosen = [names.index(n) for n in SOMA_NAMES]
    hips = nodes[chosen[0]]
    positioned = {n["name"] for n in nodes
                  if any(axis + "position" in n["channels"] for axis in "XYZ")}
    if positioned != {"Root", "Hips"}:
        raise ValueError(f"Unexpected SOMA position-channel joints: {positioned}")
    if not all(axis + "position" in hips["channels"] for axis in "XYZ"):
        raise ValueError(f"SOMA Hips has no XYZ position channels: {path}")
    world = bvh_fk(nodes, values, chosen, replace_child_position=True)
    # SOMA BVH stores centimetres with Y up. PoseCoverage stores metres with Z up.
    world = world[:, :, [0, 2, 1]].copy()
    world[:, :, 1] *= -1
    world /= 100
    steps = np.diff(source_frames)
    stride = int(steps[0]) if len(steps) and np.all(steps == steps[0]) else None
    return world, source_fps, stride, source_frames


def metadata_rows(root: Path, include_mirrors: bool):
    metadata = root / "metadata" / "seed_metadata_v003.csv"
    with metadata.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"move_soma_uniform_path", "is_mirror", "move_name", "actor_height_cm"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing BONES-SEED metadata fields: {required}")
        for row in reader:
            mirror = row["is_mirror"].strip().lower()
            if mirror not in ("true", "false"):
                raise ValueError(f"Invalid is_mirror value for {row['move_name']}: {mirror}")
            if mirror == "true" and not include_mirrors:
                continue
            relative = Path(row["move_soma_uniform_path"])
            if (relative.is_absolute() or ".." in relative.parts
                    or relative.parts[:2] != ("soma_uniform", "bvh")
                    or relative.suffix.lower() != ".bvh"):
                raise ValueError(f"Invalid SOMA Uniform path: {relative}")
            yield root / relative, Path(*relative.parts[2:]), row


def existing_matches(output: Path, source: Path, base_rig: Path,
                     target_fps: float, rig_height: float, row: dict) -> bool:
    try:
        with np.load(output, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
        return (meta.get("feature_version") == FEATURE_VERSION
                and meta.get("dataset") == "BONES_SEED_Uniform"
                and Path(meta["source"]).resolve() == source.resolve()
                and meta.get("source_mtime_ns") == source.stat().st_mtime_ns
                and meta.get("rig_mtime_ns") == base_rig.stat().st_mtime_ns
                and float(meta["target_fps"]) == target_fps
                and float(meta["actor_height_m"]) == rig_height
                and meta.get("move_name") == row["move_name"]
                and meta.get("is_mirror") == (row["is_mirror"].strip().lower() == "true")
                and float(meta["original_actor_height_cm"]) == float(row["actor_height_cm"])
                and meta.get("category") == row.get("category", "")
                and meta.get("short_description") == row.get("content_short_description", ""))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def process_collection(root: Path, output_dir: Path, target_fps: float,
                       include_mirrors: bool, force: bool) -> None:
    base_rig = root / "soma_shapes" / "soma_base_rig" / "soma_base_skel_minimal.bvh"
    rig_height = soma_uniform_height(base_rig)
    processed, skipped, failed = 0, 0, []
    seen = set()
    for i, (source, relative, row) in enumerate(metadata_rows(root, include_mirrors), 1):
        output = output_dir / relative.parent / (relative.stem + "_poses.npz")
        if output in seen:
            raise ValueError(f"Duplicate BONES-SEED output path: {output}")
        seen.add(output)
        if output.exists() and not force and existing_matches(
                output, source, base_rig, target_fps, rig_height, row):
            skipped += 1
            continue
        try:
            original_height_cm = float(row["actor_height_cm"])
            if not np.isfinite(original_height_cm) or original_height_cm <= 0:
                raise ValueError(f"Invalid metadata actor height: {row['actor_height_cm']}")
            world, fps, stride, source_frames = soma_world(source, target_fps)
            feat, floor, yaw_valid = features(world, rig_height)
            meta = dict(source=str(source.resolve()), dataset="BONES_SEED_Uniform",
                        frames=len(feat), source_fps=fps, stride=stride,
                        sampled_fps=min(fps, target_fps), target_fps=target_fps,
                        feature_version=FEATURE_VERSION,
                        source_mtime_ns=source.stat().st_mtime_ns,
                        rig_mtime_ns=base_rig.stat().st_mtime_ns,
                        source_frames=source_frames.tolist(), actor_height_m=rig_height,
                        normalization="shared_soma_uniform_rig_height",
                        original_actor_height_cm=original_height_cm,
                        move_name=row["move_name"], is_mirror=row["is_mirror"].strip().lower() == "true",
                        category=row.get("category", ""),
                        short_description=row.get("content_short_description", ""),
                        floor_z_m=floor, yaw_valid_fraction=yaw_valid)
            write_feature(output, feat, meta)
            processed += 1
        except Exception as exc:
            failed.append(dict(source=str(source), error=str(exc)))
        if i % 100 == 0:
            print(f"{i} BONES-SEED clips; processed={processed}, skipped={skipped}, failed={len(failed)}", flush=True)
    failure_log = output_dir / "failures.json"
    if failed:
        output_dir.mkdir(parents=True, exist_ok=True)
        failure_log.write_text(json.dumps(failed, indent=2))
    elif failure_log.exists():
        failure_log.unlink()
    if output_dir.exists():
        stale = [str(path.relative_to(output_dir)) for path in output_dir.rglob("*_poses.npz")
                 if path not in seen]
        if stale:
            raise ValueError(f"BONES-SEED outputs outside the current selection; remove or archive: {stale[:20]}")
    if failed:
        raise SystemExit(1)
    print(f"Done; processed={processed}, skipped={skipped}, rig_height_m={rig_height:.6f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="BONES-SEED dataset root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-fps", type=float, default=60)
    parser.add_argument("--include-mirrors", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    process_collection(args.input, args.output, args.target_fps,
                       args.include_mirrors, args.force)


if __name__ == "__main__":
    main()
