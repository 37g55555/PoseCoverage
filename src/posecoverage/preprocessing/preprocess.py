"""Make comparable framewise AMASS and BVH pose features.

Features are 21 pelvis-relative joints (yaw aligned, divided by normalization
height), followed by pelvis height above the estimated floor / that height.
World x/y trajectory is deliberately excluded. Ground height is estimated per
clip; inspect it for clips on stairs, platforms, or with no ground contact.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)
BVH_NAMES = (
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg",
    "Spine2", "LeftFoot", "RightFoot", "Spine3", "LeftToeBase", "RightToeBase",
    "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)
FEATURE_VERSION = 1


def uniform_source_frames(total_frames: int, source_fps: float, target_fps: float) -> np.ndarray:
    """Select source frames nearest a uniform target-time grid, without upsampling."""
    if total_frames <= 0 or not np.isfinite(source_fps) or not np.isfinite(target_fps) or source_fps <= 0 or target_fps <= 0:
        raise ValueError("Frame count and frame rates must be positive and finite")
    sampled_fps = min(source_fps, target_fps)
    frames = np.rint(np.arange(math.ceil(total_frames * sampled_fps / source_fps))
                    * source_fps / sampled_fps).astype(np.int64)
    return np.unique(frames[frames < total_frames])


def bvh_source_fps(frame_time_text: str) -> float:
    """Recover an integer nominal fps when the rounded BVH frame time permits it."""
    dt = float(frame_time_text)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Invalid BVH frame time: {frame_time_text}")
    raw_fps = 1 / dt
    nominal = round(raw_fps)
    if nominal > 0 and "." in frame_time_text and "e" not in frame_time_text.lower():
        decimals = len(frame_time_text.split(".", 1)[1])
        rounding_error = 0.5 * 10 ** -decimals
        if abs(1 / nominal - dt) <= rounding_error:
            return float(nominal)
    return raw_fps


def existing_feature_matches(out: Path, source: Path, target_fps: float,
                             models_dir: Path, dataset: str) -> bool:
    try:
        with np.load(out, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
        gender = meta["gender"]
        return (meta.get("feature_version") == FEATURE_VERSION
                and meta.get("dataset") == dataset
                and float(meta["target_fps"]) == target_fps
                and Path(meta["source"]).resolve() == source.resolve()
                and meta.get("source_mtime_ns") == source.stat().st_mtime_ns
                and meta.get("model_mtime_ns") == (models_dir / gender / "model.npz").stat().st_mtime_ns)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def amass_dataset(input_dir: Path, source: Path) -> str:
    if input_dir.name.lower() == "amass":
        relative = source.relative_to(input_dir)
        if len(relative.parts) < 2:
            raise ValueError(f"Expected a dataset folder below {input_dir}: {source}")
        return f"AMASS_{relative.parts[0]}"
    return f"AMASS_{input_dir.name}"


def features(world: np.ndarray, height: float):
    """world: T x 22 x 3, metres, Z up."""
    if height <= 0 or not np.isfinite(height):
        raise ValueError(f"Invalid actor height: {height}")
    # A hand or knee may support the body in handstands/crawling. Restricting
    # the floor candidates to feet puts those clips at the wrong height.
    min_body = world[:, :, 2].min(axis=1)
    floor = float(np.quantile(min_body, 0.01))
    rel = (world - world[:, :1]) / height
    across = rel[:, 2, :2] - rel[:, 1, :2] + rel[:, 17, :2] - rel[:, 16, :2]
    norm = np.linalg.norm(across, axis=1)
    angle = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
    good = norm > 0.02
    if not np.any(good):
        raise ValueError("Cannot determine body yaw from hips and shoulders")
    angle = np.interp(np.arange(len(angle)), np.flatnonzero(good), angle[good])
    c, s = np.cos(angle), np.sin(angle)
    x, y = rel[:, :, 0].copy(), rel[:, :, 1].copy()
    rel[:, :, 0] = c[:, None] * x + s[:, None] * y
    rel[:, :, 1] = -s[:, None] * x + c[:, None] * y
    root_height = (world[:, 0, 2] - floor) / height
    feat = np.concatenate((rel[:, 1:].reshape(len(world), 63), root_height[:, None]), axis=1)
    if not np.isfinite(feat).all():
        raise ValueError("Nonfinite feature values")
    return feat.astype(np.float32), floor, float(good.mean())


def load_model(path: Path):
    with np.load(path, allow_pickle=True) as m:
        return {k: m[k].astype(np.float64) for k in ("v_template", "shapedirs", "J_regressor", "kintree_table")}


def amass_world(path: Path, models: dict, target_fps: float):
    with np.load(path, allow_pickle=True) as a:
        fps = float(a["mocap_framerate"])
        sampled_fps = min(fps, target_fps)
        all_poses = a["poses"]
        source_frames = uniform_source_frames(len(all_poses), fps, target_fps)
        poses = all_poses[source_frames, :66]
        trans = a["trans"][source_frames]
        betas = a["betas"]
        gender = str(a["gender"]).lower()
    if gender not in models:
        raise ValueError(f"Unsupported AMASS gender {gender!r}: {path}")
    model = models[gender]
    shaped = model["v_template"] + np.einsum("vci,i->vc", model["shapedirs"][:, :, :len(betas)], betas)
    height = float(shaped[:, 1].max() - shaped[:, 1].min())
    joints = model["J_regressor"][:22] @ shaped
    parents = model["kintree_table"][0, :22].astype(int)
    local_r = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(len(poses), 22, 3, 3)
    pos = np.empty((len(poses), 22, 3), dtype=np.float64)
    world_r = np.empty((len(poses), 22, 3, 3), dtype=np.float64)
    pos[:, 0] = joints[0] + trans
    world_r[:, 0] = local_r[:, 0]
    for j in range(1, 22):
        p = parents[j]
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", world_r[:, p], joints[j] - joints[p])
        world_r[:, j] = world_r[:, p] @ local_r[:, j]
    steps = np.diff(source_frames)
    stride = int(steps[0]) if len(steps) and np.all(steps == steps[0]) else None
    return pos, height, fps, sampled_fps, stride, gender


def read_bvh(path: Path, selected_frames: np.ndarray):
    nodes, stack, pending, n_channels = [], [], None, 0
    frames, dt, motion_i = None, None, 0
    motion, source_frames = [], []
    selection_i = 0
    in_motion = False
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not in_motion:
                if line == "MOTION":
                    in_motion = True
                    continue
                match = re.match(r"^(ROOT|JOINT)\s+(\S+)$", line)
                if match or line == "End Site":
                    name = match.group(2) if match else nodes[stack[-1]]["name"] + "_End"
                    pending = len(nodes)
                    nodes.append(dict(name=name, parent=stack[-1] if stack else -1,
                                      offset=np.zeros(3), channels=[], indices=[]))
                elif line == "{":
                    stack.append(pending)
                    pending = None
                elif line == "}":
                    stack.pop()
                elif line.startswith("OFFSET "):
                    nodes[stack[-1]]["offset"] = np.fromstring(line[7:], sep=" ")
                elif line.startswith("CHANNELS "):
                    parts = line.split()
                    count = int(parts[1])
                    nodes[stack[-1]]["channels"] = parts[2:]
                    nodes[stack[-1]]["indices"] = list(range(n_channels, n_channels + count))
                    n_channels += count
            elif line.startswith("Frames:"):
                frames = int(line.split(":", 1)[1])
            elif line.startswith("Frame Time:"):
                dt = float(line.split(":", 1)[1])
            else:
                if selection_i < len(selected_frames) and motion_i == selected_frames[selection_i]:
                    values = np.fromstring(line, sep=" ")
                    if len(values) != n_channels:
                        raise ValueError(f"BVH frame {motion_i}: expected {n_channels} channels, got {len(values)}")
                    motion.append(values)
                    source_frames.append(motion_i)
                    selection_i += 1
                motion_i += 1
    if frames != motion_i or dt is None:
        raise ValueError(f"Invalid BVH frame count: {frames} vs {motion_i}")
    if selection_i != len(selected_frames):
        raise ValueError("BVH source frame selection did not match motion data")
    return nodes, np.asarray(motion), np.asarray(source_frames)


def bvh_header(path: Path, target_fps: float):
    """Read timing without loading motion frames."""
    total_frames, frame_time_text = None, None
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Frames:"):
                total_frames = int(line.split(":", 1)[1])
            elif line.startswith("Frame Time:"):
                frame_time_text = line.split(":", 1)[1].strip()
            if total_frames is not None and frame_time_text is not None:
                break
    if total_frames is None or frame_time_text is None:
        raise ValueError(f"Invalid BVH motion header: {path}")
    source_fps = bvh_source_fps(frame_time_text)
    source_frames = uniform_source_frames(total_frames, source_fps, target_fps)
    return source_fps, source_frames


def bvh_fk(nodes: list[dict], values: np.ndarray, chosen: list[int],
           replace_child_position: bool = False) -> np.ndarray:
    """Evaluate selected joints and their ancestors in BVH coordinates."""
    needed = set(chosen)
    for j in chosen:
        p = nodes[j]["parent"]
        while p >= 0:
            needed.add(p)
            p = nodes[p]["parent"]
    rot, pos = {}, {}
    for j in sorted(needed):
        n = nodes[j]
        vals = values[:, n["indices"]]
        rotation_channels = [c for c in n["channels"] if c.endswith("rotation")]
        if rotation_channels:
            inds = [n["channels"].index(c) for c in rotation_channels]
            order = "".join(c[0].upper() for c in rotation_channels)
            local_r = Rotation.from_euler(order, vals[:, inds], degrees=True).as_matrix()
        else:
            local_r = np.broadcast_to(np.eye(3), (len(vals), 3, 3))
        translation = np.zeros((len(vals), 3))
        has_position = False
        for axis in "XYZ":
            channel = axis + "position"
            if channel in n["channels"]:
                has_position = True
                translation[:, "XYZ".index(axis)] = vals[:, n["channels"].index(channel)]
        p = n["parent"]
        if p < 0:
            pos[j] = translation + n["offset"]
            rot[j] = local_r
        else:
            local_t = translation if replace_child_position and has_position else n["offset"]
            pos[j] = pos[p] + np.einsum("tij,tj->ti", rot[p],
                                       np.broadcast_to(local_t, (len(vals), 3)))
            rot[j] = rot[p] @ local_r
    return np.stack([pos[j] for j in chosen], axis=1)


def bvh_world(path: Path, height: float, target_fps: float):
    source_fps, source_frames = bvh_header(path, target_fps)
    nodes, values, source_frames = read_bvh(path, source_frames)
    steps = np.diff(source_frames)
    stride = int(steps[0]) if len(steps) and np.all(steps == steps[0]) else None
    names = [n["name"] for n in nodes]
    chosen = [names.index(n) for n in BVH_NAMES]
    rest = np.zeros((len(nodes), 3))
    for j, n in enumerate(nodes):
        rest[j] = n["offset"] + (rest[n["parent"]] if n["parent"] >= 0 else 0)
    rest_height = float(np.ptp(rest[:, 2]))
    if rest_height <= 0:
        raise ValueError("Invalid BVH rest height")
    world = bvh_fk(nodes, values, chosen)
    # This Vicon export is Y-up in world coordinates: (x,y,z) -> (x,-z,y).
    world = world[:, :, [0, 2, 1]].copy()
    world[:, :, 1] *= -1
    world *= height / rest_height
    return world, source_fps, stride, source_frames, rest_height


def write_feature(out: Path, feat: np.ndarray, meta: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, feature=feat, names=np.asarray(NAMES), metadata=json.dumps(meta))
    tmp.replace(out)


def process_bvh(source: Path, output: Path, height_m: float, target_fps: float) -> None:
    world, fps, stride, source_frames, rest_height = bvh_world(source, height_m, target_fps)
    feat, floor, yaw_valid = features(world, height_m)
    meta = dict(source=str(source.resolve()), dataset="ours_BVH", frames=len(feat),
                source_fps=fps, stride=stride, sampled_fps=min(fps, target_fps),
                target_fps=target_fps, feature_version=FEATURE_VERSION,
                source_mtime_ns=source.stat().st_mtime_ns,
                source_frames=source_frames.tolist(), actor_height_m=height_m,
                bvh_rest_height_units=rest_height, floor_z_m=floor,
                yaw_valid_fraction=yaw_valid)
    write_feature(output, feat, meta)


def existing_bvh_matches(output: Path, source: Path, height_m: float,
                         target_fps: float) -> bool:
    try:
        with np.load(output, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
        return (meta.get("feature_version") == FEATURE_VERSION
                and Path(meta["source"]).resolve() == source.resolve()
                and meta.get("source_mtime_ns") == source.stat().st_mtime_ns
                and float(meta["actor_height_m"]) == height_m
                and float(meta["target_fps"]) == target_fps)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def read_bvh_heights(csv_path: Path, root: Path) -> dict[Path, float]:
    """Expand one measured height per session or per BVH file."""
    heights = {}
    root = root.resolve()
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"path", "height_m"}.issubset(reader.fieldnames):
            raise ValueError("Height CSV needs path,height_m columns")
        for row in reader:
            row_path = row["path"]
            relative = Path(row_path)
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                raise ValueError(f"Invalid relative BVH path: {row_path}")
            source = (root / relative).resolve()
            if source.is_dir():
                files = sorted(path.resolve() for path in source.iterdir()
                               if path.is_file() and path.suffix.lower() == ".bvh")
                if not files:
                    raise ValueError(f"No BVH files in session: {row_path}")
            elif relative.suffix.lower() == ".bvh" and source.is_file():
                files = [source]
            else:
                raise ValueError(f"BVH path does not exist: {row_path}")
            height = float(row["height_m"])
            if not np.isfinite(height) or height <= 0:
                raise ValueError(f"Invalid actor height: {row_path}")
            for path in files:
                if path in heights:
                    raise ValueError(f"Duplicate height for BVH: {path}")
                heights[path] = height
    return heights


def bvh_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise ValueError(f"BVH directory not found: {input_dir}")
    paths = sorted(path for path in input_dir.rglob("*")
                   if path.is_file() and path.suffix.lower() == ".bvh")
    if not paths:
        raise ValueError(f"No BVH files in {input_dir}")
    return paths


def process_bvh_collection(input_dir: Path, output_dir: Path, paths: list[Path],
                           heights: dict[Path, float], target_fps: float, force: bool) -> None:
    expected_outputs = {path.relative_to(input_dir).with_suffix(".npz") for path in paths}
    stale = [str(path.relative_to(output_dir)) for path in output_dir.rglob("*.npz")
             if path.relative_to(output_dir) not in expected_outputs] if output_dir.exists() else []
    if stale:
        raise ValueError(f"Preprocessed BVH has no current source; remove or archive these files: {stale}")
    failed, processed, skipped = [], 0, 0
    for i, path in enumerate(paths, 1):
        output = output_dir / path.relative_to(input_dir).with_suffix(".npz")
        height_m = heights[path.resolve()]
        if output.exists() and not force and existing_bvh_matches(
                output, path, height_m, target_fps):
            skipped += 1
            continue
        try:
            process_bvh(path, output, height_m, target_fps)
            processed += 1
        except Exception as exc:
            failed.append(dict(source=str(path), error=str(exc)))
        if i % 10 == 0 or i == len(paths):
            print(f"{i}/{len(paths)} BVH; processed={processed}, skipped={skipped}, failed={len(failed)}", flush=True)
    failure_log = output_dir / "failures.json"
    if failed:
        output_dir.mkdir(parents=True, exist_ok=True)
        failure_log.write_text(json.dumps(failed, indent=2))
        raise SystemExit(1)
    if failure_log.exists():
        failure_log.unlink()
    print(f"Done; processed={processed}, skipped={skipped}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("amass", help="Precompute all AMASS clips under a directory")
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--models", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--target-fps", type=float, default=60)
    a.add_argument("--force", action="store_true", help="Recompute existing feature files")
    b = sub.add_parser("bvh", help="Process one BVH session or all sessions")
    b.add_argument("--input", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    heights = b.add_mutually_exclusive_group(required=True)
    heights.add_argument("--height-m", type=float,
                         help="Measured actor height for one session folder")
    heights.add_argument("--heights-csv", type=Path,
                         help="CSV with relative path,height_m for all BVH sessions or files")
    b.add_argument("--target-fps", type=float, default=60)
    b.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.command == "amass":
        models = {g: load_model(args.models / g / "model.npz") for g in ("male", "female", "neutral")}
        paths = sorted(args.input.rglob("*_poses.npz"))
        if not paths:
            raise ValueError(f"No AMASS pose files in {args.input}")
        print(f"AMASS clips: {len(paths)}", flush=True)
        failed = []
        for i, path in enumerate(paths, 1):
            out = args.output / path.relative_to(args.input)
            dataset = amass_dataset(args.input, path)
            if out.exists() and not args.force and existing_feature_matches(
                    out, path, args.target_fps, args.models, dataset):
                continue
            try:
                world, height, fps, sampled_fps, stride, gender = amass_world(path, models, args.target_fps)
                feat, floor, yaw_valid = features(world, height)
                meta = dict(source=str(path.resolve()), dataset=dataset, frames=len(feat),
                            source_fps=fps, stride=stride, sampled_fps=sampled_fps,
                            target_fps=args.target_fps, feature_version=FEATURE_VERSION,
                            source_mtime_ns=path.stat().st_mtime_ns,
                            model_mtime_ns=(args.models / gender / "model.npz").stat().st_mtime_ns,
                            actor_height_m=height, floor_z_m=floor, gender=gender,
                            yaw_valid_fraction=yaw_valid)
                write_feature(out, feat, meta)
            except Exception as exc:
                failed.append(dict(source=str(path), error=str(exc)))
            if i % 100 == 0 or i == len(paths):
                print(f"{i}/{len(paths)} processed; failed={len(failed)}", flush=True)
        failure_log = args.output / "failures.json"
        if failed:
            args.output.mkdir(parents=True, exist_ok=True)
            failure_log.write_text(json.dumps(failed, indent=2))
        elif failure_log.exists():
            failure_log.unlink()
        print(f"Done; failures={len(failed)}", flush=True)
        if failed:
            raise SystemExit(1)
    else:
        paths = bvh_files(args.input)
        if args.height_m is not None:
            if any(path.parent != args.input for path in paths):
                raise ValueError("--height-m expects one session folder with BVH files directly inside it")
            if not np.isfinite(args.height_m) or args.height_m <= 0:
                raise ValueError(f"Invalid actor height: {args.height_m}")
            heights = {path.resolve(): args.height_m for path in paths}
        else:
            heights = read_bvh_heights(args.heights_csv, args.input)
            missing = [str(path.relative_to(args.input)) for path in paths
                       if path.resolve() not in heights]
            known = {path.resolve() for path in paths}
            unknown = [str(path) for path in heights if path not in known]
            if missing or unknown:
                raise ValueError(f"Height CSV mismatch; missing={missing}, unknown={unknown}")
        process_bvh_collection(args.input, args.output, paths, heights,
                               args.target_fps, args.force)


if __name__ == "__main__":
    main()
