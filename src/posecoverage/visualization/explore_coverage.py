"""Explore uncovered reference pose intervals under the k=4 support test."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from plotly.colors import sample_colorscale
from dash import Dash, Input, Output, State, ctx, dcc, html
from flask import Response, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "knn_coverage"))
from knn_coverage import (input_signature, load_clip, projected_pose,
                          reference_signature)  # noqa: E402
from reference_radii import load_radii  # noqa: E402


CARD = "#ffffff"
TEXT = "#1f2933"
MUTED = "#63717b"
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def interval_bounds(rows: list[dict], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_starts = np.asarray([row["start"] for row in rows])
    row_ends = row_starts + np.asarray([row["frames"] for row in rows])
    boundary = np.empty_like(mask)
    boundary[0] = True
    np.logical_not(mask[:-1], out=boundary[1:])
    boundary[row_starts] = True
    np.logical_and(boundary, mask, out=boundary)
    starts = np.flatnonzero(boundary)
    boundary[-1] = True
    np.logical_not(mask[1:], out=boundary[:-1])
    boundary[row_ends - 1] = True
    np.logical_and(boundary, mask, out=boundary)
    return starts, np.flatnonzero(boundary) + 1, row_starts


def uncovered_intervals(rows: list[dict], distances: np.ndarray, radii: np.ndarray,
                        covered: np.ndarray) -> list[dict]:
    """Group uncovered runs and rank them by peak excess distance."""
    starts, ends, row_starts = interval_bounds(rows, ~covered)
    if not len(starts):
        return []
    excess = np.asarray(distances - radii, np.float32)
    peak_values = np.maximum.reduceat(excess, starts)
    chosen = np.lexsort((starts, -peak_values))
    clip_indices = np.searchsorted(row_starts, starts, side="right") - 1
    candidates = []
    for interval in chosen:
        start, end = int(starts[interval]), int(ends[interval])
        peak = start + int(np.argmax(excess[start:end]))
        clip_index = int(clip_indices[interval])
        row_start = int(row_starts[clip_index])
        candidates.append(dict(clip_index=clip_index, frame=peak - row_start,
                               start=start - row_start, end=end - row_start,
                               distance=float(distances[peak]), radius=float(radii[peak]),
                               excess=float(excess[peak]), covered=False))
    return candidates


def covered_intervals(rows: list[dict], covered: np.ndarray,
                      distances: np.ndarray, radii: np.ndarray) -> list[dict]:
    """Represent each covered run by its middle pose in the same PCA map."""
    starts, ends, row_starts = interval_bounds(rows, covered)
    clip_indices = np.searchsorted(row_starts, starts, side="right") - 1
    candidates = []
    for start, end, clip_index in zip(starts, ends, clip_indices):
        frame = int((start + end - 1) // 2)
        clip_index = int(clip_index)
        row_start = int(row_starts[clip_index])
        candidates.append(dict(clip_index=clip_index, frame=frame - row_start,
                               start=int(start - row_start), end=int(end - row_start),
                               distance=float(distances[frame]), radius=float(radii[frame]),
                               excess=float(distances[frame] - radii[frame]), covered=True))
    return candidates


def load_project(reference: Path, coverage: Path, ours: Path) -> dict:
    summary = json.loads((coverage / "summary.json").read_text())
    manifest = json.loads((reference / "manifest.json").read_text())
    if manifest["frames"] != summary["reference_frames"]:
        raise ValueError("Reference index and coverage results differ; rerun compare")
    if "reference_coverage_k4" not in summary:
        raise ValueError("Per-pose coverage is missing; rerun compare")
    if summary["reference_signature"] != reference_signature(reference):
        raise ValueError("Reference index changed since comparison; rerun compare")
    excluded = set(summary["excluded_ours"])
    current_files = {str(p.resolve()) for p in ours.rglob("*.npz")
                     if p.name not in excluded}
    ours_rows = json.loads((coverage / "ours_manifest.json").read_text())["rows"]
    if ({row["feature_file"] for row in ours_rows} != current_files
            or any(row["signature"] != input_signature(Path(row["feature_file"]))
                   for row in ours_rows)):
        raise ValueError("Compared BVH features changed; rerun compare or update")
    if sum(row["frames"] for row in ours_rows) != summary["ours_frames"]:
        raise ValueError("BVH features and coverage results differ; rerun compare")
    with np.load(coverage / "distances.npz") as distances:
        nearest = distances["reference_nearest_ours"]
        frame_distances = distances["reference_to_ours"]
        covered = distances["reference_covered_k4"]
    if (len(nearest) != manifest["frames"] or len(frame_distances) != manifest["frames"]):
        raise ValueError("Per-frame distance arrays and reference index differ")
    if len(covered) != manifest["frames"] or covered.dtype != np.bool_:
        raise ValueError("Per-frame coverage and reference index differ")
    radii = load_radii(reference, manifest["frames"])
    radii_sha256 = json.loads((reference / "reference_radii.json").read_text())["array_sha256"]
    if summary.get("reference_radii_sha256") != radii_sha256:
        raise ValueError("Reference radii changed since comparison; rerun compare")
    uncovered_candidates = uncovered_intervals(
        manifest["rows"], frame_distances, radii, covered)
    covered_candidates = covered_intervals(manifest["rows"], covered, frame_distances, radii)
    return dict(reference_rows=manifest["rows"],
                candidates=uncovered_candidates + covered_candidates,
                uncovered_count=len(uncovered_candidates), covered_count=len(covered_candidates),
                ours_rows=ours_rows, nearest=nearest, coverage=coverage,
                reference_dir=reference, reference_signature=summary["reference_signature"],
                shards=manifest["index"]["shards"])


def pose_map(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Cache the PCA display by its actual pose inputs, not summary file time."""
    cache = data["coverage"] / "pose_map.npz"
    frame_ids = np.asarray(
        [data["reference_rows"][item["clip_index"]]["start"] + item["frame"]
         for item in data["candidates"]], np.int64)
    digest = hashlib.sha256()
    digest.update(frame_ids.tobytes())
    digest.update(json.dumps(data["reference_signature"], sort_keys=True).encode())
    key = digest.hexdigest()
    if cache.exists():
        with np.load(cache) as saved:
            version = int(saved["map_version"])
            valid = (version == 13 and str(saved["cache_key"]) == key)
            if valid:
                return saved["reference_xyz"], saved["pose_bounds"]
    anchors = np.empty((len(frame_ids), 66), np.float32)
    for shard in data["shards"]:
        start, end = shard["start"], shard["start"] + shard["frames"]
        positions = np.flatnonzero((frame_ids >= start) & (frame_ids < end))
        if not len(positions):
            continue
        index = faiss.read_index(str(data["reference_dir"] / shard["file"]))
        if index.ntotal != shard["frames"]:
            raise ValueError(f"Reference shard changed: {shard['file']}")
        local_ids = np.ascontiguousarray(frame_ids[positions] - start)
        anchors[positions] = index.reconstruct_batch(local_ids)
    poses = anchors.reshape(-1, 22, 3)
    xy_extent = max(.72, float(np.abs(poses[:, :, :2]).max()) + .08)
    z_low = min(-.12, float(poses[:, :, 2].min()) - .08)
    z_high = max(1.6, float(poses[:, :, 2].max()) + .08)
    pose_bounds = np.asarray((xy_extent, z_low, z_high), np.float32)
    center = anchors.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd((anchors - center).astype(np.float64), full_matrices=False)
    reference_xyz = ((anchors - center) @ vh[:3].T).astype(np.float32)
    np.savez_compressed(cache, map_version=13, cache_key=key,
                        reference_xyz=reference_xyz, pose_bounds=pose_bounds)
    return reference_xyz, pose_bounds


def create_app(data: dict) -> Dash:
    reference_xyz, pose_bounds = pose_map(data)
    lower = reference_xyz.min(axis=0)
    upper = reference_xyz.max(axis=0)
    spans = np.maximum(upper - lower, 1e-3)
    padding = spans * .06
    axis_ranges = np.stack((lower - padding, upper + padding), axis=1)
    candidates = data["candidates"]
    reference_rows = data["reference_rows"]
    uncovered_scores = np.asarray(
        [item["excess"] for item in candidates[:data["uncovered_count"]]])
    hover_labels = [f"#{i + 1} · {Path(reference_rows[item['clip_index']]['source']).stem} "
                    f"· excess {item['excess']:.3f}"
                    for i, item in enumerate(candidates)]
    score_min, score_max = ((float(uncovered_scores.min()), float(uncovered_scores.max()))
                            if len(uncovered_scores) else (0.0, 1.0))
    score_colors = "Viridis"
    if score_max > score_min:
        fractions = np.clip((uncovered_scores - score_min) / (score_max - score_min), 0, 1)
    else:
        fractions = np.full(len(uncovered_scores), .5)
    uncovered_colors = sample_colorscale(score_colors, fractions.tolist())
    candidate_colors = uncovered_colors + ["rgb(139, 149, 156)"] * data["covered_count"]

    def needs_title_outline(color: str) -> bool:
        rgb = [int(part) / 255 for part in color[4:-1].split(",")]
        linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
                  for value in rgb]
        luminance = sum(value * weight for value, weight in
                        zip(linear, (.2126, .7152, .0722)))
        return 1.05 / (luminance + .05) < 3

    @lru_cache(maxsize=2)
    def clip_features(feature_file: str) -> np.ndarray:
        raw, _ = load_clip(Path(feature_file))
        return raw

    @lru_cache(maxsize=128)
    def selected_pose(feature_file: str, frame: int) -> np.ndarray:
        return projected_pose(clip_features(feature_file)[frame:frame + 1]).reshape(22, 3)

    starts = np.asarray([r["start"] for r in data["ours_rows"]])

    def dataset_group(dataset: str) -> str:
        if dataset.startswith("AMASS_"):
            return "AMASS"
        if dataset.startswith("BONES_SEED_"):
            return "BONES-SEED"
        return dataset

    reference_groups = [dataset_group(row["dataset"]) for row in reference_rows]
    source_names = [row["source"].casefold() for row in reference_rows]
    groups = sorted(set(reference_groups))

    def dataset_label(dataset: str) -> str:
        if dataset.startswith("AMASS_"):
            return "AMASS · " + dataset.removeprefix("AMASS_")
        if dataset == "BONES_SEED_Uniform":
            return "BONES-SEED · Uniform"
        return dataset

    @lru_cache(maxsize=1)
    def visible(search: str | None, dataset: str | None) -> tuple[int, ...]:
        query = (search or "").strip().casefold()
        return tuple(i for i, item in enumerate(candidates)
                if (not dataset or dataset == "all"
                    or reference_groups[item["clip_index"]] == dataset)
                and (not query or query in source_names[item["clip_index"]]))

    interval_lengths = np.asarray(
        [item["end"] - item["start"] for item in candidates], np.int32)

    def count_text(ids):
        uncovered = sum(i < data["uncovered_count"] for i in ids)
        covered = len(ids) - uncovered
        visible_lengths = interval_lengths[list(ids)]
        uncovered_frames = int(visible_lengths[:uncovered].sum())
        covered_frames = int(visible_lengths[uncovered:].sum())
        return (f"{uncovered:,} / {data['uncovered_count']:,} uncovered intervals "
                f"· {covered:,} covered intervals "
                f"· {uncovered_frames:,} uncovered frames "
                f"· {covered_frames:,} covered frames "
                f"· {len(data['ours_rows']):,} BVH clips")

    initial_count = count_text(visible("", "all"))

    shell = {"backgroundColor": CARD, "color": TEXT, "fontFamily": "Arial, sans-serif",
             "height": "100vh", "padding": "16px", "boxSizing": "border-box",
             "overflow": "hidden", "display": "flex", "flexDirection": "column"}
    control = {"backgroundColor": CARD, "color": TEXT, "border": "1px solid #cbd5dc",
               "borderRadius": "8px", "padding": "9px 12px", "fontSize": "14px"}
    button = {**control, "cursor": "pointer"}
    panel = {"backgroundColor": CARD, "border": "1px solid #dde5ea",
             "borderRadius": "14px", "padding": "18px", "minHeight": 0, "minWidth": 0}

    app = Dash(__name__, title="Explore pose coverage",
               assets_folder=str(Path(__file__).resolve().parent / "assets"),
               assets_ignore=r"^camera_controls\.mjs$",
               assets_path_ignore=[r"^vendor$"])

    @app.server.after_request
    def compress_json(response):
        if (response.mimetype == "application/json"
                and "gzip" in request.headers.get("Accept-Encoding", "")
                and not response.headers.get("Content-Encoding")):
            payload = response.get_data()
            if len(payload) > 65536:
                response.set_data(gzip.compress(payload, compresslevel=4, mtime=0))
                response.headers["Content-Encoding"] = "gzip"
                response.headers.add("Vary", "Accept-Encoding")
        return response
    def rgb(color):
        return [int(component) for component in color[4:-1].split(",")]

    point_colors = np.asarray([rgb(color) for color in candidate_colors], dtype=np.uint8)
    positions = np.ascontiguousarray(reference_xyz, dtype="<f4")
    center = axis_ranges.mean(axis=1)
    map_payload = json.dumps({
        "positions": base64.b64encode(positions.tobytes()).decode("ascii"),
        "colors": base64.b64encode(point_colors.tobytes()).decode("ascii"),
        "labels": hover_labels,
        "uncoveredCount": data["uncovered_count"],
        "referenceCount": len(candidates),
        "center": center.tolist(),
        "span": float(np.max(axis_ranges[:, 1] - axis_ranges[:, 0])),
        "scoreMin": score_min,
        "scoreMax": score_max,
    }, separators=(",", ":")).encode("utf-8")

    @app.server.get("/_pose_map_data")
    def map_data():
        return Response(map_payload, mimetype="application/json")

    @app.server.get("/_pose_skeleton_data")
    def skeleton_data():
        selected = int(request.args["id"])
        if selected < 0 or selected >= len(candidates):
            return Response("Unknown pose", status=404)
        item = candidates[selected]
        ref = reference_rows[item["clip_index"]]
        anchor = item["frame"]
        target = int(data["nearest"][ref["start"] + anchor])
        ours_id = int(np.searchsorted(starts, target, side="right") - 1)
        ours_row = data["ours_rows"][ours_id]
        payload = {
            "reference": selected_pose(ref["feature_file"], anchor).tolist(),
            "nearest": selected_pose(ours_row["feature_file"],
                                     target - ours_row["start"]).tolist(),
            "bounds": pose_bounds.tolist(),
            "parents": PARENTS,
        }
        return Response(json.dumps(payload, separators=(",", ":")),
                        mimetype="application/json")

    app.layout = html.Div(style=shell, children=[
        html.H1("Explore pose coverage", style={"margin": "0 0 12px", "fontSize": "30px",
                                               "flexShrink": 0}),
        html.Div(style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
                        "marginBottom": "12px", "flexShrink": 0}, children=[
            dcc.Input(id="search", type="text", placeholder="Search clip names", debounce=True,
                      style={**control, "minWidth": "260px"}),
            dcc.Dropdown(id="dataset", value="all", clearable=False,
                         options=[{"label": "All reference datasets", "value": "all"}] +
                                 [{"label": group, "value": group} for group in groups],
                         style={"width": "190px", "color": TEXT}),
            html.Button("Clear filters", id="clear", style=button),
            html.Button("Reset view", id="reset", style=button),
        ]),
        html.Div(style={"display": "grid", "gridTemplateColumns": "minmax(0, 2.2fr) minmax(360px, 1fr)",
                        "gap": "14px", "flex": "1 1 auto", "minHeight": 0,
                        "overflow": "hidden"}, children=[
            html.Div(style={**panel, "display": "flex", "flexDirection": "column"}, children=[
                html.Div(id="count", children=initial_count,
                         style={"color": MUTED, "fontSize": "14px", "marginBottom": "4px"}),
                html.Div(id="map", className="map-shell", children=[
                    html.Div(id="map-viewport", className="map-viewport"),
                    html.Div(className="map-legend", children=[
                        html.Button([html.Span(className="legend-dot uncovered"),
                                     "Uncovered intervals"], id="layer-uncovered",
                                    className="legend-button", **{"aria-pressed": "true"}),
                        html.Button([html.Span(className="legend-dot covered"),
                                     "Covered intervals"], id="layer-covered",
                                    className="legend-button", **{"aria-pressed": "true"}),
                    ]),
                    html.Button(html.Img(src="/assets/camera.svg", alt=""),
                                id="map-download", title="Download plot as PNG",
                                className="map-download"),
                    html.Div(className="map-scale", children=[
                        html.Div("Excess distance", className="map-scale-title"),
                        html.Div(className="map-scale-body", children=[
                            html.Div(className="map-scale-gradient"),
                            html.Div(id="map-scale-ticks", className="map-scale-ticks"),
                        ]),
                    ]),
                    html.Div(id="map-hover", className="map-hover"),
                    html.Div(id="map-selected", className="map-selected"),
                ]),
                html.Div("Left drag to rotate · Right drag to move view · Scroll or middle drag to zoom · Select a point to inspect its pose interval",
                         style={"color": MUTED, "fontSize": "13px", "flexShrink": 0}),
            ]),
            html.Div(style={**panel, "overflowY": "auto"}, children=[
                html.Div(id="details", style={"lineHeight": "1.65", "overflowWrap": "anywhere"}),
                html.Div(id="pose-preview", className="pose-viewport",
                         style={"height": "480px", "width": "100%", "marginTop": "8px"}),
                html.Div(style={"display": "flex", "justifyContent": "center",
                                "alignItems": "center", "gap": "28px", "marginTop": "12px"}, children=[
                    html.Button("Previous", id="previous", style=button),
                    html.Div(id="position", style={"color": MUTED, "minWidth": "78px",
                                                   "textAlign": "center"}),
                    html.Button("Next", id="next", style=button),
                ]),
                html.Div(id="match", style={"marginTop": "18px", "lineHeight": "1.6"}),
                dcc.Checklist(id="nearest-overlay", options=[{"label": " Overlay nearest BVH (orange)",
                                                               "value": "show"}], value=[],
                              style={"fontSize": "14px", "marginTop": "8px"}),
            ]),
        ]),
        dcc.Store(id="selected", data=0 if candidates else None),
        dcc.Store(id="map-filter"),
        dcc.Store(id="map-filter-sync"),
        dcc.Store(id="map-selected-sync"),
        dcc.Store(id="map-reset-sync"),
        dcc.Store(id="pose-sync"),
    ])

    @app.callback(Output("search", "value"), Output("dataset", "value"),
                  Input("clear", "n_clicks"), prevent_initial_call=True)
    def clear_filters(_):
        return "", "all"

    @app.callback(Output("selected", "data"),
                  Input("previous", "n_clicks"), Input("next", "n_clicks"),
                  Input("search", "value"), Input("dataset", "value"),
                  State("selected", "data"))
    def select(_previous, _next, search, dataset, current):
        ids = visible(search, dataset)
        if not ids:
            return None
        if current not in ids:
            return ids[0]
        if ctx.triggered_id == "previous":
            return ids[(ids.index(current) - 1) % len(ids)]
        if ctx.triggered_id == "next":
            return ids[(ids.index(current) + 1) % len(ids)]
        return current

    @app.callback(Output("map-filter", "data"), Output("count", "children"),
                  Input("search", "value"), Input("dataset", "value"),
                  prevent_initial_call=True)
    def filter_map(search, dataset):
        ids = visible(search, dataset)
        return (None if not search and dataset == "all" else list(ids),
                count_text(ids))

    app.clientside_callback(
        """function(ids) {
            window.poseMapPendingFilter = ids;
            if (window.PoseMap) window.PoseMap.setFilter(ids);
            return null;
        }""",
        Output("map-filter-sync", "data"), Input("map-filter", "data"))
    app.clientside_callback(
        """function(id) {
            window.poseMapPendingSelected = id;
            if (window.PoseMap) window.PoseMap.setSelected(id);
            return null;
        }""",
        Output("map-selected-sync", "data"), Input("selected", "data"))
    app.clientside_callback(
        """function(clicks) {
            if (window.PoseMap) window.PoseMap.reset();
            if (window.PoseSkeleton) window.PoseSkeleton.reset();
            return clicks;
        }""",
        Output("map-reset-sync", "data"), Input("reset", "n_clicks"),
        prevent_initial_call=True)

    app.clientside_callback(
        """function(id, overlay) {
            const show = (overlay || []).includes('show');
            window.poseSkeletonPending = {id, show};
            if (window.PoseSkeleton) window.PoseSkeleton.setPose(id, show).catch(console.error);
            return null;
        }""",
        Output("pose-sync", "data"), Input("selected", "data"),
        Input("nearest-overlay", "value"))

    @app.callback(Output("details", "children"),
                  Output("match", "children"), Output("position", "children"),
                  Input("selected", "data"),
                  Input("search", "value"), Input("dataset", "value"))
    def show_details(selected, search, dataset):
        if selected is None:
            return "No matching poses.", "", "0 / 0"
        visible_ids = visible(search, dataset)
        position = (f"{visible_ids.index(selected) + 1:,} / {len(visible_ids):,}"
                    if selected in visible_ids else "")
        item = candidates[int(selected)]
        ref = reference_rows[item["clip_index"]]
        anchor = item["frame"]
        target = int(data["nearest"][ref["start"] + anchor])
        ours_id = int(np.searchsorted(starts, target, side="right") - 1)
        ours_row = data["ours_rows"][ours_id]
        color = candidate_colors[int(selected)]
        title = Path(ref["source"]).stem
        title_class = "score-title score-title-light" if needs_title_outline(color) else "score-title"
        details = [
            html.H2(title, className=title_class,
                    style={"color": color, "marginBottom": "8px"}),
            html.Div(f"{dataset_label(ref['dataset'])} · frames {item['start']}–{item['end'] - 1} "
                     f"· peak frame {anchor}"),
        ]
        status = "Covered" if item["covered"] else "Uncovered"
        comparison = "≤" if item["covered"] else ">"
        distance_text = (f"{status} · BVH distance {item['distance']:.4f} "
                         f"{comparison} k=4 radius {item['radius']:.4f}")
        if not item["covered"]:
            distance_text += f" · excess {item['excess']:.4f}"
        details.append(html.Div(distance_text))
        match = [
            html.H3("Nearest BVH pose", style={"marginBottom": "8px"}),
            html.Ul([html.Li(f"{Path(ours_row['source']).name} · frame {target - ours_row['start']}")],
                    style={"paddingLeft": "20px"}),
        ]
        return details, match, position

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("processed/reference_index"))
    parser.add_argument("--coverage", type=Path, default=Path("processed/coverage"))
    parser.add_argument("--ours", type=Path, default=Path("datasets/BVH_preproc"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    app = create_app(load_project(args.reference, args.coverage, args.ours))
    print(f"Open http://localhost:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
