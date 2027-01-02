"""
FeatherIQ Quantitative CV Benchmark Harness
Scores the CV pipeline against hand-verified ground-truth rally clips on:
  - Shot Detection Precision / Recall / F1 (optimal bipartite match within +/- tol_sec)
  - Timestamp MAE (ms) on matched shots
  - Side Accuracy (Near vs Far) & Exact Hitter Accuracy (P1-P4)
  - Shot-Type Accuracy (Serve/Clear/Lift/Drop/Drive/Smash/Net)
  - Rally Start/End Boundary Error (s)
  - Tracked Speed Coverage (tracked_drag_ode vs total predicted shots)
  - Far-Player Occlusion Drift % (far player foot/center inside near player bbox)

Supports two modes:
  1. Full GPU/CPU run (saves per-clip stage caches for instant local replay):
       python eval_benchmark.py --clips-dir ./eval_clips --save-cache-dir ./eval_caches
  2. Instant rescoring from saved caches (< 1s):
       python eval_benchmark.py --from-cache-dir ./eval_caches
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def _side_of(label: str, match_format: str) -> str:
    lbl = str(label or "").strip().upper()
    if match_format == "singles":
        return "near" if lbl == "P1" else "far"
    return "near" if lbl in ("P1", "P2") else "far"


def _point_in_box(pt: Tuple[float, float], box: Tuple[float, float, float, float]) -> bool:
    x, y = float(pt[0]), float(pt[1])
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return x1 <= x <= x2 and y1 <= y <= y2


def compute_occlusion_drift_pct(
    player_tracks: Optional[List[Dict[str, Dict]]],
    match_format: str,
) -> Optional[float]:
    """Measure % of tracked frames where any observed far-court player falls inside a near-court bbox."""
    if not player_tracks:
        return None
    checked = 0
    drifted = 0
    for fdata in player_tracks:
        if not isinstance(fdata, dict) or not fdata:
            continue
        near_boxes: List[Tuple[float, float, float, float]] = []
        far_items: List[Dict] = []
        for lbl, d in fdata.items():
            if not isinstance(d, dict):
                continue
            side = _side_of(lbl, match_format)
            bb = d.get("bbox")
            if side == "near" and isinstance(bb, (list, tuple)) and len(bb) == 4:
                near_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
            elif side == "far" and bool(d.get("observed", True)):
                far_items.append(d)
        if not near_boxes or not far_items:
            continue
        for fd in far_items:
            checked += 1
            foot = fd.get("foot_px")
            bb = fd.get("bbox")
            center = None
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                center = (0.5 * (float(bb[0]) + float(bb[2])), 0.5 * (float(bb[1]) + float(bb[3])))
            hit = False
            for nb in near_boxes:
                if (foot is not None and _point_in_box((foot[0], foot[1]), nb)) or (
                    center is not None and _point_in_box(center, nb)
                ):
                    hit = True
                    break
            if hit:
                drifted += 1
    if checked == 0:
        return 0.0
    return round(100.0 * drifted / float(checked), 2)


def score_clip_predictions(
    gt_clip: Dict,
    pred_shots: List[Dict],
    pred_summary: Dict,
    player_tracks: Optional[List[Dict[str, Dict]]] = None,
    tol_sec: float = 0.35,
) -> Dict:
    """Match predicted shots to ground-truth shots via optimal 1-to-1 temporal assignment."""
    gt_shots = gt_clip.get("shots") or []
    match_format = str(gt_clip.get("match_format") or "doubles")

    n_gt = len(gt_shots)
    n_pred = len(pred_shots)

    matches: List[Tuple[int, int, float]] = []
    if n_gt > 0 and n_pred > 0:
        BIG = 1e6
        cost = np.full((n_gt, n_pred), BIG, dtype=np.float64)
        for i, gs in enumerate(gt_shots):
            tg = float(gs["timestamp_sec"])
            for j, ps in enumerate(pred_shots):
                tp = float(ps.get("timestamp_sec", -99.0))
                dt = abs(tp - tg)
                if dt <= tol_sec:
                    # Prefer exact time match, tiny tie-break bonus for same side
                    side_pen = 0.0 if _side_of(ps.get("player_label", ""), match_format) == _side_of(gs["player_label"], match_format) else 0.03
                    cost[i, j] = dt + side_pen
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < BIG * 0.5:
                dt = abs(float(pred_shots[c]["timestamp_sec"]) - float(gt_shots[r]["timestamp_sec"]))
                matches.append((int(r), int(c), dt))

    tp_count = len(matches)
    precision = (tp_count / float(n_pred)) if n_pred > 0 else 0.0
    recall = (tp_count / float(n_gt)) if n_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    matched_gt_idx = {r for r, _, _ in matches}
    matched_pred_idx = {c for _, c, _ in matches}

    ts_mae_ms = round(1000.0 * float(np.mean([dt for _, _, dt in matches])), 1) if matches else None

    # When player_anchors is not supplied for doubles, auto-assigned P1<->P2 or P3<->P4
    # labels are arbitrary per side; evaluate the 4 valid same-side permutations so Hitter Acc
    # measures real attribution rather than arbitrary initial slot naming.
    label_map: Dict[str, str] = {"P1": "P1", "P2": "P2", "P3": "P3", "P4": "P4"}
    if matches and match_format == "doubles" and not gt_clip.get("player_anchors"):
        perms = [
            {"P1": "P1", "P2": "P2", "P3": "P3", "P4": "P4"},
            {"P1": "P2", "P2": "P1", "P3": "P3", "P4": "P4"},
            {"P1": "P1", "P2": "P2", "P3": "P4", "P4": "P3"},
            {"P1": "P2", "P2": "P1", "P3": "P4", "P4": "P3"},
        ]
        best_perm = perms[0]
        best_hits = -1
        for pm in perms:
            hits = sum(
                1
                for r, c, _ in matches
                if pm.get(str(pred_shots[c].get("player_label", "")).upper(), "") == str(gt_shots[r]["player_label"]).upper()
            )
            if hits > best_hits:
                best_hits = hits
                best_perm = pm
        label_map = best_perm

    side_ok = 0
    hitter_ok = 0
    type_ok = 0
    mismatches: List[Dict] = []

    for r, c, dt in sorted(matches, key=lambda m: m[0]):
        gs = gt_shots[r]
        ps = pred_shots[c]
        gt_lbl = str(gs["player_label"]).upper()
        pr_lbl_raw = str(ps.get("player_label", "")).upper()
        pr_lbl = label_map.get(pr_lbl_raw, pr_lbl_raw)
        gt_type = str(gs["shot_type"])
        pr_type = str(ps.get("shot_type", ""))
        if _side_of(pr_lbl, match_format) == _side_of(gt_lbl, match_format):
            side_ok += 1
        if pr_lbl == gt_lbl:
            hitter_ok += 1
        if pr_type.lower() == gt_type.lower():
            type_ok += 1
        if pr_lbl != gt_lbl or pr_type.lower() != gt_type.lower():
            mismatches.append(
                {
                    "gt_t": round(float(gs["timestamp_sec"]), 2),
                    "pred_t": round(float(ps["timestamp_sec"]), 2),
                    "dt_ms": round(1000.0 * dt, 0),
                    "gt": f"{gt_lbl} {gt_type}",
                    "pred": f"{pr_lbl} {pr_type}",
                }
            )

    missed = [
        {"t": float(gt_shots[i]["timestamp_sec"]), "label": f"{gt_shots[i]['player_label']} {gt_shots[i]['shot_type']}"}
        for i in range(n_gt)
        if i not in matched_gt_idx
    ]
    ghosts = [
        {
            "t": round(float(pred_shots[j].get("timestamp_sec", 0.0)), 2),
            "label": f"{pred_shots[j].get('player_label')} {pred_shots[j].get('shot_type')}",
        }
        for j in range(n_pred)
        if j not in matched_pred_idx
    ]

    tracked_cnt = sum(1 for s in pred_shots if str(s.get("speed_provenance", "")) == "tracked_drag_ode")
    drag_est_cnt = sum(1 for s in pred_shots if str(s.get("speed_provenance", "")) == "drag_launch_est")

    gt_start = gt_clip.get("rally_start_sec")
    gt_end = gt_clip.get("rally_end_sec")
    pred_start = pred_summary.get("rally_start_sec")
    pred_end = pred_summary.get("rally_end_sec")
    start_err = round(abs(float(pred_start) - float(gt_start)), 2) if (gt_start is not None and pred_start is not None) else None
    end_err = round(abs(float(pred_end) - float(gt_end)), 2) if (gt_end is not None and pred_end is not None) else None

    occ_drift_pct = compute_occlusion_drift_pct(player_tracks, match_format)

    return {
        "gt_shots": n_gt,
        "pred_shots": n_pred,
        "matched": tp_count,
        "precision": round(100.0 * precision, 1),
        "recall": round(100.0 * recall, 1),
        "f1": round(100.0 * f1, 1),
        "ts_mae_ms": ts_mae_ms,
        "side_acc": round(100.0 * side_ok / float(tp_count), 1) if tp_count else 0.0,
        "hitter_acc": round(100.0 * hitter_ok / float(tp_count), 1) if tp_count else 0.0,
        "hitter_label_map": {k: v for k, v in label_map.items() if k != v},
        "type_acc": round(100.0 * type_ok / float(tp_count), 1) if tp_count else 0.0,
        "rally_start_err_s": start_err,
        "rally_end_err_s": end_err,
        "tracked_speed_shots": tracked_cnt,
        "tracked_speed_pct": round(100.0 * tracked_cnt / float(n_pred), 1) if n_pred else 0.0,
        "drag_est_shots": drag_est_cnt,
        "occlusion_drift_pct": occ_drift_pct,
        "missed": missed,
        "ghosts": ghosts,
        "mismatches": mismatches,
    }


def _print_scorecard(per_clip: Dict[str, Dict], verbose: bool = True) -> None:
    header = (
        f"{'Clip':<12} | {'Pred/GT':>7} | {'Prec':>5} | {'Rec':>5} | {'F1':>5} | "
        f"{'MAEms':>5} | {'Side':>5} | {'Hit':>5} | {'Type':>5} | {'EndErr':>6} | {'TrkSpd':>6} | {'OccDrf':>6}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for cname, m in per_clip.items():
        mae_s = f"{m['ts_mae_ms']:.0f}" if m["ts_mae_ms"] is not None else "--"
        end_s = f"{m['rally_end_err_s']:.2f}s" if m["rally_end_err_s"] is not None else "--"
        occ_s = f"{m['occlusion_drift_pct']:.1f}%" if m["occlusion_drift_pct"] is not None else "--"
        print(
            f"{cname:<12} | {m['pred_shots']:>3}/{m['gt_shots']:<3} | "
            f"{m['precision']:>4.1f}% | {m['recall']:>4.1f}% | {m['f1']:>4.1f}% | "
            f"{mae_s:>5} | {m['side_acc']:>4.1f}% | {m['hitter_acc']:>4.1f}% | "
            f"{m['type_acc']:>4.1f}% | {end_s:>6} | {m['tracked_speed_pct']:>5.1f}% | {occ_s:>6}"
        )
    if len(per_clip) > 1:
        vals = list(per_clip.values())
        avg_f1 = float(np.mean([v["f1"] for v in vals]))
        avg_p = float(np.mean([v["precision"] for v in vals]))
        avg_r = float(np.mean([v["recall"] for v in vals]))
        avg_side = float(np.mean([v["side_acc"] for v in vals]))
        avg_hit = float(np.mean([v["hitter_acc"] for v in vals]))
        avg_type = float(np.mean([v["type_acc"] for v in vals]))
        avg_trk = float(np.mean([v["tracked_speed_pct"] for v in vals]))
        maes = [v["ts_mae_ms"] for v in vals if v["ts_mae_ms"] is not None]
        ends = [v["rally_end_err_s"] for v in vals if v["rally_end_err_s"] is not None]
        occs = [v["occlusion_drift_pct"] for v in vals if v["occlusion_drift_pct"] is not None]
        mae_s = f"{np.mean(maes):.0f}" if maes else "--"
        end_s = f"{np.mean(ends):.2f}s" if ends else "--"
        occ_s = f"{np.mean(occs):.1f}%" if occs else "--"
        print(sep)
        print(
            f"{'MACRO AVG':<12} | {'':>7} | "
            f"{avg_p:>4.1f}% | {avg_r:>4.1f}% | {avg_f1:>4.1f}% | "
            f"{mae_s:>5} | {avg_side:>4.1f}% | {avg_hit:>4.1f}% | "
            f"{avg_type:>4.1f}% | {end_s:>6} | {avg_trk:>5.1f}% | {occ_s:>6}"
        )
    print(sep)

    if verbose:
        for cname, m in per_clip.items():
            print(f"\n[{cname}] Diagnostics:")
            if m["missed"]:
                print("  Missed GT shots :", ", ".join(f"{x['t']:.2f}s ({x['label']})" for x in m["missed"]))
            if m["ghosts"]:
                print("  Ghost pred shots:", ", ".join(f"{x['t']:.2f}s ({x['label']})" for x in m["ghosts"]))
            if m["mismatches"]:
                print("  Label mismatches:")
                for mm in m["mismatches"]:
                    print(f"    gt {mm['gt_t']:.2f}s [{mm['gt']}] vs pred {mm['pred_t']:.2f}s [{mm['pred']}] (dt={mm['dt_ms']:.0f}ms)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FeatherIQ quantitative CV benchmark.")
    parser.add_argument(
        "--gt",
        default=str(Path(__file__).resolve().parent / "eval_ground_truth.json"),
        help="Path to ground-truth JSON manifest.",
    )
    parser.add_argument(
        "--clips-dir",
        default=str(Path(__file__).resolve().parent / "eval_clips"),
        help="Directory containing raw clip1.mp4, clip2.mp4, clip3.mp4.",
    )
    parser.add_argument(
        "--clip",
        default="",
        help="Optional single clip filename to run (e.g. clip1.mp4).",
    )
    parser.add_argument(
        "--tol-sec",
        type=float,
        default=0.35,
        help="Temporal matching tolerance in seconds (default: 0.35).",
    )
    parser.add_argument(
        "--save-cache-dir",
        default="",
        help="Directory to save per-clip pipeline JSON caches for fast local replay.",
    )
    parser.add_argument(
        "--from-cache-dir",
        default="",
        help="Score directly from previously saved JSON caches without running inference.",
    )
    parser.add_argument(
        "--render-dir",
        default="",
        help="Optional directory to keep annotated output MP4s (otherwise written to temp and discarded).",
    )
    parser.add_argument(
        "--use-audio-peaks",
        action="store_true",
        default=True,
        help="Use audio+pose candidates in pipeline.analyze_video (enabled by default).",
    )
    parser.add_argument(
        "--visual-only",
        action="store_true",
        help="Disable audio impact peaks and run pure visual-only Gemini shot detection.",
    )
    parser.add_argument(
        "--shot-detector",
        default="cv",
        choices=["gemini", "cv"],
        help="Shot detection backend: cv (default, deterministic v4.3) or gemini (BYOK multimodal).",
    )
    parser.add_argument(
        "--report-json",
        default="",
        help="Optional path to save full numeric benchmark JSON report.",
    )
    args = parser.parse_args()

    gt_path = Path(args.gt)
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    clips_map: Dict[str, Dict] = gt_data.get("clips") or {}
    if args.clip:
        if args.clip not in clips_map:
            print(f"Error: clip '{args.clip}' not found in {gt_path}", file=sys.stderr)
            return 2
        clips_map = {args.clip: clips_map[args.clip]}

    per_clip_scores: Dict[str, Dict] = {}

    if args.from_cache_dir:
        cache_dir = Path(args.from_cache_dir)
        for cname, gt_clip in clips_map.items():
            cpath = cache_dir / f"{Path(cname).stem}_cache.json"
            if not cpath.exists():
                print(f"[Benchmark] Skipping {cname} (cache not found: {cpath})")
                continue
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            per_clip_scores[cname] = score_clip_predictions(
                gt_clip=gt_clip,
                pred_shots=cached.get("shots") or [],
                pred_summary=cached.get("summary") or {},
                player_tracks=cached.get("player_tracks"),
                tol_sec=args.tol_sec,
            )
    else:
        from pipeline import analyze_video

        clips_dir = Path(args.clips_dir)
        save_cache_dir = Path(args.save_cache_dir) if args.save_cache_dir else None
        if save_cache_dir is not None:
            save_cache_dir.mkdir(parents=True, exist_ok=True)
        render_dir = Path(args.render_dir) if args.render_dir else None
        if render_dir is not None:
            render_dir.mkdir(parents=True, exist_ok=True)

        for cname, gt_clip in clips_map.items():
            vpath = clips_dir / cname
            if not vpath.exists():
                print(f"[Benchmark] Skipping {cname} (video not found: {vpath})")
                continue
            t0 = time.monotonic()
            print(f"\n[Benchmark] === Running {cname} ({gt_clip['match_format']}, preset={gt_clip['calibration_preset']}) ===", flush=True)
            with tempfile.TemporaryDirectory(prefix="feiq_eval_") as tmpd:
                out_mp4 = (render_dir / f"{Path(cname).stem}_annotated.mp4") if render_dir else (Path(tmpd) / "out.mp4")
                cache_json = (
                    (save_cache_dir / f"{Path(cname).stem}_cache.json")
                    if save_cache_dir
                    else (Path(tmpd) / f"{Path(cname).stem}_cache.json")
                )
                result = analyze_video(
                    input_path=vpath,
                    output_path=out_mp4,
                    court_corners=gt_clip["court_corners"],
                    match_format=gt_clip["match_format"],
                    calibration_preset=gt_clip["calibration_preset"],
                    player_anchors=gt_clip.get("player_anchors"),
                    cache_json_path=cache_json,
                    use_audio_peaks=bool(args.use_audio_peaks) and not bool(args.visual_only),
                    skip_render=(render_dir is None),
                    shot_detector=args.shot_detector,
                )
                elapsed = time.monotonic() - t0
                player_tracks = None
                if cache_json.exists():
                    player_tracks = json.loads(cache_json.read_text(encoding="utf-8")).get("player_tracks")
                sc = score_clip_predictions(
                    gt_clip=gt_clip,
                    pred_shots=result.get("shots") or [],
                    pred_summary=result.get("summary") or {},
                    player_tracks=player_tracks,
                    tol_sec=args.tol_sec,
                )
                sc["elapsed_sec"] = round(elapsed, 1)
                per_clip_scores[cname] = sc
                print(f"[Benchmark] {cname} done in {elapsed:.1f}s -> F1={sc['f1']:.1f}%, Hitter={sc['hitter_acc']:.1f}%, Type={sc['type_acc']:.1f}%", flush=True)

    if not per_clip_scores:
        print("[Benchmark] No clips were evaluated.", file=sys.stderr)
        return 1

    _print_scorecard(per_clip_scores, verbose=True)
    if args.report_json:
        rpath = Path(args.report_json)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(per_clip_scores, indent=2), encoding="utf-8")
        print(f"\n[Benchmark] Saved report JSON to {rpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
