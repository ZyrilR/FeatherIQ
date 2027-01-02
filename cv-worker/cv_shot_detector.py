"""
FeatherIQ Deterministic CV Shot Detector & Kinematics Shot-Type Classifier (v4.0)

100% deterministic, zero-Gemini multi-sensor shot detection pipeline:
  1. Active-rally envelope gating (TrackNetV3 moving_times with player-displacement fallback).
  2. Multi-sensor temporal clustering & fusion (TrackNetV3 turnarounds + Audio DSP + YOLO pose).
  3. Alternation-aware refractory hit selection and deterministic rally start/end bounds.
  4. Pure-CV Viterbi DP side & doubles partner assignment (zero Gemini prior).
  5. 7-class shot classification combining 2D drag ODE kinematics with perspective-safe
     image-plane shuttle arc features (works even when the 3D ODE does not converge).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from gemini_shots import (
    ALL_SHOT_TYPES,
    NET_Y_M,
    _clamp_court_xy,
    _court_zone_for_y,
    _player_court_pos_at_frame,
    _refine_shot_type_with_kinematics,
    _side_of_player,
    _validate_and_refine_shot_types,
)
from sam_tracker import query_swing_activity
from shuttle_window import (
    SHOT_SPEED_BOUNDS_KMH,
    infer_shuttle_flight_side,
    infer_shuttle_release_side,
    solve_shuttle_kinematics_from_observations,
)


def _merge_spans(spans: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted((float(lo), float(hi)) for lo, hi in spans if hi >= lo)
    merged: List[Tuple[float, float]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _build_active_rally_spans(
    full_tracknet: Optional[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    fps: float,
    duration_sec: float,
) -> List[Tuple[float, float]]:
    """
    Derive active-rally time envelopes to deterministically reject pre-serve and
    post-rally dead-time audio/pose noise.
    """
    dur = max(0.0, float(duration_sec))
    if isinstance(full_tracknet, dict):
        raw_mt = full_tracknet.get("moving_times") or []
        moving_times = sorted(float(t) for t in raw_mt if 0.0 <= float(t) <= dur + 0.5)
        if len(moving_times) >= 4:
            segments: List[List[float]] = [[moving_times[0]]]
            for t_cur in moving_times[1:]:
                if (t_cur - segments[-1][-1]) <= 2.20:
                    segments[-1].append(t_cur)
                else:
                    segments.append([t_cur])
            kept_segs = [seg for seg in segments if len(seg) >= 4]
            if not kept_segs:
                kept_segs = segments
            padded = [
                (max(0.0, seg[0] - 0.45), min(dur, seg[-1] + 0.45))
                for seg in kept_segs
            ]
            return _merge_spans(padded)

    # Fallback: scan player court displacement (0.90s windows, >= 0.45m) & pose swings (>= 0.75)
    active_times: List[float] = []
    fps_safe = max(1.0, float(fps))
    if player_tracks and len(player_tracks) >= 2:
        win_f = max(1, int(round(0.90 * fps_safe)))
        step_f = max(1, int(round(0.25 * fps_safe)))
        n_tr = len(player_tracks)
        for f_lo in range(0, n_tr, step_f):
            f_hi = min(n_tr - 1, f_lo + win_f)
            if f_hi <= f_lo:
                continue
            base = player_tracks[f_lo]
            cur = player_tracks[f_hi]
            if not isinstance(base, dict) or not isinstance(cur, dict):
                continue
            max_d = 0.0
            for lbl, b_data in base.items():
                if lbl in cur and "court_m" in b_data and "court_m" in cur[lbl]:
                    bx, by = b_data["court_m"]
                    cx, cy = cur[lbl]["court_m"]
                    d = math.hypot(float(cx) - float(bx), float(cy) - float(by))
                    if d > max_d:
                        max_d = d
            if max_d >= 0.45:
                active_times.append(float(f_lo) / fps_safe)
                active_times.append(float(f_hi) / fps_safe)

    players_kin = (
        swing_kinematics.get("players")
        if isinstance(swing_kinematics, dict) and isinstance(swing_kinematics.get("players"), dict)
        else {}
    )
    for samples in players_kin.values():
        for sm in samples:
            if float(sm.get("swing_score", 0.0)) >= 0.75:
                t_sm = float(sm.get("t_sec", -1.0))
                if 0.0 <= t_sm <= dur:
                    active_times.append(t_sm)

    if active_times:
        first_a = max(0.0, min(active_times) - 0.45)
        last_a = min(dur, max(active_times) + 0.45)
        if last_a >= first_a:
            return [(first_a, last_a)]

    # Static fixture fallback (e.g., unit tests with motionless synthetic player tracks)
    return [(0.0, dur)]


def _extract_pose_swing_peaks(
    swing_kinematics: Optional[Dict],
    duration_sec: float,
) -> List[Dict]:
    """Extract per-player local maxima of pose swing score above activity thresholds."""
    players_kin = (
        swing_kinematics.get("players")
        if isinstance(swing_kinematics, dict) and isinstance(swing_kinematics.get("players"), dict)
        else {}
    )
    peaks: List[Dict] = []
    for slot in sorted(players_kin.keys()):
        raw_samples = players_kin.get(slot) or []
        if not raw_samples:
            continue
        samples = sorted(raw_samples, key=lambda s: float(s.get("t_sec", 0.0)))
        n = len(samples)
        for k, cur in enumerate(samples):
            t_sec = float(cur.get("t_sec", -1.0))
            if t_sec < 0.0 or t_sec > duration_sec + 0.05:
                continue
            sc = float(cur.get("swing_score", 0.0))
            if sc < 0.85:
                continue
            if n == 1:
                is_peak = True
            elif k == 0:
                is_peak = sc > float(samples[1].get("swing_score", 0.0))
            elif k == n - 1:
                is_peak = sc > float(samples[n - 2].get("swing_score", 0.0))
            else:
                prev_sc = float(samples[k - 1].get("swing_score", 0.0))
                next_sc = float(samples[k + 1].get("swing_score", 0.0))
                is_peak = sc >= prev_sc and sc >= next_sc
            if not is_peak:
                continue

            has_ws = "wrist_speed" in cur
            has_li = "lunge_impulse" in cur
            ws = float(cur.get("wrist_speed", 0.0))
            li = float(cur.get("lunge_impulse", 0.0))
            if has_ws or has_li:
                if ws < 1.1 and li < 1.2:
                    continue
            elif sc < 1.1:
                continue

            peaks.append(
                {
                    "t_sec": t_sec,
                    "slot": str(slot).upper(),
                    "swing_score": sc,
                    "wrist_speed": ws,
                    "lunge_impulse": li,
                    "pose_posture": str(cur.get("pose_posture", "mid")).strip().lower(),
                }
            )
    peaks.sort(key=lambda p: (p["t_sec"], p["slot"]))
    return peaks


def _cluster_and_score_hit_candidates(
    full_tracknet: Optional[Dict],
    audio_peaks: Optional[List[Dict]],
    swing_kinematics: Optional[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
    duration_sec: float,
    match_format: str = "doubles",
) -> List[Dict]:
    """
    Fuse TrackNetV3 turnarounds, Audio DSP peaks, and YOLO pose swing peaks inside
    active-rally spans using bounded temporal clustering (+-0.16s, max width 0.28s).
    """
    spans = _build_active_rally_spans(full_tracknet, player_tracks, swing_kinematics, fps, duration_sec)

    def _in_active_span(t_val: float) -> bool:
        return any(lo <= t_val <= hi for lo, hi in spans)

    cues: List[Tuple[float, str, Dict]] = []
    if isinstance(full_tracknet, dict):
        for tr in full_tracknet.get("turnarounds") or []:
            t_tr = float(tr.get("t_sec", -1.0))
            if float(tr.get("conf", 0.0)) < 0.45:
                continue
            if 0.0 <= t_tr <= duration_sec and _in_active_span(t_tr):
                cues.append((t_tr, "tracknet", dict(tr)))

    for ap in audio_peaks or []:
        t_ap = float(ap.get("t_sec", -1.0))
        if 0.0 <= t_ap <= duration_sec and _in_active_span(t_ap):
            cues.append((t_ap, "audio", dict(ap)))

    for pp in _extract_pose_swing_peaks(swing_kinematics, duration_sec):
        t_pp = float(pp.get("t_sec", -1.0))
        if 0.0 <= t_pp <= duration_sec and _in_active_span(t_pp):
            cues.append((t_pp, "pose", pp))

    if not cues:
        return []

    # Deterministic sort: timestamp, then sensor priority
    sensor_order = {"audio": 0, "tracknet": 1, "pose": 2}
    cues.sort(key=lambda c: (c[0], sensor_order.get(c[1], 9)))

    clusters: List[List[Tuple[float, str, Dict]]] = []
    for cue in cues:
        t_c = cue[0]
        if not clusters:
            clusters.append([cue])
            continue
        cur_cl = clusters[-1]
        anchor_t = cur_cl[0][0]
        if (t_c - anchor_t) <= 0.16 and (t_c - anchor_t) <= 0.28:
            cur_cl.append(cue)
        else:
            clusters.append([cue])

    near_slots = ("P1",) if match_format == "singles" else ("P1", "P2")
    far_slots = ("P2",) if match_format == "singles" else ("P3", "P4")
    has_tracknet_source = full_tracknet is not None
    has_audio_source = bool(audio_peaks)

    candidates: List[Dict] = []
    for cl in clusters:
        tr_cues = [d for _, kind, d in cl if kind == "tracknet"]
        au_cues = [d for _, kind, d in cl if kind == "audio"]
        po_cues = [d for _, kind, d in cl if kind == "pose"]

        turnaround = (
            max(
                tr_cues,
                key=lambda d: (
                    float(d.get("angle_deg", 0.0)) + 100.0 * float(d.get("conf", 0.0)),
                    -float(d.get("t_sec", 0.0)),
                ),
            )
            if tr_cues
            else None
        )
        audio_peak = (
            max(au_cues, key=lambda d: (float(d.get("strength", 0.0)), -float(d.get("t_sec", 0.0))))
            if au_cues
            else None
        )
        pose_peak = (
            max(po_cues, key=lambda d: (float(d.get("swing_score", 0.0)), -float(d.get("t_sec", 0.0))))
            if po_cues
            else None
        )

        # Sharpest contact timestamp priority: audio onset (within +-0.12s of TrackNet) -> TrackNet -> pose
        if audio_peak is not None and (
            turnaround is None
            or abs(float(audio_peak["t_sec"]) - float(turnaround["t_sec"])) <= 0.12
        ):
            t_sec = float(audio_peak["t_sec"])
        elif turnaround is not None:
            t_sec = float(turnaround["t_sec"])
        else:
            t_sec = float(pose_peak["t_sec"])  # type: ignore[index]

        t_sec = max(0.0, min(duration_sec, t_sec))
        act = (
            query_swing_activity(swing_kinematics, t_sec, half_win_before=0.18, half_win_after=0.14)
            if isinstance(swing_kinematics, dict) and swing_kinematics.get("players")
            else {}
        )
        if act:
            swing_scores = {lbl: round(float(d.get("swing_score", 0.0)), 3) for lbl, d in sorted(act.items())}
            best_pose_slot = max(sorted(act.keys()), key=lambda lbl: float(act[lbl].get("swing_score", 0.0)))
            best_pose_score = float(act[best_pose_slot].get("swing_score", 0.0))
            best_wrist_speed = float(act[best_pose_slot].get("wrist_speed", 0.0))
            best_pose_posture = str(act[best_pose_slot].get("pose_posture", "mid")).strip().lower()
        else:
            swing_scores = {}
            best_pose_slot = pose_peak["slot"] if pose_peak is not None else None
            best_pose_score = float(pose_peak["swing_score"]) if pose_peak is not None else 0.0
            best_wrist_speed = float(pose_peak.get("wrist_speed", 0.0)) if pose_peak is not None else 0.0
            best_pose_posture = str(pose_peak["pose_posture"]) if pose_peak is not None else "mid"

        if pose_peak is not None and float(pose_peak["swing_score"]) > best_pose_score:
            best_pose_score = float(pose_peak["swing_score"])
            best_wrist_speed = float(pose_peak.get("wrist_speed", 0.0))
            best_pose_slot = pose_peak["slot"]
            best_pose_posture = str(pose_peak["pose_posture"])

        has_wrist_metric = bool(act) or (pose_peak is not None and "wrist_speed" in pose_peak)

        if best_pose_posture not in ("overhead", "mid", "underhand"):
            best_pose_posture = "mid"

        has_tn = turnaround is not None
        has_au = audio_peak is not None
        # Require stronger pose confirmation (and wrist speed) when TrackNet does not corroborate
        po_thresh = 0.45 if has_tn else 0.80
        pose_ok_no_tn = (best_pose_score >= 1.10) or (
            best_pose_score >= po_thresh
            and (not has_wrist_metric or best_wrist_speed >= 1.05)
        )
        has_po = (
            ((pose_peak is not None) or (best_pose_score >= po_thresh))
            if has_tn
            else (
                (
                    pose_peak is not None
                    and (not has_wrist_metric or best_wrist_speed >= 1.05 or best_pose_score >= 1.10)
                )
                or pose_ok_no_tn
            )
        )

        n_sensors = int(has_tn) + int(has_au) + int(has_po)
        accept = False
        if n_sensors >= 2:
            if has_tn and has_au and not has_po and turnaround is not None:
                nd_ok_ta = True
                if "player_norm_d" in turnaround and turnaround["player_norm_d"] is not None:
                    nd_max_ta = 1.70 if turnaround.get("is_launch_start") else 1.55
                    nd_ok_ta = float(turnaround["player_norm_d"]) <= nd_max_ta
                if (
                    turnaround.get("nearest_player") is not None
                    and float(turnaround.get("conf", 0.0)) >= 0.50
                    and nd_ok_ta
                ):
                    accept = True
            else:
                accept = True
        elif has_tn and turnaround is not None:
            ang = float(turnaround.get("angle_deg", 0.0))
            conf = float(turnaround.get("conf", 0.0))
            nd_ok = True
            if "player_norm_d" in turnaround and turnaround["player_norm_d"] is not None:
                nd_max = 1.55 if turnaround.get("is_launch_start") else 1.40
                nd_ok = float(turnaround["player_norm_d"]) <= nd_max
            if (
                (ang >= 72.0 or ang >= 179.0)
                and turnaround.get("nearest_player") is not None
                and conf >= 0.55
                and nd_ok
            ):
                accept = True
        elif has_po and (not has_tracknet_source) and (not has_audio_source) and best_pose_score >= 1.45:
            accept = True

        if not accept:
            continue

        tr_nearest = turnaround.get("nearest_player") if turnaround is not None else None
        strength = float(audio_peak.get("strength", 0.0)) if audio_peak is not None else 0.0
        score = (
            (1.8 + (0.5 if tr_nearest else 0.0) if has_tn else 0.0)
            + (1.2 + min(1.0, strength / 8.0) if has_au else 0.0)
            + (1.0 + min(1.0, best_pose_score / 2.0) if has_po else 0.0)
        )

        # Provisional side hint for same-side refractory pruning
        side_hint: Optional[str] = None
        if act:
            sc_near = max((float(act[sl].get("swing_score", 0.0)) for sl in near_slots if sl in act), default=0.0)
            sc_far = max((float(act[sl].get("swing_score", 0.0)) for sl in far_slots if sl in act), default=0.0)
            if sc_near >= 0.85 and sc_near >= 2.0 * max(0.05, sc_far):
                side_hint = "near"
            elif sc_far >= 0.85 and sc_far >= 2.0 * max(0.05, sc_near):
                side_hint = "far"
        if side_hint is None and turnaround is not None:
            tr_side = str(turnaround.get("side") or "").lower()
            if tr_side in ("near", "far"):
                side_hint = tr_side

        sensors: List[str] = []
        if has_tn:
            sensors.append("tracknet")
        if has_au:
            sensors.append("audio")
        if has_po:
            sensors.append("pose")

        candidates.append(
            {
                "t_sec": round(t_sec, 3),
                "score": round(score, 4),
                "sensors": sensors,
                "side_hint": side_hint,
                "turnaround": turnaround,
                "audio_peak": audio_peak,
                "pose_peak": pose_peak,
                "peak_strength": strength,
                "pose_confirmed": bool(best_pose_score >= 0.42),
                "pose_score": round(best_pose_score, 3),
                "best_pose_slot": best_pose_slot,
                "contact_posture": best_pose_posture,
                "swing_scores": swing_scores,
            }
        )

    candidates.sort(key=lambda c: (c["t_sec"], -c["score"]))
    return candidates


def _select_alternating_rally_hits(
    candidates: List[Dict],
    duration_sec: float,
    full_tracknet: Optional[Dict] = None,
    min_dt_opp: float = 0.28,
    min_dt_same: float = 0.65,
) -> Tuple[List[Dict], float, float]:
    """
    Apply alternation-aware refractory filtering and compute deterministic rally bounds.
    """
    dur = max(0.0, float(duration_sec))
    if not candidates:
        return [], 0.0, round(dur, 3)

    ordered = sorted(candidates, key=lambda c: (float(c["t_sec"]), -float(c.get("score", 0.0))))
    selected: List[Dict] = []

    for cur in ordered:
        if not selected:
            selected.append(dict(cur))
            continue
        prev = selected[-1]
        dt = float(cur["t_sec"]) - float(prev["t_sec"])
        same_side = (
            cur.get("side_hint") is not None
            and prev.get("side_hint") is not None
            and cur.get("side_hint") == prev.get("side_hint")
        )
        if dt < min_dt_opp or (same_side and dt < min_dt_same):
            # Tie-break keeps earlier hit
            if float(cur.get("score", 0.0)) > float(prev.get("score", 0.0)):
                selected[-1] = dict(cur)
            continue
        selected.append(dict(cur))

    rally_start_sec = round(max(0.0, float(selected[0]["t_sec"])), 3)
    last_t = float(selected[-1]["t_sec"])
    if isinstance(full_tracknet, dict) and full_tracknet.get("moving_times"):
        mt_after = [
            float(t)
            for t in full_tracknet["moving_times"]
            if last_t <= float(t) <= (last_t + 0.65)
        ]
        end_raw = max(last_t + 0.5, (max(mt_after) + 0.25) if mt_after else (last_t + 0.8))
    else:
        end_raw = last_t + 0.8
    rally_end_sec = round(min(dur, max(rally_start_sec, end_raw)), 3)
    return selected, rally_start_sec, rally_end_sec


def _slice_full_tracknet_post_hit_obs(
    full_tracknet: Optional[Dict],
    t_i: float,
    t_next: Optional[float],
) -> List[Tuple[float, float, float, float]]:
    """
    Extract an unbiased continuous post-hit TrackNetV3 arc directly from full-clip
    track_points without using provisional hitter coordinates.
    Truncates at the next hit or intermediate turnaround to avoid crossing missed returns.
    """
    if not isinstance(full_tracknet, dict):
        return []
    raw_pts = full_tracknet.get("track_points") or []
    if not raw_pts:
        return []

    t_hi = min((float(t_next) + 0.02) if t_next is not None else (t_i + 0.70), t_i + 0.65)
    for tr in full_tracknet.get("turnarounds") or []:
        tr_t = float(tr.get("t_sec", -1.0))
        if (t_i + 0.18) < tr_t < t_hi:
            t_hi = tr_t

    t_lo = t_i - 0.03
    in_win: List[Tuple[float, float, float, float]] = []
    for pt in raw_pts:
        if len(pt) < 5:
            continue
        t_pt = float(pt[1])
        if t_lo <= t_pt <= t_hi:
            in_win.append((t_pt, float(pt[2]), float(pt[3]), float(pt[4])))

    if len(in_win) < 3:
        return []
    in_win.sort(key=lambda p: p[0])

    # Keep only the single continuous segment (dt_gap <= 0.25s) starting within t_i + 0.16s
    segs: List[List[Tuple[float, float, float, float]]] = [[in_win[0]]]
    for p in in_win[1:]:
        if (p[0] - segs[-1][-1][0]) <= 0.25:
            segs[-1].append(p)
        else:
            segs.append([p])

    for seg in segs:
        if seg[0][0] <= (t_i + 0.16) and len(seg) >= 3:
            return [
                (round(p[0] - t_i, 4), round(p[1], 2), round(p[2], 2), round(p[3], 3))
                for p in seg
            ]
    return []


def _assign_hitters_viterbi_cv(
    hits: List[Dict],
    match_format: str,
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    fps: float,
    total_frames: int,
    shuttle_windows: Optional[List[Dict]] = None,
    full_tracknet: Optional[Dict] = None,
    H_inv_list: Optional[List[np.ndarray]] = None,
) -> List[Dict]:
    """
    Pure-CV Viterbi DP over {near, far} fusing TrackNetV3 turnaround side,
    early post-hit shuttle release proximity, unbiased post-hit flight direction,
    and YOLO pose swing scores (zero Gemini prior), followed by deterministic
    within-side doubles selection.
    """
    n = len(hits)
    if n == 0:
        return hits

    fps_safe = max(1.0, float(fps))
    near_slots = ("P1",) if match_format == "singles" else ("P1", "P2")
    far_slots = ("P2",) if match_format == "singles" else ("P3", "P4")
    has_pose_map = isinstance(swing_kinematics, dict) and bool(swing_kinematics.get("players"))

    emissions: List[Tuple[float, float]] = []
    act_cache: List[Dict] = []
    rel_cache: List[Tuple[Optional[str], Optional[str], float]] = []

    for i, h in enumerate(hits):
        t_i = float(h.get("t_sec", h.get("timestamp_sec", 0.0)))
        t_next = (
            float(hits[i + 1].get("t_sec", hits[i + 1].get("timestamp_sec", t_i)))
            if (i + 1 < n)
            else None
        )
        hit_f = int(h.get("hit_frame", max(0, min(max(0, total_frames - 1), int(round(t_i * fps_safe))))))
        em_near = 0.0
        em_far = 0.0

        tr = h.get("turnaround")
        if isinstance(tr, dict):
            tr_side = str(tr.get("side") or "").lower()
            w_tr = 1.25 * max(0.4, min(1.0, float(tr.get("conf", 0.7))))
            if tr.get("player_norm_d") is not None and float(tr["player_norm_d"]) > 1.40:
                w_tr *= 0.5
            tr_near_lbl = tr.get("nearest_player")
            if tr_side == "near":
                em_near += w_tr
                if tr_near_lbl and _side_of_player(str(tr_near_lbl).upper(), match_format) == "near":
                    em_near += 0.40
            elif tr_side == "far":
                em_far += w_tr
                if tr_near_lbl and _side_of_player(str(tr_near_lbl).upper(), match_format) == "far":
                    em_far += 0.40

        obs_win = (
            shuttle_windows[i].get("obs") or []
            if shuttle_windows is not None and i < len(shuttle_windows)
            else []
        )
        obs_full = _slice_full_tracknet_post_hit_obs(full_tracknet, t_i, t_next)

        rel_obs = obs_win if obs_win else obs_full
        rel_side, rel_lbl, rel_conf = (None, None, 0.0)
        if rel_obs:
            rel_side, rel_lbl, rel_conf = infer_shuttle_release_side(
                rel_obs, player_tracks, hit_f, match_format=match_format
            )
        rel_cache.append((rel_side, rel_lbl, rel_conf))
        if rel_side == "near":
            em_near += 1.8 * rel_conf
        elif rel_side == "far":
            em_far += 1.8 * rel_conf

        # Prefer unbiased full-clip arc over hitter-seeded Stage 3b window for flight direction
        flight_obs = obs_full if len(obs_full) >= 3 else (obs_win if len(obs_win) >= 3 else [])
        if flight_obs:
            H_inv_f = (
                H_inv_list[min(hit_f, len(H_inv_list) - 1)]
                if H_inv_list
                else None
            )
            flight_side, flight_conf = infer_shuttle_flight_side(
                flight_obs,
                player_tracks,
                hit_frame=hit_f,
                H_inv=H_inv_f,
                match_format=match_format,
                fps=fps_safe,
            )
            if flight_side == "near":
                em_near += 2.1 * flight_conf
            elif flight_side == "far":
                em_far += 2.1 * flight_conf

        act = (
            query_swing_activity(swing_kinematics, t_i, half_win_before=0.16, half_win_after=0.14)
            if has_pose_map
            else {}
        )
        act_cache.append(act)
        if act:
            sc_near = max((float(act[sl].get("swing_score", 0.0)) for sl in near_slots if sl in act), default=0.0)
            sc_far = max((float(act[sl].get("swing_score", 0.0)) for sl in far_slots if sl in act), default=0.0)
            if sc_near >= 0.55 and sc_near >= 1.6 * max(0.05, sc_far):
                em_near += min(2.4, 1.15 * sc_near)
            if sc_far >= 0.45 and sc_far >= 1.5 * max(0.05, sc_near):
                em_far += min(2.0, 1.10 * sc_far)

        emissions.append((em_near, em_far))

    dp = [[0.0, 0.0] for _ in range(n)]
    back = [[0, 0] for _ in range(n)]
    dp[0][0] = emissions[0][0]
    dp[0][1] = emissions[0][1]

    for i in range(1, n):
        t_cur = float(hits[i].get("t_sec", hits[i].get("timestamp_sec", 0.0)))
        t_prv = float(hits[i - 1].get("t_sec", hits[i - 1].get("timestamp_sec", 0.0)))
        dt = t_cur - t_prv
        if dt < 0.35:
            same_pen = -0.50
        elif dt <= 1.40:
            same_pen = -1.35
        else:
            same_pen = -0.95
        for cur in (0, 1):
            em = emissions[i][cur]
            cand_0 = dp[i - 1][0] + (same_pen if cur == 0 else 0.0) + em
            cand_1 = dp[i - 1][1] + (same_pen if cur == 1 else 0.0) + em
            if cand_0 >= cand_1:
                dp[i][cur] = cand_0
                back[i][cur] = 0
            else:
                dp[i][cur] = cand_1
                back[i][cur] = 1

    opt_states = [0] * n
    opt_states[n - 1] = 0 if dp[n - 1][0] >= dp[n - 1][1] else 1
    for i in range(n - 2, -1, -1):
        opt_states[i] = back[i + 1][opt_states[i + 1]]

    for i, h in enumerate(hits):
        opt_side = "near" if opt_states[i] == 0 else "far"
        side_slots = near_slots if opt_side == "near" else far_slots
        t_i = float(h.get("t_sec", h.get("timestamp_sec", 0.0)))
        hit_f = int(h.get("hit_frame", max(0, min(max(0, total_frames - 1), int(round(t_i * fps_safe))))))
        act = act_cache[i]
        rel_side, rel_lbl, rel_conf = rel_cache[i]
        tr = h.get("turnaround") if isinstance(h.get("turnaround"), dict) else None
        pdata = (
            player_tracks[max(0, min(len(player_tracks) - 1, hit_f))]
            if player_tracks
            else {}
        )

        if len(side_slots) == 1:
            chosen_slot = side_slots[0]
        else:
            best_score = -1e9
            chosen_slot = side_slots[0]
            for sl in sorted(side_slots):
                p_score = 0.0
                d_act = act.get(sl)
                if d_act:
                    sc = float(d_act.get("swing_score", 0.0))
                    ws = float(d_act.get("wrist_speed", 0.0))
                    p_score += 1.0 * sc + 0.35 * min(3.0, ws / 1.5)
                if tr is not None and str(tr.get("nearest_player") or "").upper() == sl:
                    p_score += 1.1
                if rel_side == opt_side and rel_lbl == sl:
                    p_score += 1.4 * rel_conf
                if (
                    tr is not None
                    and tr.get("u_px") is not None
                    and tr.get("v_px") is not None
                    and isinstance(pdata, dict)
                    and sl in pdata
                ):
                    pd = pdata[sl]
                    bb = pd.get("bbox")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        cx = 0.5 * (float(bb[0]) + float(bb[2]))
                        cy = float(bb[1]) + 0.35 * (float(bb[3]) - float(bb[1]))
                        bh = max(40.0, float(bb[3]) - float(bb[1]))
                        nd = math.hypot(float(tr["u_px"]) - cx, float(tr["v_px"]) - cy) / bh
                        p_score += 0.5 / (1.0 + nd)
                    elif pd.get("head_px") is not None:
                        hx, hy = float(pd["head_px"][0]), float(pd["head_px"][1])
                        nd = math.hypot(float(tr["u_px"]) - hx, float(tr["v_px"]) - hy) / 120.0
                        p_score += 0.5 / (1.0 + nd)
                if p_score > best_score:
                    best_score = p_score
                    chosen_slot = sl

        h["player_label"] = chosen_slot
        slot_act = act.get(chosen_slot)
        if slot_act:
            slot_sc = float(slot_act.get("swing_score", 0.0))
            slot_pos = str(slot_act.get("pose_posture", "mid")).strip().lower()
            if slot_pos not in ("overhead", "mid", "underhand"):
                slot_pos = "mid"
            if i == 0 and slot_sc < 0.35:
                h["contact_posture"] = "underhand"
            else:
                h["contact_posture"] = slot_pos
                h["pose_score"] = round(max(float(h.get("pose_score", 0.0)), slot_sc), 3)
                if slot_sc >= 0.42:
                    h["pose_confirmed"] = True
        elif i == 0:
            h["contact_posture"] = "underhand"
        elif h.get("contact_posture") not in ("overhead", "mid", "underhand"):
            h["contact_posture"] = "mid"

    return hits


def _populate_shot_geometry(
    hits: List[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
    total_frames: int,
    match_format: str,
) -> List[Dict]:
    """Populate start/landing coordinates, frame indices, dt_next, and dist_m."""
    n = len(hits)
    fps_safe = max(1.0, float(fps))
    tracks = player_tracks or []
    valid_labels = {"P1", "P2"} if match_format == "singles" else {"P1", "P2", "P3", "P4"}
    max_f = max(0, int(total_frames) - 1)

    for i, s in enumerate(hits):
        ts = float(s.get("timestamp_sec", s.get("t_sec", 0.0)))
        s["timestamp_sec"] = round(ts, 3)
        f_i = max(0, min(max_f, int(round(ts * fps_safe))))
        sx, sy = _player_court_pos_at_frame(tracks, f_i, s["player_label"], match_format)
        s["hit_frame"] = f_i
        s["start_x_m"] = sx
        s["start_y_m"] = sy
        if i + 1 < n:
            nxt = hits[i + 1]
            t_next = float(nxt.get("timestamp_sec", nxt.get("t_sec", ts)))
            f_next = max(0, min(max_f, int(round(t_next * fps_safe))))
            ex, ey = _player_court_pos_at_frame(tracks, f_next, nxt["player_label"], match_format)
            s["end_frame"] = f_next
            s["landing_x_m"] = ex
            s["landing_y_m"] = ey
            s["dt_next"] = float(t_next - ts)
            s["dist_m"] = math.hypot(ex - sx, ey - sy)
        else:
            side_i = _side_of_player(s["player_label"], match_format)
            end_f = min(max_f, f_i + int(round(0.9 * fps_safe)))
            opp_labels = [lbl for lbl in sorted(valid_labels) if _side_of_player(lbl, match_format) != side_i]
            opp_pts = []
            if tracks:
                pdata = tracks[min(len(tracks) - 1, end_f)]
                opp_pts = [pdata[lbl]["court_m"] for lbl in opp_labels if lbl in pdata and "court_m" in pdata[lbl]]
            if opp_pts:
                lx, ly = _clamp_court_xy(
                    sum(float(p[0]) for p in opp_pts) / len(opp_pts),
                    sum(float(p[1]) for p in opp_pts) / len(opp_pts),
                )
            else:
                lx, ly = (3.05, 3.0 if side_i == "near" else 10.4)
            s["end_frame"] = end_f
            s["landing_x_m"] = lx
            s["landing_y_m"] = ly
            s["dt_next"] = None
            s["dist_m"] = math.hypot(lx - sx, ly - sy)
    return hits


def extract_image_plane_arc_features(
    obs: Optional[List[Tuple[float, float, float, float]]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    hit_frame: int,
    hitter_label: str,
) -> Dict:
    """
    Compute perspective-safe, player-height-normalized 2D shuttle arc features from
    post-hit observations [(t_rel_s, u_px, v_px, conf), ...].
    """
    if not obs:
        return {"has_arc": False}
    pts = sorted(
        [(float(o[0]), float(o[1]), float(o[2]), float(o[3])) for o in obs if float(o[0]) >= -0.02],
        key=lambda p: p[0],
    )
    if len(pts) < 3:
        return {"has_arc": False}

    bh_px = 120.0
    y1: Optional[float] = None
    y2: Optional[float] = None
    if player_tracks:
        f_idx = max(0, min(len(player_tracks) - 1, int(hit_frame)))
        pd = player_tracks[f_idx].get(hitter_label) if isinstance(player_tracks[f_idx], dict) else None
        if isinstance(pd, dict):
            bb = pd.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                y1, y2 = float(bb[1]), float(bb[3])
                bh_px = max(24.0, y2 - y1)
            elif pd.get("head_px") is not None and pd.get("foot_px") is not None:
                y1 = float(pd["head_px"][1])
                y2 = float(pd["foot_px"][1])
                bh_px = max(24.0, y2 - y1)

    t0, u0, v0, _ = pts[0]
    t_end, _, v_end, _ = pts[-1]
    span_t = max(1e-3, t_end - t0)

    rise_norm = max(0.0, (v0 - min(p[2] for p in pts)) / bh_px)
    arc_bulge_norm = max(
        0.0,
        max(
            ((v0 + ((p[0] - t0) / span_t) * (v_end - v0)) - p[2]) / bh_px
            for p in pts
        ),
    )

    early = [p for p in pts[1:] if 0.02 <= (p[0] - t0) <= 0.22]
    if not early:
        early = [p for p in pts[1:] if (p[0] - t0) >= 1e-3]

    if early:
        dv_rates = [(p[2] - v0) / ((p[0] - t0) * bh_px) for p in early]
        sp_rates = [math.hypot(p[1] - u0, p[2] - v0) / ((p[0] - t0) * bh_px) for p in early]
        dv_dt_early_norm = float(np.median(dv_rates))
        img_speed_norm = float(np.median(sp_rates))
    else:
        dv_dt_early_norm = 0.0
        img_speed_norm = 0.0

    release_posture: Optional[str] = None
    if y1 is not None and y2 is not None and t0 <= 0.10:
        if v0 <= y1 - 0.10 * bh_px:
            release_posture = "overhead"
        elif v0 >= y1 + 0.62 * bh_px:
            release_posture = "underhand"
        else:
            release_posture = "mid"

    return {
        "has_arc": True,
        "rise_norm": round(rise_norm, 4),
        "arc_bulge_norm": round(arc_bulge_norm, 4),
        "dv_dt_early_norm": round(dv_dt_early_norm, 4),
        "img_speed_norm": round(img_speed_norm, 4),
        "release_posture": release_posture,
    }


def _prune_boundary_dead_time_hits(
    hits: List[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    fps: float,
    duration_sec: float,
    match_format: str = "doubles",
) -> List[Dict]:
    """
    Prune stationary/walking pre-serve setup hits and post-rally dead-ball hits deterministically
    using player court displacement, pose swing activity, and tight TrackNet launch proximity.
    """
    if len(hits) < 2:
        return hits

    fps_safe = max(1.0, float(fps))
    dur = max(0.0, float(duration_sec))
    players_kin = (
        swing_kinematics.get("players")
        if isinstance(swing_kinematics, dict) and isinstance(swing_kinematics.get("players"), dict)
        else {}
    )

    def _has_pose_near(t_sec: float, tol: float = 0.25) -> bool:
        for samples in players_kin.values():
            for sm in samples:
                if abs(float(sm.get("t_sec", -99.0)) - t_sec) <= tol:
                    return True
        return False

    def _peak_kin(t_sec: float) -> Tuple[float, float, float]:
        if not players_kin:
            return 0.0, 0.0, 0.0
        act = query_swing_activity(swing_kinematics, t_sec, half_win_before=0.16, half_win_after=0.16)
        max_sc = max((float(d.get("swing_score", 0.0)) for d in act.values()), default=0.0)
        max_ws = max((float(d.get("wrist_speed", 0.0)) for d in act.values()), default=0.0)
        max_li = max((float(d.get("lunge_impulse", 0.0)) for d in act.values()), default=0.0)
        return max_sc, max_ws, max_li

    def _has_tight_tn(item: Dict) -> bool:
        tr = item.get("turnaround")
        if not isinstance(tr, dict):
            return False
        if tr.get("nearest_player") is None or float(tr.get("conf", 0.0)) < 0.65:
            return False
        nd = tr.get("player_norm_d")
        return nd is None or float(nd) <= 1.05

    def _has_real_swing_at(t_sec: float, only_side: Optional[str] = None) -> bool:
        if not players_kin:
            return False
        act = query_swing_activity(swing_kinematics, t_sec, half_win_before=0.16, half_win_after=0.16)
        for lbl, d in act.items():
            if only_side in ("near", "far") and _side_of_player(lbl, match_format) != only_side:
                continue
            sc = float(d.get("swing_score", 0.0))
            ws = float(d.get("wrist_speed", 0.0))
            if (sc >= 0.90 and ws >= 1.45) or (sc >= 1.15 and ws == 0.0):
                return True
        return False

    def _max_court_disp(
        t_lo: float,
        t_hi: float,
        only_side: Optional[str] = None,
    ) -> Optional[float]:
        if not player_tracks:
            return None
        n_tr = len(player_tracks)
        f_lo = max(0, min(n_tr - 1, int(round(t_lo * fps_safe))))
        f_hi = max(f_lo, min(n_tr - 1, int(round(t_hi * fps_safe))))
        base = player_tracks[f_lo]
        if not isinstance(base, dict) or not base:
            return None
        max_d = 0.0
        has_pair = False
        for f_i in range(f_lo + 1, f_hi + 1):
            cur = player_tracks[f_i]
            if not isinstance(cur, dict):
                continue
            for lbl, b_data in base.items():
                if only_side in ("near", "far") and _side_of_player(lbl, match_format) != only_side:
                    continue
                if lbl in cur and "court_m" in b_data and "court_m" in cur[lbl]:
                    bx, by = b_data["court_m"]
                    cx, cy = cur[lbl]["court_m"]
                    d = math.hypot(float(cx) - float(bx), float(cy) - float(by))
                    if d > max_d:
                        max_d = d
                    has_pair = True
        return max_d if has_pair else None

    items = list(hits)
    clip_has_movement = any(
        (_max_court_disp(float(h.get("t_sec", h.get("timestamp_sec", 0.0))), min(dur, float(h.get("t_sec", h.get("timestamp_sec", 0.0))) + 0.90)) or 0.0) >= 0.45
        for h in items
    )

    if clip_has_movement:
        while len(items) >= 2:
            t0 = float(items[0].get("t_sec", items[0].get("timestamp_sec", 0.0)))
            t1 = float(items[1].get("t_sec", items[1].get("timestamp_sec", t0)))
            dt_next = t1 - t0
            opp_side = (
                "far"
                if _side_of_player(str(items[0].get("player_label", "P1")), match_format) == "near"
                else "near"
            )
            disp = _max_court_disp(t0, min(dur, t0 + 0.90))
            disp_opp = _max_court_disp(t0, min(dur, t0 + 1.10), only_side=opp_side)
            max_sc, max_ws, _ = _peak_kin(t0)
            tight_tn = _has_tight_tn(items[0])
            sensors = items[0].get("sensors") or []

            # L0: Frozen court — nobody on either side moved >= 0.35m in the next 0.90s
            if disp is not None and disp < 0.35:
                items.pop(0)
            # L1: Stationary pre-serve
            elif disp is not None and disp < 0.45 and max_sc < 0.65:
                items.pop(0)
            # L2: Walking pre-serve without real swing or tight on-court launch
            elif (
                t0 <= 2.50
                and max_sc < 0.95
                and max_ws < 1.35
                and (not tight_tn)
                and (
                    (disp is not None and disp < 0.55)
                    or dt_next > 1.85
                    or (
                        t0 <= 1.60
                        and (
                            (disp_opp is not None and disp_opp < 0.55)
                            or (disp is not None and disp < 0.85)
                        )
                    )
                )
            ):
                items.pop(0)
            # L3: Very-early clip lead-in artifact
            elif (
                t0 < 0.60
                and not (max_sc >= 1.10 and max_ws >= 1.45)
                and not (len(sensors) >= 2 and tight_tn and dt_next <= 1.50)
            ):
                items.pop(0)
            else:
                break

    if players_kin:
        while len(items) >= 2:
            tl = float(items[-1].get("t_sec", items[-1].get("timestamp_sec", 0.0)))
            if (dur - tl) > 5.00:
                break
            if not _has_pose_near(tl, tol=0.25):
                break
            max_sc, max_ws, _ = _peak_kin(tl)
            tight_tn = _has_tight_tn(items[-1])
            real_swing = _has_real_swing_at(tl)
            hitter_side = _side_of_player(str(items[-1].get("player_label", "P1")), match_format)
            hitter_side_swing = _has_real_swing_at(tl, only_side=hitter_side)
            disp_tail = _max_court_disp(tl, min(dur, tl + 0.90)) if clip_has_movement else None

            prev = items[-2]
            tp = float(prev.get("t_sec", prev.get("timestamp_sec", tl)))
            dt_prev = tl - tp
            prev_real_swing = _has_real_swing_at(tp)
            prev_tight_tn = _has_tight_tn(prev)

            is_tight_return = tight_tn and (
                max_sc >= 0.50
                or max_ws >= 0.95
                or (dt_prev <= 1.15 and prev_real_swing)
            )

            # T1: Weak trailing ghost (lunge impulse alone does not save walking)
            if (not real_swing) and (not is_tight_return):
                items.pop()
            # T2: Isolated post-dead-ball scoop/walk artifact after a dead-time gap
            elif (
                len(items) >= 3
                and (dur - tp) <= 5.00
                and (not tight_tn)
                and ((not hitter_side_swing) or max_ws < 2.20)
                and (not prev_real_swing)
                and (not prev_tight_tn)
            ):
                items.pop()
            # T3: Frozen-court post-rally ghost with no swing on credited hitter's side
            elif (
                clip_has_movement
                and (not tight_tn)
                and ((not hitter_side_swing) or (items[-1].get("audio_peak") is None))
                and disp_tail is not None
                and disp_tail < 0.45
            ):
                items.pop()
            # T4: Silent non-tight ultra-short trailing echo (e.g. post-rally bounce/follow-through)
            elif (
                (not tight_tn)
                and (items[-1].get("audio_peak") is None)
                and dt_prev <= 0.40
                and ((not hitter_side_swing) or max_ws < 2.20)
            ):
                items.pop()
            else:
                break

    return items


def _dedup_post_viterbi_same_side_indices(
    hits: List[Dict],
    match_format: str,
    max_dt: float = 0.55,
    hard_min_dt: float = 0.35,
) -> List[int]:
    """
    Return kept hit indices after removing consecutive same-side ghosts within max_dt
    post-Viterbi (keeping the stronger multi-sensor hit; preserves rapid 3-sensor
    exchanges >= hard_min_dt).
    """
    if len(hits) < 2:
        return list(range(len(hits)))
    kept: List[int] = []
    for idx, cur in enumerate(hits):
        if not kept:
            kept.append(idx)
            continue
        prev = hits[kept[-1]]
        t_cur = float(cur.get("timestamp_sec", cur.get("t_sec", 0.0)))
        t_prev = float(prev.get("timestamp_sec", prev.get("t_sec", 0.0)))
        dt = t_cur - t_prev
        same_side = (
            _side_of_player(str(cur.get("player_label", "P1")), match_format)
            == _side_of_player(str(prev.get("player_label", "P1")), match_format)
        )
        if same_side and dt < max_dt:
            both_3sensor = (
                len(cur.get("sensors") or []) >= 3
                and len(prev.get("sensors") or []) >= 3
            )
            if not (dt >= hard_min_dt and both_3sensor):
                if float(cur.get("score", 0.0)) > float(prev.get("score", 0.0)):
                    kept[-1] = idx
                continue
        kept.append(idx)
    return kept


def _dedup_post_viterbi_same_side_hits(
    hits: List[Dict],
    match_format: str,
    max_dt: float = 0.55,
    hard_min_dt: float = 0.35,
) -> List[Dict]:
    """
    Remove consecutive same-side ghosts within max_dt after Viterbi assigns sides
    (keeping the stronger multi-sensor hit; preserves rapid 3-sensor exchanges >= hard_min_dt).
    """
    if len(hits) < 2:
        return hits
    return [
        hits[idx]
        for idx in _dedup_post_viterbi_same_side_indices(
            hits, match_format, max_dt=max_dt, hard_min_dt=hard_min_dt
        )
    ]


def detect_shots_deterministic(
    full_tracknet: Optional[Dict],
    audio_peaks: Optional[List[Dict]],
    swing_kinematics: Optional[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
    total_frames: int,
    match_format: str = "doubles",
) -> Tuple[List[Dict], float, float]:
    """
    Detect rally hits, assign initial hitters via pure-CV Viterbi DP, and populate
    court geometry — with zero Gemini API calls.
    """
    fps_safe = max(1.0, float(fps))
    duration_sec = float(total_frames) / fps_safe if total_frames > 0 else 0.0
    candidates = _cluster_and_score_hit_candidates(
        full_tracknet=full_tracknet,
        audio_peaks=audio_peaks,
        swing_kinematics=swing_kinematics,
        player_tracks=player_tracks,
        fps=fps_safe,
        duration_sec=duration_sec,
        match_format=match_format,
    )
    selected, r_start, r_end = _select_alternating_rally_hits(
        candidates=candidates,
        duration_sec=duration_sec,
        full_tracknet=full_tracknet,
    )
    if not selected:
        return [], r_start, r_end

    _assign_hitters_viterbi_cv(
        hits=selected,
        match_format=match_format,
        player_tracks=player_tracks,
        swing_kinematics=swing_kinematics,
        fps=fps_safe,
        total_frames=total_frames,
        shuttle_windows=None,
        full_tracknet=full_tracknet,
    )
    selected = _dedup_post_viterbi_same_side_hits(selected, match_format)
    _populate_shot_geometry(selected, player_tracks, fps_safe, total_frames, match_format)

    before_n = len(selected)
    selected = _prune_boundary_dead_time_hits(
        selected,
        player_tracks,
        swing_kinematics,
        fps_safe,
        duration_sec,
        match_format=match_format,
    )
    if len(selected) != before_n:
        _populate_shot_geometry(selected, player_tracks, fps_safe, total_frames, match_format)
        r_start = round(max(0.0, float(selected[0]["timestamp_sec"])), 3)
        last_t = float(selected[-1]["timestamp_sec"])
        if isinstance(full_tracknet, dict) and full_tracknet.get("moving_times"):
            mt_after = [
                float(t)
                for t in full_tracknet["moving_times"]
                if last_t <= float(t) <= (last_t + 0.65)
            ]
            end_raw = max(last_t + 0.5, (max(mt_after) + 0.25) if mt_after else (last_t + 0.8))
        else:
            end_raw = last_t + 0.8
        r_end = round(min(duration_sec, max(r_start, end_raw)), 3)

    for i, s in enumerate(selected):
        s["shot_type"] = "Serve" if i == 0 else "Drive"
        s["quality_score"] = 6.5
        s["is_unforced_error"] = False
        s["notes"] = "cv:" + "+".join(s.get("sensors") or [])

    return selected, r_start, r_end


def _classify_single_shot(
    shot_idx: int,
    posture: str,
    start_zone: str,
    land_zone: str,
    dist_m: float,
    dt: Optional[float],
    has_ode: bool,
    v0: Optional[float],
    theta: Optional[float],
    z_max: Optional[float],
    arc: Dict,
    d_net_start: Optional[float] = None,
    d_net_land: Optional[float] = None,
) -> str:
    if shot_idx == 0:
        return "Serve"

    has_arc = bool(arc.get("has_arc", False))
    rise_norm = float(arc.get("rise_norm", 0.0))
    arc_bulge_norm = float(arc.get("arc_bulge_norm", 0.0))
    dv_dt_early = float(arc.get("dv_dt_early_norm", 0.0))
    img_speed = float(arc.get("img_speed_norm", 0.0))

    v0_f = float(v0) if v0 is not None else 0.0
    th_f = float(theta) if theta is not None else 0.0
    z_max_f = float(z_max) if z_max is not None else 0.0

    _zone_mid_d = {"front": 1.4, "mid": 3.4, "rear": 5.6}
    dn_s = float(d_net_start) if d_net_start is not None else _zone_mid_d.get(start_zone, 3.4)
    dn_l = float(d_net_land) if d_net_land is not None else _zone_mid_d.get(land_zone, 3.4)

    # 2) Net shot: soft front-court/lunge exchange or soft low-speed front hit
    near_net_start = (start_zone == "front") or (dn_s <= 3.1)
    near_net_land = (land_zone == "front") or (dn_l <= 3.0)
    front_to_front_net = (
        start_zone == "front"
        and land_zone == "front"
        and dist_m <= 4.6
        and (dt is None or dt >= 0.42)
        and posture != "overhead"
    )
    net_geom_ok = (
        start_zone == "front"
        and (land_zone == "front" or dist_m <= 4.6)
        and not (
            has_ode
            and v0_f > 115.0
            and (land_zone != "front" or (dt is not None and dt < 0.42))
        )
        and not (has_ode and z_max_f >= 3.2 and th_f >= 35.0 and dist_m > 4.2)
        and (posture != "overhead" or (dist_m <= 3.8 and (not has_ode or v0_f <= 100.0)))
    )
    net_ode_ok = (
        start_zone == "front"
        and has_ode
        and v0_f <= 95.0
        and (z_max is None or z_max_f <= 2.7)
        and land_zone != "rear"
    )
    net_lunge_ode_ok = (
        near_net_start
        and has_ode
        and v0_f <= 85.0
        and (z_max is None or z_max_f <= 2.9)
        and land_zone != "rear"
        and (near_net_land or dist_m <= 5.2)
    )
    net_rally_end_ok = (
        dt is None
        and dn_s <= 2.6
        and posture != "overhead"
        and (not has_ode or (v0_f <= 105.0 and (z_max is None or z_max_f <= 3.0)))
        and (not has_arc or rise_norm < 0.80)
    )
    net_lunge_underhand_ok = (
        dn_s <= 3.65
        and dn_l <= 3.30
        and dist_m <= 6.8
        and posture == "underhand"
        and (not has_ode or (v0_f <= 105.0 and (z_max is None or z_max_f <= 2.95)))
        and (not has_arc or rise_norm < 0.80)
    )
    if (
        front_to_front_net
        or net_geom_ok
        or net_ode_ok
        or net_lunge_ode_ok
        or net_lunge_underhand_ok
        or net_rally_end_ok
    ):
        return "Net"

    # 2b) Explicit low-speed soft ODE rule (avoids misclassifying soft drops/nets as Lift/Clear)
    if (
        has_ode
        and v0_f <= 85.0
        and (z_max is None or z_max_f <= 3.1)
        and start_zone in ("mid", "rear")
        and land_zone != "rear"
    ):
        return "Net" if (dn_s <= 3.3 and dist_m <= 5.2) else "Drop"

    # 3) Smash: high-speed downward mid/rear attack or fast overhead downward arc (never underhand or same-side short)
    if start_zone in ("mid", "rear") and dn_s > 2.3 and posture != "underhand" and dist_m >= 2.2:
        smash_ode_fast = (
            has_ode
            and v0_f >= 190.0
            and th_f <= 10.0
            and (dt is None or dt <= 0.95)
        )
        smash_ode_steep = (
            posture == "overhead"
            and has_ode
            and v0_f >= 160.0
            and th_f <= 4.0
            and (dt is None or dt <= 0.85)
        )
        smash_fallback = (
            posture == "overhead"
            and (dt is None or dt <= 0.78)
            and land_zone != "rear"
            and (
                (
                    has_arc
                    and dv_dt_early >= -0.15
                    and arc_bulge_norm <= 0.25
                    and (rise_norm <= 0.50 or img_speed >= 3.2)
                )
                or (
                    not has_arc
                    and not has_ode
                    and dt is not None
                    and dt <= 0.62
                    and dist_m >= 4.2
                )
            )
        )
        if smash_ode_fast or smash_ode_steep or smash_fallback:
            return "Smash"

    # 4) Drop: soft overhead/mid stroke from mid/rear landing in opponent's forecourt
    if start_zone in ("mid", "rear") and (land_zone == "front" or dn_l <= 2.8):
        drop_ode = (
            posture != "underhand"
            and has_ode
            and 40.0 <= v0_f <= 185.0
            and th_f <= 26.0
            and (z_max is None or z_max_f <= 3.3)
        )
        drop_overhead = posture == "overhead" and (
            (not has_ode and (not has_arc or rise_norm <= 0.85))
            or (dt is not None and 0.45 <= dt <= 1.35 and not (has_ode and v0_f >= 190.0))
        )
        drop_mid_posture = (
            posture == "mid"
            and (dt is None or dt >= 0.50)
            and (not has_ode or (v0_f <= 175.0 and th_f <= 24.0 and (z_max is None or z_max_f <= 3.1)))
            and (not has_arc or rise_norm <= 0.75)
        )
        drop_rear_to_tight_front = (
            dn_s >= 4.2
            and dn_l <= 2.2
            and (dt is None or dt >= 0.50)
            and (not has_ode or (v0_f <= 180.0 and th_f <= 26.0 and (z_max is None or z_max_f <= 3.2)))
            and (not has_arc or rise_norm <= 0.80)
        )
        if drop_ode or drop_overhead or drop_mid_posture or drop_rear_to_tight_front:
            return "Drop"

    # 5) Drive: fast flat mid-court exchange
    drive_ode = (
        has_ode
        and 105.0 <= v0_f <= 315.0
        and -8.0 <= th_f <= 18.0
        and (z_max is None or z_max_f <= 2.9)
        and (dt is None or dt <= 0.72)
        and dist_m >= 3.8
    )
    drive_fallback = (
        posture == "mid"
        and dist_m >= 3.8
        and dt is not None
        and dt <= 0.65
        and (not has_arc or (arc_bulge_norm <= 0.28 and rise_norm <= 0.75))
        and (not has_ode or th_f <= 18.0)
    )
    if drive_ode or drive_fallback:
        return "Drive"

    # 6) Clear vs Lift: deep or high-arc shots separated by posture/zone
    dt_deep_ok = (
        dt is not None
        and dt >= 0.75
        and (land_zone == "rear" or not has_ode or v0_f >= 85.0 or z_max_f >= 3.0 or th_f >= 20.0)
    )
    is_deep_or_high = (
        land_zone == "rear"
        or (has_ode and (z_max_f >= 3.0 or th_f >= 20.0))
        or (has_arc and (rise_norm >= 0.80 or arc_bulge_norm >= 0.30))
        or dt_deep_ok
    )
    if is_deep_or_high:
        if start_zone == "front" or posture == "underhand":
            return "Lift"
        if posture == "overhead":
            return "Clear"
        if start_zone == "rear" and (not has_ode or th_f <= 46.0):
            return "Clear"
        return "Lift"

    # 7) Final fallback
    if start_zone == "front":
        return "Net" if dist_m <= 4.6 else "Lift"
    if posture == "overhead":
        if land_zone == "front":
            return "Drop"
        return "Smash" if (dt is not None and dt <= 0.68 and dist_m >= 2.2) else "Clear"
    if posture == "underhand":
        return "Lift"
    return "Drive" if (dt is not None and dt <= 0.68 and dist_m >= 3.8) else "Lift"


def classify_shots_kinematics(
    prepared_shots: List[Dict],
    shuttle_windows: Optional[List[Dict]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    H_inv_list: Optional[List[np.ndarray]],
    H_list: Optional[List[np.ndarray]],
    swing_kinematics: Optional[Dict],
    fps: float,
    total_frames: int,
    match_format: str = "doubles",
    rally_start_sec: Optional[float] = None,
    rally_end_sec: Optional[float] = None,
    full_tracknet: Optional[Dict] = None,
) -> Tuple[Dict, List[Dict]]:
    """
    Refine hitter assignment using early shuttle release proximity and unbiased flight direction,
    classify every shot into the 7 BWF shot types via 2D drag ODE + image-plane arc features,
    apply physics guardrails, and emit a Gemini-compatible result dictionary.
    """
    fps_safe = max(1.0, float(fps))
    duration_sec = float(total_frames) / fps_safe if total_frames > 0 else 0.0
    if not prepared_shots:
        r_start = round(float(rally_start_sec if rally_start_sec is not None else 0.0), 3)
        r_end = round(float(rally_end_sec if rally_end_sec is not None else duration_sec), 3)
        return (
            {
                "rally_start_sec": r_start,
                "rally_end_sec": max(r_start, r_end),
                "shots": [],
                "_model_used": "cv_deterministic_v4",
            },
            [],
        )

    # Re-run pure-CV Viterbi incorporating release proximity and unbiased post-hit flight direction
    _assign_hitters_viterbi_cv(
        hits=prepared_shots,
        match_format=match_format,
        player_tracks=player_tracks,
        swing_kinematics=swing_kinematics,
        fps=fps_safe,
        total_frames=total_frames,
        shuttle_windows=shuttle_windows,
        full_tracknet=full_tracknet,
        H_inv_list=H_inv_list,
    )
    kept_idx = _dedup_post_viterbi_same_side_indices(prepared_shots, match_format)
    if len(kept_idx) < len(prepared_shots):
        prepared_shots = [prepared_shots[k] for k in kept_idx]
        if isinstance(shuttle_windows, list) and len(shuttle_windows) > 0:
            shuttle_windows[:] = [
                shuttle_windows[k] for k in kept_idx if k < len(shuttle_windows)
            ]
        _assign_hitters_viterbi_cv(
            hits=prepared_shots,
            match_format=match_format,
            player_tracks=player_tracks,
            swing_kinematics=swing_kinematics,
            fps=fps_safe,
            total_frames=total_frames,
            shuttle_windows=shuttle_windows,
            full_tracknet=full_tracknet,
            H_inv_list=H_inv_list,
        )
    _populate_shot_geometry(prepared_shots, player_tracks, fps_safe, total_frames, match_format)

    n = len(prepared_shots)
    kin_cache: List[Optional[Dict]] = [None] * n
    has_ode_flags: List[bool] = [False] * n
    has_opp_flags: List[bool] = [False] * n

    for i, s in enumerate(prepared_shots):
        obs = (
            shuttle_windows[i].get("obs") or []
            if shuttle_windows is not None and i < len(shuttle_windows)
            else []
        )
        hit_f = int(s["hit_frame"])
        lbl = str(s["player_label"])
        side_i = _side_of_player(lbl, match_format)
        has_opp_next = (
            (i + 1 < n)
            and (_side_of_player(prepared_shots[i + 1]["player_label"], match_format) != side_i)
        )
        has_opp_flags[i] = has_opp_next
        end_posture = prepared_shots[i + 1].get("contact_posture", "mid") if (i + 1 < n) else "mid"

        arc = extract_image_plane_arc_features(obs, player_tracks, hit_f, lbl)
        posture = str(s.get("contact_posture", "mid")).strip().lower()
        if posture not in ("overhead", "mid", "underhand"):
            posture = "mid"
        rel_posture = arc.get("release_posture")
        if rel_posture in ("overhead", "underhand") and float(s.get("pose_score", 0.0)) < 0.60:
            posture = str(rel_posture)
            s["contact_posture"] = posture

        start_zone = _court_zone_for_y(float(s["start_y_m"]))
        land_zone = _court_zone_for_y(float(s["landing_y_m"]))
        d_net_start = abs(float(s["start_y_m"]) - NET_Y_M)
        d_net_land = abs(float(s["landing_y_m"]) - NET_Y_M)
        dist_m = float(s.get("dist_m", 0.0))
        dt_val = float(s["dt_next"]) if (has_opp_next and s.get("dt_next") is not None) else None

        if i == 0:
            provisional_type = "Serve"
        elif (
            start_zone == "front"
            and (land_zone == "front" or dist_m <= 4.6)
            and (dt_val is None or dt_val >= 0.40)
            and posture != "overhead"
        ):
            provisional_type = "Net"
        elif (
            d_net_start <= 3.65
            and d_net_land <= 3.30
            and dist_m <= 6.8
            and posture == "underhand"
            and (dt_val is None or dt_val >= 0.45)
        ):
            provisional_type = "Net"
        elif land_zone == "rear" and (dt_val is None or dt_val >= 0.80):
            provisional_type = "Clear" if posture == "overhead" else "Lift"
        elif posture == "overhead" and start_zone in ("mid", "rear") and dt_val is not None and dt_val <= 0.65:
            provisional_type = "Smash"
        else:
            provisional_type = "Drive"

        kin: Optional[Dict] = None
        has_ode = False
        if len(obs) >= 3 and H_inv_list:
            H_hit_f = (
                H_list[min(max(0, hit_f), len(H_list) - 1)]
                if H_list
                else None
            )
            wrist_px = (
                shuttle_windows[i].get("wrist_px")
                if shuttle_windows is not None and i < len(shuttle_windows)
                else None
            )
            kin = solve_shuttle_kinematics_from_observations(
                obs=obs,
                H_inv_list=H_inv_list,
                fps=fps_safe,
                hit_frame=hit_f,
                sx_m=float(s["start_x_m"]),
                sy_m=float(s["start_y_m"]),
                ex_m=float(s["landing_x_m"]),
                ey_m=float(s["landing_y_m"]),
                shot_type=provisional_type,
                dt_flight=dt_val,
                start_posture=posture,
                end_posture=str(end_posture),
                has_opp_endpoint=has_opp_next,
                shot_label=f"#{i + 1}",
                wrist_px=wrist_px,
                H_hit=H_hit_f,
                log_fallback=False,
            )
            med_err = kin.get("med_err")
            raw_v0 = kin.get("raw_speed_kmh")
            has_ode = (
                med_err is not None
                and float(med_err) <= 0.95
                and raw_v0 is not None
                and 18.0 <= float(raw_v0) <= 460.0
            )
            if (
                has_ode
                and dist_m <= 5.0
                and dt_val is not None
                and dt_val >= 0.45
                and float(raw_v0) > 240.0
                and kin.get("theta_deg") is not None
                and float(kin["theta_deg"]) <= 25.0
            ):
                has_ode = False
            if has_ode and posture == "underhand" and float(raw_v0) > 250.0:
                has_ode = False
        kin_cache[i] = kin
        has_ode_flags[i] = has_ode

        s["shot_type"] = _classify_single_shot(
            shot_idx=i,
            posture=posture,
            start_zone=start_zone,
            land_zone=land_zone,
            dist_m=dist_m,
            dt=dt_val,
            has_ode=has_ode,
            v0=kin.get("raw_speed_kmh") if kin else None,
            theta=kin.get("theta_deg") if kin else None,
            z_max=kin.get("z_max_m") if kin else None,
            arc=arc,
            d_net_start=d_net_start,
            d_net_land=d_net_land,
        )

    _validate_and_refine_shot_types(prepared_shots, match_format)

    for i, s in enumerate(prepared_shots):
        if has_ode_flags[i] and kin_cache[i] is not None:
            refined = _refine_shot_type_with_kinematics(s, kin_cache[i], i, has_opp_flags[i])
            if refined is not None and refined in ALL_SHOT_TYPES:
                start_zone_i = _court_zone_for_y(float(s["start_y_m"]))
                if refined == "Smash" and (
                    s.get("shot_type") == "Net"
                    or start_zone_i == "front"
                    or str(s.get("contact_posture", "mid")) == "underhand"
                    or float(s.get("dist_m", 0.0)) < 2.2
                ):
                    continue
                s["shot_type"] = refined

    # Re-enforce strict Serve invariant (i == 0 ONLY)
    prepared_shots[0]["shot_type"] = "Serve"
    for i in range(1, n):
        if prepared_shots[i].get("shot_type") == "Serve":
            posture = str(prepared_shots[i].get("contact_posture", "mid"))
            prepared_shots[i]["shot_type"] = (
                "Clear" if posture == "overhead" else ("Lift" if posture == "underhand" else "Drive")
            )

    r_start = float(rally_start_sec) if rally_start_sec is not None else float(prepared_shots[0]["timestamp_sec"])
    r_end = float(rally_end_sec) if rally_end_sec is not None else float(prepared_shots[-1]["timestamp_sec"]) + 0.8
    r_start = round(max(0.0, min(duration_sec, r_start)), 3)
    r_end = round(max(r_start, min(duration_sec, r_end)), 3)

    cv_shots = [
        {
            "shot_number": i + 1,
            "timestamp_sec": round(float(s["timestamp_sec"]), 3),
            "player_label": str(s["player_label"]),
            "shot_type": str(s["shot_type"]),
            "quality_score": float(s.get("quality_score", 6.5)),
            "is_unforced_error": bool(s.get("is_unforced_error", False)),
            "contact_posture": str(s.get("contact_posture", "mid")),
            "notes": str(s.get("notes", "")),
        }
        for i, s in enumerate(prepared_shots)
    ]
    cv_result = {
        "rally_start_sec": r_start,
        "rally_end_sec": r_end,
        "shots": cv_shots,
        "_model_used": "cv_deterministic_v4",
    }
    return cv_result, prepared_shots
