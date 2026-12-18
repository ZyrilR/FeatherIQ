"""Unit tests for FeatherIQ Vision AI accuracy fixes (pure NumPy + OpenCV)."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple
from unittest.mock import patch

import cv2
import numpy as np
import torch

from pipeline import (
    COCO_LEFT_ANKLE,
    COCO_LEFT_HIP,
    COCO_LEFT_SHOULDER,
    COCO_LEFT_WRIST,
    COCO_RIGHT_ANKLE,
    COCO_RIGHT_HIP,
    COCO_RIGHT_SHOULDER,
    COCO_RIGHT_WRIST,
    FlightArc,
    ShotEvent,
    _appearance_distance,
    _assign_zone_slots,
    _extract_player_geometry,
    _extract_pose_landmarks,
    _extract_torso_descriptor,
    _fit_gravity_ballistic_arc,
    _is_occluded_by_near_player,
    _is_valid_far_court_detection,
    _detect_corridor_motion_peak,
    _resolve_calibration_points,
    _select_cfr_fps,
    analyze_video,
    build_ballistic_arcs,
    build_court_airspace_polygon,
    build_homography,
    build_player_crop_bbox,
    build_shot_events,
    calibrate_camera_pinhole,
    compute_doubles_formation_stats,
    compute_minimap_shuttle_positions,
    detect_rally_hits,
    draw_hud,
    has_audio_track,
    invert_homography,
    needs_worker_normalization,
    normalize_input_video_if_needed,
    pinhole_ppm_at_y,
    probe_video_stream,
    project_to_image,
    rescue_blurred_shuttle_candidates,
    segment_rally_hits_state_machine,
    solve_shuttle_launch_physics,
    stitch_court_tracklets,
    validate_homography,
)
from tracknet import TrackNetV3ShuttleTracker, YoloBallDetector, fuse_shuttle_candidates


class PlayerGeometryTests(unittest.TestCase):
    def test_lunge_ankle_weighting_keeps_box_bottom_y(self) -> None:
        box = np.array([100.0, 200.0, 320.0, 520.0], dtype=np.float32)
        kpts_xy = np.zeros((17, 2), dtype=np.float32)
        kpts_conf = np.zeros(17, dtype=np.float32)

        # Wide lunge to the right: planted right ankle low & near right edge, trail left ankle behind
        kpts_xy[COCO_LEFT_ANKLE] = [145.0, 480.0]
        kpts_conf[COCO_LEFT_ANKLE] = 0.70
        kpts_xy[COCO_RIGHT_ANKLE] = [290.0, 515.0]
        kpts_conf[COCO_RIGHT_ANKLE] = 0.90

        foot_x, foot_y, _, _ = _extract_player_geometry(box, kpts_xy, kpts_conf)
        self.assertEqual(foot_y, 520.0)
        # Box midpoint is 210.0; ankle-weighted foot_x should shift decisively toward 290.0
        self.assertGreater(foot_x, 225.0)
        self.assertLessEqual(foot_x, 320.0 - 0.08 * 220.0 + 1e-6)

    def test_single_ankle_blend_and_fallback(self) -> None:
        box = np.array([100.0, 200.0, 300.0, 500.0], dtype=np.float32)
        kpts_xy = np.zeros((17, 2), dtype=np.float32)
        kpts_conf = np.zeros(17, dtype=np.float32)

        kpts_xy[COCO_RIGHT_ANKLE] = [260.0, 490.0]
        kpts_conf[COCO_RIGHT_ANKLE] = 0.85
        foot_x, foot_y, _, _ = _extract_player_geometry(box, kpts_xy, kpts_conf)
        self.assertEqual(foot_y, 500.0)
        self.assertAlmostEqual(foot_x, 0.75 * 260.0 + 0.25 * 200.0, places=4)

        # Low-confidence ankles fall back to box center
        kpts_conf[COCO_RIGHT_ANKLE] = 0.10
        fb_x, fb_y, _, _ = _extract_player_geometry(box, kpts_xy, kpts_conf)
        self.assertEqual(fb_x, 200.0)
        self.assertEqual(fb_y, 500.0)


class FarZoneAndSpectatorTests(unittest.TestCase):
    def test_iou_containment_occlusion_check(self) -> None:
        near_boxes = [(300.0, 220.0, 520.0, 720.0)]
        # Foreground torso fragment detected inside near player's upper body
        torso_frag = (340.0, 260.0, 440.0, 430.0)
        self.assertTrue(_is_occluded_by_near_player(torso_frag, near_boxes))

        # Genuine far player standing to the side behind net
        clear_far = (580.0, 280.0, 640.0, 410.0)
        self.assertFalse(_is_occluded_by_near_player(clear_far, near_boxes))

    def test_std_spectator_rejection_and_distinct_slot_pairing(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        def _det(fx: float, fy: float, bh: float = 95.0, conf: float = 0.85) -> Dict:
            return {
                "foot_px": (int(round(fx)), int(round(fy))),
                "foot_xy": (fx, fy),
                "court_m": (3.0, 3.0),
                "box_h": bh,
                "conf": conf,
                "racket_pts_px": [(fx, fy - 0.6 * bh)],
                "racket_box_px": (fx - 20.0, fy - bh, fx + 20.0, fy),
            }

        # 80-frame stationary back-fence spectator (long tracklet, near-zero std)
        spectator_trk = [(f, _det(640.0 + 0.3 * math.sin(f * 0.2), 345.0)) for f in range(80)]
        # Two active far players moving across court
        p3_trk = [(f, _det(450.0 + 18.0 * math.sin(f * 0.25), 370.0 + 6.0 * math.cos(f * 0.2))) for f in range(50)]
        p4_trk = [(f, _det(800.0 - 16.0 * math.sin(f * 0.25), 372.0 + 5.0 * math.sin(f * 0.2))) for f in range(50)]

        frames_out, _ = _assign_zone_slots(
            [spectator_trk, p3_trk, p4_trk],
            ["P3", "P4"],
            n_frames=80,
            min_travel_px=20.0,
            default_positions_m={"P3": (1.6, 3.0), "P4": (4.5, 3.0)},
            H_inv=H_inv,
            max_interp_gap=15,
            min_std_px=6.0,
        )
        # Active frames 0..49 should stay on P3 (~450) and P4 (~800), never jumping to spectator at 640
        for f in range(10, 45):
            self.assertIn("P3", frames_out[f])
            self.assertIn("P4", frames_out[f])
            self.assertLess(frames_out[f]["P3"]["foot_px"][0], 500)
            self.assertGreater(frames_out[f]["P4"]["foot_px"][0], 750)

        # Duplicate overlapping detections on one frame must not collapse P3 & P4 onto same X
        dup_a = [(f, _det(460.0 + f * 0.8, 370.0, bh=100.0, conf=0.9)) for f in range(30)]
        dup_b = [(f, _det(468.0 + f * 0.8, 372.0, bh=100.0, conf=0.85)) for f in range(30)]
        frames_dup, _ = _assign_zone_slots(
            [dup_a, dup_b],
            ["P3", "P4"],
            n_frames=30,
            min_travel_px=10.0,
            default_positions_m={"P3": (1.6, 3.0), "P4": (4.5, 3.0)},
            H_inv=H_inv,
            max_interp_gap=5,
            min_std_px=3.0,
        )
        # Only one slot should be populated per frame when detections are within 0.35 * box_h
        self.assertEqual(len(frames_dup[15]), 1)


class ShuttleBallisticAndRescueTests(unittest.TestCase):
    def test_linear_x_and_nonnegative_gravity_y(self) -> None:
        # 8 noisy observations that would bend X sideways if deg_x=2 were enabled
        obs = [
            (0, 400.0, 320.0, 0.9),
            (1, 422.0, 290.0, 0.9),
            (2, 439.0, 266.0, 0.9),
            (3, 466.0, 248.0, 0.9),
            (4, 480.0, 236.0, 0.9),
            (5, 502.0, 230.0, 0.9),
            (6, 518.0, 231.0, 0.9),
            (7, 540.0, 238.0, 0.9),
        ]
        res = _fit_gravity_ballistic_arc(obs, fps=30.0, frame_w=1280, arc_id=1)
        self.assertIsNotNone(res)
        assert res is not None
        arc, _ = res
        self.assertEqual(arc.cx_poly[0], 0.0)
        self.assertGreaterEqual(arc.cy_poly[0], 0.0)

    def test_corridor_motion_peak_and_video_rescue(self) -> None:
        h, w = 240, 320
        prev_g = np.full((h, w), 35, dtype=np.uint8)
        curr_g = np.full((h, w), 35, dtype=np.uint8)
        next_g = np.full((h, w), 35, dtype=np.uint8)

        # Static bright floodlight across all 3 frames inside ROI (must be ignored)
        for img in (prev_g, curr_g, next_g):
            cv2.circle(img, (150, 100), 5, 250, -1)

        # Transient blurred shuttle streak only in curr_g
        cv2.line(curr_g, (168, 120), (176, 122), 185, 3)

        peak = _detect_corridor_motion_peak(prev_g, curr_g, next_g, (170.0, 120.0), radius_px=28)
        self.assertIsNotNone(peak)
        assert peak is not None
        self.assertAlmostEqual(peak[0], 172.0, delta=4.0)
        self.assertAlmostEqual(peak[1], 121.0, delta=4.0)

        # Test end-to-end rescue_blurred_shuttle_candidates on a tiny temporary mp4
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = Path(tmpdir) / "shuttle_gap.mp4"
            writer = cv2.VideoWriter(
                str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
            )
            for f in range(8):
                frame = np.full((h, w, 3), 35, dtype=np.uint8)
                sx = 80 + f * 18
                sy = 120 - 4 * f
                cv2.line(frame, (sx - 4, sy), (sx + 4, sy), (210, 210, 210), 3)
                writer.write(frame)
            writer.release()

            # Drop frame 3 and extension frame 6 from initial detections
            cands: List[List[Tuple[float, float, float]]] = [
                [(80.0, 120.0, 0.9)],
                [(98.0, 116.0, 0.9)],
                [(116.0, 112.0, 0.9)],
                [],
                [(152.0, 104.0, 0.9)],
                [(170.0, 100.0, 0.9)],
                [],
                [],
            ]
            arc = FlightArc(
                arc_id=1,
                start_f=0,
                end_f=5,
                start_xy=(80.0, 120.0),
                end_xy=(170.0, 100.0),
                vx_start=18.0,
                vy_start=-4.0,
                vx_end=18.0,
                vy_end=-4.0,
                peak_px_per_sec=550.0,
                arc_rise_px=0.0,
                mean_conf=0.9,
                cx_poly=(0.0, 18.0, 80.0),
                cy_poly=(0.0, -4.0, 120.0),
                poly_f0=0,
            )
            updated, rescued_n = rescue_blurred_shuttle_candidates(
                vid_path, cands, [arc], fps=30.0, frame_w=w, frame_h=h
            )
            self.assertGreaterEqual(rescued_n, 2)
            self.assertTrue(len(updated[3]) >= 1)
            self.assertTrue(len(updated[6]) >= 1)

    def test_tracknet_chunk_frame_weights(self) -> None:
        seq_len = 8
        weights = [TrackNetV3ShuttleTracker._chunk_frame_weight(i, seq_len) for i in range(seq_len)]
        self.assertEqual(weights, [0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.25])
        # Overlapping frame where chunk 0 edge (0.25) predicts 0 and chunk 1 interior (1.0) predicts 200
        blended = (0.25 * 0.0 + 1.0 * 200.0) / (0.25 + 1.0)
        self.assertEqual(blended, 160.0)


class RallyHitAndSpeedBlendTests(unittest.TestCase):
    def test_clip_start_mid_flight_skip_and_serve_guard(self) -> None:
        # Arc 0 starts at frame 0 far from any player racket; Arc 1 rebounds from P3's racket
        arc0 = FlightArc(
            arc_id=1,
            start_f=0,
            end_f=10,
            start_xy=(640.0, 260.0),
            end_xy=(500.0, 320.0),
            vx_start=-14.0,
            vy_start=6.0,
            vx_end=-14.0,
            vy_end=8.0,
            peak_px_per_sec=480.0,
            arc_rise_px=12.0,
            mean_conf=0.85,
        )
        arc1 = FlightArc(
            arc_id=2,
            start_f=12,
            end_f=30,
            start_xy=(500.0, 320.0),
            end_xy=(760.0, 480.0),
            vx_start=15.0,
            vy_start=9.0,
            vx_end=15.0,
            vy_end=12.0,
            peak_px_per_sec=620.0,
            arc_rise_px=8.0,
            mean_conf=0.90,
        )
        pts: List[Tuple[float, float] | None] = [None] * 40
        for f in range(0, 11):
            pts[f] = (640.0 - 14.0 * f, 260.0 + 6.0 * f)
        for f in range(12, 31):
            pts[f] = (500.0 + 15.0 * (f - 12), 320.0 + 9.0 * (f - 12))

        frame_players: List[Dict[str, Dict]] = []
        for _ in range(40):
            frame_players.append(
                {
                    "P1": {
                        "foot_px": (320, 620),
                        "court_m": (1.8, 10.5),
                        "box_h": 220.0,
                        "racket_pts_px": [(330.0, 480.0)],
                        "swing_px": 2.0,
                    },
                    "P3": {
                        "foot_px": (495, 375),
                        "court_m": (2.2, 2.5),
                        "box_h": 95.0,
                        "racket_pts_px": [(500.0, 322.0)],
                        "swing_px": 18.0,
                    },
                }
            )

        hits = detect_rally_hits(
            [arc0, arc1],
            pts,
            frame_players,
            fps=30.0,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
        )
        # Clip-start mid-flight fragment arc0 should be skipped, leaving the rebound at ~frame 11
        self.assertEqual(len(hits), 1)
        self.assertGreaterEqual(hits[0][0], 10)

        # Guard Serve label on clip-start downward drive
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        downward_arc = FlightArc(
            arc_id=1,
            start_f=0,
            end_f=18,
            start_xy=(350.0, 420.0),
            end_xy=(760.0, 330.0),
            vx_start=22.0,
            vy_start=2.5,
            vx_end=20.0,
            vy_end=4.0,
            peak_px_per_sec=280.0,
            arc_rise_px=15.0,
            mean_conf=0.9,
        )
        shots = build_shot_events(
            [(0, "P1"), (18, "P3")],
            pts,
            frame_players,
            H,
            H_inv,
            fps=30.0,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={0: downward_arc},
        )
        self.assertNotEqual(shots[0].shot_type, "Serve")

    def test_smooth_speed_drag_blend_across_threshold(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        speeds: List[float] = []
        for end_f in (12, 14, 15, 16, 18, 20):
            pts = [(640.0, 450.0) if f <= end_f else None for f in range(25)]
            players = [
                {
                    "P1": {"court_m": (2.0, 10.5)},
                    "P3": {"court_m": (4.0, 2.5)},
                }
                for _ in range(25)
            ]
            arc = FlightArc(
                arc_id=1,
                start_f=0,
                end_f=end_f,
                start_xy=(640.0, 450.0),
                end_xy=(640.0, 340.0),
                vx_start=0.0,
                vy_start=-5.0,
                vx_end=0.0,
                vy_end=2.0,
                peak_px_per_sec=120.0,
                arc_rise_px=18.0,
                mean_conf=0.9,
            )
            ev = build_shot_events(
                [(0, "P1"), (end_f, "P3")],
                pts,
                players,
                H,
                H_inv,
                fps=30.0,
                frame_h=720,
                frame_w=1280,
                arc_by_hit={0: arc},
            )
            speeds.append(ev[0].speed_kmh)

        # Monotonically non-increasing as flight duration increases (no discontinuous spike)
        for i in range(len(speeds) - 1):
            self.assertGreaterEqual(speeds[i], speeds[i + 1])


class CalibrationGeometryTests(unittest.TestCase):
    def test_cropped_and_custom_calibration_geometry(self) -> None:
        c1 = [[0.20, 0.30], [0.80, 0.30], [0.95, 0.95], [0.05, 0.95]]
        H1 = build_homography(c1, 1280, 720, calibration_preset="cropped_near_doubles")
        H1_inv = invert_homography(H1, calibration_preset="cropped_near_doubles")
        poly1 = build_court_airspace_polygon(H1_inv, 1280, 720)
        crop1 = build_player_crop_bbox(H1_inv, 1280, 720)
        self.assertGreaterEqual(len(poly1), 6)
        self.assertGreater(crop1[2] - crop1[0], 64)
        self.assertGreater(crop1[3] - crop1[1], 64)

        custom = [
            [0.25, 0.28, 0.0, 0.0],
            [0.75, 0.28, 6.1, 0.0],
            [0.88, 0.78, 6.1, 8.68],
            [0.12, 0.78, 0.0, 8.68],
        ]
        _, dst2 = _resolve_calibration_points(custom, 1280, 720, calibration_preset="custom")
        H2 = build_homography(custom, 1280, 720, calibration_preset="custom")
        H2_inv = invert_homography(H2, calibration_preset="custom", dst_coords=dst2)
        poly2 = build_court_airspace_polygon(H2_inv, 1280, 720)
        self.assertGreaterEqual(len(poly2), 6)


class ReIdZoneGatingAndTaxonomyTests(unittest.TestCase):
    @staticmethod
    def _make_jersey_desc(bgr_color: Tuple[int, int, int]) -> np.ndarray:
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[:, :] = bgr_color
        box = np.array([40.0, 20.0, 140.0, 180.0], dtype=np.float32)
        desc = _extract_torso_descriptor(img, box, None, None)
        assert desc is not None
        return desc

    @staticmethod
    def _make_det(
        fx: float,
        fy: float,
        bh: float = 200.0,
        conf: float = 0.9,
        torso_hist: np.ndarray | None = None,
        court_m: Tuple[float, float] = (3.0, 10.0),
    ) -> Dict:
        return {
            "foot_px": (int(round(fx)), int(round(fy))),
            "foot_xy": (fx, fy),
            "court_m": court_m,
            "box_h": bh,
            "box_xyxy": (fx - 0.25 * bh, fy - bh, fx + 0.25 * bh, fy),
            "conf": conf,
            "racket_pts_px": [(fx, fy - 0.65 * bh)],
            "racket_box_px": (fx - 0.3 * bh, fy - bh, fx + 0.3 * bh, fy - 0.2 * bh),
            "torso_hist": torso_hist,
        }

    def test_jersey_appearance_prevents_swap_during_doubles_crossing_and_edge_dropout(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        yellow_desc = self._make_jersey_desc((20, 220, 240))  # Bright yellow BGR
        blue_white_desc = self._make_jersey_desc((235, 160, 90))  # Blue-white BGR
        self.assertGreater(_appearance_distance(yellow_desc, blue_white_desc), 0.30)
        self.assertLess(_appearance_distance(yellow_desc, yellow_desc), 1e-4)

        p1_trk: List[Tuple[int, Dict]] = []
        p2_trk: List[Tuple[int, Dict]] = []
        # Frames 0..29: P1 (yellow) crosses from left (420) to right (780),
        # P2 (blue-white) crosses from right (840) to left (460)
        for f in range(30):
            u = f / 29.0
            x1 = 420.0 + u * 360.0
            x2 = 840.0 - u * 380.0
            p1_trk.append((f, self._make_det(x1, 610.0, torso_hist=yellow_desc, court_m=(1.5 + 3.0 * u, 10.5))))
            p2_trk.append((f, self._make_det(x2, 625.0, torso_hist=blue_white_desc, court_m=(4.5 - 3.0 * u, 10.5))))

        # Frames 30..49: P1 drops out off-screen; only P2 (blue-white) remains visible at X=460
        for f in range(30, 50):
            p2_trk.append((f, self._make_det(460.0 + (f - 30) * 1.5, 625.0, torso_hist=blue_white_desc, court_m=(1.8, 10.5))))

        frames_out, _ = _assign_zone_slots(
            [p1_trk, p2_trk],
            ["P1", "P2"],
            n_frames=50,
            min_travel_px=20.0,
            default_positions_m={"P1": (1.6, 10.4), "P2": (4.5, 10.4)},
            H_inv=H_inv,
            max_interp_gap=6,
            min_std_px=5.0,
        )
        # After crossing (frame 28): P1 stayed on yellow (~768), P2 stayed on blue-white (~473)
        self.assertIn("P1", frames_out[28])
        self.assertIn("P2", frames_out[28])
        self.assertGreater(frames_out[28]["P1"]["foot_px"][0], 700)
        self.assertLess(frames_out[28]["P2"]["foot_px"][0], 540)

        # During P1 edge dropout (frame 46): lone blue-white player stays P2, never stolen by P1
        self.assertIn("P2", frames_out[46])
        self.assertNotIn("P1", frames_out[46])

    def test_front_back_doubles_partners_not_collapsed_on_same_x(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        front_trk = [(f, self._make_det(640.0 + f * 0.6, 520.0, bh=180.0, court_m=(3.0, 8.2))) for f in range(25)]
        back_trk = [(f, self._make_det(646.0 - f * 0.5, 665.0, bh=220.0, court_m=(3.1, 11.8))) for f in range(25)]

        frames_out, _ = _assign_zone_slots(
            [front_trk, back_trk],
            ["P1", "P2"],
            n_frames=25,
            min_travel_px=5.0,
            default_positions_m={"P1": (1.6, 10.4), "P2": (4.5, 10.4)},
            H_inv=H_inv,
            max_interp_gap=5,
            min_std_px=1.0,
        )
        self.assertIn("P1", frames_out[12])
        self.assertIn("P2", frames_out[12])

    def test_near_far_zone_boundaries_and_jumping_leg_occlusion(self) -> None:
        near_boxes = [(400.0, 260.0, 560.0, 620.0)]
        # Jumping near player's leg/short fragment detected as a far candidate with no upper keypoints
        leg_slice = (430.0, 390.0, 520.0, 480.0)
        self.assertTrue(
            _is_occluded_by_near_player(
                leg_slice,
                near_boxes,
                foot_x=475.0,
                has_upper_kpts=False,
            )
        )

        # Verify _extract_pose_landmarks captures overhead wrist & underhand landmarks accurately
        box = np.array([400.0, 250.0, 520.0, 550.0], dtype=np.float32)
        kxy = np.zeros((17, 2), dtype=np.float32)
        kcf = np.zeros(17, dtype=np.float32)
        kxy[COCO_LEFT_SHOULDER] = [430.0, 310.0]
        kxy[COCO_RIGHT_SHOULDER] = [490.0, 312.0]
        kxy[COCO_LEFT_HIP] = [435.0, 405.0]
        kxy[COCO_RIGHT_HIP] = [485.0, 405.0]
        kxy[COCO_RIGHT_WRIST] = [495.0, 240.0]
        kcf[[COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER, COCO_LEFT_HIP, COCO_RIGHT_HIP, COCO_RIGHT_WRIST]] = 0.9
        lm = _extract_pose_landmarks(box, kxy, kcf)
        self.assertEqual(lm["has_upper_kpts"], 1.0)
        self.assertLess(lm["min_wrist_y"], lm["shoulder_y"])

    def test_low_backhand_serve_detected_at_60fps(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        fps = 60.0
        n_frames = 60

        pts: List[Tuple[float, float] | None] = [None] * n_frames
        for f in range(2, 46):
            u = (f - 2) / 43.0
            pts[f] = (740.0 - u * 210.0, 480.0 - 55.0 * math.sin(math.pi * u) - u * 140.0)

        players: List[Dict[str, Dict]] = []
        for _ in range(n_frames):
            players.append(
                {
                    "P2": {
                        "foot_px": (740, 570),
                        "foot_xy": (740.0, 570.0),
                        "court_m": (4.0, 8.9),
                        "box_h": 210.0,
                        "racket_pts_px": [(740.0, 480.0)],
                        "pose_landmarks": {
                            "shoulder_y": 405.0,
                            "hip_y": 470.0,
                            "knee_y": 515.0,
                            "min_wrist_y": 460.0,
                            "max_wrist_y": 485.0,
                            "box_h": 210.0,
                            "has_upper_kpts": 1.0,
                        },
                    },
                    "P3": {
                        "foot_px": (530, 355),
                        "foot_xy": (530.0, 355.0),
                        "court_m": (2.3, 4.7),
                        "box_h": 110.0,
                        "racket_pts_px": [(530.0, 315.0)],
                    },
                }
            )

        serve_arc = FlightArc(
            arc_id=1,
            start_f=2,
            end_f=45,
            start_xy=(740.0, 480.0),
            end_xy=(530.0, 340.0),
            vx_start=-4.8,
            vy_start=-2.5,
            vx_end=-4.8,
            vy_end=1.8,
            peak_px_per_sec=320.0,
            arc_rise_px=45.0,
            mean_conf=0.9,
        )
        shots = build_shot_events(
            [(2, "P2"), (45, "P3")],
            pts,
            players,
            H,
            H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={2: serve_arc},
        )
        self.assertEqual(shots[0].shot_type, "Serve")
        self.assertLessEqual(shots[0].speed_kmh, 115.0)

    def test_no_phantom_shot_double_count_or_dead_time_ghost_shots(self) -> None:
        fps = 60.0
        n_frames = 220
        pts: List[Tuple[float, float] | None] = [None] * n_frames
        for f in range(2, 37):
            pts[f] = (750.0 - (f - 2) * 6.0, 470.0 - (f - 2) * 4.0)
        for f in range(42, 76):
            pts[f] = (540.0 + (f - 42) * 6.0, 330.0 + (f - 42) * 4.5)
        for f in range(82, 121):
            pts[f] = (740.0 - (f - 82) * 2.5, 480.0 - 40.0 * math.sin(math.pi * (f - 82) / 38.0) + (f - 82) * 1.0)
        # Post-rally dead-ball tiny walking fragment far from racket swing
        for f in range(200, 204):
            pts[f] = (640.0 + (f - 200) * 8.0, 460.0 - (f - 200) * 3.0)

        players: List[Dict[str, Dict]] = []
        for f in range(n_frames):
            p_map: Dict[str, Dict] = {
                "P2": {
                    "foot_px": (750, 570),
                    "court_m": (4.0, 9.0),
                    "box_h": 200.0,
                    "racket_pts_px": [(750.0, 475.0)],
                    "swing_px": 15.0 if f in (2, 82) else 1.0,
                },
                "P3": {
                    "foot_px": (540, 360),
                    "court_m": (2.2, 3.5),
                    "box_h": 110.0,
                    "racket_pts_px": [(540.0, 325.0)],
                    "swing_px": 12.0 if f == 42 else 1.0,
                },
            }
            if f >= 180:
                # Walking away after rally ends
                p_map["P2"]["foot_px"] = (980, 620)
                p_map["P2"]["racket_pts_px"] = [(980.0, 540.0)]
                p_map["P3"]["foot_px"] = (420, 355)
                p_map["P3"]["racket_pts_px"] = [(420.0, 315.0)]
            players.append(p_map)

        arcs = [
            FlightArc(1, 2, 36, (750.0, 470.0), (540.0, 330.0), -6.0, -4.0, -6.0, -2.0, 430.0, 28.0, 0.9),
            FlightArc(2, 42, 75, (540.0, 330.0), (740.0, 480.0), 6.0, 4.5, 6.0, 5.5, 450.0, 14.0, 0.9),
            FlightArc(3, 82, 120, (740.0, 480.0), (640.0, 520.0), -2.5, -3.0, -2.5, 2.5, 320.0, 40.0, 0.85),
            FlightArc(4, 200, 203, (640.0, 460.0), (664.0, 451.0), 8.0, -3.0, 8.0, -2.5, 290.0, 2.0, 0.65),
        ]
        hits = detect_rally_hits(
            arcs, pts, players, fps=fps, frame_w=1280, frame_h=720, match_format="doubles", far_corridor_x=(400.0, 880.0)
        )
        # Only the 3 real rally strokes should be counted; post-rally ghost blob must be rejected
        self.assertEqual(len(hits), 3)
        self.assertTrue(all(hf < 150 for (hf, _, _, _) in hits))

    def test_pose_gates_out_underhand_smash_and_caps_speed(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        fps = 60.0
        n_frames = 35
        pts = [(640.0, 340.0) if f <= 20 else None for f in range(n_frames)]
        players = [
            {
                "P3": {
                    "foot_px": (640, 365),
                    "foot_xy": (640.0, 365.0),
                    "court_m": (3.0, 4.2),
                    "box_h": 110.0,
                    "pose_landmarks": {
                        "shoulder_y": 290.0,
                        "hip_y": 325.0,
                        "knee_y": 345.0,
                        "min_wrist_y": 332.0,
                        "max_wrist_y": 342.0,
                        "box_h": 110.0,
                        "has_upper_kpts": 1.0,
                    },
                },
                "P1": {
                    "foot_px": (640, 610),
                    "foot_xy": (640.0, 610.0),
                    "court_m": (3.0, 9.6),
                    "box_h": 210.0,
                },
            }
            for _ in range(n_frames)
        ]
        # Fast short arc that without pose gating would try to trigger Smash
        fast_low_arc = FlightArc(
            arc_id=1,
            start_f=0,
            end_f=16,
            start_xy=(640.0, 340.0),
            end_xy=(640.0, 480.0),
            vx_start=0.0,
            vy_start=2.0,
            vx_end=0.0,
            vy_end=3.0,
            peak_px_per_sec=900.0,
            arc_rise_px=10.0,
            mean_conf=0.9,
        )
        shots = build_shot_events(
            [(0, "P3"), (16, "P1")],
            pts,
            players,
            H,
            H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={0: fast_low_arc},
        )
        self.assertEqual(shots[0].contact_posture, "underhand")
        self.assertNotEqual(shots[0].shot_type, "Smash")
        self.assertLessEqual(shots[0].speed_kmh, 138.0)

    def test_seven_shot_taxonomy_lift_clear_net_drop_drive_smash(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        fps = 30.0

        def _classify_single(
            start_m: Tuple[float, float],
            end_m: Tuple[float, float],
            dt_frames: int,
            arc: FlightArc,
            posture: str,
        ) -> str:
            n_f = dt_frames + 15
            pts = [arc.start_xy if f == 5 else (arc.end_xy if f == 5 + dt_frames else None) for f in range(n_f)]
            lm = (
                {"shoulder_y": 380.0, "hip_y": 460.0, "knee_y": 510.0, "min_wrist_y": 350.0, "max_wrist_y": 390.0, "box_h": 200.0, "has_upper_kpts": 1.0}
                if posture == "overhead"
                else {"shoulder_y": 380.0, "hip_y": 460.0, "knee_y": 510.0, "min_wrist_y": 440.0, "max_wrist_y": 480.0, "box_h": 200.0, "has_upper_kpts": 1.0}
            )
            players = [
                {
                    "P1": {"foot_px": (640, 560), "foot_xy": (640.0, 560.0), "court_m": start_m, "box_h": 200.0, "pose_landmarks": lm},
                    "P3": {"foot_px": (640, 350), "foot_xy": (640.0, 350.0), "court_m": end_m, "box_h": 110.0},
                }
                for _ in range(n_f)
            ]
            # Place a dummy shot 100 frames earlier (actually idx=1 via two hits separated by 10 frames so Serve isn't triggered)
            ev = build_shot_events(
                [(0, "P3"), (5, "P1"), (5 + dt_frames, "P3")],
                pts,
                players,
                H,
                H_inv,
                fps=fps,
                frame_h=720,
                frame_w=1280,
                arc_by_hit={5: arc},
            )
            return ev[1].shot_type

        # 1) Lift: underhand high defensive shot from front court to deep backcourt
        lift_arc = FlightArc(1, 5, 38, (640.0, 480.0), (640.0, 220.0), 0.0, -7.0, 0.0, 4.0, 260.0, 55.0, 0.9)
        self.assertEqual(_classify_single((3.0, 8.2), (3.0, 1.5), 33, lift_arc, "underhand"), "Lift")

        # 2) Clear: overhead high deep shot
        clear_arc = FlightArc(2, 5, 42, (640.0, 520.0), (640.0, 220.0), 0.0, -8.0, 0.0, 4.5, 300.0, 62.0, 0.9)
        self.assertEqual(_classify_single((3.0, 11.2), (3.0, 1.2), 37, clear_arc, "overhead"), "Clear")

        # 3) Net: front-to-front soft tight shot
        net_arc = FlightArc(3, 5, 21, (640.0, 440.0), (640.0, 390.0), 0.0, -2.0, 0.0, 1.5, 110.0, 18.0, 0.9)
        self.assertEqual(_classify_single((3.0, 7.8), (3.0, 5.4), 16, net_arc, "underhand"), "Net")

        # 4) Drop: overhead soft downward shot from rear to front
        drop_arc = FlightArc(4, 5, 30, (640.0, 520.0), (640.0, 400.0), 0.0, -1.5, 0.0, 3.0, 180.0, 16.0, 0.9)
        self.assertEqual(_classify_single((3.0, 11.5), (3.0, 5.1), 25, drop_arc, "overhead"), "Drop")

        # 5) Drive: fast flat mid-court exchange (~0.27s across 5.5m)
        drive_arc = FlightArc(5, 5, 13, (640.0, 460.0), (640.0, 360.0), 2.0, -0.5, 2.0, 0.8, 480.0, 10.0, 0.9)
        self.assertEqual(_classify_single((2.5, 9.2), (3.5, 3.8), 8, drive_arc, "overhead"), "Drive")

        # 6) Smash: fast steep overhead attack
        smash_arc = FlightArc(6, 5, 13, (640.0, 450.0), (640.0, 360.0), 0.0, 3.5, 0.0, 4.5, 680.0, 6.0, 0.9)
        self.assertEqual(_classify_single((3.0, 10.4), (3.0, 3.2), 8, smash_arc, "overhead"), "Smash")

    def test_doubles_formation_stats(self) -> None:
        frames: List[Dict[str, Dict]] = [
            {"P1": {"court_m": (3.0, 7.8)}, "P2": {"court_m": (3.2, 11.2)}},   # front-back (dy=3.4, dx=0.2)
            {"P1": {"court_m": (1.5, 10.0)}, "P2": {"court_m": (4.6, 10.2)}},  # side-by-side (dx=3.1, dy=0.2)
            {"P1": {"court_m": (3.0, 9.5)}, "P2": {"court_m": (3.4, 9.8)}},    # bunched (dist=0.5)
            {"P1": {"court_m": (1.6, 10.1)}, "P2": {"court_m": (4.5, 10.3)}},  # side-by-side
        ]
        stats = compute_doubles_formation_stats(frames)
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["front_back_pct"], 25.0)
        self.assertEqual(stats["side_by_side_pct"], 50.0)
        self.assertEqual(stats["bunched_pct"], 25.0)

    def test_far_court_gate_rejects_background_court_and_keeps_diagonal_sideline_player(self) -> None:
        # Off-center diagonal low-angle cropped calibration matching real rear-left camera
        corners = [[0.445, 0.478], [0.725, 0.478], [0.830, 0.680], [0.025, 0.680]]
        w, h = 1920, 1080
        H = build_homography(corners, w, h, calibration_preset="cropped_near_doubles")
        H_inv = invert_homography(H, calibration_preset="cropped_near_doubles")
        f_px, z_far_m = calibrate_camera_pinhole(H_inv, w)
        far_l = project_to_image(H_inv, 0.0, 0.0)
        far_r = project_to_image(H_inv, 6.1, 0.0)
        net_l = project_to_image(H_inv, 0.0, 6.7)
        net_r = project_to_image(H_inv, 6.1, 6.7)
        assert far_l and far_r and net_l and net_r
        far_floor_y = 0.5 * (far_l[1] + far_r[1])
        net_floor_y = 0.5 * (net_l[1] + net_r[1])

        # 1) Background-court person standing 2.5m behind our far baseline
        bg_pt = project_to_image(H_inv, 3.0, -2.5)
        assert bg_pt is not None
        bg_bh = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, 0.0) * 0.85
        self.assertIsNone(
            _is_valid_far_court_detection(
                bg_pt[0], bg_pt[1], bg_bh, H, f_px, z_far_m, far_floor_y, net_floor_y, h
            )
        )

        # 2) Real far-left player standing near the net (mx=0.8, my=5.5 -> foot_x < far_l[0] on diagonal camera)
        diag_pt = project_to_image(H_inv, 0.8, 5.5)
        assert diag_pt is not None
        self.assertLess(diag_pt[0], far_l[0])
        diag_bh = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, 5.5)
        res = _is_valid_far_court_detection(
            diag_pt[0], diag_pt[1], diag_bh, H, f_px, z_far_m, far_floor_y, net_floor_y, h
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertAlmostEqual(res[0], 0.8, delta=0.2)
        self.assertAlmostEqual(res[1], 5.5, delta=0.2)

    def test_mid_rally_missed_hit_does_not_trigger_false_serve(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        fps = 30.0
        n_frames = 120
        players = [
            {
                "P1": {"foot_px": (450, 560), "foot_xy": (450.0, 560.0), "court_m": (2.2, 9.2), "box_h": 200.0},
                "P3": {"foot_px": (640, 350), "foot_xy": (640.0, 350.0), "court_m": (3.1, 3.8), "box_h": 110.0},
            }
            for _ in range(n_frames)
        ]
        arc_late = FlightArc(2, 90, 110, (450.0, 480.0), (640.0, 340.0), 4.0, -3.5, 4.0, 1.5, 220.0, 28.0, 0.9)

        # Case A: continuous shuttle detections between hit 0 (f=0) and hit 1 (f=90) -> live rally, NOT Serve
        pts_live = [(500.0, 400.0) if f <= 110 else None for f in range(n_frames)]
        shots_live = build_shot_events(
            [(0, "P3"), (90, "P1")],
            pts_live,
            players,
            H,
            H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={90: arc_late},
        )
        self.assertNotEqual(shots_live[1].shot_type, "Serve")

        # Case B: >= 1.5s continuous None gap before hit 1 -> new rally Serve IS allowed
        pts_dead: List[Tuple[float, float] | None] = [
            (500.0, 400.0) if (f <= 20 or f >= 90) else None for f in range(n_frames)
        ]
        shots_dead = build_shot_events(
            [(0, "P3"), (90, "P1")],
            pts_dead,
            players,
            H,
            H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={90: arc_late},
        )
        self.assertEqual(shots_dead[1].shot_type, "Serve")


class R1BallFusionAndGlobalDPTests(unittest.TestCase):
    def test_fuse_shuttle_candidates_merge_boost_cap_and_unmatched(self) -> None:
        # frame_w=1000 -> merge_tol = max(12.0, 14.0) = 14.0 px
        t_cands = [
            [(500.0, 300.0, 0.70), (200.0, 200.0, 0.40)],
            [(100.0 + i * 20.0, 250.0, 0.50 + i * 0.05) for i in range(5)],
        ]
        y_cands = [
            [(506.0, 304.0, 0.80), (800.0, 350.0, 0.60)],
            [(102.0, 250.0, 0.55), (700.0, 220.0, 0.45), (750.0, 230.0, 0.35)],
        ]
        fused = fuse_shuttle_candidates(t_cands, y_cands, frame_w=1000, max_per_frame=4)
        self.assertEqual(len(fused), 2)

        # Frame 0: (500,300) and (506,304) within 14px -> confidence-weighted centroid + 0.15 boost
        f0 = fused[0]
        self.assertEqual(len(f0), 3)
        expected_x = (500.0 * 0.70 + 506.0 * 0.80) / 1.50
        expected_y = (300.0 * 0.70 + 304.0 * 0.80) / 1.50
        self.assertAlmostEqual(f0[0][0], expected_x, places=3)
        self.assertAlmostEqual(f0[0][1], expected_y, places=3)
        self.assertAlmostEqual(f0[0][2], 0.95, places=4)
        # Unmatched detections retained in descending confidence order
        self.assertEqual(f0[1], (800.0, 350.0, 0.60))
        self.assertEqual(f0[2], (200.0, 200.0, 0.40))

        # Frame 1: capped to top max_per_frame=4 sorted descending
        f1 = fused[1]
        self.assertEqual(len(f1), 4)
        for i in range(len(f1) - 1):
            self.assertGreaterEqual(f1[i][2], f1[i + 1][2])

    def test_yolo_ball_detector_area_aspect_airspace_and_floor_filters(self) -> None:
        det = YoloBallDetector.__new__(YoloBallDetector)
        det.target_classes = [0]

        # 1000x1000 frame -> area=1_000_000 -> area_ratio limit 0.004 => bw*bh <= 4000
        poly = np.array([[200.0, 100.0], [800.0, 100.0], [800.0, 700.0], [200.0, 700.0]], dtype=np.float32)
        rows = [
            # Valid shuttle inside airspace & floor: 20x20 (area_ratio=0.0004, aspect=1.0)
            [500.0, 400.0, 20.0, 20.0, 0.88, 0.0],
            # Too large: 70x70 = 4900 (area_ratio=0.0049 > 0.004)
            [500.0, 350.0, 70.0, 70.0, 0.95, 0.0],
            # Extreme aspect ratio: 50x10 = 500 (aspect=5.0 > 4.0)
            [450.0, 350.0, 50.0, 10.0, 0.92, 0.0],
            # Outside airspace polygon (x=100 < 200)
            [100.0, 350.0, 18.0, 18.0, 0.91, 0.0],
            # Below floor cutoff (cy=660 > max_floor_y_px=620)
            [500.0, 660.0, 18.0, 18.0, 0.90, 0.0],
            # Wrong class ID (cls=1 != 0)
            [520.0, 380.0, 18.0, 18.0, 0.93, 1.0],
        ]
        class _StubBoxes:
            def __init__(self, xywh_t: torch.Tensor, conf_t: torch.Tensor, cls_t: torch.Tensor) -> None:
                self.xywh = xywh_t
                self.conf = conf_t
                self.cls = cls_t

            def __len__(self) -> int:
                return int(self.xywh.shape[0])

        xywh = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
        conf = torch.tensor([r[4] for r in rows], dtype=torch.float32)
        cls_t = torch.tensor([r[5] for r in rows], dtype=torch.float32)
        stub_res = SimpleNamespace(boxes=_StubBoxes(xywh, conf, cls_t))

        kept = det._filter_result(
            stub_res,
            frame_w=1000,
            frame_h=1000,
            airspace_bbox=None,
            airspace_poly_f32=poly,
            max_floor_y_px=620,
        )
        self.assertEqual(kept, [(500.0, 400.0, 0.88)])

    def test_global_dp_suppresses_stationary_blobs_and_bridges_blur_gaps(self) -> None:
        # Test across high-fps badminton tiers (57.5 fps and 120 fps) with 0.28s blur gaps
        for fps, gap_sec in ((57.5, 0.28), (120.0, 0.30)):
            n_frames = int(round(fps * 1.4))
            gap_frames = int(round(fps * gap_sec))
            gap_start = int(round(fps * 0.35))
            gap_end = gap_start + gap_frames

            cands: List[List[Tuple[float, float, float]]] = [[] for _ in range(n_frames)]
            # Bright stationary ceiling light blob lasting >= 0.85s at (960, 120)
            stat_end = min(n_frames, int(round(fps * 0.95)))
            for f in range(stat_end):
                jitter = 1.5 * math.sin(f * 0.4)
                cands[f].append((960.0 + jitter, 120.0, 0.98))

            # Real flying shuttle arc from x=300..900 with a 0.28-0.30s blur gap in the middle
            flight_end = min(n_frames, int(round(fps * 0.85)))
            for f in range(2, flight_end):
                if gap_start <= f < gap_end:
                    continue
                u = (f - 2) / max(1, flight_end - 3)
                sx = 300.0 + u * 580.0
                sy = 420.0 - 110.0 * math.sin(math.pi * u)
                cands[f].append((sx, sy, 0.78))

            pts, _, arcs = build_ballistic_arcs(cands, fps=fps, frame_w=1280, frame_h=720, net_tape_y=450.0)
            # Stationary blob must NOT form any arc around (960, 120)
            for a in arcs:
                self.assertFalse(
                    abs(a.start_xy[0] - 960.0) < 25.0 and abs(a.end_xy[0] - 960.0) < 25.0,
                    f"Stationary blob formed an arc at fps={fps}: {a}",
                )
            # Real shuttle arc must bridge the blur gap into a single continuous flight arc
            self.assertGreaterEqual(len(arcs), 1)
            main_arc = max(arcs, key=lambda a: a.end_f - a.start_f)
            self.assertLessEqual(main_arc.start_f, 5)
            self.assertGreaterEqual(main_arc.end_f, flight_end - 5)
            self.assertGreater(main_arc.end_xy[0] - main_arc.start_xy[0], 450.0)
            self.assertIsNotNone(pts[2])

    def test_global_dp_5400_frames_static_distractors_and_single_frame_flashes(self) -> None:
        fps = 60.0
        n_frames = 5400
        cands: List[List[Tuple[float, float, float]]] = [[] for _ in range(n_frames)]

        static_lights = [(220.0, 120.0), (420.0, 110.0), (860.0, 115.0), (1060.0, 125.0)]
        for f in range(n_frames):
            for lx, ly in static_lights:
                cands[f].append((lx, ly, 0.95))
            if f % 2 == 0:
                # 2,700 isolated single-frame flashes scattered deterministically (no linear tracks)
                hx = abs(math.sin(f * 12.9898 + 1.7) * 43758.5453) % 1.0
                hy = abs(math.sin(f * 78.233 + 3.1) * 24634.6345) % 1.0
                fx = 100.0 + hx * 1080.0
                fy = 60.0 + hy * 600.0
                cands[f].append((fx, fy, 0.95))

        # Real 4-frame 0.22-conf shuttle arc late in the clip
        for idx, f in enumerate(range(4500, 4504)):
            cands[f].append((360.0 + idx * 38.0, 320.0 - idx * 20.0, 0.22))

        t0 = time.perf_counter()
        _, _, arcs = build_ballistic_arcs(cands, fps=fps, frame_w=1280, frame_h=720, net_tape_y=450.0)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 12.0)
        self.assertGreaterEqual(len(arcs), 1)
        for a in arcs:
            for lx, ly in static_lights:
                self.assertFalse(
                    abs(a.start_xy[0] - lx) < 25.0 and abs(a.start_xy[1] - ly) < 25.0
                    and abs(a.end_xy[0] - lx) < 25.0 and abs(a.end_xy[1] - ly) < 25.0,
                    f"Static light-bulb distractor leaked into FlightArc: {a}",
                )
        self.assertTrue(
            any(4499 <= a.start_f <= 4502 and (a.end_xy[0] - a.start_xy[0]) >= 80.0 for a in arcs),
            f"Expected 4-frame 0.22-conf real shuttle arc to be recovered, got: {arcs}",
        )


class R2RallyStateMachineTests(unittest.TestCase):
    def test_state_machine_rejects_idle_walking_and_times_out_rally_end(self) -> None:
        fps = 30.0
        n_frames = 260
        net_tape_y = 400.0
        net_floor_y = 500.0
        pts: List[Tuple[float, float] | None] = [None] * n_frames

        # 1) Pre-serve walking/ball bounce below net (frames 10..20): no net crossing, no swing
        pre_arc = FlightArc(1, 10, 20, (320.0, 540.0), (355.0, 520.0), 3.5, -2.0, 3.5, 1.0, 120.0, 8.0, 0.7)
        for f in range(10, 21):
            pts[f] = (320.0 + (f - 10) * 3.5, 540.0 - (f - 10) * 2.0)

        # 2) Valid rally start with swing-backed launch (frames 40..62) crossing net plane
        serve_arc = FlightArc(2, 40, 62, (340.0, 480.0), (680.0, 310.0), 15.0, -7.5, 15.0, 2.0, 520.0, 35.0, 0.9)
        for f in range(40, 63):
            u = (f - 40) / 22.0
            pts[f] = (340.0 + u * 340.0, 480.0 - u * 170.0)

        # 3) Opponent return (frames 66..88)
        ret_arc = FlightArc(3, 66, 88, (680.0, 310.0), (420.0, 520.0), -11.0, 9.0, -11.0, 10.0, 480.0, 12.0, 0.9)
        for f in range(66, 89):
            u = (f - 66) / 22.0
            pts[f] = (680.0 - u * 260.0, 310.0 + u * 210.0)

        # Below-net stationary shuttle on floor for > 1.0s (frames 89..130 at y=520 > net_tape_y=400)
        for f in range(89, 130):
            pts[f] = (420.0, 520.0)

        # 4) Post-rally dead fragment at frame 155..165 below net without net crossing or swing
        post_arc = FlightArc(4, 155, 165, (800.0, 560.0), (835.0, 550.0), 3.5, -1.0, 3.5, 0.5, 130.0, 4.0, 0.7)
        for f in range(155, 166):
            pts[f] = (800.0 + (f - 155) * 3.5, 560.0 - (f - 155) * 1.0)

        players: List[Dict[str, Dict]] = []
        for f in range(n_frames):
            players.append(
                {
                    "P1": {
                        "foot_px": (340, 600),
                        "court_m": (1.8, 10.2),
                        "box_h": 200.0,
                        "racket_pts_px": [(340.0, 485.0)],
                        "swing_px": 18.0 if f == 40 else 1.5,
                    },
                    "P3": {
                        "foot_px": (680, 360),
                        "court_m": (3.8, 3.2),
                        "box_h": 110.0,
                        "racket_pts_px": [(680.0, 315.0)],
                        "swing_px": 15.0 if f == 66 else 1.5,
                    },
                }
            )

        hits, intervals = segment_rally_hits_state_machine(
            [pre_arc, serve_arc, ret_arc, post_arc],
            pts,
            players,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=net_tape_y,
            net_floor_y=net_floor_y,
        )
        hit_frames = [hf for hf, _, _, _ in hits]
        self.assertEqual(len(hit_frames), 2)
        self.assertTrue(all(38 <= hf <= 90 for hf in hit_frames))
        self.assertEqual(len(intervals), 1)
        self.assertGreaterEqual(intervals[0][0], 38)
        self.assertLessEqual(intervals[0][1], 95)

    def test_state_machine_unconditional_absence_timeout_above_net(self) -> None:
        fps = 30.0
        n_frames = 140
        # Rally starts at frame 10 and last shuttle Y=220 is ABOVE net_tape_y=400, then absent > 1.5s
        pts: List[Tuple[float, float] | None] = [None] * n_frames
        arc1 = FlightArc(1, 10, 25, (350.0, 460.0), (620.0, 220.0), 18.0, -16.0, 18.0, -8.0, 520.0, 30.0, 0.9)
        for f in range(10, 26):
            u = (f - 10) / 15.0
            pts[f] = (350.0 + u * 270.0, 460.0 - u * 240.0)
        # Frames 26..89 are None (> 1.5s = 45 frames), then unrelated noise arc at frame 90..95 without swing/net
        arc2 = FlightArc(2, 90, 95, (900.0, 540.0), (925.0, 535.0), 5.0, -1.0, 5.0, 0.5, 150.0, 3.0, 0.65)
        for f in range(90, 96):
            pts[f] = (900.0 + (f - 90) * 5.0, 540.0 - (f - 90) * 1.0)

        players = [
            {
                "P1": {"foot_px": (350, 580), "court_m": (1.8, 10.0), "box_h": 200.0, "racket_pts_px": [(350.0, 465.0)], "swing_px": 16.0 if f == 10 else 1.0},
                "P3": {"foot_px": (620, 350), "court_m": (3.2, 3.0), "box_h": 110.0, "racket_pts_px": [(620.0, 310.0)], "swing_px": 1.0},
            }
            for f in range(n_frames)
        ]
        hits, intervals = segment_rally_hits_state_machine(
            [arc1, arc2],
            pts,
            players,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=400.0,
            net_floor_y=500.0,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(len(intervals), 1)
        self.assertLessEqual(intervals[0][1], 30)

    def test_state_machine_rejects_preserve_net_noise_and_post_rally_blips_and_walk_arcs(self) -> None:
        fps = 60.0
        n_frames = 540
        net_tape_y = 400.0
        net_floor_y = 500.0
        pts: List[Tuple[float, float] | None] = [None] * n_frames

        # (a) Pre-serve noise before real serve at frame 250:
        # 1) Slow net-crossing walking fragment (< 0.16 * frame_w px/s)
        pre_slow_cross = FlightArc(1, 40, 50, (500.0, 440.0), (590.0, 360.0), 9.0, -8.0, 9.0, -4.0, 150.0, 10.0, 0.75)
        for f in range(40, 51):
            u = (f - 40) / 10.0
            pts[f] = (500.0 + u * 90.0, 440.0 - u * 80.0)
        # 2) < 3 frame net-crossing spike
        pre_short_cross = FlightArc(2, 80, 82, (520.0, 440.0), (600.0, 350.0), 40.0, -45.0, 40.0, -40.0, 420.0, 5.0, 0.7)
        for f in range(80, 83):
            u = (f - 80) / 2.0
            pts[f] = (520.0 + u * 80.0, 440.0 - u * 90.0)
        # 3) 2.3 km/h slow drift arc
        pre_2kmh = FlightArc(3, 120, 150, (460.0, 460.0), (475.0, 455.0), 0.5, -0.15, 0.5, 0.1, 20.0, 2.0, 0.75)
        for f in range(120, 151):
            pts[f] = (460.0 + (f - 120) * 0.5, 460.0 - (f - 120) * 0.15)

        # Real fast serve at frame 250..278 + opponent return at 284..310
        serve_arc = FlightArc(4, 250, 278, (420.0, 480.0), (760.0, 300.0), 12.1, -6.4, 12.1, 1.5, 560.0, 42.0, 0.92)
        for f in range(250, 279):
            u = (f - 250) / 28.0
            pts[f] = (420.0 + u * 340.0, 480.0 - u * 180.0)
        ret_arc = FlightArc(5, 284, 310, (760.0, 300.0), (450.0, 510.0), -11.9, 8.1, -11.9, 9.5, 520.0, 14.0, 0.90)
        for f in range(284, 311):
            u = (f - 284) / 26.0
            pts[f] = (760.0 - u * 310.0, 300.0 + u * 210.0)

        # (b) Post-rally dead tail (311..539): isolated single-frame stray blips every 6 frames + slow below-net walking arcs
        for f in range(318, 520, 6):
            pts[f] = (640.0, 350.0)
        post_walk_1 = FlightArc(6, 430, 455, (450.0, 520.0), (468.0, 528.0), 0.72, 0.32, 0.72, 0.32, 51.0, 2.0, 0.75)
        for f in range(430, 456):
            pts[f] = (450.0 + (f - 430) * 0.72, 520.0 + (f - 430) * 0.32)
        post_walk_2 = FlightArc(7, 480, 500, (510.0, 535.0), (525.0, 540.0), 0.75, 0.25, 0.75, 0.25, 45.0, 1.5, 0.70)
        for f in range(480, 501):
            pts[f] = (510.0 + (f - 480) * 0.75, 535.0 + (f - 480) * 0.25)

        players: List[Dict[str, Dict]] = [
            {
                "P1": {
                    "foot_px": (420, 600),
                    "court_m": (2.2, 10.2),
                    "box_h": 200.0,
                    "racket_pts_px": [(420.0, 485.0)],
                    "swing_px": 18.0 if f == 250 else 1.5,
                },
                "P3": {
                    "foot_px": (760, 355),
                    "court_m": (4.2, 3.2),
                    "box_h": 110.0,
                    "racket_pts_px": [(760.0, 305.0)],
                    "swing_px": 15.0 if f == 284 else 1.5,
                },
            }
            for f in range(n_frames)
        ]

        hits, intervals = segment_rally_hits_state_machine(
            [pre_slow_cross, pre_short_cross, pre_2kmh, serve_arc, ret_arc, post_walk_1, post_walk_2],
            pts,
            players,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=net_tape_y,
            net_floor_y=net_floor_y,
        )
        hit_frames = [hf for hf, _, _, _ in hits]
        self.assertEqual(len(hit_frames), 2)
        self.assertTrue(all(248 <= hf <= 312 for hf in hit_frames))
        self.assertEqual(len(intervals), 1)
        self.assertGreaterEqual(intervals[0][0], 248)
        self.assertLessEqual(intervals[0][1], 320)

    def test_state_machine_rejects_near_waist_carry_persistent_dead_timers_and_orphan_blips(self) -> None:
        # 1) Near-court downward waist-crossing carry (straddles net_floor_y on near court, vy_start > 0, ~28 km/h)
        w_hd, h_hd = 1920, 1080
        H_low = build_homography(
            [[0.4276, 0.4621], [0.7398, 0.4633], [0.7938, 0.6806], [0.1326, 0.6416]],
            w_hd,
            h_hd,
            calibration_preset="cropped_near_doubles",
        )
        net_tape_hd = 450.0
        net_floor_hd = 590.0
        waist_carry = FlightArc(
            1, 35, 48, (900.0, 515.0), (945.0, 615.0), 3.4, 7.7, 3.4, 8.2, 480.0, 0.0, 0.85
        )
        pts_carry: List[Tuple[float, float] | None] = [None] * 120
        for f in range(35, 49):
            u = (f - 35) / 13.0
            pts_carry[f] = (900.0 + u * 45.0, 515.0 + u * 100.0)
        players_carry = [
            {
                "P2": {
                    "foot_px": (910, 760),
                    "court_m": (3.4, 9.8),
                    "box_h": 280.0,
                    "racket_pts_px": [(905.0, 560.0)],
                    "swing_px": 18.0 if 34 <= f <= 38 else 2.0,
                }
            }
            for f in range(120)
        ]
        hits_carry, iv_carry = segment_rally_hits_state_machine(
            [waist_carry],
            pts_carry,
            players_carry,
            fps=57.48,
            frame_w=w_hd,
            frame_h=h_hd,
            match_format="doubles",
            far_corridor_x=(820.0, 1420.0),
            net_tape_y=net_tape_hd,
            net_floor_y=net_floor_hd,
            H=H_low,
        )
        self.assertEqual(hits_carry, [])
        self.assertEqual(iv_carry, [])

        # 2) Persistent idle timers across intermediate rejected noise arcs (< 1.0s spacing)
        fps = 60.0
        n_f = 220
        pts_p: List[Tuple[float, float] | None] = [None] * n_f
        serve_a = FlightArc(1, 10, 35, (420.0, 480.0), (760.0, 300.0), 13.6, -7.2, 13.6, 1.0, 560.0, 40.0, 0.9)
        ret_a = FlightArc(2, 38, 60, (760.0, 300.0), (460.0, 515.0), -13.6, 9.7, -13.6, 10.5, 520.0, 12.0, 0.9)
        for f in range(10, 36):
            u = (f - 10) / 25.0
            pts_p[f] = (420.0 + u * 340.0, 480.0 - u * 180.0)
        for f in range(38, 61):
            u = (f - 38) / 22.0
            pts_p[f] = (760.0 - u * 300.0, 300.0 + u * 215.0)
        # Shuttle rests below net_tape_y=400, interrupted every 25 frames (< 1.0s) by rejected slow noise arcs
        for f in range(61, 150):
            pts_p[f] = (460.0, 520.0)
        noise_arcs = [
            FlightArc(3, 80, 86, (460.0, 520.0), (464.0, 522.0), 0.6, 0.3, 0.6, 0.3, 45.0, 0.0, 0.7),
            FlightArc(4, 108, 114, (464.0, 522.0), (468.0, 524.0), 0.6, 0.3, 0.6, 0.3, 45.0, 0.0, 0.7),
            FlightArc(5, 136, 142, (468.0, 524.0), (472.0, 526.0), 0.6, 0.3, 0.6, 0.3, 45.0, 0.0, 0.7),
            FlightArc(6, 175, 195, (500.0, 530.0), (525.0, 535.0), 1.2, 0.25, 1.2, 0.25, 85.0, 0.0, 0.75),
        ]
        players_p = [
            {
                "P1": {"foot_px": (420, 600), "court_m": (2.2, 10.2), "box_h": 200.0, "racket_pts_px": [(420.0, 485.0)], "swing_px": 18.0 if f == 10 else 1.5},
                "P3": {"foot_px": (760, 355), "court_m": (4.2, 3.2), "box_h": 110.0, "racket_pts_px": [(760.0, 305.0)], "swing_px": 16.0 if f == 38 else 1.5},
            }
            for f in range(n_f)
        ]
        hits_p, iv_p = segment_rally_hits_state_machine(
            [serve_a, ret_a, *noise_arcs],
            pts_p,
            players_p,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=400.0,
            net_floor_y=500.0,
        )
        self.assertEqual([hf for hf, _, _, _ in hits_p], [10, 36])
        self.assertEqual(len(iv_p), 1)
        self.assertLessEqual(iv_p[0][1], 65)

        # 3) Orphan 1-blip short interval (< 8 frames & < 0.14*frame_w span) pruned vs. genuine long 1-shot clear preserved
        pts_o: List[Tuple[float, float] | None] = [None] * 140
        orphan_blip = FlightArc(1, 10, 15, (580.0, 430.0), (660.0, 350.0), 16.0, -16.0, 16.0, -14.0, 360.0, 10.0, 0.85)
        for f in range(10, 16):
            u = (f - 10) / 5.0
            pts_o[f] = (580.0 + u * 80.0, 430.0 - u * 80.0)
        players_o = [
            {
                "P1": {"foot_px": (580, 560), "court_m": (2.8, 8.2), "box_h": 190.0, "racket_pts_px": [(580.0, 435.0)], "swing_px": 16.0 if f == 10 else 1.0},
            }
            for f in range(140)
        ]
        hits_o, iv_o = segment_rally_hits_state_machine(
            [orphan_blip],
            pts_o,
            players_o,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=400.0,
            net_floor_y=500.0,
        )
        self.assertEqual(hits_o, [])
        self.assertEqual(iv_o, [])

        pts_c: List[Tuple[float, float] | None] = [None] * 160
        long_clear = FlightArc(1, 10, 35, (420.0, 480.0), (740.0, 260.0), 12.8, -8.8, 12.8, 2.0, 520.0, 48.0, 0.92)
        for f in range(10, 36):
            u = (f - 10) / 25.0
            pts_c[f] = (420.0 + u * 320.0, 480.0 - u * 220.0)
        players_c = [
            {
                "P1": {"foot_px": (420, 600), "court_m": (2.2, 10.2), "box_h": 200.0, "racket_pts_px": [(420.0, 485.0)], "swing_px": 18.0 if f == 10 else 1.0},
            }
            for f in range(160)
        ]
        hits_c, iv_c = segment_rally_hits_state_machine(
            [long_clear],
            pts_c,
            players_c,
            fps=fps,
            frame_w=1280,
            frame_h=720,
            match_format="doubles",
            far_corridor_x=(400.0, 880.0),
            net_tape_y=400.0,
            net_floor_y=500.0,
        )
        self.assertEqual(len(hits_c), 1)
        self.assertEqual(len(iv_c), 1)


class R3SpeedProvenanceAndSpikeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        self.H_inv = invert_homography(self.H, calibration_preset="full_doubles")

    def test_no_38_floor_clamp_on_genuine_slow_net_shot(self) -> None:
        fps = 60.0
        n_frames = 80
        # Slow soft net shot across 1.8m in 0.70s (~9-20 km/h)
        pts: List[Tuple[float, float] | None] = [None] * n_frames
        for f in range(10, 53):
            u = (f - 10) / 42.0
            pts[f] = (640.0, 430.0 - 25.0 * u)
        players = [
            {
                "P1": {"foot_px": (640, 560), "foot_xy": (640.0, 560.0), "court_m": (3.0, 7.6), "box_h": 200.0},
                "P3": {"foot_px": (640, 360), "foot_xy": (640.0, 360.0), "court_m": (3.0, 5.8), "box_h": 110.0},
            }
            for _ in range(n_frames)
        ]
        # Give hit 0 earlier so hit 1 at frame 10 isn't classified as Serve
        slow_net_arc = FlightArc(1, 10, 52, (640.0, 430.0), (640.0, 405.0), 0.0, -0.6, 0.0, 0.4, 45.0, 12.0, 0.9)
        shots = build_shot_events(
            [(0, "P3"), (10, "P1"), (52, "P3")],
            pts,
            players,
            self.H,
            self.H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={10: slow_net_arc},
        )
        net_shot = shots[1]
        self.assertEqual(net_shot.speed_provenance, "arc")
        self.assertIsNotNone(net_shot.speed_kmh)
        assert net_shot.speed_kmh is not None
        self.assertLess(net_shot.speed_kmh, 38.0)

    def test_two_sided_neighbor_spike_rejected_before_v_trans(self) -> None:
        fps = 60.0
        n_frames = 40
        # Arc has peak_px_per_sec=0.0 so build_shot_events falls back to post-hit cleaned_pts window
        pts: List[Tuple[float, float] | None] = [(640.0, 460.0) for _ in range(n_frames)]
        for f in range(5, 25):
            pts[f] = (640.0 + (f - 5) * 1.5, 460.0 - (f - 5) * 1.5)
        # Single-frame teleport spike on frame 7 (> 85 * ppm_hit on both incoming & outgoing steps)
        pts[7] = (1260.0, 50.0)

        players = [
            {
                "P1": {"foot_px": (640, 580), "court_m": (3.0, 8.2), "box_h": 200.0},
                "P3": {"foot_px": (650, 360), "court_m": (3.1, 5.2), "box_h": 110.0},
            }
            for _ in range(n_frames)
        ]
        arc_zero_peak = FlightArc(1, 5, 24, (640.0, 460.0), (668.5, 431.5), 1.5, -1.5, 1.5, -1.5, 0.0, 8.0, 0.9)
        shots = build_shot_events(
            [(0, "P3"), (5, "P1"), (24, "P3")],
            pts,
            players,
            self.H,
            self.H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={5: arc_zero_peak},
        )
        s = shots[1]
        self.assertIsNotNone(s.speed_kmh)
        assert s.speed_kmh is not None
        # Without spike rejection, frame 7 teleport (> 300 km/h) would max out est_speed_kmh
        self.assertLess(s.speed_kmh, 80.0)

    def test_speed_provenance_variants_and_hud_rendering(self) -> None:
        fps = 60.0
        n_frames = 60
        pts: List[Tuple[float, float] | None] = [None] * n_frames
        players = [
            {
                "P1": {"foot_px": (640, 580), "court_m": (3.0, 9.8), "box_h": 200.0},
                "P3": {"foot_px": (640, 350), "court_m": (3.0, 3.2), "box_h": 110.0},
                "P2": {"foot_px": (760, 580), "court_m": (4.0, 9.8), "box_h": 200.0},
            }
            for _ in range(n_frames)
        ]

        # 1) net_crossing_est: arc is None, genuine net crossing (P1 at 9.8m -> P3 at 3.2m in 0.40s)
        # 2) unavailable: arc is None, same half (P1 at 9.8m -> P2 at 9.8m, no net crossing)
        shots = build_shot_events(
            [(5, "P1"), (29, "P3"), (35, "P1"), (45, "P2")],
            pts,
            players,
            self.H,
            self.H_inv,
            fps=fps,
            frame_h=720,
            frame_w=1280,
            arc_by_hit={},
        )
        self.assertEqual(shots[0].speed_provenance, "net_crossing_est")
        self.assertIsNotNone(shots[0].speed_kmh)
        self.assertIsNotNone(shots[0].speed_mph)

        # Shot 2 (f=35, P1 -> P2 on same half, no arc): unavailable -> None
        unavail_shot = shots[2]
        self.assertEqual(unavail_shot.speed_provenance, "unavailable")
        self.assertIsNone(unavail_shot.speed_kmh)
        self.assertIsNone(unavail_shot.speed_mph)

        # Verify draw_hud handles unavailable, net_crossing_est, and arc without error
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        for sh in (unavail_shot, shots[0]):
            rendered = draw_hud(
                blank.copy(),
                self.H_inv,
                {"P1": (640, 580)},
                {"P1": (3.0, 9.8)},
                {"Drop": 1},
                [],
                [],
                sh,
                1,
                "medium",
                player_observed={"P1": True},
            )
            self.assertEqual(rendered.shape, (720, 1280, 3))


class R4PlayerRetentionLabReIdStitchingTests(unittest.TestCase):
    def test_stationary_incourt_player_kept_while_out_of_court_spectator_pruned(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        def _det(fx: float, fy: float, raw_m: Tuple[float, float], bh: float = 110.0) -> Dict:
            return {
                "foot_px": (int(round(fx)), int(round(fy))),
                "foot_xy": (fx, fy),
                "raw_court_m": raw_m,
                "court_m": (max(0.05, min(6.05, raw_m[0])), max(0.05, min(13.35, raw_m[1]))),
                "box_h": bh,
                "conf": 0.9,
                "racket_pts_px": [(fx, fy - 0.6 * bh)],
                "racket_box_px": (fx - 20.0, fy - bh, fx + 20.0, fy),
            }

        # Stationary in-court P3 waiting for serve at (2.0, 3.0) with zero movement
        p3_stationary = [(f, _det(540.0, 360.0, (2.0, 3.0))) for f in range(30)]
        # Out-of-court stationary spectator at (-1.0, 4.0) (even though clamped court_m=(0.05, 4.0))
        spectator_out = [(f, _det(320.0, 360.0, (-1.0, 4.0))) for f in range(30)]

        frames_out, _ = _assign_zone_slots(
            [spectator_out, p3_stationary],
            ["P3"],
            n_frames=30,
            min_travel_px=25.0,
            default_positions_m={"P3": (1.6, 3.0)},
            H_inv=H_inv,
            max_interp_gap=5,
            min_std_px=8.0,
            fps=30.0,
        )
        # Stationary in-court P3 is retained; out-of-court spectator is pruned
        self.assertIn("P3", frames_out[15])
        self.assertAlmostEqual(frames_out[15]["P3"]["foot_xy"][0], 540.0, delta=2.0)

        # Verify build_player_crop_bbox includes widened +-1.25m near sideline margin
        H_wide = build_homography(
            [[0.35, 0.25], [0.65, 0.25], [0.75, 0.85], [0.25, 0.85]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_wide_inv = invert_homography(H_wide, calibration_preset="full_doubles")
        crop = build_player_crop_bbox(H_wide_inv, 1280, 720)
        p_sideline = project_to_image(H_wide_inv, -1.15, 11.0)
        assert p_sideline is not None
        self.assertGreaterEqual(p_sideline[0], crop[0])
        self.assertLessEqual(p_sideline[0], crop[2])

    def test_green_masked_cielab_torso_reid_and_yellow_jersey_preservation(self) -> None:
        # 1) ROI with 60% green court pixels (BGR ~(40, 170, 40) -> HSV H=60) and 40% blue jersey
        mixed = np.zeros((200, 200, 3), dtype=np.uint8)
        mixed[:, :] = (40, 170, 40)  # Green court
        mixed[40:140, 40:100] = (220, 90, 40)  # Blue jersey patch (>25% of torso ROI)

        pure_blue = np.zeros((200, 200, 3), dtype=np.uint8)
        pure_blue[:, :] = (220, 90, 40)

        box = np.array([20.0, 20.0, 180.0, 180.0], dtype=np.float32)
        desc_mixed = _extract_torso_descriptor(mixed, box, None, None)
        desc_blue = _extract_torso_descriptor(pure_blue, box, None, None)
        assert desc_mixed is not None and desc_blue is not None
        self.assertEqual(desc_mixed.shape, (3,))
        # Green pixels were masked out, so mixed ROI descriptor matches pure blue jersey
        self.assertLess(_appearance_distance(desc_mixed, desc_blue), 0.08)

        # 2) Bright yellow jersey (H ~ 27 in OpenCV HSV) must NOT be masked as green
        yellow_img = np.zeros((200, 200, 3), dtype=np.uint8)
        yellow_img[:, :] = (20, 220, 240)
        desc_yellow = _extract_torso_descriptor(yellow_img, box, None, None)
        assert desc_yellow is not None
        self.assertGreater(_appearance_distance(desc_yellow, desc_blue), 0.35)

        # 3) 100% green jersey falls back cleanly without returning None
        green_img = np.zeros((200, 200, 3), dtype=np.uint8)
        green_img[:, :] = (40, 170, 40)
        desc_green = _extract_torso_descriptor(green_img, box, None, None)
        self.assertIsNotNone(desc_green)

    def test_stitch_court_tracklets_and_centered_smoothing_observed_flag(self) -> None:
        H = build_homography(
            [[0.25, 0.25], [0.75, 0.25], [0.90, 0.90], [0.10, 0.90]],
            1280,
            720,
            calibration_preset="full_doubles",
        )
        H_inv = invert_homography(H, calibration_preset="full_doubles")

        yellow = np.array([85.0, -5.0, 75.0], dtype=np.float32)
        blue = np.array([50.0, 10.0, -45.0], dtype=np.float32)

        def _det(fx: float, fy: float, raw_m: Tuple[float, float], hist: np.ndarray) -> Dict:
            return {
                "foot_px": (int(round(fx)), int(round(fy))),
                "foot_xy": (fx, fy),
                "raw_court_m": raw_m,
                "court_m": (max(0.05, min(6.05, raw_m[0])), max(0.05, min(13.35, raw_m[1]))),
                "box_h": 180.0,
                "conf": 0.9,
                "racket_pts_px": [(fx, fy - 110.0)],
                "racket_box_px": (fx - 25.0, fy - 180.0, fx + 25.0, fy),
                "torso_hist": hist,
            }

        # P1 fragment A (frames 0..14) + P1 fragment B (frames 20..34) across 0.20s occlusion gap
        p1_a = [(f, _det(450.0 + f * 2.0, 560.0, (2.0 + f * 0.02, 10.0), yellow)) for f in range(15)]
        p1_b = [(f, _det(450.0 + f * 2.0, 560.0, (2.0 + f * 0.02, 10.0), yellow)) for f in range(20, 35)]
        # Crossing partner P2 (blue) near the same gap must NOT be stitched to P1
        p2_a = [(f, _det(750.0 - f * 2.0, 565.0, (4.2 - f * 0.02, 10.1), blue)) for f in range(15)]
        p2_b = [(f, _det(750.0 - f * 2.0, 565.0, (4.2 - f * 0.02, 10.1), blue)) for f in range(20, 35)]

        stitched = stitch_court_tracklets([p1_a, p2_a, p1_b, p2_b], fps=30.0, max_gap_s=1.5, max_speed_mps=9.0)
        self.assertEqual(len(stitched), 2)
        for trk in stitched:
            hists = [d["torso_hist"] for _, d in trk]
            # Every tracklet kept consistent jersey color after 1-to-1 stitching
            self.assertLess(_appearance_distance(hists[0], hists[-1]), 0.05)

        frames_out, _ = _assign_zone_slots(
            stitched,
            ["P1", "P2"],
            n_frames=38,
            min_travel_px=15.0,
            default_positions_m={"P1": (2.0, 10.0), "P2": (4.2, 10.1)},
            H_inv=H_inv,
            max_interp_gap=8,
            min_std_px=4.0,
            fps=30.0,
        )
        # Observed frames have observed=True; gap frames (15..19) & carried tail (35..37) have observed=False & swing_px=0.0
        self.assertTrue(frames_out[10]["P1"]["observed"])
        self.assertFalse(frames_out[17]["P1"]["observed"])
        self.assertFalse(frames_out[36]["P1"]["observed"])
        self.assertEqual(frames_out[17]["P1"]["swing_px"], 0.0)
        self.assertEqual(frames_out[36]["P1"]["swing_px"], 0.0)

        # draw_hud renders faded/hollow rings when observed=False without error
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        rendered = draw_hud(
            blank,
            H_inv,
            {lbl: d["foot_px"] for lbl, d in frames_out[17].items()},
            {lbl: d["court_m"] for lbl, d in frames_out[17].items()},
            {},
            [],
            [],
            None,
            0,
            "estimated",
            player_observed={lbl: bool(d["observed"]) for lbl, d in frames_out[17].items()},
        )
        self.assertEqual(rendered.shape, (720, 1280, 3))


class R5HomographyValidationTests(unittest.TestCase):
    def test_five_plus_custom_homography_validation_checks(self) -> None:
        # 1) Valid 5-point custom calibration (4 outer corners + Near Short-Service Center T, no 3 collinear)
        valid_5 = [
            [0.25, 0.25, 0.0, 0.0],
            [0.75, 0.25, 6.1, 0.0],
            [0.90, 0.90, 6.1, 13.4],
            [0.10, 0.90, 0.0, 13.4],
            [0.50, 0.60, 3.05, 8.68],
        ]
        # Compute ground-truth projective image coords for (3.05, 8.68) from the 4 outer corners
        H_ref = build_homography(valid_5[:4], 1280, 720, calibration_preset="custom")
        H_ref_inv = invert_homography(H_ref, calibration_preset="custom", dst_coords=np.array([p[2:] for p in valid_5[:4]]))
        mid_img = project_to_image(H_ref_inv, 3.05, 8.68)
        assert mid_img is not None
        valid_5[4] = [mid_img[0] / 1280.0, mid_img[1] / 720.0, 3.05, 8.68]

        H5 = build_homography(valid_5, 1280, 720, calibration_preset="custom")
        src5, dst5 = _resolve_calibration_points(valid_5, 1280, 720, calibration_preset="custom")
        _, cond5, det5, loo5 = validate_homography(H5, src5, dst5)
        self.assertGreater(det5, 0.0)
        self.assertLessEqual(cond5, 1e6)
        self.assertIsNotNone(loo5)
        assert loo5 is not None
        self.assertLess(loo5, 0.05)

        # 2) Reflected / swapped left-right corners -> det(H) <= 0 -> raises ValueError
        reflected = [
            [0.75, 0.25, 0.0, 0.0],
            [0.25, 0.25, 6.1, 0.0],
            [0.10, 0.90, 6.1, 13.4],
            [0.90, 0.90, 0.0, 13.4],
        ]
        with self.assertRaises(ValueError):
            build_homography(reflected, 1280, 720, calibration_preset="custom")

        # 3) Nearly collinear / ill-conditioned points -> cond > 1e6 -> raises ValueError
        collinear = [
            [0.20, 0.50, 0.0, 0.0],
            [0.40, 0.500001, 2.0, 0.0],
            [0.60, 0.50, 4.0, 0.0],
            [0.80, 0.500001, 6.1, 13.4],
        ]
        with self.assertRaises(ValueError):
            build_homography(collinear, 1280, 720, calibration_preset="custom")

        # 4) 5-point calibration with one gross outlier -> LOO RMS > 1.5m -> raises ValueError
        bad_outlier_5 = [list(pt) for pt in valid_5]
        bad_outlier_5[4] = [0.85, 0.30, 3.05, 6.7]
        with self.assertRaises(ValueError):
            build_homography(bad_outlier_5, 1280, 720, calibration_preset="custom")

    def test_five_point_three_collinear_on_far_baseline_passes_and_duplicates_fail(self) -> None:
        # Valid 5-point custom calibration with 3 points collinear on far baseline:
        # [Far-L (0,0), Far-C (3.05,0), Far-R (6.1,0), Near-Svc-R (6.1,8.68), Near-Svc-L (0,8.68)]
        base_4 = [
            [0.35, 0.30, 0.0, 0.0],
            [0.65, 0.30, 6.1, 0.0],
            [0.80, 0.70, 6.1, 8.68],
            [0.20, 0.70, 0.0, 8.68],
        ]
        H_ref = build_homography(base_4, 1280, 720, calibration_preset="custom")
        H_ref_inv = invert_homography(
            H_ref, calibration_preset="custom", dst_coords=np.array([p[2:] for p in base_4])
        )
        far_c_img = project_to_image(H_ref_inv, 3.05, 0.0)
        assert far_c_img is not None
        pts_5_collinear_edge = [
            base_4[0],
            [far_c_img[0] / 1280.0, far_c_img[1] / 720.0, 3.05, 0.0],
            base_4[1],
            base_4[2],
            base_4[3],
        ]
        H5 = build_homography(pts_5_collinear_edge, 1280, 720, calibration_preset="custom")
        src5, dst5 = _resolve_calibration_points(pts_5_collinear_edge, 1280, 720, calibration_preset="custom")
        _, cond5, det5, loo5 = validate_homography(H5, src5, dst5)
        self.assertGreater(det5, 0.0)
        self.assertLessEqual(cond5, 1e6)
        self.assertIsNotNone(loo5)
        assert loo5 is not None
        self.assertLess(loo5, 0.05)

        # Duplicate court (mx, my) coordinates must raise ValueError
        dup_court = [list(pt) for pt in pts_5_collinear_edge]
        dup_court[1] = [0.50, 0.30, 0.0, 0.0]
        with self.assertRaises(ValueError):
            build_homography(dup_court, 1280, 720, calibration_preset="custom")


class R6AudioPreservationTests(unittest.TestCase):
    @staticmethod
    def _probe_streams(video_path: Path) -> List[Dict]:
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(video_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout).get("streams", [])

    def test_audio_preserved_end_to_end_and_silent_video_succeeds(self) -> None:
        class _DummyPoseModel:
            def predict(self, *args, **kwargs):
                return []

        corners = [[0.20, 0.20], [0.80, 0.20], [0.90, 0.90], [0.10, 0.90]]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            av_in = tmp / "input_with_audio.mp4"
            av_out = tmp / "output_with_audio.mp4"
            sil_in = tmp / "input_silent.mp4"
            sil_out = tmp / "output_silent.mp4"

            # Generate 0.5s synthetic 320x240 MP4 with AAC audio
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=0.5:size=320x240:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest",
                    str(av_in),
                ],
                capture_output=True,
                check=True,
            )
            # Generate 0.5s silent 320x240 MP4 without audio
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=0.5:size=320x240:rate=30",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                    str(sil_in),
                ],
                capture_output=True,
                check=True,
            )

            self.assertTrue(has_audio_track(av_in))
            self.assertFalse(has_audio_track(sil_in))

            progress_events = []
            with patch("pipeline.YOLO", return_value=_DummyPoseModel()):
                analyze_video(
                    input_path=av_in,
                    output_path=av_out,
                    court_corners=corners,
                    match_format="doubles",
                    calibration_preset="full_doubles",
                    use_tracknet=False,
                    progress_callback=lambda pct, stage: progress_events.append((pct, stage)),
                )
                analyze_video(
                    input_path=sil_in,
                    output_path=sil_out,
                    court_corners=corners,
                    match_format="doubles",
                    calibration_preset="full_doubles",
                    use_tracknet=False,
                )

            self.assertGreaterEqual(len(progress_events), 5)
            pcts = [p for p, _ in progress_events]
            self.assertEqual(pcts[0], 10)
            self.assertEqual(pcts[-1], 85)
            self.assertEqual(pcts, sorted(pcts))
            self.assertTrue(all(isinstance(s, str) and len(s) > 0 for _, s in progress_events))

            av_streams = self._probe_streams(av_out)
            self.assertTrue(any(s.get("codec_type") == "video" for s in av_streams))
            self.assertTrue(
                any(s.get("codec_type") == "audio" and s.get("codec_name") == "aac" for s in av_streams),
                f"Expected preserved AAC audio stream, got: {av_streams}",
            )

            sil_streams = self._probe_streams(sil_out)
            self.assertTrue(any(s.get("codec_type") == "video" for s in sil_streams))
            self.assertFalse(any(s.get("codec_type") == "audio" for s in sil_streams))

    def test_vfr_detection_cfr_normalization_and_audio_sync(self) -> None:
        self.assertEqual(_select_cfr_fps(55.395, 55.395), (60.0, "60"))
        self.assertEqual(_select_cfr_fps(29.97, 29.97)[1], "30000/1001")
        needs_norm, reasons = needs_worker_normalization(
            {
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "color_transfer": "",
                "rotation": 0,
                "disp_w": 1080,
                "disp_h": 1920,
                "bit_rate": 5_000_000,
                "is_vfr": True,
                "has_av_offset": True,
            },
            ".mp4",
        )
        self.assertTrue(needs_norm)
        self.assertIn("vfr", reasons)
        self.assertIn("av_offset", reasons)

        class _DummyPoseModel:
            def predict(self, *args, **kwargs):
                return []

        corners = [[0.20, 0.55], [0.80, 0.55], [0.95, 0.92], [0.05, 0.92]]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vfr_in = tmp / "vfr_input.mp4"
            cfr_out = tmp / "cfr_synced_output.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=1.0:size=360x640:rate=11079/200",
                    "-f", "lavfi", "-i", "sine=frequency=523:duration=1.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest",
                    str(vfr_in),
                ],
                capture_output=True,
                check=True,
            )

            meta_in = probe_video_stream(vfr_in)
            self.assertIsNotNone(meta_in)
            assert meta_in is not None
            self.assertTrue(meta_in["is_vfr"])

            with patch("pipeline.YOLO", return_value=_DummyPoseModel()):
                analyze_video(
                    input_path=vfr_in,
                    output_path=cfr_out,
                    court_corners=corners,
                    match_format="doubles",
                    calibration_preset="full_doubles",
                    use_tracknet=False,
                )

            meta_out = probe_video_stream(cfr_out)
            self.assertIsNotNone(meta_out)
            assert meta_out is not None
            self.assertFalse(meta_out["is_vfr"])
            self.assertAlmostEqual(meta_out["avg_fps"], 60.0, delta=0.5)

            streams = self._probe_streams(cfr_out)
            v_s = next(s for s in streams if s.get("codec_type") == "video")
            a_s = next(s for s in streams if s.get("codec_type") == "audio")
            v_dur = float(v_s["duration"])
            a_dur = float(a_s["duration"])
            self.assertLess(abs(v_dur - a_dur), 0.08)


class PortraitAnchorsPhysicsAndMinimapTests(unittest.TestCase):
    def _portrait_homography(self) -> Tuple[np.ndarray, np.ndarray]:
        corners = [[0.32, 0.56], [0.68, 0.56], [0.95, 0.90], [0.05, 0.90]]
        H = build_homography(corners, 1080, 1920, calibration_preset="full_doubles")
        H_inv = invert_homography(H, calibration_preset="full_doubles")
        return H, H_inv

    def test_portrait_1080x1920_near_and_far_player_gates(self) -> None:
        H, H_inv = self._portrait_homography()
        f_px, z_far_m = calibrate_camera_pinhole(H_inv, 1080)
        self.assertGreater(f_px, 450.0)
        self.assertGreaterEqual(z_far_m, 13.8)

        nx0, ny0, nx1, ny1 = build_player_crop_bbox(H_inv, 1080, 1920)
        self.assertGreater(ny0, int(0.18 * 1920))
        self.assertGreater(nx1 - nx0, 400)

        far_l = project_to_image(H_inv, 0.0, 0.0) or (345.0, 1075.0)
        far_r = project_to_image(H_inv, 6.1, 0.0) or (735.0, 1075.0)
        net_l = project_to_image(H_inv, 0.0, 6.7) or (260.0, 1210.0)
        net_r = project_to_image(H_inv, 6.1, 6.7) or (820.0, 1210.0)
        far_floor_y = 0.5 * (far_l[1] + far_r[1])
        net_floor_y = 0.5 * (net_l[1] + net_r[1])

        # Far player foot projected at (2.8, 2.2) with portrait height ~0.048 * 1920 = 92 px
        p_far = project_to_image(H_inv, 2.8, 2.2)
        self.assertIsNotNone(p_far)
        assert p_far is not None
        res_far = _is_valid_far_court_detection(
            p_far[0],
            p_far[1],
            0.048 * 1920,
            H,
            f_px,
            z_far_m,
            far_floor_y,
            net_floor_y,
            1920,
        )
        self.assertIsNotNone(res_far)

    def test_bidirectional_player_anchors_identity_lock(self) -> None:
        H, H_inv = self._portrait_homography()
        n_frames = 40
        p1_lab = np.array([50.0, 10.0, -30.0], dtype=np.float32)
        p2_lab = np.array([85.0, 0.0, 5.0], dtype=np.float32)

        def _mk(fx: float, fy: float, mx: float, my: float, lab: np.ndarray) -> Dict:
            return {
                "foot_px": (int(round(fx)), int(round(fy))),
                "foot_xy": (fx, fy),
                "head_px": (int(round(fx)), int(round(fy - 180.0))),
                "head_xy": (fx, fy - 180.0),
                "raw_court_m": (mx, my),
                "court_m": (mx, my),
                "box_h": 180.0,
                "box_xyxy": (fx - 35.0, fy - 180.0, fx + 35.0, fy),
                "conf": 0.9,
                "racket_pts_px": [(fx, fy - 110.0)],
                "racket_box_px": (fx - 40.0, fy - 180.0, fx + 40.0, fy),
                "torso_hist": lab,
            }

        # Notice at frame 0, P1 is on the RIGHT (4.5m) and P2 is on the LEFT (1.5m),
        # while at anchor frame 30 (1.0s @ 30fps) P1 is on the LEFT (1.6m) and P2 is on the RIGHT (4.5m).
        trk_p1 = []
        trk_p2 = []
        for f in range(n_frames):
            u = f / float(n_frames - 1)
            mx1 = 4.5 - 2.9 * u
            mx2 = 1.5 + 3.0 * u
            fx1 = 800.0 - 520.0 * u
            fx2 = 280.0 + 520.0 * u
            trk_p1.append((f, _mk(fx1, 1450.0, mx1, 10.2, p1_lab)))
            trk_p2.append((f, _mk(fx2, 1460.0, mx2, 10.3, p2_lab)))

        anchors = {
            "seekSec": 30.0 / 30.0,
            "players": {
                "P1": {"courtM": [1.6, 10.2], "torsoLab": p1_lab.tolist()},
                "P2": {"courtM": [4.5, 10.3], "torsoLab": p2_lab.tolist()},
            },
        }
        frames, _ = _assign_zone_slots(
            [trk_p1, trk_p2],
            ["P1", "P2"],
            n_frames,
            min_travel_px=20.0,
            default_positions_m={"P1": (1.6, 10.4), "P2": (4.5, 10.4)},
            H_inv=H_inv,
            max_interp_gap=10,
            min_std_px=5.0,
            fps=30.0,
            player_anchors=anchors,
        )
        # Forward at frame 30 and backward at frame 0 must preserve P1=blue-jersey tracklet
        self.assertGreater(frames[0]["P1"]["court_m"][0], 3.5)
        self.assertLess(frames[0]["P2"]["court_m"][0], 2.5)
        self.assertLess(frames[30]["P1"]["court_m"][0], 2.8)
        self.assertGreater(frames[30]["P2"]["court_m"][0], 3.3)
        self.assertIn("head_px", frames[0]["P1"])

    def test_aerodynamic_shuttle_speed_and_portrait_shot_taxonomy(self) -> None:
        v_smash, _, _ = solve_shuttle_launch_physics(7.5, 0.22, 2.40, 0.80)
        v_clear, _, z_apex_clear = solve_shuttle_launch_physics(10.5, 1.25, 2.40, 2.30)
        v_drop, _, _ = solve_shuttle_launch_physics(6.5, 0.82, 2.40, 0.80)
        v_net, _, _ = solve_shuttle_launch_physics(2.2, 0.55, 0.90, 0.90)

        self.assertGreater(v_smash * 3.6, 175.0)
        self.assertLess(v_smash * 3.6, 325.0)
        self.assertGreater(v_clear * 3.6, 120.0)
        self.assertGreater(z_apex_clear, 3.8)
        self.assertGreater(v_drop * 3.6, 50.0)
        self.assertLess(v_drop * 3.6, 125.0)
        self.assertGreater(v_net * 3.6, 15.0)
        self.assertLess(v_net * 3.6, 65.0)

        H, H_inv = self._portrait_homography()
        fps = 60.0

        def _portrait_shot(
            start_m: Tuple[float, float],
            end_m: Tuple[float, float],
            dt_frames: int,
            arc: FlightArc,
            posture: str,
        ) -> str:
            n_f = dt_frames + 20
            pts = [arc.start_xy if f == 10 else (arc.end_xy if f == 10 + dt_frames else None) for f in range(n_f)]
            lm = (
                {"shoulder_y": 1220.0, "hip_y": 1310.0, "knee_y": 1380.0, "min_wrist_y": 1170.0, "max_wrist_y": 1230.0, "box_h": 240.0, "has_upper_kpts": 1.0}
                if posture == "overhead"
                else {"shoulder_y": 1220.0, "hip_y": 1310.0, "knee_y": 1380.0, "min_wrist_y": 1300.0, "max_wrist_y": 1350.0, "box_h": 240.0, "has_upper_kpts": 1.0}
            )
            players = [
                {
                    "P1": {"foot_px": (540, 1460), "foot_xy": (540.0, 1460.0), "court_m": start_m, "box_h": 240.0, "pose_landmarks": lm},
                    "P3": {"foot_px": (540, 1130), "foot_xy": (540.0, 1130.0), "court_m": end_m, "box_h": 95.0},
                }
                for _ in range(n_f)
            ]
            ev = build_shot_events(
                [(0, "P3"), (10, "P1"), (10 + dt_frames, "P3")],
                pts,
                players,
                H,
                H_inv,
                fps=fps,
                frame_h=1920,
                frame_w=1080,
                arc_by_hit={10: arc},
            )
            return ev[1].shot_type

        # Portrait Drop & Net must not collapse into Clear/Lift
        drop_arc = FlightArc(1, 10, 60, (540.0, 1280.0), (540.0, 1210.0), 0.0, -1.0, 0.0, 2.0, 190.0, 24.0, 0.9)
        self.assertEqual(_portrait_shot((3.0, 11.5), (3.0, 5.1), 50, drop_arc, "overhead"), "Drop")

        net_arc = FlightArc(2, 10, 42, (540.0, 1230.0), (540.0, 1190.0), 0.0, -1.2, 0.0, 1.0, 95.0, 16.0, 0.9)
        self.assertEqual(_portrait_shot((3.0, 7.8), (3.0, 5.4), 32, net_arc, "underhand"), "Net")

    def test_minimap_straight_chord_no_jitter_and_portrait_hud(self) -> None:
        _, H_inv = self._portrait_homography()
        shot = ShotEvent(
            shot_number=1,
            player_label="P1",
            shot_type="Clear",
            speed_kmh=142.0,
            speed_mph=88.2,
            quality_score=8.4,
            landing_x_m=4.8,
            landing_y_m=2.2,
            timestamp_sec=0.5,
            hit_frame=0,
            end_frame=30,
            start_x_m=1.2,
            start_y_m=10.8,
            speed_provenance="arc",
        )
        # Wildly jittering pixel-X detections must NOT bend the 2D minimap trajectory
        noisy_pts = [(100.0 if f % 2 == 0 else 980.0, 1300.0 - f * 8.0) for f in range(31)]
        m_pts = compute_minimap_shuttle_positions([shot], noisy_pts, H_inv, 31)
        dx_tot = shot.landing_x_m - shot.start_x_m
        dy_tot = shot.landing_y_m - shot.start_y_m
        seg_len = math.hypot(dx_tot, dy_tot)
        for pt in m_pts:
            self.assertIsNotNone(pt)
            assert pt is not None
            cross = abs((pt[0] - shot.start_x_m) * dy_tot - (pt[1] - shot.start_y_m) * dx_tot)
            perp_err = cross / seg_len
            self.assertLess(perp_err, 1e-6)

        portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
        rendered = draw_hud(
            portrait,
            H_inv,
            {"P1": (360, 1480), "P2": (720, 1470), "P3": (430, 1140), "P4": (650, 1145)},
            {"P1": (1.6, 10.4), "P2": (4.5, 10.4), "P3": (1.8, 3.0), "P4": (4.4, 3.0)},
            {"Clear": 1},
            [(540.0, 1100.0), (560.0, 980.0)],
            [(2.4, 7.6), (3.0, 6.2)],
            shot,
            1,
            "medium",
            player_observed={"P1": True, "P2": True, "P3": True, "P4": False},
            player_heads_px={"P1": (360, 1210), "P2": (720, 1200), "P3": (430, 1045), "P4": (650, 1050)},
        )
        self.assertEqual(rendered.shape, (1920, 1080, 3))
        self.assertGreater(int(np.sum(rendered)), 0)


if __name__ == "__main__":
    unittest.main()
