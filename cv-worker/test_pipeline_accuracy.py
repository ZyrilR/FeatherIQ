"""Unit tests for FeatherIQ Vision AI accuracy fixes (pure NumPy + OpenCV)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from pipeline import (
    COCO_LEFT_ANKLE,
    COCO_LEFT_WRIST,
    COCO_RIGHT_ANKLE,
    COCO_RIGHT_WRIST,
    FlightArc,
    _assign_zone_slots,
    _extract_player_geometry,
    _fit_gravity_ballistic_arc,
    _is_occluded_by_near_player,
    _detect_corridor_motion_peak,
    _resolve_calibration_points,
    build_court_airspace_polygon,
    build_homography,
    build_player_crop_bbox,
    build_shot_events,
    detect_rally_hits,
    invert_homography,
    rescue_blurred_shuttle_candidates,
)
from tracknet import TrackNetV3ShuttleTracker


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


if __name__ == "__main__":
    unittest.main()
