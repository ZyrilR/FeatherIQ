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
    COCO_LEFT_HIP,
    COCO_LEFT_SHOULDER,
    COCO_LEFT_WRIST,
    COCO_RIGHT_ANKLE,
    COCO_RIGHT_HIP,
    COCO_RIGHT_SHOULDER,
    COCO_RIGHT_WRIST,
    FlightArc,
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
    build_court_airspace_polygon,
    build_homography,
    build_player_crop_bbox,
    build_shot_events,
    calibrate_camera_pinhole,
    compute_doubles_formation_stats,
    detect_rally_hits,
    invert_homography,
    pinhole_ppm_at_y,
    project_to_image,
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


if __name__ == "__main__":
    unittest.main()
