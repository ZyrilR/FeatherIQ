"""Unit tests for FeatherIQ v3.2 CV pipeline upgrades (SAM 2.1, Audio DSP, Gemini Shots, ODE, HUD)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np

from types import SimpleNamespace
from unittest import mock

from google import genai

from gemini_shots import (
    _apply_pose_hitter_tiebreaker,
    _call_gemini_with_retries,
    _find_suspicious_gap_windows,
    _is_timeout_error,
    _prune_same_side_ghosts,
    _prune_stationary_boundary_ghosts,
    _resolve_audit_timestamp,
    _validate_and_refine_shot_types,
    analyze_shots_with_gemini,
    detect_audio_impact_peaks,
    gate_and_augment_candidates_with_pose,
    prepare_shot_candidates,
    solve_shuttle_launch_speed_kmh,
)
from pipeline import (
    ShotEvent,
    _rects_overlap_area,
    _resolve_pill_placements,
    _stabilize_hud_player_tracks,
    build_homography,
    draw_hud,
    estimate_camera_homographies,
    invert_homography,
)
from sam_tracker import (
    _audit_and_prune_sam_drift_with_yolo,
    _box_side_ok,
    _calibrate_pinhole,
    _correct_sustained_same_side_swaps,
    _despike_pixel_keyframes,
    _filter_frame_slot_collisions,
)
from shuttle_window import (
    SHOT_SPEED_BOUNDS_KMH,
    _integrate_trajectory_2d,
    _select_post_hit_tracklet,
    build_active_court_airspace_mask,
    extract_motion_blob_candidates,
    extract_shuttle_turnaround_events,
    project_3d_court_to_image,
    solve_shuttle_speed_from_observations,
)


def _rect_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    m[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    return m


def _write_test_media_with_audio(samples: np.ndarray, sr: int, out_mp4: Path) -> None:
    wav_path = out_mp4.with_suffix(".wav")
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(out_mp4),
            "-loglevel",
            "error",
        ],
        check=True,
    )


class TestSamTrackerV32(unittest.TestCase):
    def test_near_occludes_far_drops_waist_snap(self) -> None:
        h, w = 400, 300
        # Near player P2 covers x=80..160, y=120..300
        # Far player P4 snapped onto P2's waist: x=100..140, y=170..230
        near_box = (80.0, 120.0, 160.0, 300.0)
        far_box = (100.0, 170.0, 140.0, 230.0)
        frame_obs = {
            "P2": {"bbox": near_box, "foot_px": (120.0, 300.0), "court_m": (2.5, 9.5), "mask_h": 180.0},
            "P4": {"bbox": far_box, "foot_px": (120.0, 230.0), "court_m": (2.5, 5.2), "mask_h": 60.0},
        }
        frame_masks = {
            "P2": _rect_mask(h, w, (80, 120, 160, 300)),
            "P4": _rect_mask(h, w, (100, 170, 140, 230)),
        }
        out_obs, _ = _filter_frame_slot_collisions(frame_obs, frame_masks, "doubles", {})
        self.assertIn("P2", out_obs)
        self.assertNotIn("P4", out_obs)

    def test_near_occludes_far_drops_partial_overlap_by_containment(self) -> None:
        h, w = 400, 300
        near_box = (100.0, 100.0, 180.0, 300.0)
        # Only ~25% of far mask overlaps near mask (not inside center)
        far_box = (60.0, 150.0, 120.0, 210.0)
        frame_obs = {
            "P2": {"bbox": near_box, "foot_px": (140.0, 300.0), "court_m": (2.5, 9.5), "mask_h": 200.0},
            "P4": {"bbox": far_box, "foot_px": (90.0, 210.0), "court_m": (1.8, 5.0), "mask_h": 60.0},
        }
        frame_masks = {
            "P2": _rect_mask(h, w, (100, 100, 180, 300)),
            "P4": _rect_mask(h, w, (60, 150, 120, 210)),
        }
        out_obs, _ = _filter_frame_slot_collisions(frame_obs, frame_masks, "doubles", {})
        self.assertIn("P2", out_obs)
        self.assertNotIn("P4", out_obs)

    def test_same_side_collapse_at_iou_040_uses_jump_and_color(self) -> None:
        h, w = 300, 300
        # Two far boxes with IoU ~ 0.40
        box_a = (100.0, 100.0, 150.0, 180.0)
        box_b = (120.0, 100.0, 170.0, 180.0)
        frame_obs = {
            "P3": {
                "bbox": box_a,
                "foot_px": (125.0, 180.0),
                "court_m": (2.0, 3.0),
                "mask_h": 80.0,
                "torso_lab": (75.0, 0.0, 0.0),
            },
            "P4": {
                "bbox": box_b,
                "foot_px": (145.0, 180.0),
                "court_m": (2.4, 3.0),
                "mask_h": 80.0,
                "torso_lab": (75.0, 0.0, 0.0),
            },
        }
        frame_masks = {
            "P3": _rect_mask(h, w, (100, 100, 150, 180)),
            "P4": _rect_mask(h, w, (120, 100, 170, 180)),
        }
        last_foot = {"P3": (124.0, 180.0), "P4": (240.0, 180.0)}
        ref_labs = {"P3": (75.0, 0.0, 0.0), "P4": (25.0, 30.0, -20.0)}
        out_obs, _ = _filter_frame_slot_collisions(frame_obs, frame_masks, "doubles", last_foot, ref_labs=ref_labs)
        self.assertIn("P3", out_obs)
        self.assertNotIn("P4", out_obs)

    def test_sustained_same_side_swap_auto_corrected(self) -> None:
        ref_labs = {
            "P1": (80.0, -10.0, 20.0),
            "P2": (20.0, 5.0, -10.0),
            "P3": (75.0, 30.0, 10.0),
            "P4": (25.0, -20.0, -25.0),
        }
        obs = {}
        # Frame 0: normal
        obs[0] = {
            "P3": {"bbox": (50, 50, 90, 140), "torso_lab": ref_labs["P3"]},
            "P4": {"bbox": (180, 50, 220, 140), "torso_lab": ref_labs["P4"]},
        }
        # Frame 10: single-frame noise swap (must NOT trigger)
        obs[10] = {
            "P3": {"bbox": (180, 50, 220, 140), "torso_lab": ref_labs["P4"]},
            "P4": {"bbox": (50, 50, 90, 140), "torso_lab": ref_labs["P3"]},
        }
        # Frame 20: back to normal
        obs[20] = {
            "P3": {"bbox": (50, 50, 90, 140), "torso_lab": ref_labs["P3"]},
            "P4": {"bbox": (180, 50, 220, 140), "torso_lab": ref_labs["P4"]},
        }
        # Frames 30, 40, 50, 60: sustained swap
        for f in (30, 40, 50, 60):
            obs[f] = {
                "P3": {"bbox": (180, 50, 220, 140), "torso_lab": ref_labs["P4"]},
                "P4": {"bbox": (50, 50, 90, 140), "torso_lab": ref_labs["P3"]},
            }
        # Frames 70, 80: recovered
        for f in (70, 80):
            obs[f] = {
                "P3": {"bbox": (50, 50, 90, 140), "torso_lab": ref_labs["P3"]},
                "P4": {"bbox": (180, 50, 220, 140), "torso_lab": ref_labs["P4"]},
            }

        swapped = _correct_sustained_same_side_swaps(obs, ref_labs, "doubles")
        self.assertEqual(swapped, 4)
        # Single noise frame untouched
        self.assertEqual(obs[10]["P3"]["torso_lab"], ref_labs["P4"])
        # Sustained run corrected
        for f in (30, 40, 50, 60):
            self.assertEqual(obs[f]["P3"]["torso_lab"], ref_labs["P3"])
            self.assertEqual(obs[f]["P4"]["torso_lab"], ref_labs["P4"])
        # Normal/recovered frames untouched
        self.assertEqual(obs[70]["P3"]["torso_lab"], ref_labs["P3"])

    def test_despike_pixel_keyframes_rejects_single_teleport(self) -> None:
        kf = np.array([0.0, 6.0, 12.0, 18.0, 24.0])
        xs = np.array([100.0, 104.0, 420.0, 110.0, 114.0])
        ys = np.array([200.0, 200.0, 200.0, 200.0, 200.0])
        xo, _ = _despike_pixel_keyframes(kf, xs, ys, fps=30.0, max_px_speed=400.0)
        self.assertLess(abs(xo[2] - 107.0), 5.0)


class TestGeminiShotsV32(unittest.TestCase):
    def test_audio_dsp_rejects_music_tone_and_detects_impulses(self) -> None:
        sr = 22050
        dur = 5.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        rng = np.random.default_rng(42)
        # Sustained 2.5 kHz music-like tone + gentle noise
        sig = 0.08 * np.sin(2.0 * np.pi * 2500.0 * t) + 0.005 * rng.standard_normal(len(t))

        hit_times = [1.2, 2.5, 3.8]
        for ht in hit_times:
            i0 = int(round(ht * sr))
            n_imp = int(round(0.015 * sr))
            env = np.exp(-np.linspace(0.0, 5.0, n_imp))
            burst = 0.75 * env * np.sin(2.0 * np.pi * 3600.0 * np.arange(n_imp) / sr)
            sig[i0 : i0 + n_imp] += burst

        with tempfile.TemporaryDirectory() as tmpdir:
            m4a = Path(tmpdir) / "synth.m4a"
            _write_test_media_with_audio(sig, sr, m4a)
            peaks = detect_audio_impact_peaks(m4a)

        self.assertEqual(len(peaks), len(hit_times), f"Unexpected peaks: {peaks}")
        for p, expected_t in zip(peaks, hit_times):
            self.assertLess(abs(p["t_sec"] - expected_t), 0.08)
            self.assertIn("tier", p)
            self.assertIn("onset", p)
            self.assertIn(p["tier"], ("soft", "medium", "strong"))

    def test_prune_same_side_ghosts(self) -> None:
        shots = [
            {"timestamp_sec": 5.0, "player_label": "P1", "peak_strength": 9.0, "quality_score": 7.0},
            {"timestamp_sec": 6.0, "player_label": "P4", "peak_strength": 8.0, "quality_score": 7.0},
            {"timestamp_sec": 6.45, "player_label": "P3", "peak_strength": 2.5, "quality_score": 6.0},
            {"timestamp_sec": 7.2, "player_label": "P1", "peak_strength": 7.5, "quality_score": 7.5},
        ]
        pruned = _prune_same_side_ghosts(shots, "doubles", max_dt=0.72)
        self.assertEqual([s["player_label"] for s in pruned], ["P1", "P4", "P1"])

    def test_validate_shot_types_rules_6_to_9(self) -> None:
        shots = [
            {
                "player_label": "P1", "shot_type": "Serve", "contact_posture": "underhand",
                "start_y_m": 8.7, "landing_y_m": 4.2, "dt_next": 0.7, "dist_m": 4.5,
            },
            {
                "player_label": "P3", "shot_type": "Drop", "contact_posture": "underhand",
                "start_y_m": 5.5, "landing_y_m": 8.2, "dt_next": 0.6, "dist_m": 3.0,
            },
            {
                "player_label": "P1", "shot_type": "Drop", "contact_posture": "underhand",
                "start_y_m": 8.2, "landing_y_m": 0.8, "dt_next": 1.3, "dist_m": 7.5,
            },
            {
                "player_label": "P3", "shot_type": "Smash", "contact_posture": "underhand",
                "start_y_m": 3.0, "landing_y_m": 10.0, "dt_next": 0.5, "dist_m": 7.2,
            },
            {
                "player_label": "P1", "shot_type": "Clear", "contact_posture": "underhand",
                "start_y_m": 11.5, "landing_y_m": 1.5, "dt_next": 1.4, "dist_m": 10.0,
            },
            {
                "player_label": "P3", "shot_type": "Lift", "contact_posture": "overhead",
                "start_y_m": 2.0, "landing_y_m": 12.2, "dt_next": 1.4, "dist_m": 10.2,
            },
        ]
        out = _validate_and_refine_shot_types(shots, "doubles")
        self.assertEqual(out[1]["shot_type"], "Net")
        self.assertEqual(out[2]["shot_type"], "Lift")
        self.assertEqual(out[3]["shot_type"], "Drive")
        self.assertEqual(out[4]["shot_type"], "Lift")
        self.assertEqual(out[5]["shot_type"], "Clear")

    def test_ode_speed_solver_coverage_and_rejection(self) -> None:
        valid_cases = [
            ("Serve", 4.5, 0.75, "underhand", "mid", 8.8, 4.5),
            ("Smash", 8.5, 0.45, "overhead", "underhand", 11.2, 2.8),
            ("Smash", 9.5, 0.85, "overhead", "underhand", 11.8, 2.3),
            ("Drive", 7.5, 0.50, "mid", "mid", 10.2, 3.0),
            ("Drive", 9.0, 0.92, "mid", "mid", 11.2, 2.2),
            ("Lift", 9.5, 2.35, "underhand", "overhead", 8.2, 0.5),
            ("Clear", 10.5, 1.45, "overhead", "overhead", 12.0, 1.5),
            ("Drop", 7.5, 0.95, "overhead", "underhand", 11.5, 4.2),
            ("Net", 2.8, 0.55, "underhand", "underhand", 8.0, 5.2),
            ("Net", 2.2, 0.45, "underhand", "underhand", 7.7, 5.5),
        ]
        for st, d, dt, sp, ep, sy, ey in valid_cases:
            spd, prov = solve_shuttle_launch_speed_kmh(d, dt, st, sp, ep, sy, ey)
            self.assertEqual(prov, "drag_launch_est", f"Failed case: {st} d={d} dt={dt}")
            self.assertIsNotNone(spd)
            self.assertGreaterEqual(spd, 15.0)
            self.assertLessEqual(spd, 500.0)

        # Clearly unphysical flight times must still return unavailable
        for bad_dt in (0.05, 4.0):
            spd, prov = solve_shuttle_launch_speed_kmh(8.0, bad_dt, "Smash", "overhead", "mid", 11.0, 3.0)
            self.assertIsNone(spd)
            self.assertEqual(prov, "unavailable")

    def test_genai_client_disables_hidden_sdk_retries(self) -> None:
        client = genai.Client(
            api_key="dummy",
            http_options={"timeout": 45000, "retry_options": {"attempts": 1}},
        )
        self.assertEqual(client.interactions.sdk_configuration.retry_config.max_retries, 0)

    def test_is_timeout_error_detects_types_and_messages(self) -> None:
        class DummyTimeoutError(Exception):
            pass

        self.assertTrue(_is_timeout_error(TimeoutError()))
        self.assertTrue(_is_timeout_error(DummyTimeoutError("opaque")))
        self.assertTrue(_is_timeout_error(RuntimeError("DEADLINE_EXCEEDED")))
        self.assertFalse(_is_timeout_error(RuntimeError("503 overloaded")))

    def test_call_gemini_with_retries_fails_over_immediately_on_timeout(self) -> None:
        calls = []

        def _fake_create(**kwargs):
            calls.append(kwargs)
            if kwargs["model"] == "gemini-3.5-flash":
                raise TimeoutError("request stalled")
            return SimpleNamespace(output_text='{"shots": []}')

        stub_client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))
        exhausted: set[str] = set()
        parsed, model_used = _call_gemini_with_retries(
            client=stub_client,
            models_to_try=["gemini-3.5-flash", "gemini-3.5-flash-lite"],
            video_uri="https://example.invalid/video.mp4",
            prompt="test",
            schema={"type": "object"},
            video_fps=6.0,
            exhausted_models=exhausted,
            timeout_sec=45.0,
        )
        self.assertEqual(parsed, {"shots": []})
        self.assertEqual(model_used, "gemini-3.5-flash-lite")
        self.assertEqual([c["model"] for c in calls], ["gemini-3.5-flash", "gemini-3.5-flash-lite"])
        self.assertIn("gemini-3.5-flash", exhausted)
        for call in calls:
            self.assertEqual(call["timeout"], 45.0)
            self.assertIs(call["automatic_continuation"], False)


class TestHudRenderingV32(unittest.TestCase):
    def test_draw_hud_portrait_and_landscape(self) -> None:
        H_inv = np.array(
            [
                [100.0, 0.0, 200.0],
                [0.0, 50.0, 400.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        players_px = {
            "P1": (400.0, 1200.0),
            "P2": (700.0, 1180.0),
            "P3": (430.0, 800.0),
            "P4": (680.0, 790.0),
        }
        players_m = {
            "P1": (1.8, 10.5),
            "P2": (4.5, 10.2),
            "P3": (1.9, 3.2),
            "P4": (4.4, 3.1),
        }
        players_heads = {lbl: (px, py - 150.0) for lbl, (px, py) in players_px.items()}
        shots = [
            ShotEvent(
                shot_number=i + 1,
                player_label=lbl,
                shot_type=st,
                speed_kmh=spd,
                speed_mph=(spd * 0.621371) if spd else None,
                quality_score=7.5,
                landing_x_m=3.0,
                landing_y_m=3.0 if lbl in ("P1", "P2") else 10.0,
                timestamp_sec=5.0 + i * 0.8,
                is_unforced_error=False,
                notes="ok",
                hit_frame=150 + i * 24,
                end_frame=174 + i * 24,
                start_x_m=3.0,
                start_y_m=10.0 if lbl in ("P1", "P2") else 3.0,
                contact_posture="overhead",
                court_zone="rear",
                speed_provenance="drag_launch_est" if spd else "unavailable",
            )
            for i, (lbl, st, spd) in enumerate(
                [
                    ("P1", "Serve", 42.0),
                    ("P4", "Lift", 110.0),
                    ("P1", "Smash", 185.0),
                    ("P3", "Drive", 115.0),
                    ("P2", "Net", None),
                ]
            )
        ]

        for h, w in ((1920, 1080), (1080, 1920)):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            out = draw_hud(
                frame=canvas,
                H_inv=H_inv,
                player_positions_px=players_px,
                player_positions_m=players_m,
                shot_type_counts={"Serve": 1, "Lift": 1, "Smash": 1, "Drive": 1, "Net": 1},
                active_shot=shots[-1],
                shot_count=len(shots),
                t_sec=8.4,
                rally_end_sec=15.0,
                player_observed={k: True for k in players_px},
                player_heads_px=players_heads,
                recent_shots=shots,
            )
            self.assertEqual(out.shape, (h, w, 3))
            self.assertGreater(int(np.count_nonzero(out)), 50000)


class TestV33AccuracyUpgrades(unittest.TestCase):
    def _make_sample_homography(self, w: int = 1280, h: int = 720):
        from gemini_shots import ALL_SHOT_TYPES

        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, w, h, "full_doubles")
        H_inv = invert_homography(H, "full_doubles")
        return H, H_inv

    def test_pose_gates_offcourt_noise_and_adds_visual_swing(self) -> None:
        audio_peaks = [
            {"t_sec": 1.0, "strength": 4.2, "onset": 2.0, "tier": "medium"},  # neighboring court pop
            {"t_sec": 2.0, "strength": 6.5, "onset": 3.0, "tier": "strong"},  # real on-court smash
        ]
        swing_kin = {
            "fps": 30.0,
            "sampled_hz": 10.0,
            "players": {
                "P1": [
                    {"t_sec": 1.0, "swing_score": 0.08, "wrist_speed": 0.1, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 2.0, "swing_score": 1.45, "wrist_speed": 2.0, "lunge_impulse": 0.5, "pose_posture": "overhead"},
                    {"t_sec": 2.5, "swing_score": 0.90, "wrist_speed": 0.4, "lunge_impulse": 0.6, "pose_posture": "mid"},  # footwork bump
                    {"t_sec": 3.0, "swing_score": 0.12, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 3.1, "swing_score": 1.65, "wrist_speed": 2.1, "lunge_impulse": 1.5, "pose_posture": "underhand"},
                    {"t_sec": 3.2, "swing_score": 0.15, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                ],
                "P2": [
                    {"t_sec": 1.0, "swing_score": 0.05, "wrist_speed": 0.1, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 2.0, "swing_score": 0.18, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                ],
            },
        }
        out = gate_and_augment_candidates_with_pose(audio_peaks, swing_kin, None, fps=30.0, match_format="doubles")
        times = [round(c["t_sec"], 2) for c in out]
        self.assertNotIn(1.0, times)
        self.assertNotIn(2.5, times)
        self.assertIn(2.0, times)
        self.assertIn(3.1, times)
        p20 = next(c for c in out if abs(c["t_sec"] - 2.0) < 0.05)
        self.assertEqual(p20["likely_hitter"], "P1")
        self.assertTrue(p20["pose_confirmed"])
        p31 = next(c for c in out if abs(c["t_sec"] - 3.1) < 0.05)
        self.assertEqual(p31["source"], "visual_swing")
        self.assertEqual(p31["pose_posture"], "underhand")

    def test_visual_only_candidates_and_gap_windows_without_audio(self) -> None:
        swing_kin = {
            "fps": 30.0,
            "sampled_hz": 10.0,
            "players": {
                "P1": [
                    {"t_sec": 1.8, "swing_score": 0.10, "wrist_speed": 0.1, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 1.9, "swing_score": 1.72, "wrist_speed": 2.4, "lunge_impulse": 0.8, "pose_posture": "overhead"},
                    {"t_sec": 2.0, "swing_score": 0.15, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 4.0, "swing_score": 0.90, "wrist_speed": 0.3, "lunge_impulse": 0.2, "pose_posture": "mid"},  # ignored footwork
                ],
            },
        }
        vis_only = gate_and_augment_candidates_with_pose([], swing_kin, None, fps=30.0, match_format="doubles")
        self.assertEqual(len(vis_only), 1)
        self.assertEqual(vis_only[0]["source"], "visual_swing")
        self.assertAlmostEqual(vis_only[0]["t_sec"], 1.9, places=2)

        # Without audio peaks, missing opening Serve and >=1.55s mid-rally gap still generate audit windows
        raw_shots = [
            {"shot_number": 1, "timestamp_sec": 3.0, "player_label": "P3", "shot_type": "Lift"},
            {"shot_number": 2, "timestamp_sec": 5.0, "player_label": "P1", "shot_type": "Smash"},
        ]
        windows = _find_suspicious_gap_windows(raw_shots, [], duration_sec=8.0, match_format="doubles")
        reasons = " | ".join(w["reason"] for w in windows)
        self.assertIn("opening Serve", reasons)
        self.assertIn("long visual gap", reasons)

    def test_mid_rally_tracked_ode_handles_crosscourt_azimuth_offset(self) -> None:
        w, h = 1280, 720
        _, H_inv = self._make_sample_homography(w, h)
        # True Smash launched 15 deg cross-court from hitter (2.4, 10.6) relative to opponent foot (3.0, 2.5)
        sx, sy, ex, ey = 2.4, 10.6, 3.0, 2.5
        base_ang = np.arctan2(ey - sy, ex - sx)
        true_ang = base_ang + np.radians(15.0)
        ux, uy = float(np.cos(true_ang)), float(np.sin(true_ang))
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(64.0, np.radians(-8.0), 2.55, 0.55, step_s=0.005)
        obs = []
        for t_s in np.linspace(0.03, 0.26, 8):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx + s_i * ux, sy + s_i * uy, z_i)
            self.assertIsNotNone(proj)
            obs.append((float(t_s), float(proj[0]), float(proj[1]), 0.85))
        spd, prov = solve_shuttle_speed_from_observations(
            obs=obs,
            H_inv_list=[H_inv],
            fps=30.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Smash",
            dt_flight=0.28,
            start_posture="overhead",
            end_posture="underhand",
            has_opp_endpoint=True,
            shot_label="#1 Smash",
        )
        self.assertEqual(prov, "tracked_drag_ode")
        self.assertIsNotNone(spd)
        self.assertGreater(spd, 175.0)
        self.assertLess(spd, 320.0)

    def test_resolve_audit_timestamp_protects_orig_time(self) -> None:
        wmap = [
            {"window_id": 1, "orig_start": 10.0, "orig_end": 12.0, "reel_start": 0.3, "reel_end": 2.3},
            {"window_id": 2, "orig_start": 18.5, "orig_end": 20.0, "reel_start": 2.6, "reel_end": 4.1},
        ]
        # Direct burned-in ORIG timestamp
        self.assertAlmostEqual(_resolve_audit_timestamp(11.25, 1, wmap), 11.25, places=3)
        # Accidental local stitched-reel timestamp remapped cleanly to ORIG time
        self.assertAlmostEqual(_resolve_audit_timestamp(3.10, 2, wmap), 19.00, places=3)
        # Out-of-window hallucination rejected
        self.assertIsNone(_resolve_audit_timestamp(25.0, 2, wmap))

    def test_pose_tiebreaker_and_relaxed_ghost_pruning(self) -> None:
        swing_kin = {
            "fps": 30.0,
            "sampled_hz": 10.0,
            "players": {
                "P1": [{"t_sec": 4.0, "swing_score": 0.12, "pose_posture": "mid"}],
                "P2": [{"t_sec": 4.0, "swing_score": 1.35, "pose_posture": "overhead"}],
            },
        }
        shots = [
            {"timestamp_sec": 4.0, "player_label": "P1", "peak_strength": 6.0, "quality_score": 7.0},
        ]
        corrected = _apply_pose_hitter_tiebreaker(shots, "doubles", swing_kin)
        self.assertEqual(corrected, 1)
        self.assertEqual(shots[0]["player_label"], "P2")

        # Rapid 0.45s same-side hits BOTH pose-confirmed must survive
        rapid_confirmed = [
            {"timestamp_sec": 5.0, "player_label": "P1", "peak_strength": 5.0, "quality_score": 7.0, "pose_confirmed": True, "pose_score": 1.0},
            {"timestamp_sec": 5.45, "player_label": "P2", "peak_strength": 4.0, "quality_score": 7.0, "pose_confirmed": True, "pose_score": 0.9},
        ]
        kept = _prune_same_side_ghosts(rapid_confirmed, "doubles", max_dt=0.72, hard_min_dt=0.35)
        self.assertEqual(len(kept), 2)

        # Rapid 0.45s where one is NOT pose-confirmed gets pruned
        rapid_unconfirmed = [
            {"timestamp_sec": 5.0, "player_label": "P1", "peak_strength": 8.0, "quality_score": 7.0, "pose_confirmed": True, "pose_score": 1.0},
            {"timestamp_sec": 5.45, "player_label": "P2", "peak_strength": 2.0, "quality_score": 6.0, "pose_confirmed": False, "pose_score": 0.1},
        ]
        pruned = _prune_same_side_ghosts(rapid_unconfirmed, "doubles", max_dt=0.72, hard_min_dt=0.35)
        self.assertEqual(len(pruned), 1)
        self.assertEqual(pruned[0]["player_label"], "P1")

    def test_active_court_mask_and_tracked_drag_ode_solver(self) -> None:
        w, h = 1280, 720
        _, H_inv = self._make_sample_homography(w, h)
        mask = build_active_court_airspace_mask(H_inv, w, h)
        # Active center court must be kept; far left/right side courts must be masked out
        self.assertEqual(int(mask[420, 640]), 255)
        self.assertEqual(int(mask[420, 20]), 0)
        self.assertEqual(int(mask[420, w - 20]), 0)

        # Synthesize a fast Smash (70 m/s ~= 252 km/h, -9 deg) from near rear (2.8, 11.2) -> far (3.4, 2.5)
        sx, sy, ex, ey = 2.8, 11.2, 3.4, 2.5
        dx, dy = ex - sx, ey - sy
        dist = float(np.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        v_true_mps = 70.0
        th_true_rad = np.radians(-9.0)
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(v_true_mps, th_true_rad, 2.55, 0.45, step_s=0.005)
        obs = []
        for t_s in np.linspace(0.03, 0.30, 8):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx + s_i * ux, sy + s_i * uy, z_i)
            self.assertIsNotNone(proj)
            obs.append((float(t_s), float(proj[0]), float(proj[1]), 0.85))

        # Test rally-ending Smash (no opponent next shot!) still returns accurate tracked_drag_ode speed
        spd, prov = solve_shuttle_speed_from_observations(
            obs=obs,
            H_inv_list=[H_inv],
            fps=30.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Smash",
            dt_flight=None,
            start_posture="overhead",
            end_posture="underhand",
            has_opp_endpoint=False,
        )
        self.assertEqual(prov, "tracked_drag_ode")
        self.assertIsNotNone(spd)
        self.assertGreater(spd, 180.0)
        self.assertLess(spd, 340.0)

        # Synthesize a Lift (30 m/s ~= 108 km/h, 45 deg) and verify it isn't over-estimated
        t_l, s_l, z_l, _ = _integrate_trajectory_2d(30.0, np.radians(45.0), 0.75, 1.9, step_s=0.005)
        obs_lift = []
        for t_s in np.linspace(0.04, 0.40, 9):
            s_i = float(np.interp(t_s, t_l, s_l))
            z_i = float(np.interp(t_s, t_l, z_l))
            proj = project_3d_court_to_image(H_inv, 2.2 + s_i * 0.08, 8.2 - s_i * 0.99, z_i)
            obs_lift.append((float(t_s), float(proj[0]), float(proj[1]), 0.85))
        spd_l, prov_l = solve_shuttle_speed_from_observations(
            obs=obs_lift,
            H_inv_list=[H_inv],
            fps=30.0,
            hit_frame=0,
            sx_m=2.2,
            sy_m=8.2,
            ex_m=2.9,
            ey_m=0.8,
            shot_type="Lift",
            dt_flight=1.75,
            start_posture="underhand",
            end_posture="overhead",
            has_opp_endpoint=True,
        )
        self.assertEqual(prov_l, "tracked_drag_ode")
        self.assertIsNotNone(spd_l)
        self.assertLess(spd_l, 165.0)

        # Noisy garbage points must cleanly return unavailable
        bad_obs = [(0.05, 10.0, 10.0, 0.5), (0.10, 900.0, 600.0, 0.5), (0.15, 200.0, 50.0, 0.5)]
        spd_b, prov_b = solve_shuttle_speed_from_observations(
            obs=bad_obs, H_inv_list=[H_inv], fps=30.0, hit_frame=0,
            sx_m=sx, sy_m=sy, ex_m=ex, ey_m=ey, shot_type="Smash", has_opp_endpoint=False,
        )
        self.assertIsNone(spd_b)
        self.assertEqual(prov_b, "unavailable")

    def test_motion_blob_fallback_tracks_synthetic_shuttle(self) -> None:
        h, w = 240, 320
        bg = np.full((h, w, 3), 40, dtype=np.uint8)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        mask = np.full((h, w), 255, dtype=np.uint8)
        frames = []
        rel_times = []
        for k in range(10):
            fr = bg.copy()
            cx = 160 + k * 6
            cy = 180 - k * 14
            cv2.circle(fr, (cx, cy), 4, (245, 245, 245), -1)
            frames.append(fr)
            rel_times.append(k / 30.0)
        cands = extract_motion_blob_candidates(frames, bg_gray, [mask] * len(frames))
        track = _select_post_hit_tracklet(cands, rel_times, (160.0, 180.0), (0.3, -1.0), ppm_x_ref=40.0)
        self.assertGreaterEqual(len(track), 6)

    def test_camera_stabilization_static_bypass_and_pan_recovery(self) -> None:
        w, h = 640, 360
        H_ref, H_inv_ref = self._make_sample_homography(w, h)
        rng = np.random.default_rng(7)
        # Textured court-like background with corners for LK optical flow
        base = np.full((h, w, 3), 50, dtype=np.uint8)
        for _ in range(90):
            x = int(rng.integers(20, w - 20))
            y = int(rng.integers(20, h - 20))
            sz = int(rng.integers(6, 14))
            col = tuple(int(c) for c in rng.integers(140, 250, size=3))
            cv2.rectangle(base, (x, y), (x + sz, y + sz), col, -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            static_mp4 = Path(tmpdir) / "static.mp4"
            moved_mp4 = Path(tmpdir) / "moved.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            # Static clip
            ws = cv2.VideoWriter(str(static_mp4), fourcc, 30.0, (w, h))
            for _ in range(10):
                ws.write(base)
            ws.release()
            fp_static = [{} for _ in range(10)]
            _, _, st_static = estimate_camera_homographies(static_mp4, H_ref, H_inv_ref, fp_static, w, h, ref_frame_idx=0)
            self.assertFalse(st_static["camera_stabilized"])
            self.assertLess(st_static["median_shift_px"], 1.0)

            # Panned clip (+2 px/frame right pan) with a moving player box that must be masked out
            wm = cv2.VideoWriter(str(moved_mp4), fourcc, 30.0, (w, h))
            fp_moved = []
            for f_i in range(10):
                shift_x = float(f_i * 2.5)
                M_pan = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, 0.0]], dtype=np.float32)
                fr = cv2.warpAffine(base, M_pan, (w, h), borderMode=cv2.BORDER_REFLECT)
                px0 = 280 + f_i * 6
                cv2.rectangle(fr, (px0, 140), (px0 + 45, 250), (0, 255, 0), -1)
                wm.write(fr)
                fp_moved.append(
                    {"P1": {"foot_px": (px0 + 22.0, 250.0), "head_px": (px0 + 22.0, 140.0), "court_m": (3.0, 10.0), "bbox": (float(px0), 140.0, float(px0 + 45), 250.0)}}
                )
            wm.release()
            H_list, _, st_moved = estimate_camera_homographies(moved_mp4, H_ref, H_inv_ref, fp_moved, w, h, ref_frame_idx=0)
            self.assertTrue(st_moved["camera_stabilized"])
            # Last frame shifted ~22.5 px right; mapping (320 + 22.5, 180) through H_list[-1] matches (320, 180) through H_ref
            p_ref = cv2.perspectiveTransform(np.array([[[320.0, 180.0]]], dtype=np.float32), H_ref)[0][0]
            p_cor = cv2.perspectiveTransform(np.array([[[342.5, 180.0]]], dtype=np.float32), H_list[-1])[0][0]
            self.assertLess(float(np.hypot(p_ref[0] - p_cor[0], p_ref[1] - p_cor[1])), 0.25)

    def test_hud_stacked_pill_collision_avoidance_and_dropout_bridge(self) -> None:
        # 4 stacked players at identical (x, y) must produce zero overlapping pill rectangles
        items = [
            {"label": f"P{i}", "hx": 540.0, "hy": 420.0, "pw": 48, "ph": 26, "foot_y": 560 + i}
            for i in range(1, 5)
        ]
        excl = [(20, 20, 320, 190), (880, 20, 1060, 150)]
        placed = _resolve_pill_placements(items, 1080, 1920, s=1.0, exclusion_rects=excl)
        rects = [(v[0], v[1], v[2], v[3]) for v in placed.values()]
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                self.assertEqual(_rects_overlap_area(rects[i], rects[j]), 0, f"Overlap between {rects[i]} and {rects[j]}")
            for er in excl:
                self.assertEqual(_rects_overlap_area(rects[i], er), 0)

        # Single-frame missing player slot must be smoothly bridged without disappearing
        tracks = [
            {"P1": {"foot_px": (100.0, 200.0), "head_px": (100.0, 100.0), "court_m": (2.0, 10.0), "observed": True}},
            {},  # single-frame dropout
            {"P1": {"foot_px": (110.0, 200.0), "head_px": (110.0, 100.0), "court_m": (2.2, 10.0), "observed": True}},
        ]
        bridged = _stabilize_hud_player_tracks(tracks, fps=30.0)
        self.assertIn("P1", bridged[1])
        self.assertAlmostEqual(bridged[1]["P1"]["foot_px"][0], 105.0, places=1)
        self.assertEqual(bridged[1]["P1"]["obs_alpha"], 1.0)


class TestV35ArchitecturalFixes(unittest.TestCase):
    def _make_sample_homography(self, w: int = 1080, h: int = 1920):
        corners = [[0.28, 0.45], [0.72, 0.45], [0.92, 0.88], [0.08, 0.88]]
        H = build_homography(corners, w, h, "full_doubles")
        H_inv = invert_homography(H, "full_doubles")
        return H, H_inv

    def test_partial_body_split_and_appearance_drift_collapse_guard(self) -> None:
        h, w = 500, 400
        # P1 covers upper torso (y=120..260); P2 drifted onto P1's lower legs (y=250..360) -> low mask IoU < 0.15!
        p1_box = (120.0, 120.0, 200.0, 260.0)
        p2_box = (125.0, 250.0, 195.0, 360.0)
        black_shirt = (18.0, 0.0, 0.0)
        grey_shirt = (72.0, -2.0, -4.0)
        frame_obs = {
            "P1": {
                "bbox": p1_box,
                "foot_px": (160.0, 260.0),
                "court_m": (2.6, 10.2),
                "mask_h": 140.0,
                "torso_lab": black_shirt,
            },
            "P2": {
                "bbox": p2_box,
                "foot_px": (160.0, 360.0),
                "court_m": (2.6, 10.8),
                "mask_h": 110.0,
                "torso_lab": black_shirt,  # drifted onto P1's black shirt
            },
        }
        frame_masks = {
            "P1": _rect_mask(h, w, (120, 120, 200, 260)),
            "P2": _rect_mask(h, w, (125, 250, 195, 360)),
        }
        ref_labs = {"P1": black_shirt, "P2": grey_shirt}
        last_foot = {"P1": (160.0, 265.0), "P2": (300.0, 340.0)}
        out_obs, _ = _filter_frame_slot_collisions(
            frame_obs, frame_masks, "doubles", last_foot, ref_labs=ref_labs
        )
        self.assertIn("P1", out_obs)
        self.assertNotIn("P2", out_obs)

    def test_strict_net_boundary_blocks_far_hijack_of_near_net_player(self) -> None:
        w, h = 1080, 1920
        H, H_inv = self._make_sample_homography(w, h)
        f_px, z_far_m = _calibrate_pinhole(H_inv, w)
        # Project a near-court player standing close to the net at (4.5, 6.95)
        pt = cv2.perspectiveTransform(np.array([[[4.5, 6.95]]], dtype=np.float32), H_inv)[0][0]
        fx, fy = float(pt[0]), float(pt[1])
        near_box = (fx - 60.0, fy - 240.0, fx + 60.0, fy)
        # Strict 0.12m margin must reject this near-court player as a "far" slot
        self.assertFalse(_box_side_ok(near_box, H, "far", y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m))
        self.assertTrue(_box_side_ok(near_box, H, "near", y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m))

        # Even if feet land right at y=6.72m, an oversized foreground box must be blocked for far slots
        pt_net = cv2.perspectiveTransform(np.array([[[4.5, 6.72]]], dtype=np.float32), H_inv)[0][0]
        nx, ny = float(pt_net[0]), float(pt_net[1])
        huge_box = (nx - 90.0, ny - 480.0, nx + 90.0, ny)
        self.assertFalse(_box_side_ok(huge_box, H, "far", y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m))

    def test_yolo_drift_audit_prunes_collapsed_tail(self) -> None:
        w, h = 1080, 1920
        H, H_inv = self._make_sample_homography(w, h)
        f_px, z_far_m = _calibrate_pinhole(H_inv, w)
        pt_left = cv2.perspectiveTransform(np.array([[[2.0, 10.4]]], dtype=np.float32), H_inv)[0][0]
        pt_right = cv2.perspectiveTransform(np.array([[[4.6, 9.8]]], dtype=np.float32), H_inv)[0][0]
        box_left = (float(pt_left[0]) - 60, float(pt_left[1]) - 260, float(pt_left[0]) + 60, float(pt_left[1]))
        box_left_sub = (float(pt_left[0]) - 50, float(pt_left[1]) - 150, float(pt_left[0]) + 50, float(pt_left[1]))
        box_right = (float(pt_right[0]) - 55, float(pt_right[1]) - 240, float(pt_right[0]) + 55, float(pt_right[1]))

        black_lab = (18.0, 0.0, 0.0)
        grey_lab = (72.0, -2.0, -3.0)
        ref_labs = {"P1": black_lab, "P2": grey_lab, "P3": (60.0, 10.0, 10.0), "P4": (30.0, -10.0, 5.0)}

        obs = {}
        pre_dets = {}
        for f_i in (0, 30, 60, 90, 120):
            if f_i < 60:
                obs[f_i] = {
                    "P1": {"bbox": box_left, "court_m": (2.0, 10.4), "torso_lab": black_lab},
                    "P2": {"bbox": box_right, "court_m": (4.6, 9.8), "torso_lab": grey_lab},
                }
            else:
                # Collapsed tail: both P1 and P2 sitting on left person while right person is unclaimed!
                obs[f_i] = {
                    "P1": {"bbox": box_left, "court_m": (2.0, 10.4), "torso_lab": black_lab},
                    "P2": {"bbox": box_left_sub, "court_m": (2.0, 10.5), "torso_lab": black_lab},
                }
            pre_dets[f_i] = [
                {"box": box_left, "conf": 0.90, "torso_lab": black_lab},
                {"box": box_right, "conf": 0.88, "torso_lab": grey_lab},
            ]

        pruned = _audit_and_prune_sam_drift_with_yolo(
            cap=None,
            observations=obs,
            H=H,
            H_inv=H_inv,
            fps=60.0,
            match_format="doubles",
            f_px=f_px,
            z_far_m=z_far_m,
            ref_labs=ref_labs,
            precomputed_dets=pre_dets,
        )
        self.assertGreaterEqual(pruned, 3)
        self.assertIn("P2", obs[0])
        self.assertIn("P1", obs[90])
        self.assertNotIn("P2", obs[90])
        self.assertNotIn("P2", obs[120])

    def test_ode_fixed_length_residuals_never_crash_when_net_crossing_toggles(self) -> None:
        w, h = 1280, 720
        from gemini_shots import ALL_SHOT_TYPES

        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, w, h, "full_doubles")
        H_inv = invert_homography(H, "full_doubles")
        # Short low-speed Net observations near the net where trial trajectories flip across x_net_m
        sx, sy, ex, ey = 2.8, 8.1, 3.1, 5.2
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(12.0, np.radians(38.0), 1.20, 0.65, step_s=0.005)
        dx, dy = ex - sx, ey - sy
        dist = float(np.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        obs = []
        for t_s in np.linspace(0.03, 0.38, 10):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx + s_i * ux, sy + s_i * uy, z_i)
            self.assertIsNotNone(proj)
            obs.append((float(t_s), float(proj[0]), float(proj[1]), 0.80))

        spd, prov = solve_shuttle_speed_from_observations(
            obs=obs,
            H_inv_list=[H_inv],
            fps=60.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Net",
            dt_flight=0.60,
            start_posture="underhand",
            end_posture="underhand",
            has_opp_endpoint=True,
            shot_label="#15 Net",
            H_hit=H,
        )
        self.assertEqual(prov, "tracked_drag_ode")
        self.assertIsNotNone(spd)
        self.assertGreaterEqual(spd, SHOT_SPEED_BOUNDS_KMH["Net"][0])
        self.assertLessEqual(spd, SHOT_SPEED_BOUNDS_KMH["Net"][1])

    def test_shot_speed_bounds_reject_absurd_speeds(self) -> None:
        # 1) Endpoint fallback must reject slow 15-40 km/h Drive or Clear instead of emitting nonsense
        spd_slow_drive, prov_d = solve_shuttle_launch_speed_kmh(
            dist_m=3.0, dt_flight=1.05, shot_type="Drive", start_posture="mid", end_posture="mid", sy_m=8.0, ey_m=5.0
        )
        self.assertIsNone(spd_slow_drive)
        self.assertEqual(prov_d, "unavailable")

        spd_slow_clear, prov_c = solve_shuttle_launch_speed_kmh(
            dist_m=3.2, dt_flight=2.40, shot_type="Clear", start_posture="overhead", end_posture="overhead", sy_m=8.5, ey_m=5.3
        )
        self.assertIsNone(spd_slow_clear)
        self.assertEqual(prov_c, "unavailable")

        # 2) Tracked ODE must reject a 140+ km/h trajectory labeled as a delicate Net shot
        w, h = 1280, 720
        from gemini_shots import ALL_SHOT_TYPES

        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H_inv = invert_homography(build_homography(corners, w, h, "full_doubles"), "full_doubles")
        sx, sy, ex, ey = 2.8, 8.2, 3.2, 4.8
        dx, dy = ex - sx, ey - sy
        dist = float(np.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(45.0, np.radians(15.0), 1.20, 0.40, step_s=0.005)
        obs_fast = []
        for t_s in np.linspace(0.02, 0.18, 7):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx + s_i * ux, sy + s_i * uy, z_i)
            obs_fast.append((float(t_s), float(proj[0]), float(proj[1]), 0.9))
        spd_net, prov_net = solve_shuttle_speed_from_observations(
            obs=obs_fast,
            H_inv_list=[H_inv],
            fps=60.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Net",
            dt_flight=None,
            start_posture="underhand",
            end_posture="underhand",
            has_opp_endpoint=False,
        )
        self.assertIsNone(spd_net)
        self.assertEqual(prov_net, "unavailable")

    def test_extract_shuttle_turnaround_events_detects_far_and_near_reversals(self) -> None:
        w, h = 1080, 1920
        _, H_inv = self._make_sample_homography(w, h)
        fps = 30.0
        n_frames = 90
        tracks = [
            {
                "P1": {"bbox": (360.0, 1180.0, 480.0, 1460.0), "head_px": (420.0, 1180.0), "foot_px": (420.0, 1460.0)},
                "P3": {"bbox": (380.0, 760.0, 440.0, 880.0), "head_px": (410.0, 760.0), "foot_px": (410.0, 880.0)},
            }
            for _ in range(n_frames)
        ]
        # Synthetic V-shape shuttle flight: near(420,1220) -> far(410,800) at f=30 (1.0s) -> near(420,1240) at f=54 (1.8s) -> far(410,820)
        dets = {}
        for f in range(10, 76):
            if f <= 30:
                u = (f - 10) / 20.0
                px, py = 420.0 - 10.0 * u, 1220.0 - 420.0 * u
            elif f <= 54:
                u = (f - 30) / 24.0
                px, py = 410.0 + 10.0 * u, 800.0 + 440.0 * u
            else:
                u = (f - 54) / 22.0
                px, py = 420.0 - 10.0 * u, 1240.0 - 420.0 * u
            dets[f] = [(px, py, 0.90)]

        out = extract_shuttle_turnaround_events(dets, tracks, [H_inv] * n_frames, fps, w, h, "doubles")
        trs = out["turnarounds"]
        self.assertGreaterEqual(len(trs), 2)
        far_rev = next((e for e in trs if abs(e["t_sec"] - 1.0) <= 0.15), None)
        near_rev = next((e for e in trs if abs(e["t_sec"] - 1.8) <= 0.15), None)
        self.assertIsNotNone(far_rev, f"Missing far reversal at 1.0s in {trs}")
        self.assertIsNotNone(near_rev, f"Missing near reversal at 1.8s in {trs}")
        self.assertEqual(far_rev["side"], "far")
        self.assertEqual(far_rev["nearest_player"], "P3")
        self.assertEqual(near_rev["side"], "near")
        self.assertEqual(near_rev["nearest_player"], "P1")
        self.assertIsNotNone(out["active_rally_bounds"])

    def test_pre_serve_audit_always_triggers_and_tags_focus_side(self) -> None:
        # Even when Pass 1 labeled Shot #1 as Serve at 5.4s (P2 near), Pass 2 MUST audit far side before 5.4s
        raw_shots = [
            {"shot_number": 1, "timestamp_sec": 5.4, "player_label": "P2", "shot_type": "Serve"},
            {"shot_number": 2, "timestamp_sec": 6.2, "player_label": "P3", "shot_type": "Lift"},
        ]
        turnarounds = [{"t_sec": 4.4, "side": "far", "nearest_player": "P4", "angle_deg": 120.0}]
        windows = _find_suspicious_gap_windows(
            raw_shots, [], duration_sec=10.0, match_format="doubles", shuttle_turnarounds=turnarounds
        )
        serve_win = next((w for w in windows if "opening Serve" in w["reason"]), None)
        self.assertIsNotNone(serve_win)
        self.assertEqual(serve_win["focus_side"], "far")
        rev_win = next((w for w in windows if "shuttle reversal" in w["reason"]), None)
        self.assertIsNotNone(rev_win)
        self.assertEqual(rev_win["focus_side"], "far")

    def test_near_pose_posture_fusion_cross_side_tiebreaker_and_dead_ball_pruning(self) -> None:
        fps = 30.0
        total_frames = int(28.0 * fps)
        tracks = [
            {
                "P1": {"court_m": (2.2, 10.6), "foot_px": (400.0, 1200.0)},
                "P2": {"court_m": (4.4, 8.2), "foot_px": (680.0, 1050.0)},
                "P3": {"court_m": (1.8, 3.0), "foot_px": (420.0, 800.0)},
                "P4": {"court_m": (4.5, 3.2), "foot_px": (640.0, 810.0)},
            }
            for _ in range(total_frames)
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 15.0,
            "players": {
                "P1": [
                    {"t_sec": 8.0, "swing_score": 0.35, "wrist_speed": 0.4, "pose_posture": "mid", "wrist_px": (400.0, 1050.0)},
                    {"t_sec": 18.0, "swing_score": 2.10, "wrist_speed": 3.4, "pose_posture": "overhead", "wrist_px": (410.0, 900.0)},
                    {"t_sec": 21.3, "swing_score": 1.95, "wrist_speed": 2.8, "pose_posture": "overhead", "wrist_px": (410.0, 910.0)},
                    {"t_sec": 27.5, "swing_score": 0.12, "wrist_speed": 0.1, "pose_posture": "mid", "wrist_px": (400.0, 1080.0)},
                ],
                "P2": [
                    {"t_sec": 8.0, "swing_score": 1.40, "wrist_speed": 2.3, "pose_posture": "underhand", "wrist_px": (680.0, 1020.0)},
                    {"t_sec": 18.0, "swing_score": 0.20, "wrist_speed": 0.2, "pose_posture": "mid", "wrist_px": (680.0, 980.0)},
                    {"t_sec": 21.3, "swing_score": 0.15, "wrist_speed": 0.2, "pose_posture": "mid", "wrist_px": (680.0, 980.0)},
                    {"t_sec": 27.5, "swing_score": 0.10, "wrist_speed": 0.1, "pose_posture": "mid", "wrist_px": (680.0, 980.0)},
                ],
                "P3": [
                    {"t_sec": 18.0, "swing_score": 0.15, "wrist_speed": 0.2, "pose_posture": "mid", "wrist_px": (420.0, 760.0)},
                    {"t_sec": 21.3, "swing_score": 0.18, "wrist_speed": 0.2, "pose_posture": "mid", "wrist_px": (420.0, 760.0)},
                    {"t_sec": 27.5, "swing_score": 0.10, "wrist_speed": 0.1, "pose_posture": "mid", "wrist_px": (420.0, 760.0)},
                ],
                "P4": [
                    {"t_sec": 18.0, "swing_score": 0.10, "wrist_speed": 0.1, "pose_posture": "mid", "wrist_px": (640.0, 770.0)},
                ],
            },
        }
        gemini_res = {
            "shots": [
                {"timestamp_sec": 4.5, "player_label": "P4", "shot_type": "Serve", "contact_posture": "underhand", "quality_score": 7.0},
                # Same-side error (P1 split-stepping at 0.35 while P2 lunged underhand) + bad Drop label
                {"timestamp_sec": 8.0, "player_label": "P1", "shot_type": "Drop", "contact_posture": "overhead", "quality_score": 7.0},
                # Cross-side error (#10): P1 jump smash credited to P3
                {"timestamp_sec": 18.0, "player_label": "P3", "shot_type": "Smash", "contact_posture": "overhead", "quality_score": 8.5},
                # Cross-side + wrong type (#12): P1 overhead jump stroke credited to P3 as mid Drive
                {"timestamp_sec": 21.3, "player_label": "P3", "shot_type": "Drive", "contact_posture": "mid", "quality_score": 7.5},
                {"timestamp_sec": 21.9, "player_label": "P4", "shot_type": "Lift", "contact_posture": "underhand", "quality_score": 6.5},
                # Trailing post-rally ghost shot (no moving shuttle after 25.0s, low swing)
                {"timestamp_sec": 27.5, "player_label": "P3", "shot_type": "Net", "contact_posture": "underhand", "quality_score": 5.0},
            ]
        }
        turnarounds = [
            {"t_sec": 18.0, "side": "near", "nearest_player": "P1"},
            {"t_sec": 21.3, "side": "near", "nearest_player": "P1"},
        ]
        moving_times = [4.6, 8.1, 18.0, 21.3, 22.0, 24.5]
        prepped = prepare_shot_candidates(
            gemini_result=gemini_res,
            player_tracks=tracks,
            audio_peaks=[],
            fps=fps,
            total_frames=total_frames,
            match_format="doubles",
            swing_kinematics=swing_kin,
            shuttle_turnarounds=turnarounds,
            shuttle_moving_times=moving_times,
        )
        # Dead-ball ghost at 27.5s must be pruned -> 5 shots remain
        self.assertEqual(len(prepped), 5)
        self.assertLess(prepped[-1]["timestamp_sec"], 26.0)
        # 8.0s reassigned P1 -> P2 (despite P1 split-step 0.35), posture overridden -> underhand -> Lift/Net (not Drop)
        s8 = next(s for s in prepped if abs(s["timestamp_sec"] - 8.0) < 0.05)
        self.assertEqual(s8["player_label"], "P2")
        self.assertEqual(s8["contact_posture"], "underhand")
        self.assertIn(s8["shot_type"], ("Net", "Lift"))
        # 18.0s rescued from P3 -> P1
        s18 = next(s for s in prepped if abs(s["timestamp_sec"] - 18.0) < 0.05)
        self.assertEqual(s18["player_label"], "P1")
        # 21.3s rescued from P3 -> P1 and overhead Drive -> Smash (dt=0.6s <= 0.72s)
        s21 = next(s for s in prepped if abs(s["timestamp_sec"] - 21.3) < 0.05)
        self.assertEqual(s21["player_label"], "P1")
        self.assertEqual(s21["contact_posture"], "overhead")
        self.assertEqual(s21["shot_type"], "Smash")

    def test_transient_503_retries_with_backoff_without_blacklisting_model(self) -> None:
        calls = []

        def _fake_create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "gemini-3.8-flash":
                raise RuntimeError("Error code: 503 - service_unavailable high demand")
            return SimpleNamespace(output_text='{"shots": []}')

        stub_client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))
        exhausted: set[str] = set()
        parsed, model_used = _call_gemini_with_retries(
            client=stub_client,
            models_to_try=["gemini-3.8-flash", "gemini-3.6-flash"],
            video_uri="https://example.invalid/video.mp4",
            prompt="test",
            schema={"type": "object"},
            video_fps=6.0,
            exhausted_models=exhausted,
            timeout_sec=60.0,
            backoffs=(0.0, 0.0),
        )
        self.assertEqual(parsed, {"shots": []})
        self.assertEqual(model_used, "gemini-3.6-flash")
        # 3 attempts on primary 503 model, then 1 on fallback
        self.assertEqual(
            calls,
            ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.6-flash"],
        )
        # Transient 503 must NOT permanently blacklist gemini-3.8-flash for Pass 2
        self.assertNotIn("gemini-3.8-flash", exhausted)


class TestV36ShotCountNetAndLatency(unittest.TestCase):
    def test_stationary_boundary_ghosts_pruned_while_quiet_serve_kept(self) -> None:
        fps = 30.0
        dur = 28.0
        n_frames = int(dur * fps)
        # All players stand still from 0.0..4.5s, then P2 lunges/moves > 0.7m after 4.5s serve
        tracks = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            p2_x = 4.4 if t_s <= 4.55 else min(5.2, 4.4 + (t_s - 4.55) * 1.4)
            tracks.append(
                {
                    "P1": {"court_m": (1.8, 10.4)},
                    "P2": {"court_m": (p2_x, 9.2)},
                    "P3": {"court_m": (1.8, 3.0)},
                    "P4": {"court_m": (4.4, 3.2)},
                }
            )
        swing_kin = {
            "fps": fps,
            "sampled_hz": 15.0,
            "players": {
                "P1": [
                    {"t_sec": 0.1, "swing_score": 0.08, "wrist_speed": 0.1, "lunge_impulse": 0.1},
                    {"t_sec": 2.0, "swing_score": 0.12, "wrist_speed": 0.2, "lunge_impulse": 0.1},
                    {"t_sec": 4.5, "swing_score": 0.28, "wrist_speed": 0.4, "lunge_impulse": 0.2},
                    {"t_sec": 12.0, "swing_score": 1.40, "wrist_speed": 2.2, "lunge_impulse": 1.0},
                    {"t_sec": 27.3, "swing_score": 0.15, "wrist_speed": 0.2, "lunge_impulse": 0.2},
                ],
                "P4": [
                    {"t_sec": 0.1, "swing_score": 0.05, "wrist_speed": 0.1, "lunge_impulse": 0.1},
                    {"t_sec": 2.0, "swing_score": 0.07, "wrist_speed": 0.1, "lunge_impulse": 0.1},
                    {"t_sec": 4.5, "swing_score": 0.35, "wrist_speed": 0.6, "lunge_impulse": 0.2},
                    {"t_sec": 27.3, "swing_score": 0.10, "wrist_speed": 0.2, "lunge_impulse": 0.1},
                ],
            },
        }
        shots = [
            {"timestamp_sec": 0.1, "player_label": "P2", "shot_type": "Serve", "peak_strength": 0.0},
            {"timestamp_sec": 2.0, "player_label": "P4", "shot_type": "Drive", "peak_strength": 0.0},
            {"timestamp_sec": 4.5, "player_label": "P4", "shot_type": "Serve", "peak_strength": 0.0},
            {"timestamp_sec": 12.0, "player_label": "P1", "shot_type": "Smash", "peak_strength": 0.0},
            {"timestamp_sec": 27.3, "player_label": "P2", "shot_type": "Drive", "peak_strength": 0.0},
        ]
        pruned = _prune_stationary_boundary_ghosts(shots, tracks, swing_kin, fps, dur)
        self.assertEqual([s["timestamp_sec"] for s in pruned], [4.5, 12.0])

    def test_front_court_net_shots_recognized_mid_rally_and_rally_ending(self) -> None:
        fps = 30.0
        total_frames = int(28.0 * fps)
        tracks = [
            {
                "P1": {"court_m": (2.2, 10.6), "foot_px": (400.0, 1200.0)},
                "P2": {"court_m": (4.0, 8.0), "foot_px": (660.0, 1020.0)},
                "P3": {"court_m": (2.0, 2.8), "foot_px": (420.0, 780.0)},
                "P4": {"court_m": (4.1, 5.2), "foot_px": (640.0, 860.0)},
            }
            for _ in range(total_frames)
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 15.0,
            "players": {
                "P2": [
                    # Low lunge net touch at 13.0s (Gemini wrongly called it mid Drive)
                    {"t_sec": 13.0, "swing_score": 0.90, "wrist_speed": 1.3, "pose_posture": "underhand", "wrist_px": (650.0, 1000.0)},
                    # Rally-ending net touch at 26.0s (also wrongly called mid Drive)
                    {"t_sec": 26.0, "swing_score": 0.85, "wrist_speed": 1.2, "pose_posture": "underhand", "wrist_px": (650.0, 1000.0)},
                ],
                "P1": [
                    # Fast mid-court Drive at 16.0s MUST stay Drive
                    {"t_sec": 16.0, "swing_score": 1.40, "wrist_speed": 2.4, "pose_posture": "mid", "wrist_px": (420.0, 1100.0)},
                ],
            },
        }
        gemini_res = {
            "shots": [
                {"timestamp_sec": 5.0, "player_label": "P4", "shot_type": "Serve", "contact_posture": "underhand", "quality_score": 7.0},
                # Front-to-front Net touch mislabeled as mid Drive
                {"timestamp_sec": 13.0, "player_label": "P2", "shot_type": "Drive", "contact_posture": "mid", "quality_score": 7.0},
                {"timestamp_sec": 13.6, "player_label": "P4", "shot_type": "Drive", "contact_posture": "mid", "quality_score": 7.0},
                {"timestamp_sec": 14.1, "player_label": "P2", "shot_type": "Lift", "contact_posture": "underhand", "quality_score": 6.5},
                # True mid-court Drive -> must stay Drive
                {"timestamp_sec": 16.0, "player_label": "P1", "shot_type": "Drive", "contact_posture": "mid", "quality_score": 7.5},
                {"timestamp_sec": 16.5, "player_label": "P3", "shot_type": "Lift", "contact_posture": "underhand", "quality_score": 6.5},
                # Rally-ending front-court Net shot mislabeled as mid Drive
                {"timestamp_sec": 26.0, "player_label": "P2", "shot_type": "Drive", "contact_posture": "mid", "quality_score": 8.0},
            ]
        }
        prepped = prepare_shot_candidates(
            gemini_result=gemini_res,
            player_tracks=tracks,
            audio_peaks=[],
            fps=fps,
            total_frames=total_frames,
            match_format="doubles",
            swing_kinematics=swing_kin,
        )
        by_t = {round(s["timestamp_sec"], 1): s for s in prepped}
        self.assertEqual(by_t[13.0]["contact_posture"], "underhand")
        self.assertEqual(by_t[13.0]["shot_type"], "Net")
        self.assertEqual(by_t[13.6]["shot_type"], "Net")
        self.assertEqual(by_t[16.0]["shot_type"], "Drive")
        self.assertEqual(by_t[26.0]["contact_posture"], "underhand")
        self.assertEqual(by_t[26.0]["shot_type"], "Net")

    def test_call_gemini_passes_low_thinking_level(self) -> None:
        captured = []

        def _fake_create(**kwargs):
            captured.append(kwargs)
            return SimpleNamespace(output_text='{"shots": []}')

        stub_client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))
        parsed, model_used = _call_gemini_with_retries(
            client=stub_client,
            models_to_try=["gemini-3.6-flash"],
            video_uri="https://example.invalid/video.mp4",
            prompt="test",
            schema={"type": "object"},
            video_fps=6.0,
            timeout_sec=60.0,
            thinking_level="low",
        )
        self.assertEqual(parsed, {"shots": []})
        self.assertEqual(model_used, "gemini-3.6-flash")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].get("generation_config"), {"thinking_level": "low"})

    def test_visual_only_pass1_prompt_omits_noisy_cue_dump(self) -> None:
        seen_prompts = []
        seen_models = []
        seen_gen_cfg = []

        class _FakeFiles:
            def upload(self, file, config):
                return SimpleNamespace(name="files/abc", uri="https://example.invalid/p.mp4", state="ACTIVE")

            def get(self, name):
                return SimpleNamespace(name=name, uri="https://example.invalid/p.mp4", state="ACTIVE")

            def delete(self, name):
                return None

        class _FakeInteractions:
            def create(self, **kwargs):
                seen_models.append(kwargs["model"])
                seen_gen_cfg.append(kwargs.get("generation_config"))
                for part in kwargs["input"]:
                    if part.get("type") == "text":
                        seen_prompts.append(part["text"])
                return SimpleNamespace(output_text='{"rally_start_sec": 4.5, "rally_end_sec": 10.0, "shots": []}')

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                self.files = _FakeFiles()
                self.interactions = _FakeInteractions()

        noisy_cues = [
            {"t_sec": 0.07, "source": "shuttle_reversal", "shuttle_side": "far"},
            {"t_sec": 1.25, "source": "visual_swing", "likely_hitter": "P1"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_mp4 = Path(tmpdir) / "preview.mp4"
            dummy_mp4.write_bytes(b"fake")
            env_patch = {"GEMINI_API_KEY": "test-key"}
            with mock.patch.dict("os.environ", env_patch, clear=False):
                os.environ.pop("GEMINI_SHOT_MODEL", None)
                os.environ.pop("GEMINI_THINKING_LEVEL", None)
                with mock.patch("gemini_shots.genai.Client", _FakeClient):
                    res = analyze_shots_with_gemini(
                        preview_path=dummy_mp4,
                        duration_sec=28.0,
                        match_format="doubles",
                        players_tracked=["P1", "P2", "P3", "P4"],
                        audio_peaks=[],
                        gated_candidates=noisy_cues,
                        visual_only=True,
                        shuttle_turnarounds=[{"t_sec": 0.07, "side": "far"}],
                    )

        self.assertEqual(res["shots"], [])
        self.assertEqual(seen_models[0], "gemini-3.5-flash-lite")
        self.assertEqual(seen_gen_cfg[0], {"thinking_level": "medium"})
        self.assertGreaterEqual(len(seen_prompts), 1)
        p1_prompt = seen_prompts[0]
        self.assertNotIn("shuttle_reversal", p1_prompt)
        self.assertNotIn("0.07", p1_prompt)
        self.assertNotIn("visual_swing", p1_prompt)
        self.assertIn("NEVER label front-court net touches as `Drive`", p1_prompt)


class TestPass1EvalFixes(unittest.TestCase):
    def test_serve_invariant_forbids_serve_after_shot_one(self) -> None:
        shots = [
            {
                "timestamp_sec": 1.0,
                "player_label": "P3",
                "shot_type": "Serve",
                "contact_posture": "underhand",
                "start_x_m": 3.0,
                "start_y_m": 4.5,
                "landing_x_m": 3.0,
                "landing_y_m": 9.0,
                "dt_next": 0.60,
                "dist_m": 4.5,
            },
            {
                "timestamp_sec": 1.6,
                "player_label": "P1",
                "shot_type": "Serve",
                "contact_posture": "mid",
                "start_x_m": 3.0,
                "start_y_m": 9.0,
                "landing_x_m": 3.0,
                "landing_y_m": 2.0,
                "dt_next": 0.55,
                "dist_m": 7.0,
            },
            {
                "timestamp_sec": 2.15,
                "player_label": "P4",
                "shot_type": "Serve",
                "contact_posture": "overhead",
                "start_x_m": 3.0,
                "start_y_m": 2.0,
                "landing_x_m": 3.0,
                "landing_y_m": 11.5,
                "dt_next": 0.90,
                "dist_m": 9.5,
            },
        ]
        refined = _validate_and_refine_shot_types(shots, match_format="doubles")
        self.assertEqual(refined[0]["shot_type"], "Serve")
        self.assertNotEqual(refined[1]["shot_type"], "Serve")
        self.assertNotEqual(refined[2]["shot_type"], "Serve")
        self.assertEqual(refined[1]["shot_type"], "Drive")
        self.assertEqual(refined[2]["shot_type"], "Clear")

    def test_trailing_continuation_windows_created_after_early_truncation(self) -> None:
        pass1_shots = [
            {"shot_number": 1, "timestamp_sec": 1.0, "player_label": "P3", "shot_type": "Serve"},
            {"shot_number": 2, "timestamp_sec": 2.0, "player_label": "P1", "shot_type": "Drive"},
        ]
        peaks = [
            {"t_sec": 1.0, "strength": 5.0, "pose_confirmed": True, "source": "audio+pose"},
            {"t_sec": 2.0, "strength": 6.0, "pose_confirmed": True, "source": "audio+pose"},
            {"t_sec": 4.5, "strength": 7.0, "pose_confirmed": True, "source": "audio+pose"},
            {"t_sec": 5.4, "strength": 6.5, "pose_confirmed": True, "source": "audio+pose"},
        ]
        windows = _find_suspicious_gap_windows(
            pass1_shots, peaks, duration_sec=10.0, match_format="doubles"
        )
        self.assertTrue(
            any("rally continuation" in w["reason"] and w["start_sec"] <= 4.5 <= w["end_sec"] for w in windows),
            f"Expected rally continuation window in {windows}",
        )

    def test_eval_benchmark_same_side_permutation_scoring(self) -> None:
        from eval_benchmark import score_clip_predictions

        gt_clip = {
            "match_format": "doubles",
            "shots": [
                {"timestamp_sec": 1.0, "player_label": "P1", "shot_type": "Serve"},
                {"timestamp_sec": 2.0, "player_label": "P3", "shot_type": "Drive"},
                {"timestamp_sec": 3.0, "player_label": "P2", "shot_type": "Lift"},
                {"timestamp_sec": 4.0, "player_label": "P4", "shot_type": "Smash"},
            ],
        }
        # Swapped P1<->P2 and P3<->P4 without player_anchors
        pred_shots = [
            {"timestamp_sec": 1.02, "player_label": "P2", "shot_type": "Serve"},
            {"timestamp_sec": 1.98, "player_label": "P4", "shot_type": "Drive"},
            {"timestamp_sec": 3.01, "player_label": "P1", "shot_type": "Lift"},
            {"timestamp_sec": 4.00, "player_label": "P3", "shot_type": "Smash"},
        ]
        sc = score_clip_predictions(gt_clip, pred_shots, {})
        self.assertEqual(sc["hitter_acc"], 100.0)
        self.assertEqual(sc["hitter_label_map"], {"P1": "P2", "P2": "P1", "P3": "P4", "P4": "P3"})


class TestPass2OcclusionAndPreviewCrop(unittest.TestCase):
    def test_mark_occluded_far_players_zeros_drift_and_hides_hud_marker(self) -> None:
        from eval_benchmark import compute_occlusion_drift_pct
        from sam_tracker import _mark_occluded_far_players

        tracks = [
            {
                "P1": {"foot_px": (500.0, 620.0), "head_px": (500.0, 420.0), "court_m": (3.0, 10.0), "bbox": (450.0, 420.0, 550.0, 620.0), "observed": True, "obs_alpha": 1.0},
                # P3 center/foot lies directly inside P1's bbox (occluded behind P1)
                "P3": {"foot_px": (505.0, 490.0), "head_px": (505.0, 430.0), "court_m": (3.0, 3.0), "bbox": (485.0, 430.0, 525.0, 490.0), "observed": True, "obs_alpha": 1.0},
                # P4 stands clearly beside P1 (not occluded)
                "P4": {"foot_px": (700.0, 480.0), "head_px": (700.0, 420.0), "court_m": (4.5, 3.0), "bbox": (680.0, 420.0, 720.0, 480.0), "observed": True, "obs_alpha": 1.0},
            }
        ]
        n_occ = _mark_occluded_far_players(tracks, match_format="doubles")
        self.assertEqual(n_occ, 1)
        self.assertFalse(tracks[0]["P3"]["observed"])
        self.assertTrue(tracks[0]["P3"]["occluded"])
        self.assertEqual(tracks[0]["P3"]["obs_alpha"], 0.0)
        self.assertTrue(tracks[0]["P4"]["observed"])
        self.assertEqual(compute_occlusion_drift_pct(tracks, "doubles"), 0.0)

        # Verify _stabilize_hud_player_tracks preserves occluded alpha=0.0 and draw_hud skips marker
        stab = _stabilize_hud_player_tracks(tracks, fps=30.0)
        self.assertEqual(stab[0]["P3"]["obs_alpha"], 0.0)
        self.assertFalse(stab[0]["P3"]["observed"])

        from gemini_shots import ALL_SHOT_TYPES

        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, 1280, 720, "full_doubles")
        H_inv = invert_homography(H, "full_doubles")
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = draw_hud(
            frame=img,
            H_inv=H_inv,
            player_positions_px={k: v["foot_px"] for k, v in stab[0].items()},
            player_positions_m={k: v["court_m"] for k, v in stab[0].items()},
            shot_type_counts={t: 0 for t in ALL_SHOT_TYPES},
            active_shot=None,
            shot_count=0,
            t_sec=1.0,
            rally_end_sec=10.0,
            player_observed={k: v["observed"] for k, v in stab[0].items()},
            player_heads_px={k: v["head_px"] for k, v in stab[0].items()},
            player_alpha={"P1": 1.0, "P3": 0.0, "P4": 0.55},
        )
        self.assertEqual(out.shape, (720, 1280, 3))

    def test_preview_court_crop_activates_on_pillarboxed_frame(self) -> None:
        from gemini_shots import _compute_preview_court_crop

        # Pillarboxed 1920x1080 where court sits inside center x in [0.35..0.65]
        corners_pb = [[0.42, 0.35], [0.58, 0.35], [0.64, 0.85], [0.36, 0.85]]
        H = build_homography(corners_pb, 1920, 1080, "full_singles")
        H_inv = invert_homography(H, "full_singles")
        cx0, cy0, cx1, cy1 = _compute_preview_court_crop(1920, 1080, H_inv, None)
        self.assertGreater(cx0, 300)
        self.assertLess(cx1, 1620)
        self.assertEqual(cy0, 0)
        self.assertEqual(cy1, 1080)
        self.assertLess(cx1 - cx0, 0.78 * 1920)


class TestPass3PhysicsAndViterbi(unittest.TestCase):
    def _sample_h_inv(self, w: int = 1280, h: int = 720):
        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, w, h, "full_doubles")
        return invert_homography(H, "full_doubles")

    def test_soft_l1_ode_handles_outlier_frame(self) -> None:
        from shuttle_window import solve_shuttle_kinematics_from_observations

        H_inv = self._sample_h_inv()
        sx, sy, ex, ey = 3.0, 9.8, 3.0, 3.0
        v0_true_mps = 80.0  # 288 km/h smash
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(
            v0_true_mps, np.radians(-6.0), 2.55, 0.60, step_s=0.005
        )
        obs = []
        for idx, t_s in enumerate(np.linspace(0.02, 0.16, 8)):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx, sy - s_i, z_i)
            u_i, v_i = float(proj[0]), float(proj[1])
            if idx == 3:
                u_i += 400.0  # extreme TrackNet outlier frame
            obs.append((float(t_s), u_i, v_i, 0.9))

        kin = solve_shuttle_kinematics_from_observations(
            obs=obs,
            H_inv_list=[H_inv],
            fps=60.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Smash",
            dt_flight=None,
            start_posture="overhead",
            end_posture="mid",
            has_opp_endpoint=False,
            log_fallback=False,
        )
        self.assertEqual(kin["provenance"], "tracked_drag_ode", f"Rejected: {kin}")
        self.assertIsNotNone(kin["speed_kmh"])
        v0_true_kmh = v0_true_mps * 3.6
        self.assertLessEqual(abs(kin["speed_kmh"] - v0_true_kmh) / v0_true_kmh, 0.28)
        self.assertLessEqual(abs(kin["theta_deg"] - (-6.0)), 1.5)
        self.assertLessEqual(kin["med_err"], 0.05)

    def test_viterbi_side_alignment_fixes_flash_lite_flips(self) -> None:
        from gemini_shots import _align_shot_sides_viterbi

        # Ground truth alternation: P1, P3, P1, P3, P1, P3 (near, far, near, far, near, far)
        # flash-lite inverted shots #1, #2, #4
        deduped = [
            {"timestamp_sec": 1.0, "hit_frame": 30, "player_label": "P3", "shot_type": "Serve", "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 4.0, "landing_x_m": 3.0, "landing_y_m": 9.0, "dt_next": 0.8, "dist_m": 5.0},
            {"timestamp_sec": 1.8, "hit_frame": 54, "player_label": "P1", "shot_type": "Lift", "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 9.0, "landing_x_m": 3.0, "landing_y_m": 3.0, "dt_next": 0.9, "dist_m": 6.0},
            {"timestamp_sec": 2.7, "hit_frame": 81, "player_label": "P1", "shot_type": "Clear", "contact_posture": "overhead", "start_x_m": 3.0, "start_y_m": 9.5, "landing_x_m": 3.0, "landing_y_m": 3.0, "dt_next": 0.85, "dist_m": 6.5},
            {"timestamp_sec": 3.55, "hit_frame": 106, "player_label": "P1", "shot_type": "Drop", "contact_posture": "overhead", "start_x_m": 3.0, "start_y_m": 9.5, "landing_x_m": 3.0, "landing_y_m": 4.5, "dt_next": 0.75, "dist_m": 5.0},
            {"timestamp_sec": 4.3, "hit_frame": 129, "player_label": "P1", "shot_type": "Net", "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 8.0, "landing_x_m": 3.0, "landing_y_m": 5.0, "dt_next": 0.7, "dist_m": 3.0},
            {"timestamp_sec": 5.0, "hit_frame": 150, "player_label": "P3", "shot_type": "Lift", "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 4.0, "landing_x_m": 3.0, "landing_y_m": 10.0, "dt_next": None, "dist_m": 6.0},
        ]
        # Minimal player_tracks & strong pose anchors on shots #0 (near), #2 (near), #4 (near)
        base_frame = {
            "P1": {"foot_px": (640.0, 620.0), "head_px": (640.0, 440.0), "court_m": (3.0, 9.5), "bbox": (590.0, 440.0, 690.0, 620.0)},
            "P2": {"foot_px": (440.0, 620.0), "head_px": (440.0, 440.0), "court_m": (1.8, 9.5), "bbox": (390.0, 440.0, 490.0, 620.0)},
            "P3": {"foot_px": (640.0, 320.0), "head_px": (640.0, 220.0), "court_m": (3.0, 3.0), "bbox": (610.0, 220.0, 670.0, 320.0)},
            "P4": {"foot_px": (820.0, 320.0), "head_px": (820.0, 220.0), "court_m": (4.5, 3.0), "bbox": (790.0, 220.0, 850.0, 320.0)},
        }
        tracks = [base_frame for _ in range(180)]
        swing_kin = {
            "fps": 30.0,
            "sampled_hz": 10.0,
            "players": {
                "P1": [
                    {"t_sec": 1.0, "swing_score": 1.6, "wrist_speed": 2.0, "lunge_impulse": 0.4, "pose_posture": "underhand"},
                    {"t_sec": 2.7, "swing_score": 1.8, "wrist_speed": 2.2, "lunge_impulse": 0.6, "pose_posture": "overhead"},
                    {"t_sec": 4.3, "swing_score": 1.5, "wrist_speed": 1.9, "lunge_impulse": 0.8, "pose_posture": "underhand"},
                ],
                "P3": [
                    {"t_sec": 1.8, "swing_score": 0.9, "wrist_speed": 1.2, "lunge_impulse": 0.4, "pose_posture": "underhand"},
                    {"t_sec": 5.0, "swing_score": 1.1, "wrist_speed": 1.3, "lunge_impulse": 0.5, "pose_posture": "underhand"},
                ],
            },
        }
        flipped = _align_shot_sides_viterbi(
            deduped=deduped,
            match_format="doubles",
            player_tracks=tracks,
            swing_kinematics=swing_kin,
            shuttle_windows=None,
            model_used="gemini-3.5-flash-lite",
            total_frames=180,
            fps=30.0,
        )
        self.assertGreaterEqual(flipped, 3)
        sides = [("near" if s["player_label"] in ("P1", "P2") else "far") for s in deduped]
        self.assertEqual(sides, ["near", "far", "near", "far", "near", "far"])

    def test_kinematics_refines_mislabeled_smash_and_accepts_speed_no_endpoint_fallback(self) -> None:
        from gemini_shots import build_shots_and_speeds
        from pipeline import ShotEvent

        H_inv = self._sample_h_inv()
        sx, sy, ex, ey = 3.0, 11.0, 3.0, 2.0
        v0_true_mps = 94.4  # ~340 km/h smash, outside Drive upper bound 320 km/h
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(
            v0_true_mps, np.radians(-5.0), 2.45, 0.60, step_s=0.005
        )
        # Compute physically consistent flight time to opponent's court position
        dist_m = abs(sy - ey)
        d_eff = max(0.8, dist_m - min(1.05, 0.22 * dist_m))
        dt_true = float(np.interp(d_eff, s_arr, t_arr))
        obs_smash = []
        for t_s in np.linspace(0.015, 0.14, 8):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx, sy - s_i, z_i)
            obs_smash.append((float(t_s), float(proj[0]), float(proj[1]), 0.9))

        prepared = [
            {
                "timestamp_sec": 1.0,
                "hit_frame": 60,
                "end_frame": int(round((1.0 + dt_true) * 60.0)),
                "player_label": "P1",
                "shot_type": "Drive",  # mislabeled by Gemini
                "quality_score": 8.0,
                "is_unforced_error": False,
                "contact_posture": "overhead",
                "notes": "fast flat hit",
                "start_x_m": sx,
                "start_y_m": sy,
                "landing_x_m": ex,
                "landing_y_m": ey,
                "dt_next": dt_true,
                "dist_m": dist_m,
            },
            {
                "timestamp_sec": 1.0 + dt_true,
                "hit_frame": int(round((1.0 + dt_true) * 60.0)),
                "end_frame": 150,
                "player_label": "P3",
                "shot_type": "Lift",
                "quality_score": 6.5,
                "is_unforced_error": False,
                "contact_posture": "underhand",
                "notes": "untracked return",
                "start_x_m": ex,
                "start_y_m": ey,
                "landing_x_m": sx,
                "landing_y_m": sy,
                "dt_next": 0.95,
                "dist_m": dist_m,
            },
            {
                "timestamp_sec": 1.95 + dt_true,
                "hit_frame": int(round((1.95 + dt_true) * 60.0)),
                "end_frame": 190,
                "player_label": "P1",
                "shot_type": "Clear",
                "quality_score": 6.5,
                "is_unforced_error": False,
                "contact_posture": "overhead",
                "notes": "final shot",
                "start_x_m": sx,
                "start_y_m": sy,
                "landing_x_m": ex,
                "landing_y_m": ey,
                "dt_next": None,
                "dist_m": dist_m,
            },
        ]
        shuttle_wins = [
            {"obs": obs_smash, "source": "tracknet", "wrist_px": None},
            {"obs": [], "source": "none", "wrist_px": None},
            {"obs": [], "source": "none", "wrist_px": None},
        ]
        events, _, _ = build_shots_and_speeds(
            gemini_result={"_model_used": "gemini-3.5-flash", "rally_start_sec": 1.0, "rally_end_sec": 2.55},
            player_tracks=[],
            audio_peaks=[],
            fps=60.0,
            total_frames=200,
            match_format="doubles",
            shot_event_cls=ShotEvent,
            shuttle_windows=shuttle_wins,
            H_inv_list=[H_inv] * 200,
            prepared_shots=prepared,
        )
        self.assertEqual(events[0].shot_type, "Smash")
        self.assertEqual(events[0].speed_provenance, "tracked_drag_ode")
        self.assertIsNotNone(events[0].speed_kmh)
        self.assertGreaterEqual(events[0].speed_kmh, 235.0)
        # Untracked shot #2 must NOT emit noisy endpoint-only drag_launch_est
        self.assertIsNone(events[1].speed_kmh)
        self.assertEqual(events[1].speed_provenance, "unavailable")

    def test_ode_v0_upper_bound_capped_inside_smash_envelope(self) -> None:
        from shuttle_window import solve_shuttle_kinematics_from_observations

        H_inv = self._sample_h_inv()
        sx, sy, ex, ey = 3.0, 10.8, 3.0, 2.2
        # Synthesize an ultra-fast 140 m/s (504 km/h) smash that previously hit 145 m/s -> speed_oob
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(
            140.0, np.radians(-6.0), 2.55, 0.50, step_s=0.005
        )
        obs = []
        for t_s in np.linspace(0.015, 0.12, 8):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx, sy - s_i, z_i)
            obs.append((float(t_s), float(proj[0]), float(proj[1]), 0.9))

        kin = solve_shuttle_kinematics_from_observations(
            obs=obs,
            H_inv_list=[H_inv],
            fps=60.0,
            hit_frame=0,
            sx_m=sx,
            sy_m=sy,
            ex_m=ex,
            ey_m=ey,
            shot_type="Smash",
            dt_flight=None,
            start_posture="overhead",
            end_posture="underhand",
            has_opp_endpoint=False,
            log_fallback=False,
        )
        self.assertNotEqual(kin["reject_reason"], "speed_oob")
        self.assertIsNotNone(kin["raw_speed_kmh"])
        self.assertLessEqual(kin["raw_speed_kmh"], 460.0)
        self.assertEqual(kin["provenance"], "tracked_drag_ode")

    def test_flash_lite_default_runs_full_pass2_audit(self) -> None:
        calls: list[dict] = []
        upload_count = 0

        class _FakeFiles:
            def upload(self, file, config):
                nonlocal upload_count
                upload_count += 1
                return SimpleNamespace(name="files/abc", uri="https://example.invalid/p.mp4", state="ACTIVE")

            def get(self, name):
                return SimpleNamespace(name=name, uri="https://example.invalid/p.mp4", state="ACTIVE")

            def delete(self, name):
                return None

        class _FakeInteractions:
            def create(self, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "rally_start_sec": 1.0,
                                "rally_end_sec": 6.0,
                                "shots": [
                                    {
                                        "shot_number": 1,
                                        "timestamp_sec": 1.0,
                                        "player_label": "P1",
                                        "shot_type": "Serve",
                                        "contact_posture": "underhand",
                                        "quality_score": 7.0,
                                        "is_unforced_error": False,
                                        "notes": "serve",
                                    },
                                    {
                                        "shot_number": 2,
                                        "timestamp_sec": 2.4,
                                        "player_label": "P3",
                                        "shot_type": "Lift",
                                        "contact_posture": "overhead",
                                        "quality_score": 6.0,
                                        "is_unforced_error": False,
                                        "notes": "mislabeled smash",
                                    },
                                    {
                                        "shot_number": 3,
                                        "timestamp_sec": 8.9,
                                        "player_label": "P2",
                                        "shot_type": "Drive",
                                        "contact_posture": "mid",
                                        "quality_score": 5.0,
                                        "is_unforced_error": False,
                                        "notes": "post-rally ghost",
                                    },
                                ],
                            }
                        )
                    )
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "missed_shots": [
                                {
                                    "timestamp_sec": 5.0,
                                    "player_label": "P3",
                                    "shot_type": "Lift",
                                    "contact_posture": "underhand",
                                    "quality_score": 6.5,
                                    "is_unforced_error": False,
                                    "notes": "missed in pass 1",
                                }
                            ],
                            "drop_shot_numbers": [3],
                            "fix_shots": [
                                {
                                    "shot_number": 2,
                                    "player_label": "P3",
                                    "shot_type": "Smash",
                                    "contact_posture": "overhead",
                                }
                            ],
                        }
                    )
                )

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                self.files = _FakeFiles()
                self.interactions = _FakeInteractions()

        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_mp4 = Path(tmpdir) / "preview.mp4"
            dummy_mp4.write_bytes(b"fake")
            src_mp4 = Path(tmpdir) / "source.mp4"
            src_mp4.write_bytes(b"fake-src")
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False):
                os.environ.pop("GEMINI_SHOT_MODEL", None)
                os.environ.pop("GEMINI_THINKING_LEVEL", None)
                with mock.patch("gemini_shots.genai.Client", _FakeClient):
                    res = analyze_shots_with_gemini(
                        preview_path=dummy_mp4,
                        duration_sec=10.0,
                        match_format="doubles",
                        players_tracked=["P1", "P2", "P3", "P4"],
                        audio_peaks=[{"t_sec": 5.0, "strength": 5.0}],
                        source_video_path=src_mp4,
                    )

        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(upload_count, 1)  # reuses Pass 1 preview URI (no audit reel upload)
        self.assertEqual(calls[0]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(calls[0]["generation_config"], {"thinking_level": "medium"})
        self.assertEqual(calls[1]["model"], "gemini-3.5-flash-lite")
        p2_text = next(p["text"] for p in calls[1]["input"] if p.get("type") == "text")
        self.assertIn("#1 t=", p2_text)
        self.assertIn("player=P1(near)", p2_text)
        self.assertTrue(any(abs(float(s["timestamp_sec"]) - 5.0) < 1e-3 for s in res["shots"]))
        self.assertFalse(any(abs(float(s["timestamp_sec"]) - 8.9) < 1e-3 for s in res["shots"]))
        shot2 = next(s for s in res["shots"] if abs(float(s["timestamp_sec"]) - 2.4) < 1e-3)
        self.assertEqual(shot2["shot_type"], "Smash")


class TestV310FlashLiteAccuracy(unittest.TestCase):
    def test_stationary_boundary_ghosts_pruned_despite_loud_offcourt_audio(self) -> None:
        fps = 30.0
        dur = 20.8
        n_frames = int(dur * fps)
        tracks = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            p2_x = 4.4 if t_s <= 4.55 else (min(5.3, 4.4 + (t_s - 4.55) * 1.4) if t_s < 16.0 else 4.8)
            tracks.append(
                {
                    "P1": {"court_m": (1.8, 10.4)},
                    "P2": {"court_m": (p2_x, 9.2)},
                    "P3": {"court_m": (1.8, 3.0)},
                    "P4": {"court_m": (4.4, 3.2)},
                }
            )
        swing_kin = {
            "fps": fps,
            "sampled_hz": 15.0,
            "players": {
                "P1": [
                    {"t_sec": 0.16, "swing_score": 0.10, "wrist_speed": 0.2, "lunge_impulse": 0.1},
                    {"t_sec": 4.5, "swing_score": 0.30, "wrist_speed": 0.4, "lunge_impulse": 0.2},
                    {"t_sec": 11.0, "swing_score": 1.35, "wrist_speed": 2.1, "lunge_impulse": 0.9},
                    {"t_sec": 17.5, "swing_score": 0.12, "wrist_speed": 0.2, "lunge_impulse": 0.1},
                ],
                "P4": [
                    {"t_sec": 0.16, "swing_score": 0.08, "wrist_speed": 0.1, "lunge_impulse": 0.1},
                    {"t_sec": 4.5, "swing_score": 0.35, "wrist_speed": 0.5, "lunge_impulse": 0.2},
                    {"t_sec": 17.5, "swing_score": 0.10, "wrist_speed": 0.1, "lunge_impulse": 0.1},
                ],
            },
        }
        shots = [
            {"timestamp_sec": 0.16, "player_label": "P3", "shot_type": "Serve", "peak_strength": 5.5},
            {"timestamp_sec": 4.5, "player_label": "P4", "shot_type": "Serve", "peak_strength": 0.0},
            {"timestamp_sec": 11.0, "player_label": "P1", "shot_type": "Smash", "peak_strength": 4.8},
            {"timestamp_sec": 17.5, "player_label": "P2", "shot_type": "Drive", "peak_strength": 5.5},
        ]
        pruned = _prune_stationary_boundary_ghosts(shots, tracks, swing_kin, fps, dur)
        self.assertEqual([s["timestamp_sec"] for s in pruned], [4.5, 11.0])

    def test_kinematics_upgrades_mislabeled_lift_to_smash_and_clear_to_drive(self) -> None:
        from gemini_shots import _refine_shot_type_with_kinematics

        lift_smash = {
            "shot_type": "Lift",
            "contact_posture": "overhead",
            "start_y_m": 10.5,
            "landing_y_m": 2.5,
            "dt_next": 0.52,
        }
        kin_smash = {"med_err": 0.25, "raw_speed_kmh": 310.0, "theta_deg": -6.0, "z_max_m": 2.5}
        self.assertEqual(_refine_shot_type_with_kinematics(lift_smash, kin_smash, 3, True), "Smash")

        clear_drive = {
            "shot_type": "Clear",
            "contact_posture": "mid",
            "start_y_m": 9.8,
            "landing_y_m": 3.0,
            "dt_next": 0.50,
        }
        kin_drive = {"med_err": 0.30, "raw_speed_kmh": 210.0, "theta_deg": 4.0, "z_max_m": 2.2}
        self.assertEqual(_refine_shot_type_with_kinematics(clear_drive, kin_drive, 4, True), "Drive")

        # Underhand or short same-side (< 2.2m) lifts must NEVER upgrade to Smash
        underhand_lift = {
            "shot_type": "Lift",
            "contact_posture": "underhand",
            "start_y_m": 10.5,
            "landing_y_m": 2.5,
            "dt_next": 0.45,
            "dist_m": 8.0,
        }
        kin_fast = {"med_err": 0.25, "raw_speed_kmh": 412.0, "theta_deg": 3.3, "z_max_m": 2.2}
        self.assertNotEqual(_refine_shot_type_with_kinematics(underhand_lift, kin_fast, 5, True), "Smash")

        short_same_side = {
            "shot_type": "Lift",
            "contact_posture": "mid",
            "start_y_m": 10.0,
            "landing_y_m": 10.4,
            "dt_next": 0.45,
            "dist_m": 0.47,
        }
        self.assertNotEqual(_refine_shot_type_with_kinematics(short_same_side, kin_fast, 6, False), "Smash")

    def test_validate_shot_types_clear_to_front_becomes_drop(self) -> None:
        shots = [
            {
                "timestamp_sec": 1.0,
                "player_label": "P1",
                "shot_type": "Serve",
                "contact_posture": "underhand",
                "start_x_m": 3.0,
                "start_y_m": 9.0,
                "landing_x_m": 3.0,
                "landing_y_m": 4.5,
                "dt_next": 0.70,
                "dist_m": 4.5,
            },
            {
                "timestamp_sec": 1.7,
                "player_label": "P3",
                "shot_type": "Clear",
                "contact_posture": "overhead",
                "start_x_m": 3.0,
                "start_y_m": 2.2,
                "landing_x_m": 3.0,
                "landing_y_m": 8.2,
                "dt_next": 0.72,
                "dist_m": 6.0,
            },
            {
                "timestamp_sec": 2.42,
                "player_label": "P1",
                "shot_type": "Clear",
                "contact_posture": "overhead",
                "start_x_m": 3.0,
                "start_y_m": 10.0,
                "landing_x_m": 3.0,
                "landing_y_m": 4.5,
                "dt_next": 0.50,
                "dist_m": 5.5,
            },
            {
                "timestamp_sec": 2.92,
                "player_label": "P3",
                "shot_type": "Lift",
                "contact_posture": "underhand",
                "start_x_m": 3.0,
                "start_y_m": 4.5,
                "landing_x_m": 3.0,
                "landing_y_m": 10.5,
                "dt_next": None,
                "dist_m": 6.0,
            },
        ]
        out = _validate_and_refine_shot_types(shots, "doubles")
        self.assertEqual(out[1]["shot_type"], "Drop")
        self.assertEqual(out[2]["shot_type"], "Smash")

    def test_pre_serve_window_covers_early_rally_when_first_shot_is_late(self) -> None:
        raw_shots = [
            {"shot_number": 1, "timestamp_sec": 3.96, "player_label": "P2", "shot_type": "Serve"},
            {"shot_number": 2, "timestamp_sec": 4.60, "player_label": "P1", "shot_type": "Lift"},
        ]
        audio_peaks = [
            {"t_sec": 1.33, "strength": 4.5, "pose_confirmed": False},
            {"t_sec": 2.00, "strength": 4.0, "pose_confirmed": False},
        ]
        windows = _find_suspicious_gap_windows(
            raw_shots, audio_peaks, duration_sec=20.0, match_format="singles"
        )
        serve_win = next((w for w in windows if "opening Serve" in w["reason"]), None)
        self.assertIsNotNone(serve_win)
        self.assertLessEqual(serve_win["start_sec"], 1.15)
        peak_ts = [float(p["t_sec"]) for p in serve_win["unused_peaks"]]
        self.assertIn(1.33, peak_ts)

    def test_lite_pass2_counts_real_edits_only_and_blocks_fast_smash_to_clear(self) -> None:
        calls: list[dict] = []

        class _FakeFiles:
            def upload(self, file, config):
                return SimpleNamespace(name="files/abc", uri="https://example.invalid/p.mp4", state="ACTIVE")

            def get(self, name):
                return SimpleNamespace(name=name, uri="https://example.invalid/p.mp4", state="ACTIVE")

            def delete(self, name):
                return None

        class _FakeInteractions:
            def create(self, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "rally_start_sec": 1.0,
                                "rally_end_sec": 4.0,
                                "shots": [
                                    {
                                        "shot_number": 1,
                                        "timestamp_sec": 1.0,
                                        "player_label": "P1",
                                        "shot_type": "Serve",
                                        "contact_posture": "underhand",
                                        "quality_score": 7.0,
                                        "is_unforced_error": False,
                                        "notes": "serve",
                                    },
                                    {
                                        "shot_number": 2,
                                        "timestamp_sec": 2.0,
                                        "player_label": "P2",
                                        "shot_type": "Smash",
                                        "contact_posture": "overhead",
                                        "quality_score": 8.0,
                                        "is_unforced_error": False,
                                        "notes": "smash",
                                    },
                                    {
                                        "shot_number": 3,
                                        "timestamp_sec": 2.55,
                                        "player_label": "P1",
                                        "shot_type": "Lift",
                                        "contact_posture": "underhand",
                                        "quality_score": 6.5,
                                        "is_unforced_error": False,
                                        "notes": "lift",
                                    },
                                ],
                            }
                        )
                    )
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "missed_shots": [],
                            "drop_shot_numbers": [],
                            "fix_shots": [
                                {
                                    "shot_number": 1,
                                    "player_label": "P1",
                                    "shot_type": "Serve",
                                    "contact_posture": "underhand",
                                },
                                {
                                    "shot_number": 2,
                                    "player_label": "P2",
                                    "shot_type": "Clear",
                                    "contact_posture": "overhead",
                                },
                            ],
                        }
                    )
                )

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                self.files = _FakeFiles()
                self.interactions = _FakeInteractions()

        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_mp4 = Path(tmpdir) / "preview.mp4"
            dummy_mp4.write_bytes(b"fake")
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False):
                os.environ.pop("GEMINI_SHOT_MODEL", None)
                os.environ.pop("GEMINI_THINKING_LEVEL", None)
                with mock.patch("gemini_shots.genai.Client", _FakeClient):
                    res = analyze_shots_with_gemini(
                        preview_path=dummy_mp4,
                        duration_sec=5.0,
                        match_format="singles",
                        players_tracked=["P1", "P2"],
                        audio_peaks=[],
                    )

        shot2 = next(s for s in res["shots"] if s["shot_number"] == 2)
        self.assertEqual(shot2["shot_type"], "Smash")
        self.assertEqual(res["_pass2_fixed"], 0)


class TestV4DeterministicCvDetector(unittest.TestCase):
    def _sample_h_inv(self, w: int = 1280, h: int = 720):
        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, w, h, "full_doubles")
        return invert_homography(H, "full_doubles")

    def test_cv_multisensor_fusion_and_offcourt_audio_rejection(self) -> None:
        from cv_shot_detector import detect_shots_deterministic

        fps = 30.0
        total_frames = 600  # 20s
        moving_times = [round(1.9 + 0.1 * k, 2) for k in range(60)]  # 1.9..7.8s
        full_tracknet = {
            "moving_times": moving_times,
            "turnarounds": [
                {"t_sec": 2.05, "frame": 61, "u_px": 500.0, "v_px": 500.0, "side": "near", "nearest_player": "P1", "angle_deg": 180.0, "conf": 0.80},
                {"t_sec": 3.10, "frame": 93, "u_px": 640.0, "v_px": 280.0, "side": "far", "nearest_player": "P3", "angle_deg": 95.0, "conf": 0.75},
                {"t_sec": 6.75, "frame": 202, "u_px": 660.0, "v_px": 290.0, "side": "far", "nearest_player": "P3", "angle_deg": 60.0, "conf": 0.65},
            ],
        }
        audio_peaks = [
            {"t_sec": 0.16, "strength": 7.5, "onset": 3.1, "tier": "strong"},  # pre-serve off-court
            {"t_sec": 2.00, "strength": 5.0, "onset": 2.4, "tier": "medium"},  # fuses with 2.05 TN -> 2.00
            {"t_sec": 4.20, "strength": 4.8, "onset": 2.2, "tier": "medium"},  # fuses with pose -> 4.20
            {"t_sec": 5.80, "strength": 6.2, "onset": 2.8, "tier": "strong"},  # unsupported audio pop -> reject
            {"t_sec": 17.50, "strength": 8.0, "onset": 3.4, "tier": "strong"},  # post-rally off-court
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 4.10, "swing_score": 0.20, "wrist_speed": 0.3, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 4.20, "swing_score": 1.40, "wrist_speed": 2.1, "lunge_impulse": 0.5, "pose_posture": "overhead"},
                    {"t_sec": 4.30, "swing_score": 0.25, "wrist_speed": 0.3, "lunge_impulse": 0.1, "pose_posture": "mid"},
                ],
                "P3": [
                    {"t_sec": 6.65, "swing_score": 0.15, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "underhand"},
                    {"t_sec": 6.80, "swing_score": 0.95, "wrist_speed": 1.3, "lunge_impulse": 0.4, "pose_posture": "underhand"},
                    {"t_sec": 6.95, "swing_score": 0.20, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "underhand"},
                ],
            },
        }
        base_frame = {
            "P1": {"foot_px": (500.0, 620.0), "head_px": (500.0, 440.0), "court_m": (2.2, 9.8), "bbox": (450.0, 440.0, 550.0, 620.0)},
            "P2": {"foot_px": (760.0, 620.0), "head_px": (760.0, 440.0), "court_m": (4.0, 9.8), "bbox": (710.0, 440.0, 810.0, 620.0)},
            "P3": {"foot_px": (640.0, 320.0), "head_px": (640.0, 220.0), "court_m": (3.0, 3.0), "bbox": (610.0, 220.0, 670.0, 320.0)},
            "P4": {"foot_px": (820.0, 320.0), "head_px": (820.0, 220.0), "court_m": (4.6, 3.0), "bbox": (790.0, 220.0, 850.0, 320.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]

        shots, r_start, r_end = detect_shots_deterministic(
            full_tracknet=full_tracknet,
            audio_peaks=audio_peaks,
            swing_kinematics=swing_kin,
            player_tracks=tracks,
            fps=fps,
            total_frames=total_frames,
            match_format="doubles",
        )
        ts_list = [s["timestamp_sec"] for s in shots]
        self.assertEqual(ts_list, [2.0, 3.1, 4.2, 6.75])
        self.assertEqual(shots[0]["sensors"], ["tracknet", "audio"])
        self.assertEqual(shots[2]["sensors"], ["audio", "pose"])
        self.assertEqual(shots[3]["sensors"], ["tracknet", "pose"])
        self.assertNotIn(0.16, ts_list)
        self.assertNotIn(5.80, ts_list)
        self.assertNotIn(17.50, ts_list)
        self.assertEqual(r_start, 2.0)
        self.assertGreater(r_end, 6.75)

    def test_cv_quiet_serve_and_net_from_tracknet_turnaround_alone(self) -> None:
        from cv_shot_detector import classify_shots_kinematics, detect_shots_deterministic

        fps = 30.0
        total_frames = 150
        full_tracknet = {
            "moving_times": [round(1.2 + 0.1 * k, 2) for k in range(20)],
            "turnarounds": [
                {"t_sec": 1.33, "frame": 40, "u_px": 640.0, "v_px": 490.0, "side": "near", "nearest_player": "P1", "angle_deg": 180.0, "conf": 0.70},
                {"t_sec": 2.00, "frame": 60, "u_px": 640.0, "v_px": 390.0, "side": "far", "nearest_player": "P2", "angle_deg": 110.0, "conf": 0.65},
            ],
        }
        base_frame = {
            "P1": {"foot_px": (640.0, 560.0), "head_px": (640.0, 410.0), "court_m": (3.0, 8.2), "bbox": (600.0, 410.0, 680.0, 560.0)},
            "P2": {"foot_px": (640.0, 420.0), "head_px": (640.0, 310.0), "court_m": (3.0, 5.2), "bbox": (610.0, 310.0, 670.0, 420.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]

        prep, r_start, r_end = detect_shots_deterministic(
            full_tracknet=full_tracknet,
            audio_peaks=[],
            swing_kinematics={"fps": fps, "sampled_hz": 0.0, "players": {}},
            player_tracks=tracks,
            fps=fps,
            total_frames=total_frames,
            match_format="singles",
        )
        self.assertEqual([s["timestamp_sec"] for s in prep], [1.33, 2.0])
        cv_res, prep_cls = classify_shots_kinematics(
            prepared_shots=prep,
            shuttle_windows=[{"obs": [], "source": "none"}, {"obs": [], "source": "none"}],
            player_tracks=tracks,
            H_inv_list=[],
            H_list=[],
            swing_kinematics={"fps": fps, "sampled_hz": 0.0, "players": {}},
            fps=fps,
            total_frames=total_frames,
            match_format="singles",
            rally_start_sec=r_start,
            rally_end_sec=r_end,
        )
        self.assertEqual([(s["player_label"], s["shot_type"]) for s in cv_res["shots"]], [("P1", "Serve"), ("P2", "Net")])
        self.assertEqual(cv_res["_model_used"], "cv_deterministic_v4")
        self.assertEqual(len(prep_cls), 2)

    def test_cv_viterbi_pure_side_and_doubles_partner_assignment(self) -> None:
        from cv_shot_detector import _assign_hitters_viterbi_cv

        fps = 30.0
        total_frames = 150
        base_frame = {
            "P1": {"foot_px": (380.0, 620.0), "head_px": (380.0, 440.0), "court_m": (1.8, 9.8), "bbox": (330.0, 440.0, 430.0, 620.0)},
            "P2": {"foot_px": (840.0, 620.0), "head_px": (840.0, 440.0), "court_m": (4.4, 9.8), "bbox": (790.0, 440.0, 890.0, 620.0)},
            "P3": {"foot_px": (480.0, 320.0), "head_px": (480.0, 220.0), "court_m": (2.0, 3.0), "bbox": (450.0, 220.0, 510.0, 320.0)},
            "P4": {"foot_px": (780.0, 320.0), "head_px": (780.0, 220.0), "court_m": (4.4, 3.0), "bbox": (750.0, 220.0, 810.0, 320.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]
        hits = [
            {"t_sec": 1.0, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.8}},
            {"t_sec": 1.8, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.75}},
            # Noisy turnaround on shot 2 says "far", overridden by release proximity + pose on P2
            {"t_sec": 2.6, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.40}},
            {"t_sec": 3.4, "turnaround": {"side": "far", "nearest_player": None, "conf": 0.70}},
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [{"t_sec": 1.0, "swing_score": 1.2, "wrist_speed": 1.6, "pose_posture": "underhand"}],
                "P2": [{"t_sec": 2.6, "swing_score": 1.4, "wrist_speed": 2.0, "pose_posture": "overhead"}],
                "P3": [
                    {"t_sec": 1.8, "swing_score": 0.9, "wrist_speed": 1.2, "pose_posture": "underhand"},
                    {"t_sec": 3.4, "swing_score": 0.2, "wrist_speed": 0.3, "pose_posture": "mid"},
                ],
                "P4": [{"t_sec": 3.4, "swing_score": 1.5, "wrist_speed": 2.2, "pose_posture": "overhead"}],
            },
        }
        # Early release right next to P2's upper torso (840, 485)
        shuttle_wins = [
            {"obs": []},
            {"obs": []},
            {"obs": [(0.02, 845.0, 480.0, 0.9), (0.06, 840.0, 450.0, 0.9), (0.10, 830.0, 420.0, 0.9)]},
            {"obs": []},
        ]
        _assign_hitters_viterbi_cv(
            hits=hits,
            match_format="doubles",
            player_tracks=tracks,
            swing_kinematics=swing_kin,
            fps=fps,
            total_frames=total_frames,
            shuttle_windows=shuttle_wins,
        )
        self.assertEqual([h["player_label"] for h in hits], ["P1", "P3", "P2", "P4"])

    def test_cv_7class_kinematics_and_image_plane_arc_classification(self) -> None:
        import math
        from cv_shot_detector import _classify_single_shot, classify_shots_kinematics

        H_inv = self._sample_h_inv()
        fps = 60.0
        total_frames = 600

        def _synth_obs(sx, sy, ex, ey, v0_mps, th_deg, z_start):
            t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(
                v0_mps, np.radians(th_deg), z_start, 0.65, step_s=0.005
            )
            dist = math.hypot(ex - sx, ey - sy)
            ux, uy = (ex - sx) / max(1e-6, dist), (ey - sy) / max(1e-6, dist)
            obs = []
            for t_s in np.linspace(0.015, 0.16, 8):
                s_i = float(np.interp(t_s, t_arr, s_arr))
                z_i = float(np.interp(t_s, t_arr, z_arr))
                proj = project_3d_court_to_image(H_inv, sx + ux * s_i, sy + uy * s_i, z_i)
                obs.append((float(t_s), float(proj[0]), float(proj[1]), 0.9))
            return obs

        # Sub-test A: ODE-solved 7-class rally
        specs = [
            # (t, lbl, posture, sx, sy, ex, ey, dt, v0_mps, th_deg, z_start, expected)
            (1.00, "P1", "underhand", 3.0, 8.8, 3.0, 4.7, 0.70, 18.0, 22.0, 0.95, "Serve"),
            (1.70, "P3", "overhead", 3.0, 2.5, 3.0, 10.5, 0.48, 85.0, -6.0, 2.55, "Smash"),
            (2.18, "P1", "underhand", 3.0, 10.5, 3.0, 1.2, 1.15, 45.0, 52.0, 0.75, "Lift"),
            (3.33, "P3", "overhead", 3.0, 1.2, 3.0, 11.8, 1.15, 52.0, 40.0, 2.45, "Clear"),
            (4.48, "P1", "mid", 3.0, 9.5, 3.0, 3.0, 0.50, 55.0, 3.0, 1.50, "Drive"),
            (4.98, "P3", "overhead", 3.0, 1.8, 3.0, 8.2, 0.78, 28.0, 10.0, 2.45, "Drop"),
            (5.76, "P1", "underhand", 3.0, 8.2, 3.0, 5.2, None, 14.0, 35.0, 1.20, "Net"),
        ]
        prepared = []
        shuttle_wins = []
        tracks = [{} for _ in range(total_frames)]
        for i, (t_s, lbl, pos, sx, sy, ex, ey, dt, v0, th, zs, _) in enumerate(specs):
            hf = int(round(t_s * fps))
            prepared.append(
                {
                    "t_sec": t_s,
                    "timestamp_sec": t_s,
                    "hit_frame": hf,
                    "end_frame": min(total_frames - 1, hf + int(round((dt or 0.9) * fps))),
                    "player_label": lbl,
                    "shot_type": "Serve" if i in (0, 2) else "Drive",  # verify Serve invariant strips i=2
                    "contact_posture": pos,
                    "pose_score": 1.1,
                    "start_x_m": sx,
                    "start_y_m": sy,
                    "landing_x_m": ex,
                    "landing_y_m": ey,
                    "dt_next": dt,
                    "dist_m": math.hypot(ex - sx, ey - sy),
                    "turnaround": {"side": "near" if lbl == "P1" else "far", "nearest_player": lbl, "conf": 0.9},
                    "sensors": ["tracknet", "pose"],
                }
            )
            pf = project_3d_court_to_image(H_inv, sx, sy, 0.0)
            ph = project_3d_court_to_image(H_inv, sx, sy, 1.75)
            fx, fy = float(pf[0]), float(pf[1])
            hx, hy = float(ph[0]), float(ph[1])
            bw = max(30.0, 0.30 * abs(fy - hy))
            tracks[hf][lbl] = {
                "court_m": (sx, sy),
                "foot_px": (fx, fy),
                "head_px": (hx, hy),
                "bbox": (fx - bw, min(hy, fy - 24.0), fx + bw, fy),
            }
            shuttle_wins.append({"obs": _synth_obs(sx, sy, ex, ey, v0, th, zs), "source": "tracknet", "wrist_px": None})

        cv_res, _ = classify_shots_kinematics(
            prepared_shots=prepared,
            shuttle_windows=shuttle_wins,
            player_tracks=tracks,
            H_inv_list=[H_inv] * total_frames,
            H_list=[],
            swing_kinematics=None,
            fps=fps,
            total_frames=total_frames,
            match_format="doubles",
        )
        got_types = [s["shot_type"] for s in cv_res["shots"]]
        expected_types = [sp[-1] for sp in specs]
        self.assertEqual(got_types, expected_types)
        self.assertEqual(sum(1 for t in got_types if t == "Serve"), 1)

        # Sub-test B: ODE-fallback image-plane arc rules
        self.assertEqual(
            _classify_single_shot(1, "overhead", "rear", "mid", 6.5, 0.55, False, None, None, None, {"has_arc": True, "dv_dt_early_norm": 1.2, "arc_bulge_norm": 0.05, "rise_norm": 0.0, "img_speed_norm": 4.0}),
            "Smash",
        )
        self.assertEqual(
            _classify_single_shot(2, "overhead", "rear", "front", 6.8, 0.85, False, None, None, None, {"has_arc": True, "dv_dt_early_norm": 0.2, "arc_bulge_norm": 0.15, "rise_norm": 0.3, "img_speed_norm": 1.6}),
            "Drop",
        )
        self.assertEqual(
            _classify_single_shot(3, "mid", "mid", "mid", 5.5, 0.52, False, None, None, None, {"has_arc": True, "dv_dt_early_norm": -0.1, "arc_bulge_norm": 0.10, "rise_norm": 0.25, "img_speed_norm": 3.0}),
            "Drive",
        )
        self.assertEqual(
            _classify_single_shot(4, "underhand", "front", "front", 3.0, 0.60, False, None, None, None, {"has_arc": False}),
            "Net",
        )
        self.assertEqual(
            _classify_single_shot(5, "overhead", "rear", "rear", 10.0, 1.10, False, None, None, None, {"has_arc": True, "dv_dt_early_norm": -1.8, "arc_bulge_norm": 0.55, "rise_norm": 1.4, "img_speed_norm": 2.4}),
            "Clear",
        )
        self.assertEqual(
            _classify_single_shot(6, "underhand", "front", "rear", 7.2, 1.15, False, None, None, None, {"has_arc": True, "dv_dt_early_norm": -2.2, "arc_bulge_norm": 0.60, "rise_norm": 1.6, "img_speed_norm": 2.5}),
            "Lift",
        )

    def test_cv_repeatability_and_offline_mode_without_gemini_key(self) -> None:
        import copy
        import importlib
        import sys
        from cv_shot_detector import classify_shots_kinematics, detect_shots_deterministic
        from pipeline import _resolve_shot_detector

        fps = 30.0
        total_frames = 240
        full_tracknet = {
            "moving_times": [round(1.0 + 0.1 * k, 2) for k in range(30)],
            "turnarounds": [
                {"t_sec": 1.2, "frame": 36, "u_px": 640.0, "v_px": 500.0, "side": "near", "nearest_player": "P1", "angle_deg": 180.0, "conf": 0.78},
                {"t_sec": 2.1, "frame": 63, "u_px": 640.0, "v_px": 280.0, "side": "far", "nearest_player": "P2", "angle_deg": 100.0, "conf": 0.72},
                {"t_sec": 3.0, "frame": 90, "u_px": 620.0, "v_px": 490.0, "side": "near", "nearest_player": "P1", "angle_deg": 92.0, "conf": 0.75},
            ],
        }
        audio_peaks = [
            {"t_sec": 1.22, "strength": 4.2, "onset": 2.1, "tier": "medium"},
            {"t_sec": 2.09, "strength": 4.6, "onset": 2.3, "tier": "medium"},
            {"t_sec": 3.01, "strength": 5.2, "onset": 2.5, "tier": "medium"},
        ]
        tracks = [
            {
                "P1": {"foot_px": (640.0, 560.0), "head_px": (640.0, 400.0), "court_m": (3.0, 9.2), "bbox": (600.0, 400.0, 680.0, 560.0)},
                "P2": {"foot_px": (640.0, 320.0), "head_px": (640.0, 220.0), "court_m": (3.0, 3.0), "bbox": (610.0, 220.0, 670.0, 320.0)},
            }
            for _ in range(total_frames)
        ]

        def _run_once():
            p, rs, re = detect_shots_deterministic(
                copy.deepcopy(full_tracknet),
                copy.deepcopy(audio_peaks),
                {"fps": fps, "sampled_hz": 0.0, "players": {}},
                copy.deepcopy(tracks),
                fps,
                total_frames,
                match_format="singles",
            )
            wins = [{"obs": [], "source": "none"} for _ in p]
            res, p_out = classify_shots_kinematics(
                p, wins, copy.deepcopy(tracks), [], [], None, fps, total_frames, "singles", rs, re
            )
            return res, p_out

        res1, prep1 = _run_once()
        res2, prep2 = _run_once()
        self.assertEqual(res1, res2)
        self.assertEqual(prep1, prep2)

        with mock.patch.dict(os.environ, {"FEATHERIQ_SHOT_DETECTOR": ""}, clear=False):
            self.assertEqual(_resolve_shot_detector(None), "cv")
        with mock.patch.dict(os.environ, {"FEATHERIQ_SHOT_DETECTOR": "gemini"}, clear=False):
            self.assertEqual(_resolve_shot_detector(None), "gemini")
            self.assertEqual(_resolve_shot_detector("cv"), "cv")

        # Verify offline coaching skip works with no GEMINI_API_KEY
        fake_env = {
            "DATABASE_URL": "postgresql://fake:fake@localhost/fake",
            "R2_BUCKET_NAME": "fake-bucket",
            "R2_ACCOUNT_ID": "fake-account",
            "R2_ACCESS_KEY_ID": "fake-key",
            "R2_SECRET_ACCESS_KEY": "fake-secret",
            "GEMINI_API_KEY": "",
        }
        with mock.patch.dict(os.environ, fake_env, clear=False):
            with mock.patch("dotenv.load_dotenv"):
                with mock.patch("boto3.client", return_value=mock.MagicMock()):
                    sys.modules.pop("worker", None)
                    worker_mod = importlib.import_module("worker")
                    worker_mod.GEMINI_API_KEY = ""
                    with mock.patch.object(worker_mod.genai, "Client") as mock_client:
                        fb = worker_mod.generate_coaching_feedback(
                            "P1",
                            {"shot_detection_mode": "cv_deterministic"},
                            res1["shots"],
                        )
                        mock_client.assert_not_called()
                    self.assertIn("GEMINI_API_KEY", fb["summary"])
                    self.assertEqual(fb["strengths"], [])

    def test_v41_gravity_apex_rejected_and_low_conf_filtered(self) -> None:
        from shuttle_window import extract_shuttle_turnaround_events

        w, h = 1280, 720
        corners = [[0.32, 0.36], [0.68, 0.36], [0.84, 0.90], [0.16, 0.90]]
        H = build_homography(corners, w, h, "full_doubles")
        H_inv = invert_homography(H, "full_doubles")
        fps = 30.0
        n_frames = 90
        tracks = [
            {
                "P1": {"bbox": (260.0, 480.0, 340.0, 640.0), "head_px": (300.0, 480.0), "foot_px": (300.0, 640.0)},
                "P3": {"bbox": (940.0, 260.0, 990.0, 380.0), "head_px": (965.0, 260.0), "foot_px": (965.0, 380.0)},
            }
            for _ in range(n_frames)
        ]
        dets = {}
        # High-conf parabolic arc peaking mid-air far from both players at f=25 (u=640, v=100)
        for f in range(10, 41):
            t_u = (f - 25) / 15.0
            px = 640.0 + 180.0 * t_u
            py = 100.0 + 160.0 * (t_u ** 2)
            dets[f] = [(px, py, 0.85)]
        # Low-conf background noise far from rally (conf < 0.45) must be ignored
        for f in range(60, 80):
            dets[f] = [(100.0 + (f - 60) * 15.0, 120.0 + (f - 60) * 8.0, 0.30)]

        out = extract_shuttle_turnaround_events(dets, tracks, [H_inv] * n_frames, fps, w, h, "doubles")
        # Low-conf tail must not pollute moving_times
        self.assertTrue(all(t < 1.8 for t in out["moving_times"]), f"Low-conf leaked: {out['moving_times']}")
        # Mid-air gravity apex around t=0.83s (f=25) must be rejected
        mid_apex = [e for e in out["turnarounds"] if (not e.get("is_launch_start")) and abs(e["t_sec"] - (25.0 / fps)) <= 0.25]
        self.assertEqual(mid_apex, [], f"Gravity apex wrongly kept: {mid_apex}")

    def test_v41_boundary_dead_time_ghosts_pruned(self) -> None:
        from cv_shot_detector import detect_shots_deterministic

        fps = 30.0
        dur = 20.0
        n_frames = int(dur * fps)
        tracks = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            p1_x = 3.0 if t_s < 4.0 else (min(4.2, 3.0 + (t_s - 4.0) * 1.4) if t_s < 14.0 else 3.8)
            tracks.append(
                {
                    "P1": {"court_m": (p1_x, 9.8), "foot_px": (640.0, 560.0), "head_px": (640.0, 400.0), "bbox": (600.0, 400.0, 680.0, 560.0)},
                    "P2": {"court_m": (3.0, 3.0), "foot_px": (640.0, 320.0), "head_px": (640.0, 220.0), "bbox": (610.0, 220.0, 670.0, 320.0)},
                }
            )
        full_tracknet = {
            "moving_times": [round(0.4 + 0.1 * k, 2) for k in range(180)],
            "turnarounds": [
                {"t_sec": 0.50, "side": "near", "nearest_player": "P1", "player_norm_d": 0.8, "angle_deg": 180.0, "conf": 0.72, "is_launch_start": True},
                {"t_sec": 4.00, "side": "near", "nearest_player": "P1", "player_norm_d": 0.5, "angle_deg": 110.0, "conf": 0.80},
                {"t_sec": 8.00, "side": "far", "nearest_player": "P2", "player_norm_d": 0.6, "angle_deg": 100.0, "conf": 0.78},
                {"t_sec": 17.50, "side": "near", "nearest_player": "P1", "player_norm_d": 0.9, "angle_deg": 95.0, "conf": 0.70},
            ],
        }
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 0.50, "swing_score": 0.15, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                    {"t_sec": 4.00, "swing_score": 1.10, "wrist_speed": 1.8, "lunge_impulse": 0.5, "pose_posture": "underhand"},
                    {"t_sec": 17.50, "swing_score": 0.20, "wrist_speed": 0.2, "lunge_impulse": 0.1, "pose_posture": "mid"},
                ],
                "P2": [
                    {"t_sec": 8.00, "swing_score": 0.95, "wrist_speed": 1.4, "lunge_impulse": 0.4, "pose_posture": "overhead"},
                ],
            },
        }
        shots, r_start, r_end = detect_shots_deterministic(
            full_tracknet=full_tracknet,
            audio_peaks=[],
            swing_kinematics=swing_kin,
            player_tracks=tracks,
            fps=fps,
            total_frames=n_frames,
            match_format="singles",
        )
        self.assertEqual([s["timestamp_sec"] for s in shots], [4.0, 8.0])
        self.assertEqual(r_start, 4.0)
        self.assertLess(r_end, 12.0)

    def test_v41_viterbi_resyncs_parity_on_strong_near_swing_and_overhead_release(self) -> None:
        from cv_shot_detector import _assign_hitters_viterbi_cv
        from shuttle_window import infer_shuttle_release_side

        fps = 30.0
        total_frames = 150
        # Near player P1 bbox top y1=440, bh=200; overhead shuttle at v0=390 (above head, inside reach segment!)
        # Far player P3 stands behind P1 in 2D at (640, 260..360)
        base_frame = {
            "P1": {"foot_px": (640.0, 640.0), "head_px": (640.0, 440.0), "court_m": (3.0, 10.2), "bbox": (590.0, 440.0, 690.0, 640.0)},
            "P3": {"foot_px": (640.0, 360.0), "head_px": (640.0, 260.0), "court_m": (3.0, 3.0), "bbox": (615.0, 260.0, 665.0, 360.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]
        obs_overhead_near = [(0.02, 642.0, 390.0, 0.90), (0.06, 642.0, 360.0, 0.90), (0.10, 642.0, 330.0, 0.90)]
        rel_side, rel_lbl, rel_conf = infer_shuttle_release_side(obs_overhead_near, tracks, 30, "doubles")
        # Full vertical reach segment reaches y1 - 0.35*bh = 370px, so overhead near release beats far P3!
        self.assertEqual(rel_side, "near", f"Expected near, got {(rel_side, rel_lbl, rel_conf)}")
        self.assertEqual(rel_lbl, "P1")

        # Viterbi parity resync test: shot 1 & shot 2 both have strong near swings (missed far hit between)
        hits = [
            {"t_sec": 1.0, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 2.0, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.80, "player_norm_d": 0.5}},
            {"t_sec": 3.0, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.60, "player_norm_d": 1.6}},
            {"t_sec": 4.0, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 2.0, "swing_score": 1.8, "wrist_speed": 2.4, "pose_posture": "overhead"},
                    {"t_sec": 3.0, "swing_score": 1.9, "wrist_speed": 2.5, "pose_posture": "overhead"},
                ],
                "P3": [
                    {"t_sec": 1.0, "swing_score": 1.1, "wrist_speed": 1.5, "pose_posture": "underhand"},
                    {"t_sec": 4.0, "swing_score": 1.2, "wrist_speed": 1.6, "pose_posture": "underhand"},
                ],
            },
        }
        _assign_hitters_viterbi_cv(hits, "doubles", tracks, swing_kin, fps, total_frames, shuttle_windows=None)
        sides = [("near" if h["player_label"] in ("P1", "P2") else "far") for h in hits]
        self.assertEqual(sides, ["far", "near", "near", "far"])

    def test_v41_low_speed_lunge_net_and_mid_posture_drop_classification(self) -> None:
        from cv_shot_detector import _classify_single_shot

        # Lunge Net shot at d_net_start=2.8m (mid zone border), soft ODE v0=58 km/h
        self.assertEqual(
            _classify_single_shot(
                shot_idx=3,
                posture="underhand",
                start_zone="mid",
                land_zone="front",
                dist_m=4.6,
                dt=0.80,
                has_ode=True,
                v0=58.0,
                theta=28.0,
                z_max=2.4,
                arc={"has_arc": False},
                d_net_start=2.8,
                d_net_land=2.0,
            ),
            "Net",
        )
        # Soft low-speed ODE shot from rear->mid (v0=62 km/h) -> Drop (not Clear/Lift)
        self.assertEqual(
            _classify_single_shot(
                shot_idx=4,
                posture="overhead",
                start_zone="rear",
                land_zone="mid",
                dist_m=7.0,
                dt=0.95,
                has_ode=True,
                v0=62.0,
                theta=14.0,
                z_max=2.6,
                arc={"has_arc": False},
                d_net_start=5.0,
                d_net_land=2.6,
            ),
            "Drop",
        )
        # Mid-posture mid->front Drop without ODE
        self.assertEqual(
            _classify_single_shot(
                shot_idx=5,
                posture="mid",
                start_zone="mid",
                land_zone="front",
                dist_m=5.2,
                dt=0.72,
                has_ode=False,
                v0=None,
                theta=None,
                z_max=None,
                arc={"has_arc": False},
                d_net_start=3.6,
                d_net_land=1.8,
            ),
            "Drop",
        )

    def test_v42_adjacent_court_and_walking_boundary_ghosts_pruned(self) -> None:
        from cv_shot_detector import detect_shots_deterministic

        fps = 30.0
        dur = 21.0
        n_frames = int(dur * fps)
        tracks = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            # Near-side P1 walks slightly pre-serve (0..2s), then moves actively on Serve return (2.0..3.1s)
            if t_s < 2.0:
                p1_x = 2.0 + 0.15 * t_s
                p1_y = 9.8
            elif t_s < 3.2:
                p1_x = 2.3 + 0.65 * (t_s - 2.0)
                p1_y = 9.8 - 0.55 * (t_s - 2.0)
            else:
                p1_x = 3.0
                p1_y = 9.2
            # Far-side P4 stands slightly swaying pre-serve
            p4_x = 4.4 if t_s < 2.0 else 4.2
            tracks.append(
                {
                    "P1": {"court_m": (p1_x, p1_y), "foot_px": (500.0, 620.0), "head_px": (500.0, 440.0), "bbox": (450.0, 440.0, 550.0, 620.0)},
                    "P2": {"court_m": (4.2, 9.8), "foot_px": (760.0, 620.0), "head_px": (760.0, 440.0), "bbox": (710.0, 440.0, 810.0, 620.0)},
                    "P3": {"court_m": (2.2, 3.0), "foot_px": (480.0, 320.0), "head_px": (480.0, 220.0), "bbox": (450.0, 220.0, 510.0, 320.0)},
                    "P4": {"court_m": (p4_x, 3.2), "foot_px": (780.0, 320.0), "head_px": (780.0, 220.0), "bbox": (750.0, 220.0, 810.0, 320.0)},
                }
            )
        full_tracknet = {
            "moving_times": [round(0.1 * k, 2) for k in range(206)],  # 0.0..20.5s (adjacent-court motion)
            "turnarounds": [
                {"t_sec": 0.20, "side": "near", "nearest_player": "P1", "player_norm_d": 1.35, "angle_deg": 180.0, "conf": 0.68, "is_launch_start": True},
                {"t_sec": 0.80, "side": "near", "nearest_player": "P1", "player_norm_d": 1.30, "angle_deg": 95.0, "conf": 0.65},
                {"t_sec": 2.00, "side": "far", "nearest_player": "P4", "player_norm_d": 0.65, "angle_deg": 110.0, "conf": 0.78},
                # Adjacent-court turnaround + audio without pose -> must be rejected by gating
                {"t_sec": 5.00, "side": "near", "nearest_player": "P1", "player_norm_d": 2.00, "angle_deg": 115.0, "conf": 0.72},
                {"t_sec": 16.05, "side": "near", "nearest_player": "P1", "player_norm_d": 0.55, "angle_deg": 120.0, "conf": 0.82},
                {"t_sec": 16.95, "side": "far", "nearest_player": "P3", "player_norm_d": 0.60, "angle_deg": 98.0, "conf": 0.72},
                {"t_sec": 17.40, "side": "near", "nearest_player": "P1", "player_norm_d": 1.30, "angle_deg": 92.0, "conf": 0.62},
                {"t_sec": 18.48, "side": "far", "nearest_player": "P3", "player_norm_d": 1.25, "angle_deg": 90.0, "conf": 0.60},
                {"t_sec": 19.56, "side": "near", "nearest_player": "P1", "player_norm_d": 1.35, "angle_deg": 95.0, "conf": 0.58},
            ],
        }
        audio_peaks = [
            {"t_sec": 5.00, "strength": 6.5, "onset": 2.8, "tier": "strong"},   # pairs with distant TN (nd=2.0) -> reject
            {"t_sec": 6.50, "strength": 6.0, "onset": 2.5, "tier": "medium"},   # pairs with walking pose -> reject
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 0.20, "swing_score": 0.30, "wrist_speed": 0.45, "lunge_impulse": 0.90, "pose_posture": "mid"},
                    {"t_sec": 0.80, "swing_score": 0.60, "wrist_speed": 0.80, "lunge_impulse": 1.30, "pose_posture": "mid"},
                    {"t_sec": 6.50, "swing_score": 0.72, "wrist_speed": 0.85, "lunge_impulse": 1.35, "pose_posture": "mid"},
                    {"t_sec": 16.05, "swing_score": 1.60, "wrist_speed": 2.40, "lunge_impulse": 0.80, "pose_posture": "overhead"},
                    {"t_sec": 17.40, "swing_score": 0.30, "wrist_speed": 0.50, "lunge_impulse": 1.40, "pose_posture": "mid"},
                    {"t_sec": 19.56, "swing_score": 0.40, "wrist_speed": 0.60, "lunge_impulse": 1.35, "pose_posture": "mid"},
                ],
                "P3": [
                    {"t_sec": 16.95, "swing_score": 0.55, "wrist_speed": 1.00, "lunge_impulse": 0.60, "pose_posture": "underhand"},
                    {"t_sec": 18.48, "swing_score": 0.55, "wrist_speed": 0.85, "lunge_impulse": 1.50, "pose_posture": "mid"},
                ],
                "P4": [
                    {"t_sec": 2.00, "swing_score": 0.85, "wrist_speed": 1.30, "lunge_impulse": 0.35, "pose_posture": "underhand"},
                ],
            },
        }
        shots, r_start, r_end = detect_shots_deterministic(
            full_tracknet=full_tracknet,
            audio_peaks=audio_peaks,
            swing_kinematics=swing_kin,
            player_tracks=tracks,
            fps=fps,
            total_frames=n_frames,
            match_format="doubles",
        )
        self.assertEqual([s["timestamp_sec"] for s in shots], [2.0, 16.05, 16.95])
        self.assertEqual(r_start, 2.0)
        self.assertLessEqual(r_end, 17.9)

    def test_v42_front_to_front_net_protected_from_inflated_provisional_ode(self) -> None:
        import math
        from cv_shot_detector import _classify_single_shot, classify_shots_kinematics

        # Inflated provisional ODE (v0=355 km/h) must NOT block front -> front Net
        self.assertEqual(
            _classify_single_shot(
                shot_idx=4,
                posture="underhand",
                start_zone="front",
                land_zone="front",
                dist_m=3.2,
                dt=0.65,
                has_ode=True,
                v0=355.0,
                theta=8.0,
                z_max=2.1,
                arc={"has_arc": False},
                d_net_start=1.4,
                d_net_land=1.8,
            ),
            "Net",
        )
        # Fast front -> mid punch drive must remain Drive
        self.assertEqual(
            _classify_single_shot(
                shot_idx=5,
                posture="mid",
                start_zone="front",
                land_zone="mid",
                dist_m=4.2,
                dt=0.35,
                has_ode=True,
                v0=155.0,
                theta=4.0,
                z_max=1.9,
                arc={"has_arc": False},
                d_net_start=1.5,
                d_net_land=2.7,
            ),
            "Drive",
        )

        # Synthetic front -> front Net classified via classify_shots_kinematics (provisional Net priors)
        H_inv = self._sample_h_inv()
        fps = 60.0
        total_frames = 240
        sx, sy, ex, ey = 3.0, 8.1, 3.0, 5.1
        t_arr, s_arr, z_arr, _ = _integrate_trajectory_2d(14.0, np.radians(35.0), 1.20, 0.70, step_s=0.005)
        obs_net = []
        for t_s in np.linspace(0.015, 0.16, 8):
            s_i = float(np.interp(t_s, t_arr, s_arr))
            z_i = float(np.interp(t_s, t_arr, z_arr))
            proj = project_3d_court_to_image(H_inv, sx, sy - s_i, z_i)
            obs_net.append((float(t_s), float(proj[0]), float(proj[1]), 0.90))

        tracks = [{} for _ in range(total_frames)]
        for hf, lbl, x_m, y_m in ((60, "P1", sx, sy), (102, "P2", ex, ey)):
            pf = project_3d_court_to_image(H_inv, x_m, y_m, 0.0)
            ph = project_3d_court_to_image(H_inv, x_m, y_m, 1.75)
            fx, fy = float(pf[0]), float(pf[1])
            hx, hy = float(ph[0]), float(ph[1])
            bw = max(28.0, 0.30 * abs(fy - hy))
            tracks[hf][lbl] = {
                "court_m": (x_m, y_m),
                "foot_px": (fx, fy),
                "head_px": (hx, hy),
                "bbox": (fx - bw, min(hy, fy - 24.0), fx + bw, fy),
            }
        # Fill other frames so Viterbi/geometry always see both players
        for f_i in range(total_frames):
            tracks[f_i].setdefault("P1", tracks[60]["P1"])
            tracks[f_i].setdefault("P2", tracks[102]["P2"])

        prepared = [
            {
                "t_sec": 0.2,
                "timestamp_sec": 0.2,
                "hit_frame": 12,
                "end_frame": 60,
                "player_label": "P2",
                "shot_type": "Serve",
                "contact_posture": "underhand",
                "pose_score": 1.0,
                "start_x_m": ex,
                "start_y_m": ey,
                "landing_x_m": sx,
                "landing_y_m": sy,
                "dt_next": 0.8,
                "dist_m": math.hypot(ex - sx, ey - sy),
                "turnaround": {"side": "far", "nearest_player": "P2", "conf": 0.85},
                "sensors": ["tracknet", "pose"],
            },
            {
                "t_sec": 1.0,
                "timestamp_sec": 1.0,
                "hit_frame": 60,
                "end_frame": 102,
                "player_label": "P1",
                "shot_type": "Drive",
                "contact_posture": "underhand",
                "pose_score": 1.0,
                "start_x_m": sx,
                "start_y_m": sy,
                "landing_x_m": ex,
                "landing_y_m": ey,
                "dt_next": 0.7,
                "dist_m": math.hypot(ex - sx, ey - sy),
                "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.85},
                "sensors": ["tracknet", "pose"],
            },
        ]
        shuttle_wins = [
            {"obs": [], "source": "none", "wrist_px": None},
            {"obs": obs_net, "source": "tracknet", "wrist_px": None},
        ]
        cv_res, _ = classify_shots_kinematics(
            prepared_shots=prepared,
            shuttle_windows=shuttle_wins,
            player_tracks=tracks,
            H_inv_list=[H_inv] * total_frames,
            H_list=[],
            swing_kinematics=None,
            fps=fps,
            total_frames=total_frames,
            match_format="singles",
        )
        self.assertEqual([s["shot_type"] for s in cv_res["shots"]], ["Serve", "Net"])

    def test_v42_flight_direction_anchors_viterbi_parity_and_guards_far_lift(self) -> None:
        from cv_shot_detector import _assign_hitters_viterbi_cv
        from shuttle_window import infer_shuttle_flight_side

        H_inv = self._sample_h_inv()
        fps = 30.0
        total_frames = 180
        base_frame = {
            "P1": {"foot_px": (520.0, 620.0), "head_px": (520.0, 440.0), "court_m": (2.5, 10.2), "bbox": (470.0, 440.0, 570.0, 620.0)},
            "P2": {"foot_px": (760.0, 620.0), "head_px": (760.0, 440.0), "court_m": (4.0, 10.2), "bbox": (710.0, 440.0, 810.0, 620.0)},
            "P3": {"foot_px": (580.0, 320.0), "head_px": (580.0, 220.0), "court_m": (2.6, 3.0), "bbox": (550.0, 220.0, 610.0, 320.0)},
            "P4": {"foot_px": (740.0, 320.0), "head_px": (740.0, 220.0), "court_m": (4.2, 3.0), "bbox": (710.0, 220.0, 770.0, 320.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]

        # 1) Far -> Near downward arc -> "far"
        obs_far_to_near = [
            (0.00, 585.0, 265.0, 0.9),
            (0.05, 570.0, 330.0, 0.9),
            (0.10, 555.0, 405.0, 0.9),
            (0.15, 535.0, 480.0, 0.9),
        ]
        side_fn, conf_fn = infer_shuttle_flight_side(obs_far_to_near, tracks, 30, H_inv=H_inv, match_format="doubles", fps=fps)
        self.assertEqual(side_fn, "far")
        self.assertGreater(conf_fn, 0.4)

        # 2) Near -> Far upward arc approaching far court -> "near"
        obs_near_to_far = [
            (0.00, 525.0, 495.0, 0.9),
            (0.05, 540.0, 420.0, 0.9),
            (0.10, 560.0, 345.0, 0.9),
            (0.15, 578.0, 275.0, 0.9),
        ]
        side_nf, conf_nf = infer_shuttle_flight_side(obs_near_to_far, tracks, 60, H_inv=H_inv, match_format="doubles", fps=fps)
        self.assertEqual(side_nf, "near")
        self.assertGreater(conf_nf, 0.4)

        # 3) Far-court Lift rising into sky away from far player -> (None, 0.0)
        obs_far_lift_sky = [
            (0.00, 585.0, 260.0, 0.9),
            (0.05, 585.0, 180.0, 0.9),
            (0.10, 585.0, 110.0, 0.9),
            (0.15, 585.0, 50.0, 0.9),
        ]
        self.assertEqual(
            infer_shuttle_flight_side(obs_far_lift_sky, tracks, 60, H_inv=H_inv, match_format="doubles", fps=fps),
            (None, 0.0),
        )

        # 4) Distant adjacent-court arc -> (None, 0.0)
        obs_adj = [
            (0.00, 60.0, 450.0, 0.9),
            (0.05, 65.0, 360.0, 0.9),
            (0.10, 70.0, 270.0, 0.9),
            (0.15, 75.0, 190.0, 0.9),
        ]
        self.assertEqual(
            infer_shuttle_flight_side(obs_adj, tracks, 60, H_inv=H_inv, match_format="doubles", fps=fps),
            (None, 0.0),
        )

        # 5) Pure-CV Viterbi with unbiased full_tracknet["track_points"] overrides noisy turnaround sides
        track_points = (
            [(int(round((1.0 + dt) * fps)), 1.0 + dt, u, v, c) for dt, u, v, c in obs_near_to_far]
            + [(int(round((2.0 + dt) * fps)), 2.0 + dt, u, v, c) for dt, u, v, c in obs_far_to_near]
            + [(int(round((3.0 + dt) * fps)), 3.0 + dt, u, v, c) for dt, u, v, c in obs_near_to_far]
            + [(int(round((4.0 + dt) * fps)), 4.0 + dt, u, v, c) for dt, u, v, c in obs_far_to_near]
        )
        full_tn = {"track_points": track_points, "turnarounds": []}
        hits = [
            # All 4 turnarounds report inverted side with modest conf
            {"t_sec": 1.0, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.48, "player_norm_d": 1.2}},
            {"t_sec": 2.0, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.48, "player_norm_d": 1.2}},
            {"t_sec": 3.0, "turnaround": {"side": "far", "nearest_player": "P3", "conf": 0.48, "player_norm_d": 1.2}},
            {"t_sec": 4.0, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.48, "player_norm_d": 1.2}},
        ]
        _assign_hitters_viterbi_cv(
            hits=hits,
            match_format="doubles",
            player_tracks=tracks,
            swing_kinematics=None,
            fps=fps,
            total_frames=total_frames,
            shuttle_windows=None,
            full_tracknet=full_tn,
            H_inv_list=[H_inv] * total_frames,
        )
        sides = [("near" if h["player_label"] in ("P1", "P2") else "far") for h in hits]
        self.assertEqual(sides, ["near", "far", "near", "far"])

    def test_v43_frozen_preserves_post_viterbi_dedup_and_no_underhand_smash(self) -> None:
        from cv_shot_detector import (
            _classify_single_shot,
            _dedup_post_viterbi_same_side_hits,
            _prune_boundary_dead_time_hits,
        )

        # 1) Rule L0: Frozen-court pre-serve (disp < 0.35m) pruned even with strong pose/tight TN
        fps = 30.0
        dur = 12.0
        n_frames = int(dur * fps)
        tracks = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            p1_x = 2.0 if t_s < 2.0 else min(3.2, 2.0 + 1.0 * (t_s - 2.0))
            tracks.append(
                {
                    "P1": {"court_m": (p1_x, 9.8)},
                    "P3": {"court_m": (3.0, 3.0)},
                }
            )
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 0.20, "swing_score": 1.30, "wrist_speed": 1.80, "pose_posture": "underhand"},
                    {"t_sec": 0.80, "swing_score": 1.10, "wrist_speed": 1.50, "pose_posture": "mid"},
                    {"t_sec": 2.00, "swing_score": 0.90, "wrist_speed": 1.40, "pose_posture": "underhand"},
                ],
                "P3": [
                    {"t_sec": 3.20, "swing_score": 1.20, "wrist_speed": 1.70, "pose_posture": "overhead"},
                ],
            },
        }
        hits_l0 = [
            {"t_sec": 0.20, "timestamp_sec": 0.20, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 0.80, "timestamp_sec": 0.80, "player_label": "P3", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 2.00, "timestamp_sec": 2.00, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 3.20, "timestamp_sec": 3.20, "player_label": "P3", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
        ]
        pruned_l0 = _prune_boundary_dead_time_hits(hits_l0, tracks, swing_kin, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in pruned_l0], [2.0, 3.2])

        # 2) Post-Viterbi same-side < 0.65s dedup keeps stronger hit; keeps rapid 3-sensor >= 0.35s
        dedup_in = [
            {"t_sec": 13.13, "player_label": "P2", "score": 2.4, "sensors": ["audio", "pose"]},
            {"t_sec": 13.57, "player_label": "P2", "score": 4.8, "sensors": ["tracknet", "audio", "pose"]},
            {"t_sec": 14.00, "player_label": "P2", "score": 4.5, "sensors": ["tracknet", "audio", "pose"]},
            {"t_sec": 14.50, "player_label": "P3", "score": 3.2, "sensors": ["tracknet", "pose"]},
        ]
        dedup_out = _dedup_post_viterbi_same_side_hits(dedup_in, match_format="doubles")
        self.assertEqual([h["t_sec"] for h in dedup_out], [13.57, 14.0, 14.5])

        # 3) Underhand & short same-side (< 2.2m) shots must NEVER classify as Smash
        self.assertNotEqual(
            _classify_single_shot(
                shot_idx=7,
                posture="underhand",
                start_zone="rear",
                land_zone="mid",
                dist_m=8.5,
                dt=0.45,
                has_ode=True,
                v0=360.0,
                theta=2.0,
                z_max=2.1,
                arc={"has_arc": False},
                d_net_start=5.5,
                d_net_land=3.0,
            ),
            "Smash",
        )
        self.assertNotEqual(
            _classify_single_shot(
                shot_idx=8,
                posture="overhead",
                start_zone="mid",
                land_zone="mid",
                dist_m=0.8,
                dt=0.45,
                has_ode=True,
                v0=340.0,
                theta=-4.0,
                z_max=2.4,
                arc={"has_arc": False},
                d_net_start=3.4,
                d_net_land=3.6,
            ),
            "Smash",
        )

    def test_v44_pose_skips_occluded_and_despikes_far_wrist_jitter(self) -> None:
        import cv2
        import numpy as np
        from sam_tracker import _sanitize_wrist_sequence, extract_player_swing_kinematics

        def _make_kp(lw, rw, ls, rs, lw_cf=0.60, rw_cf=0.60):
            xy = np.zeros((17, 2), dtype=np.float32)
            cf = np.zeros(17, dtype=np.float32)
            for idx, pt, c_val in ((5, ls, 0.8), (6, rs, 0.8), (9, lw, lw_cf), (10, rw, rw_cf)):
                if pt is not None:
                    xy[idx] = pt
                    cf[idx] = c_val
            return (xy, cf)

        # 1) Stationary small far-court box (h_box=95px) with 1-frame wrist teleport -> despiked
        seq_spike = [
            {"t_sec": 0.0, "h_box": 95.0, "kp": _make_kp((100.0, 200.0), (120.0, 200.0), (102.0, 175.0), (118.0, 175.0))},
            {"t_sec": 0.1, "h_box": 95.0, "kp": _make_kp((100.0, 200.0), (150.0, 145.0), (102.0, 175.0), (118.0, 175.0))},
            {"t_sec": 0.2, "h_box": 95.0, "kp": _make_kp((100.0, 200.0), (120.0, 200.0), (102.0, 175.0), (118.0, 175.0))},
        ]
        lw_sp, rw_sp = _sanitize_wrist_sequence(seq_spike)
        self.assertIsNotNone(rw_sp[1])
        self.assertAlmostEqual(rw_sp[1][0], 120.0, places=2)
        self.assertAlmostEqual(rw_sp[1][1], 200.0, places=2)

        # 2) 1-frame L/R wrist label swap -> un-swapped cleanly
        seq_swap = [
            {"t_sec": 0.0, "h_box": 120.0, "kp": _make_kp((100.0, 200.0), (145.0, 200.0), (110.0, 170.0), (135.0, 170.0))},
            {"t_sec": 0.1, "h_box": 120.0, "kp": _make_kp((146.0, 201.0), (101.0, 199.0), (110.0, 170.0), (135.0, 170.0))},
            {"t_sec": 0.2, "h_box": 120.0, "kp": _make_kp((102.0, 200.0), (144.0, 200.0), (110.0, 170.0), (135.0, 170.0))},
        ]
        lw_sw, rw_sw = _sanitize_wrist_sequence(seq_swap)
        self.assertLess(abs(lw_sw[1][0] - 101.0), 1.0)
        self.assertLess(abs(rw_sw[1][0] - 146.0), 1.0)

        # 3) Anatomical out-of-reach outlier (> 0.72 * h_box from shoulder) -> rejected
        seq_reach = [
            {"t_sec": 0.0, "h_box": 100.0, "kp": _make_kp((100.0, 200.0), (200.0, 170.0), (105.0, 170.0), (120.0, 170.0))},
        ]
        lw_rc, rw_rc = _sanitize_wrist_sequence(seq_reach)
        self.assertIsNotNone(lw_rc[0])
        self.assertIsNone(rw_rc[0])

        # 4) Real monotonic 3-frame overhead swing (h_box=220px) -> preserved untouched
        seq_swing = [
            {"t_sec": 0.0, "h_box": 220.0, "kp": _make_kp((100.0, 260.0), (160.0, 260.0), (115.0, 220.0), (145.0, 220.0))},
            {"t_sec": 0.1, "h_box": 220.0, "kp": _make_kp((100.0, 260.0), (168.0, 195.0), (115.0, 220.0), (145.0, 220.0))},
            {"t_sec": 0.2, "h_box": 220.0, "kp": _make_kp((100.0, 260.0), (176.0, 130.0), (115.0, 220.0), (145.0, 220.0))},
        ]
        _, rw_swg = _sanitize_wrist_sequence(seq_swing)
        self.assertEqual(rw_swg, [(160.0, 260.0), (168.0, 195.0), (176.0, 130.0)])

        # 4b) Large foreground box (h_box=340px) crossing wrists during smash rotation -> NOT L/R swapped
        seq_fg_cross = [
            {"t_sec": 0.0, "h_box": 340.0, "kp": _make_kp((655.0, 974.0), (626.0, 1053.0), (620.0, 1040.0), (660.0, 1040.0))},
            {"t_sec": 0.1, "h_box": 340.0, "kp": _make_kp((585.0, 1081.0), (678.0, 1043.0), (620.0, 1040.0), (660.0, 1040.0))},
        ]
        lw_fg, rw_fg = _sanitize_wrist_sequence(seq_fg_cross)
        self.assertEqual(lw_fg[1], (585.0, 1081.0))
        self.assertEqual(rw_fg[1], (678.0, 1043.0))

        # 5) Occluded slots (occluded=True or obs_alpha<=0.10) are skipped in extract_player_swing_kinematics
        seen_crops = []

        class _FakePose:
            def __init__(self, *args, **kwargs):
                pass

            def predict(self, imgs, **kwargs):
                seen_crops.append(len(imgs))
                return [SimpleNamespace(keypoints=None, orig_shape=im.shape[:2]) for im in imgs]

        with tempfile.TemporaryDirectory() as tmpdir:
            vpath = Path(tmpdir) / "tiny.mp4"
            writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            for _ in range(4):
                writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
            writer.release()

            tracks = [
                {
                    "P1": {"bbox": (40.0, 60.0, 110.0, 220.0), "foot_px": (75.0, 220.0), "head_px": (75.0, 60.0), "observed": True, "obs_alpha": 1.0},
                    "P3": {"bbox": (150.0, 60.0, 190.0, 160.0), "foot_px": (170.0, 160.0), "head_px": (170.0, 60.0), "observed": False, "occluded": True, "obs_alpha": 0.0},
                    "P4": {"bbox": (210.0, 60.0, 250.0, 160.0), "foot_px": (230.0, 160.0), "head_px": (230.0, 60.0), "observed": False, "obs_alpha": 0.05},
                }
                for _ in range(4)
            ]
            with mock.patch("sam_tracker.YOLO", _FakePose):
                out = extract_player_swing_kinematics(vpath, tracks, fps=10.0, total_frames=4, device="cpu")
        self.assertIn("P1", out["players"])
        self.assertNotIn("P3", out["players"])
        self.assertNotIn("P4", out["players"])
        self.assertGreater(sum(seen_crops), 0)

    def test_v44_trailing_pruner_per_player_swing_and_frozen_court(self) -> None:
        from cv_shot_detector import _prune_boundary_dead_time_hits

        fps = 30.0
        dur = 21.0
        n_frames = int(dur * fps)

        def _make_tracks(tail_move: bool = False):
            tracks = []
            for f_i in range(n_frames):
                t_s = f_i / fps
                if t_s < 16.0:
                    p1_x = 2.0 + (0.9 * (t_s - 5.0) if 5.0 <= t_s < 6.2 else 0.0)
                elif tail_move:
                    p1_x = 2.5 + 1.2 * min(1.0, max(0.0, t_s - 18.0))
                else:
                    p1_x = 2.5 + (0.10 if t_s >= 18.5 else 0.0)
                tracks.append(
                    {
                        "P1": {"court_m": (p1_x, 9.8)},
                        "P2": {"court_m": (4.0, 10.2)},
                        "P3": {"court_m": (2.2, 3.0)},
                        "P4": {"court_m": (4.2, 3.0)},
                    }
                )
            return tracks

        # T1: split-player max_sc (P2=0.72, ws=0.54) & max_ws (P4=0.52, ws=1.54) must be pruned
        swing_t1 = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P2": [
                    {"t_sec": 16.24, "swing_score": 2.10, "wrist_speed": 4.20, "pose_posture": "overhead"},
                    {"t_sec": 19.56, "swing_score": 0.72, "wrist_speed": 0.54, "pose_posture": "mid"},
                ],
                "P3": [
                    {"t_sec": 17.08, "swing_score": 1.35, "wrist_speed": 2.40, "pose_posture": "underhand"},
                ],
                "P4": [
                    {"t_sec": 19.56, "swing_score": 0.52, "wrist_speed": 1.54, "pose_posture": "mid"},
                ],
            },
        }
        hits_t1 = [
            {"t_sec": 5.00, "timestamp_sec": 5.00, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 16.24, "timestamp_sec": 16.24, "player_label": "P2", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P2", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 17.08, "timestamp_sec": 17.08, "player_label": "P3", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 19.56, "timestamp_sec": 19.56, "player_label": "P2", "sensors": ["tracknet", "audio", "pose"], "turnaround": {"nearest_player": "P2", "conf": 0.60, "player_norm_d": 1.25}},
        ]
        pruned_t1 = _prune_boundary_dead_time_hits(hits_t1, _make_tracks(False), swing_t1, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in pruned_t1], [5.0, 16.24, 17.08])

        # T3: frozen court (<0.45m) + no swing on credited hitter's side (near) -> pruned even if far swung
        swing_t3 = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 16.24, "swing_score": 1.80, "wrist_speed": 3.50, "pose_posture": "overhead"},
                    {"t_sec": 18.48, "swing_score": 0.35, "wrist_speed": 0.70, "pose_posture": "mid"},
                ],
                "P3": [
                    {"t_sec": 17.08, "swing_score": 1.25, "wrist_speed": 2.10, "pose_posture": "underhand"},
                    {"t_sec": 18.48, "swing_score": 1.15, "wrist_speed": 1.85, "pose_posture": "mid"},
                ],
            },
        }
        hits_t3 = [
            {"t_sec": 5.00, "timestamp_sec": 5.00, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 16.24, "timestamp_sec": 16.24, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 17.08, "timestamp_sec": 17.08, "player_label": "P3", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 18.48, "timestamp_sec": 18.48, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.60, "player_norm_d": 1.25}},
        ]
        pruned_t3 = _prune_boundary_dead_time_hits(hits_t3, _make_tracks(False), swing_t3, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in pruned_t3], [5.0, 16.24, 17.08])

        # Keeping a real final shot when court has active movement (>= 1.0m)
        kept_t3 = _prune_boundary_dead_time_hits(hits_t3, _make_tracks(True), swing_t3, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in kept_t3], [5.0, 16.24, 17.08, 18.48])

        # T3b: silent (audio_peak=None) frozen-court trailing ghost pruned even when hitter_side_swing is True
        swing_t3b = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [
                    {"t_sec": 16.24, "swing_score": 1.80, "wrist_speed": 3.50, "pose_posture": "overhead"},
                    {"t_sec": 18.48, "swing_score": 1.25, "wrist_speed": 2.40, "pose_posture": "mid"},
                ],
                "P3": [
                    {"t_sec": 17.08, "swing_score": 1.25, "wrist_speed": 2.10, "pose_posture": "underhand"},
                ],
            },
        }
        hits_t3b = [
            {"t_sec": 5.00, "timestamp_sec": 5.00, "player_label": "P1", "audio_peak": {"t_sec": 5.00}, "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 16.24, "timestamp_sec": 16.24, "player_label": "P1", "audio_peak": {"t_sec": 16.24}, "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 17.08, "timestamp_sec": 17.08, "player_label": "P3", "audio_peak": {"t_sec": 17.08}, "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 18.48, "timestamp_sec": 18.48, "player_label": "P1", "audio_peak": None, "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.60, "player_norm_d": 1.25}},
        ]
        pruned_t3b = _prune_boundary_dead_time_hits(hits_t3b, _make_tracks(False), swing_t3b, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in pruned_t3b], [5.0, 16.24, 17.08])

        # L2: preserve real t0=2.00s high Serve with disp=0.61m, dt_next=0.84s even when disp_opp=0.10m
        tracks_l2 = []
        for f_i in range(n_frames):
            t_s = f_i / fps
            p3_x = 2.2 + (0.61 * min(1.0, max(0.0, (t_s - 2.00) / 0.90)))
            p1_x = 2.0 + (0.10 if t_s >= 2.5 else 0.0)
            tracks_l2.append(
                {
                    "P1": {"court_m": (p1_x, 9.8)},
                    "P2": {"court_m": (4.0, 10.2)},
                    "P3": {"court_m": (p3_x, 3.0)},
                    "P4": {"court_m": (4.2, 3.0)},
                }
            )
        swing_l2 = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P4": [{"t_sec": 2.00, "swing_score": 0.45, "wrist_speed": 0.80, "pose_posture": "underhand"}],
                "P1": [{"t_sec": 2.84, "swing_score": 1.20, "wrist_speed": 1.90, "pose_posture": "mid"}],
            },
        }
        hits_l2 = [
            {"t_sec": 2.00, "timestamp_sec": 2.00, "player_label": "P4", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P4", "conf": 0.60, "player_norm_d": 1.15}},
            {"t_sec": 2.84, "timestamp_sec": 2.84, "player_label": "P1", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.80, "player_norm_d": 0.55}},
            {"t_sec": 4.20, "timestamp_sec": 4.20, "player_label": "P3", "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.60}},
        ]
        kept_l2 = _prune_boundary_dead_time_hits(hits_l2, tracks_l2, swing_l2, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in kept_l2], [2.0, 2.84, 4.2])

    def test_v44_viterbi_long_gap_decay_and_lunge_net_rear_drop(self) -> None:
        from cv_shot_detector import _assign_hitters_viterbi_cv, _classify_single_shot

        # 1) Long-gap (>1.25s) same_pen decay keeps near on #1 (1.26s) and #3 (4.15s)
        fps = 30.0
        total_frames = 180
        base_frame = {
            "P1": {"foot_px": (520.0, 620.0), "head_px": (520.0, 440.0), "court_m": (2.5, 9.2), "bbox": (470.0, 440.0, 570.0, 620.0)},
            "P2": {"foot_px": (760.0, 620.0), "head_px": (760.0, 440.0), "court_m": (4.0, 10.6), "bbox": (710.0, 440.0, 810.0, 620.0)},
            "P3": {"foot_px": (580.0, 320.0), "head_px": (580.0, 220.0), "court_m": (2.6, 2.2), "bbox": (550.0, 220.0, 610.0, 320.0)},
            "P4": {"foot_px": (740.0, 320.0), "head_px": (740.0, 220.0), "court_m": (4.2, 2.2), "bbox": (710.0, 220.0, 770.0, 320.0)},
        }
        tracks = [base_frame for _ in range(total_frames)]
        hits = [
            {"t_sec": 1.26, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.68, "player_norm_d": 0.7}},
            {"t_sec": 2.74, "turnaround": {"side": "near", "nearest_player": "P2", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 4.15, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.68, "player_norm_d": 0.7}},
        ]
        swing_kin = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P2": [{"t_sec": 2.74, "swing_score": 2.1, "wrist_speed": 4.5, "pose_posture": "overhead"}],
            },
        }
        _assign_hitters_viterbi_cv(hits, "doubles", tracks, swing_kin, fps, total_frames, shuttle_windows=None)
        sides = [("near" if h["player_label"] in ("P1", "P2") else "far") for h in hits]
        self.assertEqual(sides, ["near", "near", "near"])

        # 2) Rally-ending front lunge -> Net
        self.assertEqual(
            _classify_single_shot(
                shot_idx=10, posture="mid", start_zone="front", land_zone="rear",
                dist_m=5.62, dt=None, has_ode=False, v0=None, theta=None, z_max=None,
                arc={"has_arc": False}, d_net_start=0.92, d_net_land=4.57,
            ),
            "Net",
        )
        # 3) Lunging underhand net exchange -> Net
        self.assertEqual(
            _classify_single_shot(
                shot_idx=11, posture="underhand", start_zone="mid", land_zone="mid",
                dist_m=6.48, dt=0.87, has_ode=False, v0=None, theta=None, z_max=None,
                arc={"has_arc": False}, d_net_start=3.33, d_net_land=3.10,
            ),
            "Net",
        )
        # 4) Real underhand lift -> Lift
        self.assertEqual(
            _classify_single_shot(
                shot_idx=12, posture="underhand", start_zone="mid", land_zone="rear",
                dist_m=9.41, dt=0.88, has_ode=False, v0=None, theta=None, z_max=None,
                arc={"has_arc": False}, d_net_start=3.86, d_net_land=5.53,
            ),
            "Lift",
        )
        # 5) Rear-to-tight-front drop -> Drop (preserved by Rule 6)
        self.assertEqual(
            _classify_single_shot(
                shot_idx=13, posture="underhand", start_zone="rear", land_zone="front",
                dist_m=7.03, dt=1.20, has_ode=False, v0=None, theta=None, z_max=None,
                arc={"has_arc": False}, d_net_start=5.52, d_net_land=0.92,
            ),
            "Drop",
        )
        shots_rule6 = [
            {
                "timestamp_sec": 1.0, "player_label": "P1", "shot_type": "Serve",
                "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 9.5,
                "landing_x_m": 3.0, "landing_y_m": 2.0, "dt_next": 1.0, "dist_m": 7.5,
            },
            {
                "timestamp_sec": 2.0, "player_label": "P3", "shot_type": "Drop",
                "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 1.18,
                "landing_x_m": 3.0, "landing_y_m": 7.62, "dt_next": 1.2, "dist_m": 7.03,
            },
            {
                "timestamp_sec": 3.2, "player_label": "P1", "shot_type": "Net",
                "contact_posture": "underhand", "start_x_m": 3.0, "start_y_m": 7.62,
                "landing_x_m": 3.0, "landing_y_m": 5.2, "dt_next": None, "dist_m": 2.42,
            },
        ]
        refined_rule6 = _validate_and_refine_shot_types(shots_rule6, "doubles")
        self.assertEqual(refined_rule6[1]["shot_type"], "Drop")

        # 6) Post-Viterbi dedup keeps 0.63s same-side return (13.30->13.93) while merging <0.55s echo
        from cv_shot_detector import _dedup_post_viterbi_same_side_hits, classify_shots_kinematics

        dedup_in = [
            {"t_sec": 13.30, "player_label": "P1", "score": 3.0, "sensors": ["tracknet", "pose"]},
            {"t_sec": 13.93, "player_label": "P1", "score": 3.2, "sensors": ["tracknet", "pose"]},
            {"t_sec": 14.38, "player_label": "P1", "score": 2.1, "sensors": ["audio", "pose"]},
        ]
        dedup_out = _dedup_post_viterbi_same_side_hits(dedup_in, match_format="doubles")
        self.assertEqual([h["t_sec"] for h in dedup_out], [13.30, 13.93])

        # 7) Bogus >250 km/h underhand lunge ODE fit is discarded so shot classifies as Net
        H_inv = self._sample_h_inv()
        tracks_u = [
            {
                "P1": {"foot_px": (640.0, 520.0), "head_px": (640.0, 380.0), "court_m": (3.0, 9.9), "bbox": (600.0, 380.0, 680.0, 520.0)},
                "P2": {"foot_px": (640.0, 340.0), "head_px": (640.0, 240.0), "court_m": (3.0, 3.6), "bbox": (615.0, 240.0, 665.0, 340.0)},
            }
            for _ in range(120)
        ]
        prep_u = [
            {
                "t_sec": 1.0, "timestamp_sec": 1.0, "hit_frame": 30, "end_frame": 60,
                "player_label": "P1", "shot_type": "Serve", "contact_posture": "underhand", "pose_score": 1.0,
                "start_x_m": 3.0, "start_y_m": 9.9, "landing_x_m": 3.0, "landing_y_m": 3.6,
                "dt_next": 1.0, "dist_m": 6.3, "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.9}, "sensors": ["tracknet", "pose"],
            },
            {
                "t_sec": 2.0, "timestamp_sec": 2.0, "hit_frame": 60, "end_frame": 86,
                "player_label": "P2", "shot_type": "Drive", "contact_posture": "underhand", "pose_score": 1.0,
                "start_x_m": 3.0, "start_y_m": 3.6, "landing_x_m": 3.0, "landing_y_m": 9.9,
                "dt_next": 0.85, "dist_m": 6.3, "turnaround": {"side": "far", "nearest_player": "P2", "conf": 0.9}, "sensors": ["tracknet", "pose"],
            },
        ]
        wins_u = [
            {"obs": [], "source": "none", "wrist_px": None},
            {"obs": [(0.02, 640.0, 290.0, 0.9), (0.06, 640.0, 310.0, 0.9), (0.10, 640.0, 330.0, 0.9)], "source": "tracknet", "wrist_px": None},
        ]
        bogus_kin = {"speed_kmh": 347.2, "provenance": "tracked_drag_ode", "raw_speed_kmh": 347.2, "theta_deg": 4.0, "z_max_m": 2.2, "z_net_m": 1.6, "med_err": 0.25, "reject_reason": None}
        seen_prov = []

        def _fake_ode(*args, **kwargs):
            seen_prov.append(kwargs.get("shot_type"))
            return bogus_kin

        with mock.patch("cv_shot_detector.solve_shuttle_kinematics_from_observations", side_effect=_fake_ode):
            res_u, _ = classify_shots_kinematics(prep_u, wins_u, tracks_u, [H_inv] * 120, [], None, 30.0, 120, "singles")
        self.assertEqual(seen_prov, ["Net"])
        self.assertEqual([s["shot_type"] for s in res_u["shots"]], ["Serve", "Net"])

    def test_v45_pose_preserves_real_far_swing_stage3b_dedup_and_tail_echo(self) -> None:
        import numpy as np
        from cv_shot_detector import (
            _classify_single_shot,
            _prune_boundary_dead_time_hits,
            classify_shots_kinematics,
        )
        from sam_tracker import _sanitize_wrist_sequence

        def _make_kp(lw, rw, ls, rs, lw_cf=0.78, rw_cf=0.95):
            xy = np.zeros((17, 2), dtype=np.float32)
            cf = np.zeros(17, dtype=np.float32)
            for idx, pt, c_val in ((5, ls, 0.8), (6, rs, 0.8), (9, lw, lw_cf), (10, rw, rw_cf)):
                if pt is not None:
                    xy[idx] = pt
                    cf[idx] = c_val
            return (xy, cf)

        # 1a) High-confidence single-arm far-court swing (h_box=111px, sp_l~4.14, sp_r~2.52) -> preserved untouched
        seq_real_far = [
            {"t_sec": 0.00, "h_box": 111.0, "kp": _make_kp((100.0, 200.0), (130.0, 200.0), (105.0, 175.0), (125.0, 175.0), lw_cf=0.91)},
            {"t_sec": 0.08, "h_box": 111.0, "kp": _make_kp((100.0, 163.2), (130.0, 200.0), (105.0, 175.0), (125.0, 175.0), lw_cf=0.78)},
            {"t_sec": 0.16, "h_box": 111.0, "kp": _make_kp((100.0, 185.6), (130.0, 200.0), (105.0, 175.0), (125.0, 175.0), lw_cf=0.92)},
        ]
        lw_real, rw_real = _sanitize_wrist_sequence(seq_real_far)
        self.assertIsNotNone(lw_real[1])
        self.assertAlmostEqual(lw_real[1][0], 100.0, places=3)
        self.assertAlmostEqual(lw_real[1][1], 163.2, places=3)
        self.assertIsNotNone(rw_real[1])
        self.assertAlmostEqual(rw_real[1][0], 130.0, places=3)
        self.assertAlmostEqual(rw_real[1][1], 200.0, places=3)

        # 1b) Low-confidence far-court jitter spike (lw_conf=0.40, sp_l=2.5, sp_r=2.5) -> despiked
        seq_low_conf = [
            {"t_sec": 0.00, "h_box": 100.0, "kp": _make_kp((100.0, 200.0), (125.0, 200.0), (105.0, 175.0), (120.0, 175.0), lw_cf=0.75)},
            {"t_sec": 0.10, "h_box": 100.0, "kp": _make_kp((100.0, 175.0), (125.0, 200.0), (105.0, 175.0), (120.0, 175.0), lw_cf=0.40)},
            {"t_sec": 0.20, "h_box": 100.0, "kp": _make_kp((100.0, 200.0), (125.0, 200.0), (105.0, 175.0), (120.0, 175.0), lw_cf=0.75)},
        ]
        lw_lc, _ = _sanitize_wrist_sequence(seq_low_conf)
        self.assertAlmostEqual(lw_lc[1][0], 100.0, places=2)
        self.assertAlmostEqual(lw_lc[1][1], 200.0, places=2)

        # 1c) Relaxed 0.28 confidence keeps conf=0.30 far-court wrist (h_box=108px)
        seq_conf30 = [
            {"t_sec": 0.00, "h_box": 108.0, "kp": _make_kp((100.0, 200.0), (125.0, 200.0), (105.0, 175.0), (120.0, 175.0), lw_cf=0.30, rw_cf=0.26)},
        ]
        lw_c30, rw_c30 = _sanitize_wrist_sequence(seq_conf30)
        self.assertEqual(lw_c30[0], (100.0, 200.0))
        self.assertIsNone(rw_c30[0])

        # 2) Stage 3b post-Viterbi dedup removes newly same-sided <0.55s pair and aligns shuttle_windows in-place
        fps = 30.0
        total_frames = 180
        base_frame = {
            "P1": {"foot_px": (500.0, 620.0), "head_px": (500.0, 440.0), "court_m": (2.2, 9.8), "bbox": (450.0, 440.0, 550.0, 620.0)},
            "P2": {"foot_px": (760.0, 620.0), "head_px": (760.0, 440.0), "court_m": (4.0, 10.2), "bbox": (710.0, 440.0, 810.0, 620.0)},
            "P3": {"foot_px": (560.0, 320.0), "head_px": (560.0, 220.0), "court_m": (2.4, 3.0), "bbox": (530.0, 220.0, 590.0, 320.0)},
            "P4": {"foot_px": (780.0, 320.0), "head_px": (780.0, 220.0), "court_m": (4.4, 3.0), "bbox": (750.0, 220.0, 810.0, 320.0)},
        }
        tracks_s3b = [base_frame for _ in range(total_frames)]
        prep_s3b = [
            {"t_sec": 1.00, "timestamp_sec": 1.00, "hit_frame": 30, "player_label": "P1", "score": 3.5, "sensors": ["tracknet", "pose"], "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.90, "player_norm_d": 0.4}, "contact_posture": "underhand"},
            {"t_sec": 2.00, "timestamp_sec": 2.00, "hit_frame": 60, "player_label": "P4", "score": 2.2, "sensors": ["audio", "pose"], "turnaround": None, "contact_posture": "mid"},
            {"t_sec": 2.33, "timestamp_sec": 2.33, "hit_frame": 70, "player_label": "P2", "score": 3.4, "sensors": ["tracknet", "pose"], "turnaround": {"side": "far", "nearest_player": "P4", "conf": 0.90, "player_norm_d": 0.4}, "contact_posture": "underhand"},
            {"t_sec": 3.10, "timestamp_sec": 3.10, "hit_frame": 93, "player_label": "P1", "score": 3.6, "sensors": ["tracknet", "audio", "pose"], "turnaround": {"side": "near", "nearest_player": "P1", "conf": 0.90, "player_norm_d": 0.4}, "contact_posture": "overhead"},
        ]
        # Stage 3b release proximity puts BOTH 2.00s and 2.33s on far side (P4) -> dedup keeps stronger 2.33s window
        wins_s3b = [
            {"obs": [(0.02, 500.0, 490.0, 0.9)], "source": "tracknet", "wrist_px": None},
            {"obs": [(0.02, 780.0, 260.0, 0.9)], "source": "tracknet", "wrist_px": None},
            {"obs": [(0.02, 782.0, 262.0, 0.9)], "source": "tracknet", "wrist_px": None},
            {"obs": [(0.02, 502.0, 470.0, 0.9)], "source": "tracknet", "wrist_px": None},
        ]
        cv_res_s3b, prep_out_s3b = classify_shots_kinematics(
            prepared_shots=prep_s3b,
            shuttle_windows=wins_s3b,
            player_tracks=tracks_s3b,
            H_inv_list=[],
            H_list=[],
            swing_kinematics=None,
            fps=fps,
            total_frames=total_frames,
            match_format="doubles",
        )
        self.assertEqual([s["timestamp_sec"] for s in cv_res_s3b["shots"]], [1.0, 2.33, 3.1])
        self.assertEqual(len(prep_out_s3b), len(wins_s3b))
        self.assertEqual(wins_s3b[1]["obs"][0][1], 782.0)

        # 3) Fast downward smash with dt=0.903s (v0=203.6 km/h, theta=2.0 deg) -> Smash
        self.assertEqual(
            _classify_single_shot(
                shot_idx=9,
                posture="mid",
                start_zone="rear",
                land_zone="mid",
                dist_m=8.6,
                dt=0.903,
                has_ode=True,
                v0=203.6,
                theta=2.0,
                z_max=2.1,
                arc={"has_arc": False},
                d_net_start=4.6,
                d_net_land=3.9,
            ),
            "Smash",
        )

        # 4) Rule T4 prunes silent non-tight-TN ultra-short trailing echo even with disp_tail >= 0.45m,
        #    while preserving a loud (audio_peak present) or tight-TN final hit
        dur = 20.0
        n_f = int(dur * fps)
        tracks_t4 = []
        for f_i in range(n_f):
            t_s = f_i / fps
            p1_x = 2.0 + (0.8 * min(1.0, max(0.0, t_s - 5.0))) + (0.9 * min(1.0, max(0.0, t_s - 17.40)))
            tracks_t4.append(
                {
                    "P1": {"court_m": (p1_x, 9.8)},
                    "P2": {"court_m": (4.0, 10.2)},
                    "P3": {"court_m": (2.2, 3.0)},
                    "P4": {"court_m": (4.2, 3.0)},
                }
            )
        swing_t4 = {
            "fps": fps,
            "sampled_hz": 12.0,
            "players": {
                "P1": [{"t_sec": 17.08, "swing_score": 1.40, "wrist_speed": 2.40, "pose_posture": "underhand"}],
                "P3": [{"t_sec": 17.40, "swing_score": 1.05, "wrist_speed": 1.70, "pose_posture": "mid"}],
            },
        }
        base_hits_t4 = [
            {"t_sec": 5.00, "timestamp_sec": 5.00, "player_label": "P1", "audio_peak": {"t_sec": 5.00}, "sensors": ["tracknet", "audio", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.85, "player_norm_d": 0.5}},
            {"t_sec": 17.08, "timestamp_sec": 17.08, "player_label": "P1", "audio_peak": {"t_sec": 17.08}, "sensors": ["tracknet", "audio", "pose"], "turnaround": {"nearest_player": "P1", "conf": 0.80, "player_norm_d": 0.6}},
            {"t_sec": 17.40, "timestamp_sec": 17.40, "player_label": "P3", "audio_peak": None, "sensors": ["tracknet", "pose"], "turnaround": {"nearest_player": "P3", "conf": 0.60, "player_norm_d": 1.25}},
        ]
        pruned_t4 = _prune_boundary_dead_time_hits(list(base_hits_t4), tracks_t4, swing_t4, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in pruned_t4], [5.0, 17.08])

        loud_hits_t4 = [dict(base_hits_t4[0]), dict(base_hits_t4[1]), {**base_hits_t4[2], "audio_peak": {"t_sec": 17.40}}]
        kept_loud_t4 = _prune_boundary_dead_time_hits(loud_hits_t4, tracks_t4, swing_t4, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in kept_loud_t4], [5.0, 17.08, 17.40])

        tight_hits_t4 = [dict(base_hits_t4[0]), dict(base_hits_t4[1]), {**base_hits_t4[2], "turnaround": {"nearest_player": "P3", "conf": 0.80, "player_norm_d": 0.70}}]
        kept_tight_t4 = _prune_boundary_dead_time_hits(tight_hits_t4, tracks_t4, swing_t4, fps, dur, match_format="doubles")
        self.assertEqual([h["timestamp_sec"] for h in kept_tight_t4], [5.0, 17.08, 17.40])


if __name__ == "__main__":
    unittest.main()
