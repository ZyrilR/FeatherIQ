"""Unit tests for FeatherIQ v3.2 CV pipeline upgrades (SAM 2.1, Audio DSP, Gemini Shots, ODE, HUD)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np

from types import SimpleNamespace

from google import genai

from gemini_shots import (
    _apply_pose_hitter_tiebreaker,
    _call_gemini_with_retries,
    _find_suspicious_gap_windows,
    _is_timeout_error,
    _prune_same_side_ghosts,
    _resolve_audit_timestamp,
    _validate_and_refine_shot_types,
    detect_audio_impact_peaks,
    gate_and_augment_candidates_with_pose,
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
    _correct_sustained_same_side_swaps,
    _despike_pixel_keyframes,
    _filter_frame_slot_collisions,
)
from shuttle_window import (
    _integrate_trajectory_2d,
    _select_post_hit_tracklet,
    build_active_court_airspace_mask,
    extract_motion_blob_candidates,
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


if __name__ == "__main__":
    unittest.main()
