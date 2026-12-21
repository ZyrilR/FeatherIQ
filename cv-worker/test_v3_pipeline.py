"""Unit tests for FeatherIQ v3.2 CV pipeline upgrades (SAM 2.1, Audio DSP, Gemini Shots, ODE, HUD)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from google import genai

from gemini_shots import (
    _call_gemini_with_retries,
    _is_timeout_error,
    _prune_same_side_ghosts,
    _validate_and_refine_shot_types,
    detect_audio_impact_peaks,
    solve_shuttle_launch_speed_kmh,
)
from pipeline import ShotEvent, draw_hud
from sam_tracker import (
    _correct_sustained_same_side_swaps,
    _despike_pixel_keyframes,
    _filter_frame_slot_collisions,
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


if __name__ == "__main__":
    unittest.main()
