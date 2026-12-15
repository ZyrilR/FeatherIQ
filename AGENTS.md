# FeatherIQ — Project Context & Agent Guidelines

## 1. Project Overview
**FeatherIQ** is a badminton skill-assessment and rally-analytics Progressive Web App.
Players upload a 15–90s video recorded from a **single stationary rear-court camera** (minimum **30 fps**; adapts to 60/120+ fps), calibrate 4 court reference corners (supporting full-court and cropped low-angle presets), claim their player label (`P1`–`P4`), and receive:
- An **annotated HUD video** (projected court wireframe, shuttlecock trail, perspective-calibrated `km/h` shuttle speed, shot type callout, shot count, all-court shot types breakdown, player floor rings, and an enlarged real-time 2D court minimap across `P1`–`P4`)
- **Shot-by-shot quality grades** across all players & **Gemini AI coaching feedback** tailored to the user's claimed player (*Strengths*, *What You're Lacking*, *Recommended Drills*)

## 2. Architecture ($0/month Free-Tier Stack)
- `web/` — **Next.js (App Router, TypeScript, Tailwind CSS)** Progressive Web App (hosted on Vercel).
  - Calibration presets & 4-point homography wireframe preview (`web/src/lib/courtPresets.ts`, `web/src/components/CourtCalibrator.tsx`).
  - Match APIs (`GET/POST /api/matches`, `GET/DELETE /api/matches/[id]`, `POST /api/upload-url`). `DELETE /api/matches/[id]` removes R2 objects (`annotated/` + `raw/`) before deleting the Neon row.
- `db/` — **Neon PostgreSQL** (`db/schema.sql`). Stores `players`, `matches` (including `calibration_preset`), `shots`, and `analysis_jobs`.
- **Cloudflare R2** — Object storage (10 GB free) for `.mp4` videos only. **Raw uploads must be deleted after processing** to stay within the 10 GB limit, `POST /api/upload-url` requires `fileSize` to enforce a **9.5 GiB** total bucket cap (`507`) and **250 MiB** per-upload cap (`413`) with `ContentLength`-signed presigned URLs, and `cv-worker/setup_r2_lifecycle.py` configures an opt-in 1-day expiration rule on `raw/`.
- `cv-worker/` — **Python + PyTorch + OpenCV + FFmpeg** (local `.venv` or **Google Colab** GPU):
  - `tracknet.py` — **TrackNetV3** (`qaz812345/TrackNetV3` PyTorch U-Net, auto-downloading `TrackNet_best.pt` to `cv-worker/weights/`) with perspective court-airspace masking (replacing out-of-court pixels with `median_rgb` to block adjacent courts), temporal-continuity decoding, and court-masked `MotionShuttleTracker` fallback.
  - `pipeline.py` — 2-pass Vision AI pipeline: Pass 1 runs court-masked TrackNetV3 + cropped-ROI `YOLO11n-pose` (`ByteTrack`) with grounded shoe-sole `box[3]` projection, low-angle far-court stabilization, jump-smash hold, and stationary spectator filtering; cleans trajectories (pure-NumPy Savitzky-Golay filter), detects court-only hits (rejecting gravity apexes), computes perspective-calibrated `km/h` shuttle speeds, and renders Pass 2 resolution-scaled BGR HUD overlays (KM/H speed, shot count, all-player shot types used, and enlarged 2D minimap) + H.264 MP4. Also provides a standalone local CLI (`python pipeline.py --video ...`).
  - `worker.py` — Polls Neon `analysis_jobs`, downloads from R2, runs `pipeline.py`, calls **Google Gemini (`gemini-3.5-flash-lite`)** for coaching feedback, uploads annotated `.mp4` to R2, and deletes the raw upload.

## 3. Domain & Engineering Rules
- **BWF Court Dimensions:** Standard court is `6.1m` wide × `13.4m` long (singles inset `0.46m`, net at `6.7m`, short service lines at `4.72m` and `8.68m`). Homography maps the 4 normalized user-selected points `[TL, TR, BR, BL]` to the selected `calibration_preset` meter coordinates (`full_doubles`, `full_singles`, `cropped_near_doubles`, `inner_service_box`).
- **Adaptive FPS Confidence:** (thresholds include buffer for NTSC/VFR frame-rate drops)
  - `120+ fps` (`>= 100 fps`) → `"high"`
  - `60 fps` (`>= 50 fps`) → `"medium"`
  - `30 fps` (`< 50 fps`) → `"estimated"`
- **OS & Shell:** User develops on **Windows 11 (PowerShell)**. Use `npx.cmd` / `npm.cmd` if execution policy blocks `.ps1` wrappers.
- **No Unexplained Jargon:** Keep UI copy and code comments clear and accessible.

## 4. Documentation Sync Rule
Whenever you modify:
- Database tables or columns (`db/schema.sql`)
- API endpoints or payload shapes (`web/src/app/api/`)
- The Vision AI pipeline inputs/outputs or model stack (`cv-worker/`)
- Project milestones or feature completion status (Section 5 below)

**Update this `AGENTS.md` (and `README.md` if setup steps change) in the same task** so project context never drifts from the code.

## 5. Current Stage & Roadmap
**Current Stage:** v2 Vision AI, low-angle calibration, and storage hygiene implemented locally (Gitflow: `main` + `develop` on private GitHub repo `ZyrilR/FeatherIQ`).

### Completed (v1)
- [x] Next.js PWA (`web/`): video upload, 4-corner court calibrator, and live-polling match dashboard.
- [x] Neon PostgreSQL (`production` branch): linked via `neon.ts`, schema applied (`players`, `matches`, `shots`, `analysis_jobs`).
- [x] Cloudflare R2 (`featheriq-videos`): CORS configured, raw uploads auto-deleted after processing, `9.5 GiB` total / `250 MiB` per-file quota with `ContentLength`-signed presigned URLs.
- [x] `cv-worker/`: local `.venv` + `--once` mode + `YOLO11n-pose` / `ByteTrack` / `MOG2` baseline + FFmpeg H.264 HUD + Gemini `gemini-3.5-flash-lite` (Interactions API) coaching verified end-to-end.

### Next Up (v2)
- [x] **Vision AI & Low-Angle Support:** Upgraded shuttle tracker to **TrackNetV3** (`cv-worker/tracknet.py` with perspective court-airspace masking, temporal-continuity decoding, and motion fallback), added cropped-ROI `YOLO11n-pose` + shoe-sole tracking for all court players (`P1`–`P4`), perspective-calibrated `km/h` speeds, redesigned all-player Shot Types HUD + enlarged 2D minimap (`cv-worker/pipeline.py`), and 4 calibration presets with airspace mask preview & draggable handles (`web/src/components/CourtCalibrator.tsx`).
- [x] **Storage Hygiene:** Added `DELETE /api/matches/[id]` + two-step **Delete Match** UI in `MatchDashboard.tsx` (removes R2 video + Neon row) and `cv-worker/setup_r2_lifecycle.py` for an opt-in 1-day `raw/` lifecycle rule.
- [ ] **Auth:** Wire **Neon Auth (Better Auth)** to gate uploads and scope matches to `matches.player_id`.
- [ ] **Production Deploy:** Deploy `web/` to Vercel (add Vercel origin to R2 CORS) and verify `cv-worker/FeatherIQ_Colab_Worker.ipynb` on Google Colab T4 GPU.
