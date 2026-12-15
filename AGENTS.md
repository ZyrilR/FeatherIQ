# FeatherIQ — Project Context & Agent Guidelines

## 1. Project Overview
**FeatherIQ** is a badminton skill-assessment and rally-analytics Progressive Web App.
Players upload a 15–90s video recorded from a **single stationary rear-court camera** (minimum **30 fps**; adapts to 60/120+ fps), calibrate 4 court reference corners (supporting full-court and cropped low-angle presets), claim their player label (`P1`–`P4`), and receive:
- An **annotated HUD video** (semi-transparent glassmorphic cards for `SHUTTLE SPEED` in `km/h`, `SHOT COUNT`, and `SHOT TYPE`, perspective-scaled player foot circles + labels for `P1`–`P4`, minimal gravity-constrained shuttlecock comet trail, and an enlarged real-time 2D court map with 4 colored player dots + moving white shuttlecock dot)
- **Shot-by-shot quality grades** across all players & **Gemini AI coaching feedback** tailored to the user's claimed player (*Strengths*, *What You're Lacking*, *Recommended Drills*)

## 2. Architecture ($0/month Free-Tier Stack)
- `web/` — **Next.js (App Router, TypeScript, Tailwind CSS)** Progressive Web App (hosted on Vercel).
  - Client-side multi-GB rally splitter/trimmer (`web/src/components/VideoRallyEditor.tsx`, `web/src/lib/videoTrimmer.ts`) via `mediabunny` + WebCodecs (`BlobSource`, `audio: { discard: true }`) with an optional skip-editing mode for clips `<= 250 MiB`.
  - Calibration presets & flexible 4-point homography wireframe preview (`web/src/lib/courtPresets.ts`, `web/src/components/CourtCalibrator.tsx`), including `"custom"` mode (pick any 4 visible BWF line intersections out of 22, stored as `[nx, ny, mx, my]` in `matches.court_corners`) and ray-clipped airspace preview.
  - Match APIs (`GET/POST /api/matches`, `GET/DELETE /api/matches/[id]`, `POST /api/upload-url`). `DELETE /api/matches/[id]` removes R2 objects (`annotated/` + `raw/`) before deleting the Neon row.
- `db/` — **Neon PostgreSQL** (`db/schema.sql`). Stores `players`, `matches` (including `calibration_preset`), `shots`, and `analysis_jobs`.
- **Cloudflare R2** — Object storage (10 GB free) for `.mp4` videos only. **Raw uploads must be deleted after processing** to stay within the 10 GB limit, `POST /api/upload-url` requires `fileSize` to enforce a **9.5 GiB** total bucket cap (`507`) and **250 MiB** per-upload cap (`413`) with `ContentLength`-signed presigned URLs, and `cv-worker/setup_r2_lifecycle.py` configures an opt-in 1-day expiration rule on `raw/`.
- `cv-worker/` — **Python + PyTorch + OpenCV + FFmpeg** (local `.venv` or **Google Colab** GPU):
  - `tracknet.py` — **TrackNetV3** (`qaz812345/TrackNetV3` PyTorch U-Net, auto-downloading `TrackNet_best.pt` to `cv-worker/weights/`) with overlapping sliding-window batched inference (`stride = seq_len - 2`, interior-weighted blending), perspective court-airspace + floor masking, strengthened temporal static-hotspot suppression (`88th` percentile + `5x5` dilation to remove flickering LED floodlights/chairs), multi-peak extraction, and court-masked `MotionShuttleTracker` fallback.
  - `pipeline.py` — 2-pass Vision AI pipeline: Pass 1 links multi-peak shuttle detections into linear-X / gravity-Y ballistic `FlightArc`s ($a_x = 0, a_y \ge 0$) with 1–3 frame ballistic-corridor motion rescue for blurred frames, and runs 2-zone (`Near` foreground + `Far` high-zoom) `YOLO11n-pose` player tracking with strict near/far court boundary gating, pinhole scale checks, HSV torso jersey Re-ID (preventing ID swaps during doubles crossing/rotations), ankle-weighted lunge `foot_x`, far-zone box IoU/containment occlusion filtering (suppressing jumping near-player leg slices), and `std`-based spectator rejection to recognize all 4 court players (`P1, P2` near; `P3, P4` far); detects shots via FPS-normalized arc rebounds + player-proximity/dead-ball guards + `Near <-> Far` rally alternation, classifies shots using a pose-gated 7-type taxonomy (`Serve`, `Clear`, `Lift`, `Drop`, `Drive`, `Smash`, `Net`) with contact-posture speed caps, computes `doubles_formation_pct` + active/dead rally time + dynamic per-shot `km/h` speeds via 3D pinhole focal-length calibration + smooth drag blend, and renders Pass 2 glassmorphic HUD overlays + live white shuttle dot on the 2D court map + H.264 MP4. Also provides a standalone local CLI (`python pipeline.py --video ...`).
  - `worker.py` — Polls Neon `analysis_jobs`, downloads from R2, runs `pipeline.py`, calls **Google Gemini (`gemini-3.5-flash-lite`)** for coaching feedback (using shot placement, contact posture, court zone, and doubles formation telemetry), uploads annotated `.mp4` to R2, and deletes the raw upload.

## 3. Domain & Engineering Rules
- **BWF Court Dimensions:** Standard court is `6.1m` wide × `13.4m` long (singles inset `0.46m`, net at `6.7m`, short service lines at `4.72m` and `8.68m`). Homography maps the 4 normalized user-selected points `[TL, TR, BR, BL]` to the selected `calibration_preset` meter coordinates (`full_doubles`, `full_singles`, `cropped_near_doubles`, `inner_service_box`), or maps `[nx, ny, mx, my]` tuples in `custom` mode from any 4 non-collinear visible BWF intersections. Cropped near sidelines are ray-clipped to frame boundaries so foreground players and low shots are never masked out.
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
