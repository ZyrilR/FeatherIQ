# FeatherIQ — Project Context & Agent Guidelines

## 1. Project Overview
**FeatherIQ** is a badminton skill-assessment and rally-analytics Progressive Web App.
Players upload a 15–90s video recorded from a **single stationary rear-court camera** (minimum **30 fps**; adapts to 60/120+ fps), calibrate 4+ court reference points (supporting full-court, cropped low-angle presets, BWF line-alignment auto-detect/snap, and 4–22 custom intersections), claim their player label (`P1`–`P4`), and receive:
- An **annotated HUD video** (preserving original audio when present, with semi-transparent glassmorphic cards for `SHUTTLE SPEED` in `km/h` or `-- km/h` when unverified, `SHOT COUNT`, and `SHOT TYPE`, perspective-scaled player foot circles / hollow occlusion rings + labels for `P1`–`P4`, minimal gravity-constrained shuttlecock comet trail, and an enlarged real-time 2D court map with 4 colored player dots + moving white shuttlecock dot)
- **Shot-by-shot quality grades** across all players & **Gemini AI coaching feedback** tailored to the user's claimed player (*Strengths*, *What You're Lacking*, *Recommended Drills*)

## 2. Architecture ($0/month Free-Tier Stack)
- `web/` — **Next.js (App Router, TypeScript, Tailwind CSS)** Progressive Web App (hosted on Vercel).
  - Client-side multi-GB rally splitter/trimmer (`web/src/components/VideoRallyEditor.tsx`, `web/src/lib/videoTrimmer.ts`) via `mediabunny` + WebCodecs (`BlobSource`, `tracks: "primary"`) preserving original audio when present (falling back to `audio: { discard: true }` only if the browser cannot decode/encode an exotic audio track, and handling silent clips cleanly) with an optional skip-editing mode for clips `<= 250 MiB`.
  - Calibration presets, BWF line-alignment auto-detect/snap (`web/src/lib/courtAutoDetect.ts` — `autoDetectCourtCorners`, `snapCornersToLines`), and Normalized DLT homography wireframe preview (`web/src/lib/courtPresets.ts`, `web/src/components/CourtCalibrator.tsx`), including `"custom"` mode (pick `4–22` visible BWF line intersections stored as `[nx, ny, mx, my]` in `matches.court_corners`), `validateHomography` checks (`det(H) > 0`, normalized condition number `<= 1e6`, horizon checks, and `5+` leave-one-out RMS metric error), and ray-clipped airspace preview.
  - Match APIs (`GET/POST /api/matches`, `GET/DELETE /api/matches/[id]`, `POST /api/upload-url`) & dashboard (`web/src/components/MatchDashboard.tsx` handling nullable `speed_kmh` as `-- km/h`). `POST /api/matches` enforces `validateHomography` server-side; `DELETE /api/matches/[id]` removes R2 objects (`annotated/` + `raw/`) before deleting the Neon row.
- `db/` — **Neon PostgreSQL** (`db/schema.sql`). Stores `players`, `matches` (including `calibration_preset` and variable-length `court_corners` JSONB), `shots` (nullable `speed_kmh`/`speed_mph`), and `analysis_jobs`.
- **Cloudflare R2** — Object storage (10 GB free) for `.mp4` videos only. **Raw uploads must be deleted after processing** to stay within the 10 GB limit, `POST /api/upload-url` requires `fileSize` to enforce a **9.5 GiB** total bucket cap (`507`) and **250 MiB** per-upload cap (`413`) with `ContentLength`-signed presigned URLs, and `cv-worker/setup_r2_lifecycle.py` configures an opt-in 1-day expiration rule on `raw/`.
- `cv-worker/` — **Python + PyTorch + OpenCV + FFmpeg** (local `.venv` or **Google Colab** GPU):
  - `tracknet.py` — **TrackNetV3** (`qaz812345/TrackNetV3` PyTorch U-Net, auto-downloading `TrackNet_best.pt` to `cv-worker/weights/`) + **`YoloBallDetector`** (`yolo11s-ball.pt`, auto-downloaded via `ensure_ball_weights` to `cv-worker/weights/`, filtered by `area_ratio <= 0.004`, `aspect_ratio <= 4.0`, and court-airspace/floor masking) fused per frame via `fuse_shuttle_candidates` (corroboration confidence boost + retained unmatched peaks), plus overlapping sliding-window TrackNet inference (`stride = seq_len - 2`, interior-weighted blending), temporal static-hotspot suppression, and court-masked `MotionShuttleTracker` fallback (`--no-tracknet`).
  - `pipeline.py` — 2-pass Vision AI pipeline: Pass 1 links fused multi-peak shuttle detections via a **Global Dynamic-Programming (DP) path solver** in `build_ballistic_arcs` (suppressing stationary blobs `>= 0.65 s` and down-weighting stationary transitions `0.05x`, followed by hit-turn splitting, linear-X / gravity-Y `FlightArc` fitting, and `rescue_blurred_shuttle_candidates`), and runs 2-zone (`Near` foreground + `Far` high-zoom) `YOLO11n-pose` player tracking (`track_court_players_two_zone`) with widened near-court sideline margins (`±1.20 m`, crop `±1.25 m`), green court/wall masking + **CIELAB median torso Re-ID** (`_extract_torso_descriptor`), cost-ordered 1-to-1 court-space fragment stitching (`stitch_court_tracklets`), in-court stationary player retention (`0.0..6.1 m` × `0.0..13.4 m`, pruning spectators only outside the court polygon), centered rolling smoothing, and far-zone occlusion filtering; filters active rallies through `segment_rally_hits_state_machine` (`IDLE` vs `ACTIVE`, starting only on a net-crossing or sustained swing-backed player flight and ending when below-net stationary/absent `> 1.0 s` or absent `> 1.5 s`); computes `ShotEvent`s with **observed speed provenance** (`"arc"` | `"net_crossing_est"` | `"unavailable"`, no `38.0` floor clamp, two-sided neighbor spike rejection before `v_trans_mps`, nullable `speed_kmh`/`speed_mph`), pose-gated 7-type taxonomy (`Serve`, `Clear`, `Lift`, `Drop`, `Drive`, `Smash`, `Net`), `doubles_formation_pct`, and shared `validate_homography` (`cv2.findHomography(..., 0)`, `det(H) > 0`, normalized condition number `<= 1e6`, `5+` leave-one-out RMS check); renders Pass 2 glassmorphic HUD overlays (faded/hollow rings on `observed=False` frames, `-- km/h` + `NO ARC` or `EST.` speed badges, 2D court map) and muxes original source audio via `has_audio_track` (`ffprobe`) + FFmpeg AAC (`-map 0:v:0 -map 1:a:0? -c:a aac -b:a 160k -shortest`, falling back cleanly to `-an` for silent/corrupt-audio clips). Also provides a standalone local CLI (`python pipeline.py --video ...`).
  - `worker.py` — Polls Neon `analysis_jobs`, downloads from R2, runs `pipeline.py`, calls **Google Gemini (`gemini-3.5-flash-lite`)** for coaching feedback (using shot placement, contact posture, court zone, nullable speed provenance, and doubles formation telemetry), uploads annotated `.mp4` to R2, and deletes the raw upload.

## 3. Domain & Engineering Rules
- **BWF Court Dimensions:** Standard court is `6.1m` wide × `13.4m` long (singles inset `0.46m`, net at `6.7m`, short service lines at `4.72m` and `8.68m`). Homography maps the 4 normalized user-selected points `[TL, TR, BR, BL]` to the selected `calibration_preset` meter coordinates (`full_doubles`, `full_singles`, `cropped_near_doubles`, `inner_service_box`), or maps `4–22` `[nx, ny, mx, my]` tuples in `custom` mode from non-collinear visible BWF intersections. Both frontend (`validateHomography`) and backend (`validate_homography`) enforce `det(H) > 0`, normalized condition number `<= 1e6`, positive horizon denominators, and `5+` leave-one-out RMS metric error `<= 1.5 m`. Cropped near sidelines are ray-clipped to frame boundaries so foreground players and low shots are never masked out.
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
- [x] **Production Vision AI, Calibration & Audio Upgrade (`R1`–`R6`):**
  - Fused `yolo11s-ball.pt` (`YoloBallDetector`) with TrackNetV3 (`fuse_shuttle_candidates`) and replaced greedy linking with a Global DP path solver (`build_ballistic_arcs`, stationary suppression + `0.05x` transition down-weighting).
  - Added the `IDLE`/`ACTIVE` rally state machine (`segment_rally_hits_state_machine`), observed speed provenance (`"arc"` | `"net_crossing_est"` | `"unavailable"`, removing `max(38.0, ...)` and adding two-sided spike validation + `-- km/h` / `NO ARC` / `EST.` HUD & nullable `MatchDashboard` rendering).
  - Fixed `P1`/`P3` player dropouts with in-court stationary retention (`0.0..6.1m` × `0.0..13.4m`), `±1.20m` near-sideline margin, green-masked CIELAB torso Re-ID, court-space fragment stitching (`stitch_court_tracklets`), centered rolling smoothing, and faded/hollow occlusion rings.
  - Added BWF line-alignment Auto-Detect Corners & Snap to Lines (`courtAutoDetect.ts`, `CourtCalibrator.tsx`) plus `4–22` custom intersections with shared `det(H) > 0`, normalized condition-number, horizon, and `5+` leave-one-out RMS checks (`validateHomography` / `validate_homography`).
  - Preserved original audio end-to-end across `videoTrimmer.ts` (`tracks: "primary"`) and `pipeline.py` (`has_audio_track` + FFmpeg AAC muxing with silent/corrupt-audio fallback).
- [x] **Storage Hygiene:** Added `DELETE /api/matches/[id]` + two-step **Delete Match** UI in `MatchDashboard.tsx` (removes R2 video + Neon row) and `cv-worker/setup_r2_lifecycle.py` for an opt-in 1-day `raw/` lifecycle rule.
- [ ] **Auth:** Wire **Neon Auth (Better Auth)** to gate uploads and scope matches to `matches.player_id`.
- [ ] **Production Deploy:** Deploy `web/` to Vercel (add Vercel origin to R2 CORS) and verify `cv-worker/FeatherIQ_Colab_Worker.ipynb` on Google Colab T4 GPU.
