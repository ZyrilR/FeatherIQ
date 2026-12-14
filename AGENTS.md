# FeatherIQ — Project Context & Agent Guidelines

## 1. Project Overview
**FeatherIQ** is a badminton skill-assessment and rally-analytics Progressive Web App.
Players upload a 15–90s video recorded from a **single stationary rear-court camera** (minimum **30 fps**; adapts to 60/120+ fps), calibrate the 4 court corners, claim their player label (`P1`–`P4`), and receive:
- An **annotated HUD video** (shuttle speed, shot type callout, shot count, player floor rings, distance covered, 2D court minimap)
- **Shot-by-shot quality grades** & **Gemini AI coaching feedback** (*Strengths*, *What You're Lacking*, *Recommended Drills*)

## 2. Architecture ($0/month Free-Tier Stack)
- `web/` — **Next.js (App Router, TypeScript, Tailwind CSS)** Progressive Web App (hosted on Vercel).
- `db/` — **Neon PostgreSQL** (`db/schema.sql`). Stores `players`, `matches`, `shots`, and `analysis_jobs`.
- **Cloudflare R2** — Object storage (10 GB free) for `.mp4` videos only. **Raw uploads must be deleted after processing** to stay within the 10 GB limit, and `POST /api/upload-url` requires `fileSize` to enforce a **9.5 GiB** total bucket cap (`507`) and **250 MiB** per-upload cap (`413`) with `ContentLength`-signed presigned URLs.
- `cv-worker/` — **Python + PyTorch + OpenCV + FFmpeg** running on **Google Colab** (GPU). Polls Neon `analysis_jobs`, downloads from R2, runs Vision AI (`pipeline.py`), calls **Google Gemini (`gemini-3.5-flash-lite`)** for coaching feedback, and uploads the annotated `.mp4` back to R2.

## 3. Domain & Engineering Rules
- **BWF Court Dimensions:** Standard court is `6.1m` wide × `13.4m` long. Homography maps the 4 normalized user-selected corners `[TL, TR, BR, BL]` to these exact meter coordinates.
- **Adaptive FPS Confidence:** (thresholds include buffer for NTSC/VFR frame-rate drops)
  - `120+ fps` (`>= 100 fps`) → `"high"`
  - `60 fps` (`>= 50 fps`) → `"medium"`
  - `30 fps` (`< 50 fps`) → `"estimated"`
- **OS & Shell:** User develops on **Windows 11 (PowerShell)**. Use `npx.cmd` if execution policy blocks `npx`.
- **No Unexplained Jargon:** Keep UI copy and code comments clear and accessible.

## 4. Documentation Sync Rule
Whenever you modify:
- Database tables or columns (`db/schema.sql`)
- API endpoints or payload shapes (`web/src/app/api/`)
- The Vision AI pipeline inputs/outputs or model stack (`cv-worker/`)

**Update this `AGENTS.md` (and `README.md` if setup steps change) in the same task** so project context never drifts from the code.
