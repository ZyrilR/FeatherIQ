# FeatherIQ — Badminton Skill & Rally Analytics

**FeatherIQ** is an AI-powered badminton match and rally analyzer. Upload a single-camera rear-court video (30/60/120+ fps, singles or doubles), calibrate 4+ court reference points (full court, low-angle cropped presets, BWF line-alignment auto-detect/snap, or custom intersections with a live projected court wireframe), pick which player is you, and receive:
- **Annotated HUD Video Replay** (preserving original audio when present, with court wireframe, shuttlecock trail, provenance-verified shuttle speed, shot type callouts, shot counter, player floor/occlusion rings, and a 2D court minimap)
- **Shot-by-Shot Quality Assessment** (speed, landing depth, net clearance, unforced errors)
- **Gemini AI Coaching Feedback** (*"What You're Lacking"* breakdown + personalized drill recommendations)

---

## Architecture ($0/month Free-Tier Stack)

| Component | Service | Purpose |
| :--- | :--- | :--- |
| **Frontend (PWA)** | **Vercel** (Next.js + Tailwind CSS) | Mobile-friendly Progressive Web App for trimming/uploading clips (with audio preserved), auto-detecting or calibrating 4+ court points, managing stored matches, and viewing skill dashboards. |
| **Database & Job Queue** | **Neon** (Free PostgreSQL) | Stores player profiles, match metadata (`calibration_preset`), shot-by-shot metrics, and pending video analysis jobs. |
| **Video Storage** | **Cloudflare R2** (10 GB Free) | Temporarily holds raw uploaded `.mp4` files and stores finished annotated clips (raw uploads are auto-deleted after analysis; dashboard Delete Match removes R2 objects). |
| **Vision AI Worker** | **Google Colab / Local Python** (PyTorch + OpenCV + FFmpeg) | Runs validated court homography, CIELAB Re-ID + fragment-stitched `YOLO11n-pose` player tracking, **TrackNetV3 + YOLO11s-ball** shuttle fusion with Global DP linking, rally state-machine shot detection, observed speed provenance, HUD rendering, and FFmpeg AAC audio remuxing. |
| **Coaching AI** | **Google Gemini API** (Free Tier) | Analyzes structured match stats and generates personalized skill-gap insights and drills. |

---

## Folder Structure

```text
FeatherIQ/
├── web/          # Next.js Progressive Web App (frontend + API routes)
├── cv-worker/    # Computer Vision pipeline (TrackNetV3 + YOLO11n-pose), job worker & R2 helper
├── db/           # Neon PostgreSQL database schema (schema.sql)
└── README.md     # Project documentation & setup guide
```

---

## Quick Setup Guide

### 1. Database (Neon)
1. Create a free project at [neon.tech](https://neon.tech).
2. Open the **SQL Editor** in Neon and run `db/schema.sql`.
3. Copy your `DATABASE_URL` connection string.

### 2. Video Storage (Cloudflare R2)
1. Create a free Cloudflare account and enable **R2 Object Storage** (10 GB free).
2. Create a bucket named `featheriq-videos` and generate an **API Token** (Access Key ID + Secret Access Key).
3. Configure a CORS policy on the bucket allowing `PUT` and `GET` from your Vercel domain (and `http://localhost:3000`).
4. *(Optional)* Configure the 1-day expiration rule on `raw/` uploads:
   ```powershell
   cd cv-worker
   .\.venv\Scripts\python.exe setup_r2_lifecycle.py          # Dry-run preview
   .\.venv\Scripts\python.exe setup_r2_lifecycle.py --apply  # Apply rule to R2
   ```

### 3. Coaching AI (Google Gemini)
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).

### 4. Web App (`web/`)
```powershell
cd web
copy .env.example .env.local
# Fill in DATABASE_URL, R2_*, and GEMINI_API_KEY in .env.local
npm.cmd install
npm.cmd run dev
```

### 5. Local Vision AI Testing (`cv-worker/`)

#### Option A: Standalone Local Video Test (no R2/Neon upload needed)
On first run, `TrackNet_best.pt` (~136 MB) and `yolo11s-ball.pt` (~19 MB) are automatically downloaded to `cv-worker/weights/` (alongside `cv-worker/yolo11n-pose.pt`):
```powershell
cd cv-worker
.\.venv\Scripts\python.exe pipeline.py --video "C:\path\to\rally.mp4" --preset cropped_near_doubles --format doubles
```
Use `--no-tracknet` to test with the lightweight `MotionShuttleTracker` fallback without downloading TrackNetV3 or YOLO11s-ball weights. If the source video has an audio stream, FFmpeg preserves it in the annotated `.mp4` output.

#### Option B: Full Local End-to-End Test (Web UI + Neon + R2 + Worker)
1. Start the web app (`npm.cmd run dev` in `web/`), upload a clip at `http://localhost:3000`, calibrate corners, and verify the cyan court wireframe aligns with the court lines.
2. Run one queued job locally:
   ```powershell
   cd cv-worker
   .\.venv\Scripts\python.exe worker.py --once
   ```

### 6. Cloud Worker (`cv-worker/` in Google Colab)
1. Push this repo to GitHub.
2. Open `cv-worker/FeatherIQ_Colab_Worker.ipynb` in Google Colab with a **GPU runtime** (`Runtime -> Change runtime type -> T4/L4 GPU`).
3. Add your `DATABASE_URL`, `R2_*`, and `GEMINI_API_KEY` to Colab Secrets, then run all cells.
