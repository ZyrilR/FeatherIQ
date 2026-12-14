# FeatherIQ — Badminton Skill & Rally Analytics

**FeatherIQ** is an AI-powered badminton match and rally analyzer. Upload a single-camera rear-court video (30/60/120+ fps, singles or doubles), calibrate the 4 court corners, pick which player is you, and receive:
- **Annotated HUD Video Replay** (shuttle speed, shot type callouts, shot counter, player floor rings, distance covered, and a 2D court minimap)
- **Shot-by-Shot Quality Assessment** (speed, landing depth, net clearance, unforced errors)
- **Gemini AI Coaching Feedback** (*"What You're Lacking"* breakdown + personalized drill recommendations)

---

## Architecture ($0/month Free-Tier Stack)

| Component | Service | Purpose |
| :--- | :--- | :--- |
| **Frontend (PWA)** | **Vercel** (Next.js + Tailwind CSS) | Mobile-friendly Progressive Web App for uploading clips, calibrating court corners, and viewing skill dashboards. |
| **Database & Job Queue** | **Neon** (Free PostgreSQL) | Stores player profiles, match metadata, shot-by-shot metrics, and pending video analysis jobs. |
| **Video Storage** | **Cloudflare R2** (10 GB Free) | Temporarily holds raw uploaded `.mp4` files and stores finished annotated clips (raw uploads are auto-deleted after analysis). |
| **Vision AI Worker** | **Google Colab** (Python + PyTorch + OpenCV + FFmpeg) | Polls Neon for pending jobs, runs court homography, player/pose tracking (`YOLO-Pose` + `ByteTrack`), shuttle tracking (`TrackNet` / motion fallback), and renders HUD overlays. |
| **Coaching AI** | **Google Gemini API** (Free Tier) | Analyzes structured match stats and generates personalized skill-gap insights and drills. |

---

## Folder Structure

```text
FeatherIQ/
├── web/          # Next.js Progressive Web App (frontend + API routes)
├── cv-worker/    # Google Colab Python Computer Vision pipeline & job poller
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

### 3. Coaching AI (Google Gemini)
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).

### 4. Web App (`web/`)
```powershell
cd web
copy .env.example .env.local
# Fill in DATABASE_URL, R2_*, and GEMINI_API_KEY in .env.local
npm install
npm run dev
```

### 5. Vision AI Worker (`cv-worker/` in Google Colab)
1. Push this repo to GitHub (or upload `cv-worker/` to Google Drive).
2. Open `cv-worker/FeatherIQ_Colab_Worker.ipynb` in Google Colab with a **GPU runtime** (`Runtime -> Change runtime type -> T4/L4 GPU`).
3. Add your `DATABASE_URL`, `R2_*`, and `GEMINI_API_KEY` to Colab Secrets, then run all cells.
