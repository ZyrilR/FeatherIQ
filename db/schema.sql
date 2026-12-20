-- FeatherIQ PostgreSQL Schema (Neon)
-- Run this in your Neon SQL Editor to initialize all tables.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. Players (user profiles for tracking skill progression over time)
CREATE TABLE IF NOT EXISTS players (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email TEXT UNIQUE,
    display_name TEXT NOT NULL,
    skill_level TEXT DEFAULT 'Intermediate',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Matches / Uploaded Rally Clips
CREATE TABLE IF NOT EXISTS matches (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    player_id UUID REFERENCES players(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    match_format TEXT NOT NULL CHECK (match_format IN ('singles', 'doubles')),
    target_player_label TEXT NOT NULL DEFAULT 'P1', -- P1, P2, P3, or P4 claimed by user
    raw_video_key TEXT NOT NULL,
    annotated_video_key TEXT,
    fps NUMERIC(6, 2),
    speed_confidence TEXT, -- 'high' (120fps+), 'medium' (60fps), 'estimated' (30fps)
    court_corners JSONB NOT NULL, -- [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] normalized 0..1
    calibration_preset TEXT NOT NULL DEFAULT 'full_doubles',
    player_anchors JSONB, -- optional calibration-frame player anchors {seekSec, players: {P1..P4}}
    summary_stats JSONB, -- total shots, avg/max smash speed, distance covered, etc.
    coaching_feedback JSONB, -- Gemini AI assessment: strengths, weaknesses, drills
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
    progress_pct INTEGER NOT NULL DEFAULT 0,
    progress_stage TEXT,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

-- 3. Shot-by-Shot Telemetry
CREATE TABLE IF NOT EXISTS shots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    match_id UUID NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    shot_number INTEGER NOT NULL,
    player_label TEXT NOT NULL, -- P1..P4
    shot_type TEXT NOT NULL, -- Serve, Clear, Lift, Drop, Smash, Drive, Net
    speed_kmh NUMERIC(6, 2),
    speed_mph NUMERIC(6, 2),
    quality_score NUMERIC(4, 1), -- 0.0 to 10.0
    landing_x_m NUMERIC(5, 2), -- court coordinates in meters (0..6.1)
    landing_y_m NUMERIC(5, 2), -- court coordinates in meters (0..13.4)
    timestamp_sec NUMERIC(8, 3) NOT NULL,
    is_unforced_error BOOLEAN DEFAULT FALSE,
    notes TEXT
);

-- 4. Job Queue for Google Colab Worker
CREATE TABLE IF NOT EXISTS analysis_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    match_id UUID NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'claimed', 'done', 'failed')),
    worker_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_matches_player_created ON matches(player_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_shots_match ON shots(match_id, shot_number);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON analysis_jobs(status, created_at ASC);

-- Idempotent column upgrades for existing databases
ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_pct INTEGER NOT NULL DEFAULT 0;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_stage TEXT;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS player_anchors JSONB;
