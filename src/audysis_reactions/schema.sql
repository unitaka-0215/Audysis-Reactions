-- セッション
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    settings TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 動画
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL CHECK (role IN ('speaker', 'listener')),
    original_name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    width INTEGER,
    height INTEGER,
    fps REAL,
    duration_sec REAL,
    frame_count INTEGER,
    container TEXT,
    video_codec TEXT,
    pixel_format TEXT,
    audio_codec TEXT,
    audio_sample_rate INTEGER,
    audio_channels INTEGER,
    size_bytes INTEGER,
    frame_interval TEXT,
    warnings TEXT,
    estimates TEXT,
    status TEXT NOT NULL,
    step TEXT NOT NULL,
    error TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE (session_id, role)
);

-- 動画内人物
CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id)
);

-- 工程
CREATE TABLE IF NOT EXISTS stages (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('each', 'speaker', 'listener', 'common')),
    output_folder TEXT,
    sort_order INTEGER NOT NULL
);

-- 工程の開始条件
CREATE TABLE IF NOT EXISTS stage_dependencies (
    stage_id TEXT NOT NULL REFERENCES stages(id),
    requires_stage_id TEXT NOT NULL REFERENCES stages(id),
    requires_role TEXT CHECK (requires_role IN ('speaker', 'listener')),
    PRIMARY KEY (stage_id, requires_stage_id)
);

-- セッションごとの工程の進捗
CREATE TABLE IF NOT EXISTS session_stages (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    stage_id TEXT NOT NULL REFERENCES stages(id),
    role TEXT NOT NULL CHECK (role IN ('speaker', 'listener', 'common')),
    status TEXT NOT NULL,
    estimated_sec REAL,
    started_at TEXT,
    finished_at TEXT,
    actual_sec REAL,
    error TEXT,
    PRIMARY KEY (session_id, stage_id, role)
);

-- 工程の定義
INSERT INTO stages (id, label, role, output_folder, sort_order) VALUES
    ('validate', '動画の検証', 'each', 'input', 1),
    ('speaker_video', '話し手30fps変換', 'speaker', 'video', 2),
    ('speaker_audio', '音声抽出', 'speaker', 'audio', 3),
    ('transcript', '文字起こし', 'speaker', 'transcript', 4),
    ('listener_video', '聞き手30fps変換', 'listener', 'features', 5),
    ('features', 'MediaPipe解析', 'listener', 'features', 6),
    ('clips', 'クリップ切出し', 'listener', 'clips', 7),
    ('labels', 'ラベル付け', 'common', 'labels', 8),
    ('review', 'レビュー', 'common', 'review', 9),
    ('dataset', 'データセット作成', 'common', 'dataset', 10)
ON CONFLICT (id) DO UPDATE SET
    label = excluded.label,
    role = excluded.role,
    output_folder = excluded.output_folder,
    sort_order = excluded.sort_order;

-- 工程の開始条件
INSERT OR IGNORE INTO stage_dependencies (stage_id, requires_stage_id, requires_role) VALUES
    ('speaker_video', 'validate', 'speaker'),
    ('speaker_audio', 'speaker_video', NULL),
    ('transcript', 'speaker_audio', NULL),
    ('listener_video', 'validate', 'listener'),
    ('features', 'listener_video', NULL),
    ('clips', 'features', NULL),
    ('labels', 'transcript', NULL),
    ('labels', 'clips', NULL),
    ('review', 'labels', NULL),
    ('dataset', 'review', NULL);
