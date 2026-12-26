-- セッションの組と状態
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    speaker_video_id TEXT,
    listener_video_id TEXT,
    status TEXT NOT NULL,
    stages_done INTEGER NOT NULL DEFAULT 0,
    stages_total INTEGER NOT NULL DEFAULT 0,
    settings TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- LLM・VLM処理の切り替え
CREATE TABLE IF NOT EXISTS session_ai (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    checkpoint_id TEXT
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

-- 複数動画に映る人を識別する
CREATE TABLE IF NOT EXISTS participants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    note TEXT,
    face_embedding BLOB,
    created_at TEXT NOT NULL
);

-- 動画内人物
CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id),
    participant_id TEXT REFERENCES participants(id),
    submission_no INTEGER
);

-- 工程(処理媒体と処理内容)
CREATE TABLE IF NOT EXISTS stages (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('each', 'speaker', 'listener', 'common')),
    device TEXT NOT NULL DEFAULT 'cpu' CHECK (device IN ('cpu', 'gpu', 'manual')),
    version INTEGER NOT NULL DEFAULT 1,
    output_folder TEXT,
    sort_order INTEGER NOT NULL
);

-- 工程の流れ
CREATE TABLE IF NOT EXISTS stage_flows (
    from_stage_id TEXT NOT NULL REFERENCES stages(id),
    from_role TEXT CHECK (from_role IN ('speaker', 'listener')),
    to_stage_id TEXT NOT NULL REFERENCES stages(id),
    device TEXT,
    PRIMARY KEY (from_stage_id, to_stage_id)
);

-- セッションごとの工程の進捗
CREATE TABLE IF NOT EXISTS session_stages (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    stage_id TEXT NOT NULL REFERENCES stages(id),
    role TEXT NOT NULL CHECK (role IN ('speaker', 'listener', 'common')),
    device TEXT NOT NULL DEFAULT 'cpu' CHECK (device IN ('cpu', 'gpu', 'manual')),
    status TEXT NOT NULL CHECK (status IN ('waiting', 'ready', 'processing', 'done', 'error')),
    version INTEGER,
    estimated_sec REAL,
    ready_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    actual_sec REAL,
    clips_done INTEGER,
    clips_total INTEGER,
    error TEXT,
    PRIMARY KEY (session_id, stage_id, role)
);

-- 前処理が完了した動画
CREATE VIEW IF NOT EXISTS finished_videos AS
SELECT s.id AS session_id, s.name AS session_name, s.created_at, v.role, v.original_name, st.stage_id
FROM sessions s
JOIN videos v ON v.session_id = s.id
JOIN session_stages st ON st.session_id = s.id AND st.role = v.role
WHERE st.status = 'done';

-- ジョブの動作記録
CREATE TABLE IF NOT EXISTS workers (
    id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    heartbeat_at TEXT NOT NULL
);

-- 切り出した場面
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id),
    start_frame INTEGER NOT NULL,
    end_frame INTEGER NOT NULL,
    vlm_judge_count INTEGER NOT NULL DEFAULT 0,
    vlm_extra_judged INTEGER NOT NULL DEFAULT 0 CHECK (vlm_extra_judged IN (0, 1)),
    random_negative INTEGER NOT NULL DEFAULT 0 CHECK (random_negative IN (0, 1)),
    UNIQUE (video_id, start_frame, end_frame)
);

-- 工程を行ったフレームの範囲
CREATE TABLE IF NOT EXISTS processed_frames (
    video_id TEXT NOT NULL REFERENCES videos(id),
    stage_id TEXT NOT NULL REFERENCES stages(id),
    start_frame INTEGER NOT NULL,
    end_frame INTEGER NOT NULL,
    PRIMARY KEY (video_id, stage_id, start_frame)
);

-- 工程の定義
INSERT INTO stages (id, label, role, device, version, output_folder, sort_order) VALUES
    ('validate', '動画の検証', 'each', 'cpu', 1, 'input', 1),
    ('speaker_video', '話し手30Hz逐次解析', 'speaker', 'cpu', 6, 'video', 2),
    ('speaker_audio', '音声抽出', 'speaker', 'cpu', 3, 'audio', 3),
    ('transcript', '文字起こし', 'speaker', 'cpu', 3, 'transcript', 4),
    ('listener_video', '聞き手30fps変換', 'listener', 'cpu', 2, 'features', 5),
    ('features', 'MediaPipe解析', 'listener', 'cpu', 4, 'features', 6),
    ('gaze', '視線推定・顔の隠れ判定', 'listener', 'gpu', 4, 'gaze', 7),
    ('motion', '動作値の表', 'listener', 'cpu', 1, 'motion', 8),
    ('clips', 'クリップ切出し', 'listener', 'cpu', 2, 'clips', 9),
    ('background', '背景除去', 'listener', 'gpu', 2, 'background', 10),
    ('actions', '動作観察', 'listener', 'gpu', 2, 'actions', 11),
    ('labels', '発話・行動の分類と対応付け(LLM)', 'common', 'gpu', 2, 'labels', 12),
    ('review', 'レビュー', 'common', 'manual', 1, 'review', 13),
    ('dataset', 'データセット作成', 'common', 'cpu', 1, 'dataset', 14)
ON CONFLICT (id) DO UPDATE SET
    label = excluded.label,
    role = excluded.role,
    device = excluded.device,
    version = excluded.version,
    output_folder = excluded.output_folder,
    sort_order = excluded.sort_order;


-- 工程の流れ（ファイル内容の置き換え）
DELETE FROM stage_flows;
INSERT INTO stage_flows (from_stage_id, from_role, to_stage_id) VALUES
    ('validate', 'speaker', 'speaker_video'),
    ('speaker_video', NULL, 'speaker_audio'),
    ('speaker_audio', NULL, 'transcript'),
    ('transcript', NULL, 'labels'),
    ('validate', 'listener', 'listener_video'),
    ('listener_video', NULL, 'features'),
    ('listener_video', NULL, 'gaze'),
    ('features', NULL, 'gaze'),
    ('features', NULL, 'clips'),
    ('clips', NULL, 'background'),
    ('background', NULL, 'actions'),
    ('gaze', NULL, 'labels'),
    ('gaze', NULL, 'motion'),
    ('motion', NULL, 'labels'),
    ('motion', NULL, 'actions'),
    ('actions', NULL, 'labels'),
    ('labels', NULL, 'review'),
    ('review', NULL, 'dataset');
