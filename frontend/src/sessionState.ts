export type Role = 'speaker' | 'listener'

export type StageRole = Role | 'common'

export type Status = 'waiting' | 'ready' | 'processing' | 'done' | 'error' | 'skipped'

export type Device = 'cpu' | 'gpu'

export type VideoState = {
  role: Role
  original_name: string
  status: Status
  step: string
  error: string | null
  warnings: string[]
  fps: number | null
  width: number | null
  height: number | null
  duration_sec: number | null
  updated_at: string
  participant_id: string | null
  participant_name: string | null
  submission_no: number | null
}

export type Participant = {
  id: string
  name: string
  note: string | null
  video_count: number
}

export type StageState = {
  stage_id: string
  role: StageRole
  label: string
  status: Status
  error: string | null
  device: Device | 'manual'
  sort_order: number
  runnable: boolean
  started_at: string | null
  finished_at: string | null
  actual_sec: number | null
  estimated_sec: number | null
  clips_done: number | null
  clips_total: number | null
}

export type Phase = 0 | 1 | 2 | 3

export type CheckStep = 'cpu' | 'gpu' | 'overall'

export type CheckItem = {
  label: string
  status: 'ok' | 'ng' | 'warn' | 'pending'
  detail: string
  role?: Role | null
}

export type CheckResult = {
  items: CheckItem[]
  checked_at: string
  continued_at?: string
}

export type ReviewInterval = { start_ms: number, end_ms: number }

export type TimingPoint = { speaker_ms: number, listener_ms: number, delta_ms: number }
export type VideoSync =
  | { error: string }
  | { offset_ms: number, drift_ms: number | null, start_ms: Record<Role, number>, duration_ms: number }
export type VideoTiming = {
  duration_ms: Partial<Record<Role, number | null>>
  duration_delta_ms: number | null
  sync: VideoSync | null
  anchors: TimingPoint[]
  playback_extremes: Partial<Record<'positive' | 'negative', TimingPoint>>
}

//重複の合計数
export function unionLength(spans: { start: number, end: number }[]) {
  let total = 0
  let end = -Infinity
  for (const span of spans.toSorted((a, b) => a.start - b.start)) {
    total += Math.max(0, span.end - Math.max(end, span.start))
    end = Math.max(end, span.end)
  }
  return total
}

export function exclusionTotalMs(intervals: ReviewInterval[]) {
  return unionLength(intervals.map(({ start_ms, end_ms }) => ({ start: start_ms, end: end_ms })))
}

export type SessionState = {
  video_timing: VideoTiming
  review_exclusions: ReviewInterval[]
  ai_enabled: boolean
  id: string
  name: string
  status: Status | 'hold' | 'excluded'
  running: boolean
  cpu_running: boolean
  phase: Phase
  halt_reason: string | null
  excluded: boolean
  checks: Partial<Record<CheckStep, CheckResult>>
  videos: VideoState[]
  stages: StageState[]
}

export type SessionsResponse = {
  sessions: SessionState[]
  worker_alive: boolean
}

export type DisplayItem = {
  key: string
  label: string
  status: Status
  startedAt: string | null
  estimatedSec: number | null
  clips: string | null
}

export type QueueGroup = {
  videoName: string | null
  items: DisplayItem[]
}

export const ROLE_LABELS: Record<StageRole, string> = {
  speaker: '話し手',
  listener: '聞き手',
  common: '共通',
}

export const STATUS_LABELS: Record<Status, string> = {
  skipped: 'スキップ',
  waiting: '待機中',
  ready: '開始可能',
  processing: '処理中',
  done: '完了',
  error: '失敗',
}

export const DEVICE_LABELS: Record<Device, string> = {
  cpu: 'CPU',
  gpu: 'GPU',
}

export const CHECK_STEPS: CheckStep[] = ['cpu', 'gpu', 'overall']

export const CHECK_LABELS: Record<CheckStep, string> = {
  cpu: 'CPU処理の確認',
  gpu: 'GPU処理の確認',
  overall: '全体の結果の確認',
}

export const CHECK_STATUS_LABELS: Record<CheckItem['status'], string> = {
  ok: '問題なし',
  ng: '問題あり',
  warn: '要確認',
  pending: '未完了',
}

//各処理の確認項目
export function qualityWarnings(session: SessionState, role: Role): CheckItem[] {
  return Object.values(session.checks).flatMap((check) =>
    check ? check.items.filter((item) => item.status === 'warn' && item.role === role) : [],
  )
}

export function reviewWarnings(session: SessionState) {
  const warnings = session.videos.flatMap(video =>
    video.warnings.map(message => ROLE_LABELS[video.role] + '・' + message),
  )
  for (const step of CHECK_STEPS) {
    for (const item of session.checks[step]?.items ?? []) {
      if (item.status !== 'warn' && item.status !== 'ng') continue
      const source = item.role ? ROLE_LABELS[item.role] : CHECK_LABELS[step]
      const label = item.label.startsWith(source) ? item.label : source + '・' + item.label
      warnings.push((item.status === 'ng' ? '問題あり・' : '') + label + '　' + item.detail)
    }
  }
  return warnings
}

export const WORKER_STOPPED_MESSAGE = 'ジョブ管理プロセスが動いていません。audysis-worker を起動してください'

type QueueItem = {
  session: SessionState
  stage: StageState
}

function targetName({ session, stage }: QueueItem): string {
  const video = session.videos.find((video) => video.role === stage.role)
  return video ? video.original_name : session.videos.map((video) => video.original_name).join(' / ')
}

//クリップの進捗
export function clipsText(stage: StageState): string | null {
  return stage.clips_total === null ? null : (stage.clips_done ?? 0) + ' / ' + stage.clips_total + ' クリップ'
}

//区分付きの工程名
export function stageLabel(stage: StageState): string {
  return stage.label + '(' + ROLE_LABELS[stage.role] + ')'
}

export function isFinished(stage: StageState): boolean {
  return stage.status === 'done' || stage.status === 'error'
}

function toItem({ session, stage }: QueueItem): DisplayItem {
  return {
    key: session.id + '/' + stage.stage_id + '/' + stage.role,
    label: stageLabel(stage),
    status: stage.status,
    startedAt: stage.started_at,
    estimatedSec: stage.estimated_sec,
    clips: clipsText(stage),
  }
}

//秒を分秒で表す
export function formatSeconds(seconds: number): string {
  const rounded = Math.max(Math.floor(seconds), 0)
  const minutes = Math.floor(rounded / 60)
  return minutes > 0 ? minutes + '分' + String(rounded % 60).padStart(2, '0') + '秒' : rounded + '秒'
}

//処理順に並べる
function executionOrder(sessions: SessionState[]): QueueItem[] {
  const items = sessions.flatMap((session, sessionIndex) =>
    session.stages
      .filter((stage) => stage.runnable && !isFinished(stage))
      .map((stage) => ({ session, stage, sessionIndex })),
  )
  const orderKey = ({ stage, sessionIndex }: (typeof items)[number]) =>
    stage.device === 'gpu' ? [1, stage.sort_order, sessionIndex] : [0, sessionIndex, stage.sort_order]
  return items
    .map((item) => ({ item, key: orderKey(item) }))
    .sort((a, b) => a.key[0] - b.key[0] || a.key[1] - b.key[1] || a.key[2] - b.key[2])
    .map(({ item }) => ({ session: item.session, stage: item.stage }))
}

export function deviceQueue(sessions: SessionState[], device: Device): QueueGroup {
  const ordered = executionOrder(sessions).filter((item) => item.stage.device === device)

  const current = ordered.find((item) => item.stage.status === 'processing')
  if (current) {
    const next = ordered.filter((item) => item !== current).slice(0, 2)
    return { videoName: targetName(current), items: [current, ...next].map(toItem) }
  }

  if (device === 'cpu') {
    for (const session of sessions) {
      const video = session.videos.find((video) => video.status === 'processing')
      if (video) {
        const step = {
          key: session.id + '/' + video.role + '/' + video.step,
          label: video.step,
          status: video.status,
          startedAt: video.updated_at,
          estimatedSec: null,
          clips: null,
        }
        return { videoName: video.original_name, items: [step, ...ordered.slice(0, 2).map(toItem)] }
      }
    }
  }
  return { videoName: null, items: ordered.slice(0, 3).map(toItem) }
}
