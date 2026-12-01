export type Role = 'speaker' | 'listener'

export type StageRole = Role | 'common'

export type Status = 'waiting' | 'ready' | 'processing' | 'done' | 'error'

export type Device = 'cpu' | 'gpu'

export type VideoState = {
  role: Role
  original_name: string
  status: Status
  step: string
  error: string | null
  warnings: string[]
  updated_at: string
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
  estimated_sec: number | null
  clips_done: number | null
  clips_total: number | null
}

export type SessionState = {
  id: string
  name: string
  status: Status
  running: boolean
  cpu_running: boolean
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

function toItem({ session, stage }: QueueItem): DisplayItem {
  return {
    key: session.id + '/' + stage.stage_id + '/' + stage.role,
    label: stage.label + '(' + ROLE_LABELS[stage.role] + ')',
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
      .filter((stage) => stage.runnable && stage.status !== 'done' && stage.status !== 'error')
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
