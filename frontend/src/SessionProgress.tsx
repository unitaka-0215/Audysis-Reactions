import { useEffect, useState } from 'react'

type Role = 'speaker' | 'listener'

type StageRole = Role | 'common'

type Status = 'waiting' | 'ready' | 'processing' | 'done' | 'error'

type VideoState = {
  role: Role
  original_name: string
  status: Status
  step: string
  error: string | null
  warnings: string[]
  updated_at: string
}

type StageState = {
  stage_id: string
  role: StageRole
  label: string
  status: Status
  error: string | null
  device: 'cpu' | 'gpu' | 'manual'
  sort_order: number
  runnable: boolean
  started_at: string | null
  estimated_sec: number | null
  clips_done: number | null
  clips_total: number | null
}

type SessionState = {
  id: string
  name: string
  status: Status
  running: boolean
  videos: VideoState[]
  stages: StageState[]
}

export type StartResult = {
  session_ids: string[]
  errors: { names: string[]; error: string }[]
  unmatched: { role: Role; name: string }[]
}

type SessionProgressProps = {
  start: StartResult
  onRunningChange: (running: boolean) => void
}

const ROLE_LABELS: Record<StageRole, string> = {
  speaker: '話し手',
  listener: '聞き手',
  common: '共通',
}

const POLL_MS = 300

const STATUS_LABELS: Record<Status, string> = {
  waiting: '待機中',
  ready: '開始可能',
  processing: '処理中',
  done: '完了',
  error: '失敗',
}

type QueueItem = {
  session: SessionState
  stage: StageState
}

type DisplayItem = {
  key: string
  label: string
  status: Status
  startedAt: string | null
  estimatedSec: number | null
  clips: string | null
}

type Device = 'cpu' | 'gpu'

type QueueGroup = {
  videoName: string | null
  items: DisplayItem[]
}

type DisplayState = Record<Device, QueueGroup>

const DEVICES: Device[] = ['cpu', 'gpu']

const DEVICE_LABELS: Record<Device, string> = {
  cpu: 'CPU',
  gpu: 'GPU',
}

//工程の対象の動画名
function targetName({ session, stage }: QueueItem): string {
  const video = session.videos.find((video) => video.role === stage.role)
  return video ? video.original_name : session.videos.map((video) => video.original_name).join(' / ')
}

function toItem({ session, stage }: QueueItem): DisplayItem {
  return {
    key: session.id + '/' + stage.stage_id + '/' + stage.role,
    label: stage.label + '(' + ROLE_LABELS[stage.role] + ')',
    status: stage.status,
    startedAt: stage.started_at,
    estimatedSec: stage.estimated_sec,
    clips: stage.clips_total === null ? null : (stage.clips_done ?? 0) + ' / ' + stage.clips_total + ' クリップ',
  }
}

//秒を分秒で表す
function formatSeconds(seconds: number): string {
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

//処理する工程の順番
function deviceQueue(sessions: SessionState[], device: Device): QueueGroup {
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

function currentDisplay(sessions: SessionState[]): DisplayState {
  return { cpu: deviceQueue(sessions, 'cpu'), gpu: deviceQueue(sessions, 'gpu') }
}

//処理中と次の二つの工程
function StageQueue({ items, now }: { items: DisplayItem[]; now: number }) {
  return (
    <ol>
      {items.map((item) => (
        <li key={item.key} className={item.status === 'processing' ? 'current' : 'next'}>
          <span className={'dot ' + item.status} title={STATUS_LABELS[item.status]} aria-label={STATUS_LABELS[item.status]} />
          {item.label}
          {item.status === 'processing' && item.startedAt && (
            <span className="elapsed">
              {item.clips && item.clips + ' · '}
              {formatSeconds((now - Date.parse(item.startedAt)) / 1000)}
              {item.estimatedSec !== null && ' / 見込み ' + formatSeconds(item.estimatedSec)}
            </span>
          )}
        </li>
      ))}
    </ol>
  )
}

//セッションごとの処理状態
function SessionProgress({ start, onRunningChange }: SessionProgressProps) {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [running, setRunning] = useState(start.session_ids.length > 0)
  const [message, setMessage] = useState('')
  const [display, setDisplay] = useState<DisplayState | null>(null)
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    onRunningChange(running)
  }, [running, onRunningChange])

  useEffect(() => {
    if (!running) return

    const query = new URLSearchParams(start.session_ids.map((id) => ['ids', id]))

    async function load() {
      try {
        const response = await fetch(`/api/sessions?${query}`)
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const body: { sessions: SessionState[] } = await response.json()
        setSessions(body.sessions)
        setDisplay(currentDisplay(body.sessions))
        setNow(Date.now())
        setRunning(body.sessions.some((session) => session.running))
      } catch {
        setMessage('処理状態を取得できませんでした')
        setRunning(false)
      }
    }

    load()
    const timer = setInterval(load, POLL_MS)
    return () => clearInterval(timer)
  }, [running, start.session_ids])

  return (
    <div className="session-progress">
      {message && <p className="status error">{message}</p>}
      {running && display && (
        <div className="stage-queues">
          {DEVICES.map((device) => {
            const group = display[device]
            return (
              <div key={device} className="stage-queue">
                <h4>{DEVICE_LABELS[device]}</h4>
                {group.items.length === 0 ? (
                  <p className="note">待っている工程はありません</p>
                ) : (
                  <>
                    <p className="current-video">
                      {group.videoName ? '処理中の動画' : '次に処理する工程'}
                      {group.videoName && <span className="file-name">{group.videoName}</span>}                    </p>
                    <StageQueue items={group.items} now={now} />
                  </>
                )}
              </div>
            )
          })}
        </div>
      )}
      {start.errors.length > 0 && (
        <div className="status error">
          <p>登録できなかった動画</p>
          <ul>
            {start.errors.map((item) => (
              <li key={item.names.join('/')}>
                {item.names.join(', ')}: {item.error}
              </li>
            ))}
          </ul>
        </div>
      )}
      {start.unmatched.length > 0 && (
        <div className="status warning">
          <p>組になる動画が見つからず、処理しなかった動画</p>
          <ul>
            {start.unmatched.map((video) => (
              <li key={video.role + '/' + video.name}>
                {ROLE_LABELS[video.role]}: {video.name}
              </li>
            ))}
          </ul>
        </div>
      )}
      {sessions.map((session) => (
        <div key={session.id} className="session">
          <h3>
            {session.name}
            {session.running && <span className="detail">処理中</span>}
          </h3>
          <table>
            <thead>
              <tr>
                <th>区分</th>
                <th>動画</th>
                <th>状態</th>
              </tr>
            </thead>
            <tbody>
              {session.videos.map((video) => (
                <tr key={video.role}>
                  <td>{ROLE_LABELS[video.role]}</td>
                  <td className="file-name">{video.original_name}</td>
                  <td className={video.status === 'error' ? 'error' : ''}>
                    {video.step}
                    {video.error && <span className="detail">{video.error}</span>}
                    {video.warnings.map((warning) => (
                      <span key={warning} className="detail warning">⚠ {warning}</span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  )
}

export default SessionProgress
