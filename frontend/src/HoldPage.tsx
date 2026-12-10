import { useCallback, useEffect, useState } from 'react'
import CheckTable from './CheckTable'
import PhaseBadge from './PhaseBadge'
import QualityNotes from './QualityNotes'
import { CHECK_LABELS, ROLE_LABELS, WORKER_STOPPED_MESSAGE } from './sessionState'
import type { CheckStep, SessionState, SessionsResponse, VideoState } from './sessionState'

const POLL_MS = 2000

type Action = 'continue' | 'requeue' | 'exclude' | 'include'

const ACTION_CONFIRMS: Record<Action, string> = {
  continue: '問題があるまま次の工程へ進めます。よろしいですか？',
  requeue: 'このセッションを再処理します。よろしいですか？',
  exclude: 'このセッションを除外します。よろしいですか？',
  include: '除外を取り消して保留に戻します。よろしいですか？',
}

const PHASE_STEPS: CheckStep[] = ['cpu', 'gpu', 'overall']

//動画情報
function videoInfo(video: VideoState): string {
  const parts = []
  if (video.width && video.height) parts.push(video.width + '×' + video.height)
  if (video.fps) parts.push(video.fps.toFixed(2) + 'fps')
  if (video.duration_sec) parts.push(video.duration_sec.toFixed(1) + '秒')
  return parts.join(' / ')
}

type HoldSessionProps = {
  session: SessionState
  busy: boolean
  onAction: (session: SessionState, action: Action) => void
}

function HoldSession({ session, busy, onAction }: HoldSessionProps) {
  const disabled = busy || session.running
  const step = PHASE_STEPS[session.phase]

  return (
    <div className="session">
      <h3>
        {session.name}
        <PhaseBadge session={session} />
        {session.running && <span className="detail">処理待ち・処理中</span>}
      </h3>
      {session.halt_reason && <p className="status error">処理を停止しました: {session.halt_reason}</p>}
      {!session.excluded && step && <p className="note">続行すると{CHECK_LABELS[step]}を通過扱いにして次へ進みます</p>}
      <ul className="video-names">
        {session.videos.map((video) => (
          <li key={video.role}>
            {ROLE_LABELS[video.role]}: <span className="file-name">{video.original_name}</span>
            <span className="detail">{videoInfo(video)}</span>
            {video.warnings.map((warning) => (
              <span key={warning} className="detail warning">⚠ {warning}</span>
            ))}
            <QualityNotes session={session} role={video.role} />
          </li>
        ))}
      </ul>
      <CheckTable session={session} />
      <div className="hold-actions">
        {session.excluded ? (
          <button type="button" disabled={disabled} onClick={() => onAction(session, 'include')}>除外を取り消す</button>
        ) : (
          <>
            <button type="button" disabled={disabled} onClick={() => onAction(session, 'continue')}>そのまま続行</button>
            <button type="button" disabled={disabled} onClick={() => onAction(session, 'requeue')}>再処理</button>
            <button type="button" className="danger" disabled={disabled} onClick={() => onAction(session, 'exclude')}>除外</button>
          </>
        )}
      </div>
    </div>
  )
}

//保留セッションの確認・操作
function HoldPage() {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [workerAlive, setWorkerAlive] = useState(true)
  const [message, setMessage] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      const response = await fetch('/api/sessions/all')
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const body: SessionsResponse = await response.json()
      setSessions(body.sessions)
      setWorkerAlive(body.worker_alive)
    } catch {
      setMessage('処理状態を取得できませんでした')
    }
  }, [])

  useEffect(() => {
    load()
    const timer = setInterval(load, POLL_MS)
    return () => clearInterval(timer)
  }, [load])

  async function runAction(session: SessionState, action: Action) {
    if (!window.confirm(session.name + '\n' + ACTION_CONFIRMS[action])) return

    setBusyId(session.id)
    setMessage('')
    try {
      const response = await fetch('/api/sessions/' + session.id + '/' + action, { method: 'POST' })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        setMessage(body.detail ?? '操作できませんでした')
      }
      await load()
    } catch {
      setMessage('操作できませんでした')
    } finally {
      setBusyId(null)
    }
  }

  const held = sessions.filter((session) => session.halt_reason && !session.excluded)
  const excluded = sessions.filter((session) => session.excluded)

  return (
    <section id="hold">
      <h2>保留セッション</h2>
      <div className="session-progress">
        {message && <p className="status error">{message}</p>}
        {!workerAlive && <p className="status warning">{WORKER_STOPPED_MESSAGE}</p>}

        <h3 className="group-title">保留中のセッション({held.length})</h3>
        {held.length === 0 && <p className="note">ありません</p>}
        {held.map((session) => (
          <HoldSession key={session.id} session={session} busy={busyId === session.id} onAction={runAction} />
        ))}

        <h3 className="group-title">除外したセッション({excluded.length})</h3>
        {excluded.length === 0 && <p className="note">ありません</p>}
        {excluded.map((session) => (
          <HoldSession key={session.id} session={session} busy={busyId === session.id} onAction={runAction} />
        ))}
      </div>
    </section>
  )
}

export default HoldPage
