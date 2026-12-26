import { useState } from 'react'
import { errorDetail } from './api'
import CheckTable from './CheckTable'
import QualityNotes from './QualityNotes'
import { LoadStatus, SessionGroup, SessionTitle } from './SessionParts'
import { CHECK_LABELS, CHECK_STEPS, ROLE_LABELS } from './sessionState'
import type { SessionState, VideoState } from './sessionState'
import { useSessions } from './useSessions'

const POLL_MS = 2000

type Action = 'continue' | 'requeue' | 'exclude' | 'include'

const ACTION_CONFIRMS: Record<Action, string> = {
  continue: '問題があるまま次の工程へ進めます。よろしいですか？',
  requeue: 'このセッションを再処理します。よろしいですか？',
  exclude: 'このセッションを除外します。よろしいですか？',
  include: '除外を取り消して保留に戻します。よろしいですか？',
}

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
  const step = CHECK_STEPS[session.phase]

  return (
    <div className="session">
      <SessionTitle session={session} detail={session.running && '処理待ち・処理中'} />
      {session.halt_reason && <p className="status error">処理を停止しました: {session.halt_reason}</p>}
      {!session.excluded && step && <p className="note">続行すると{CHECK_LABELS[step]}を通過扱いにして次へ進みます</p>}
      <ul className="video-names">
        {session.videos.map((video) => (
          <li key={video.role}>
            {ROLE_LABELS[video.role]}: <span className="file-name">{video.original_name}</span>
            <span className="detail">{videoInfo(video)}</span>
            <QualityNotes session={session} video={video} />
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
  const { sessions, workerAlive, message, setMessage, load } = useSessions({ pollMs: POLL_MS, keepMessage: true })
  const [busyId, setBusyId] = useState<string | null>(null)

  async function runAction(session: SessionState, action: Action) {
    if (!window.confirm(session.name + '\n' + ACTION_CONFIRMS[action])) return

    setBusyId(session.id)
    setMessage('')
    try {
      const response = await fetch('/api/sessions/' + session.id + '/' + action, { method: 'POST' })
      if (!response.ok) setMessage(await errorDetail(response, '操作できませんでした'))
      await load()
    } catch {
      setMessage('操作できませんでした')
    } finally {
      setBusyId(null)
    }
  }

  const held = sessions.filter((session) => session.halt_reason && !session.excluded)
  const excluded = sessions.filter((session) => session.excluded)
  const renderSession = (session: SessionState) => (
    <HoldSession key={session.id} session={session} busy={busyId === session.id} onAction={runAction} />
  )

  return (
    <section id="hold">
      <h2>保留セッション</h2>
      <div className="session-progress">
        <LoadStatus message={message} workerAlive={workerAlive} />
        <SessionGroup title="保留中のセッション" sessions={held} render={renderSession} />
        <SessionGroup title="除外したセッション" sessions={excluded} render={renderSession} />
      </div>
    </section>
  )
}

export default HoldPage
