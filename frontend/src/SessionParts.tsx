import type { ReactNode } from 'react'
import PhaseBadge from './PhaseBadge'
import { WORKER_STOPPED_MESSAGE } from './sessionState'
import type { SessionState } from './sessionState'

//取得失敗・停止時の表示
export function LoadStatus({ message, workerAlive }: { message: string; workerAlive: boolean }) {
  return (
    <>
      {message && <p className="status error">{message}</p>}
      {!workerAlive && <p className="status warning">{WORKER_STOPPED_MESSAGE}</p>}
    </>
  )
}

//セッションの見出し
export function SessionTitle({ session, detail }: { session: SessionState; detail?: string | false }) {
  return (
    <h3>
      {session.name}
      <PhaseBadge session={session} />
      {detail && <span className="detail">{detail}</span>}
    </h3>
  )
}

type SessionGroupProps = {
  title: string
  sessions: SessionState[]
  render: (session: SessionState) => ReactNode
}

//件数付きセッションの一覧
export function SessionGroup({ title, sessions, render }: SessionGroupProps) {
  return (
    <>
      <h3 className="group-title">{title}({sessions.length})</h3>
      {sessions.length === 0 && <p className="note">ありません</p>}
      {sessions.map(render)}
    </>
  )
}
