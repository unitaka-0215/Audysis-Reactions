import { useEffect, useState } from 'react'
import CheckTable from './CheckTable'
import PhaseBadge from './PhaseBadge'
import { ROLE_LABELS, WORKER_STOPPED_MESSAGE } from './sessionState'
import type { SessionState, SessionsResponse } from './sessionState'

const POLL_MS = 2000

function SessionResult({ session }: { session: SessionState }) {
  return (
    <div className="session">
      <h3>
        {session.name}
        <PhaseBadge session={session} />
      </h3>
      {session.halt_reason && <p className="status error">{session.halt_reason}</p>}
      <ul className="video-names">
        {session.videos.map((video) => (
          <li key={video.role}>
            {ROLE_LABELS[video.role]}: <span className="file-name">{video.original_name}</span>
            {video.warnings.map((warning) => (
              <span key={warning} className="detail warning">⚠ {warning}</span>
            ))}
          </li>
        ))}
      </ul>
      <CheckTable session={session} />
    </div>
  )
}

//処理全体の確認画面
function ResultsPage() {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [workerAlive, setWorkerAlive] = useState(true)
  const [message, setMessage] = useState('')

  useEffect(() => {
    async function load() {
      try {
        const response = await fetch('/api/sessions/all')
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const body: SessionsResponse = await response.json()
        setSessions(body.sessions)
        setWorkerAlive(body.worker_alive)
        setMessage('')
      } catch {
        setMessage('処理状態を取得できませんでした')
      }
    }

    load()
    const timer = setInterval(load, POLL_MS)
    return () => clearInterval(timer)
  }, [])

  const halted = sessions.filter((session) => session.halt_reason)
  const finished = sessions.filter((session) => !session.halt_reason && session.phase >= 2)

  return (
    <section id="results">
      <h2>処理結果全体の確認</h2>
      <div className="session-progress">
        {message && <p className="status error">{message}</p>}
        {!workerAlive && <p className="status warning">{WORKER_STOPPED_MESSAGE}</p>}

        <h3 className="group-title">問題があり停止したセッション({halted.length})</h3>
        {halted.length === 0 && <p className="note">ありません</p>}
        {halted.map((session) => <SessionResult key={session.id} session={session} />)}

        <h3 className="group-title">GPU処理まで終えたセッション({finished.length})</h3>
        {finished.length === 0 && <p className="note">ありません</p>}
        {finished.map((session) => <SessionResult key={session.id} session={session} />)}
      </div>
    </section>
  )
}

export default ResultsPage
