import { useEffect, useState } from 'react'
import PhaseBadge from './PhaseBadge'
import QualityNotes from './QualityNotes'
import StageQueue from './StageQueue'
import { ROLE_LABELS, WORKER_STOPPED_MESSAGE, deviceQueue } from './sessionState'
import type { QueueGroup, Role, SessionState, SessionsResponse } from './sessionState'

export type StartResult = {
  session_ids: string[]
  errors: { names: string[]; error: string }[]
  unmatched: { role: Role; name: string }[]
}

type SessionProgressProps = {
  start: StartResult
  onRunningChange: (running: boolean) => void
}

const POLL_MS = 300

//セッションごとの前処理状態
function SessionProgress({ start, onRunningChange }: SessionProgressProps) {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [running, setRunning] = useState(start.session_ids.length > 0)
  const [message, setMessage] = useState('')
  const [queue, setQueue] = useState<QueueGroup | null>(null)
  const [workerAlive, setWorkerAlive] = useState(true)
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
        const body: SessionsResponse = await response.json()
        setSessions(body.sessions)
        setQueue(deviceQueue(body.sessions, 'cpu'))
        setWorkerAlive(body.worker_alive)
        setNow(Date.now())
        setRunning(body.sessions.some((session) => session.cpu_running))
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
      {running && !workerAlive && <p className="status warning">{WORKER_STOPPED_MESSAGE}</p>}
      {running && queue && <StageQueue device="cpu" group={queue} now={now} />}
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
            <PhaseBadge session={session} />
            {session.cpu_running && <span className="detail">処理中</span>}
          </h3>
          {session.halt_reason && <p className="status error">{session.halt_reason}</p>}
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
                    <QualityNotes session={session} role={video.role} />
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
