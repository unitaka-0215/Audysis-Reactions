import { useEffect, useRef, useState } from 'react'
import PhaseBadge from './PhaseBadge'
import StageQueue from './StageQueue'
import { ROLE_LABELS, STATUS_LABELS, WORKER_STOPPED_MESSAGE, clipsText, deviceQueue, formatSeconds } from './sessionState'
import type { SessionState, SessionsResponse, StageState } from './sessionState'

const POLL_MS = 3000

//現在工程と結果の確認
function isGpuPageStage(stage: StageState): boolean {
  return stage.device === 'gpu' || stage.stage_id === 'review'
}

//工程の進捗
function progressText(stage: StageState, now: number): string {
  const parts = []
  const clips = clipsText(stage)
  if (clips) parts.push(clips)
  if (stage.status === 'processing' && stage.started_at) {
    parts.push(formatSeconds((now - Date.parse(stage.started_at)) / 1000))
  }
  if ((stage.status === 'done' || stage.status === 'error') && stage.actual_sec !== null) {
    parts.push(formatSeconds(stage.actual_sec))
  }
  return parts.join(' · ')
}

//GPUの処理と確認画面
function GpuPage() {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [workerAlive, setWorkerAlive] = useState(true)
  const [message, setMessage] = useState('')
  const [now, setNow] = useState(() => Date.now())
  const gpuSessionIds = useRef(new Set<string>())

  useEffect(() => {
    function moveWhenFinished(sessions: SessionState[]) {
      const watched = gpuSessionIds.current
      sessions
        .filter((session) => session.running && session.phase === 1 && !session.halt_reason)
        .forEach((session) => watched.add(session.id))
      const finished = sessions.some(
        (session) => watched.has(session.id) && !session.running && (session.phase >= 2 || session.halt_reason),
      )
      if (finished && !sessions.some((session) => session.running)) {
        watched.clear()
        window.location.hash = '#/results'
      }
    }

    async function load() {
      try {
        const response = await fetch('/api/sessions/all')
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const body: SessionsResponse = await response.json()
        setSessions(body.sessions)
        moveWhenFinished(body.sessions)
        setWorkerAlive(body.worker_alive)
        setNow(Date.now())
        setMessage('')
      } catch {
        setMessage('処理状態を取得できませんでした')
      }
    }

    load()
    const timer = setInterval(load, POLL_MS)
    return () => clearInterval(timer)
  }, [])

  return (
    <section id="gpu">
      <h2>GPU処理・結果の確認</h2>
      <div className="session-progress">
        {message && <p className="status error">{message}</p>}
        {!workerAlive && <p className="status warning">{WORKER_STOPPED_MESSAGE}</p>}
        <StageQueue device="gpu" group={deviceQueue(sessions, 'gpu')} now={now} />
        {sessions.length === 0 && <p className="note">登録されたセッションはありません</p>}
        {sessions.map((session) => (
          <div key={session.id} className="session">
            <h3>
              {session.name}
              <PhaseBadge session={session} />
              {session.running && <span className="detail">処理待ち・処理中</span>}
            </h3>
            {session.halt_reason && <p className="status error">{session.halt_reason}</p>}
            <table>
              <thead>
                <tr>
                  <th>工程</th>
                  <th>区分</th>
                  <th>状態</th>
                  <th>進捗</th>
                </tr>
              </thead>
              <tbody>
                {session.stages.filter(isGpuPageStage).map((stage) => (
                  <tr key={stage.stage_id + '/' + stage.role}>
                    <td>
                      {stage.label}
                      {stage.device === 'gpu' && !stage.runnable && stage.status !== 'skipped' && <span className="detail">未実装</span>}
                    </td>
                    <td>{ROLE_LABELS[stage.role]}</td>
                    <td className={stage.status === 'error' ? 'error' : ''}>
                      {stage.stage_id === 'review' && stage.status !== 'skipped' && !stage.runnable
                        ? '未実装'
                        : STATUS_LABELS[stage.status]}
                      {stage.error && <span className="detail">{stage.error}</span>}
                    </td>
                    <td className="progress">{progressText(stage, now)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </section>
  )
}

export default GpuPage
