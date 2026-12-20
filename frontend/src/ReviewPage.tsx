import { useEffect, useState } from 'react'
import { ROLE_LABELS, type Role } from './sessionState'

type ReviewSession = { id: string, name: string, roles: Role[] }

function ReviewVideo({ session, role }: { session: ReviewSession, role: Role }) {
  const [failed, setFailed] = useState(false)
  return (
    <div>
      <h3>{ROLE_LABELS[role]}</h3>
      {!session.roles.includes(role) ? (
        <p className="note">処理済みの動画がありません</p>
      ) : failed ? (
        <p className="status error">動画を再生できませんでした</p>
      ) : (
        <video
          aria-label={ROLE_LABELS[role]}
          controls
          playsInline
          preload="metadata"
          src={`/api/review/sessions/${session.id}/${role}`}
          onError={() => setFailed(true)}
        />
      )}
    </div>
  )
}

export default function ReviewPage() {
  const [sessions, setSessions] = useState<ReviewSession[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [message, setMessage] = useState('読み込み中…')

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch('/api/review/sessions', { signal: controller.signal })
        if (!response.ok) throw new Error()
        const body: { sessions: ReviewSession[] } = await response.json()
        setSessions(body.sessions)
        setMessage(body.sessions.length ? '' : '確認できる動画はまだありません')
      } catch {
        if (!controller.signal.aborted) setMessage('セッション一覧を取得できませんでした')
      }
    }
    load()
    return () => controller.abort()
  }, [])

  const selected = sessions.find(session => session.id === selectedId)
  return (
    <section id="review">
      <h2>処理済み動画の確認（30 Hz）</h2>
      {message ? <p className="note">{message}</p> : (
        <select aria-label="確認するセッション" value={selectedId} onChange={event => setSelectedId(event.target.value)}>
          <option value="">セッションを選択してください</option>
          {sessions.map(session => (
            <option key={session.id} value={session.id}>{session.name}</option>
          ))}
        </select>
      )}
      {selected && (
        <div className="review-videos" key={selected.id}>
          <ReviewVideo session={selected} role="speaker" />
          <ReviewVideo session={selected} role="listener" />
        </div>
      )}
    </section>
  )
}
