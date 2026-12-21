import { ReviewExclusions } from './ReviewSummary'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ROLE_LABELS, type Role, type VideoTiming } from './sessionState'
import { mergeSpeechSegments, speechAt, syncVideos, type PlaybackState, type Segment } from './reviewPlayback'

type ReviewSession = { id: string, name: string, roles: Role[] }

function formatTime(seconds: number) {
  const tenths = Math.floor(seconds * 10)
  const minutes = Math.floor(tenths / 600)
  return `${minutes}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}.${tenths % 10}`
}

function ReviewTranscript({ sessionId, time }: { sessionId: string, time: number }) {
  const [segments, setSegments] = useState<Segment[]>([])
  const [message, setMessage] = useState('書き起こしを読み込み中…')

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch(`/api/review/sessions/${sessionId}/transcript`, { signal: controller.signal })
        if (!response.ok) throw new Error()
        const body: { segments: Segment[] | null } = await response.json()
        if (controller.signal.aborted) return
        setSegments(mergeSpeechSegments(body.segments ?? []))
        setMessage(body.segments === null ? '書き起こしがありません' : '')
      } catch {
        if (!controller.signal.aborted) setMessage('書き起こしを取得できませんでした')
      }
    }
    load()
    return () => controller.abort()
  }, [sessionId])

  const text = speechAt(segments, time)
  return (
    <div className="review-transcript">
      <strong>話し手の発話</strong>
      <p className={text ? undefined : 'note'}>{message || text || '発話なし'}</p>
    </div>
  )
}

function ReviewVideos({ session }: { session: ReviewSession }) {
  const speaker = useRef<HTMLVideoElement>(null)
  const listener = useRef<HTMLVideoElement>(null)
  const playback = useRef<ReturnType<typeof syncVideos> | null>(null)
  const [failed, setFailed] = useState<Role[]>([])
  const [extremes, setExtremes] = useState<VideoTiming['playback_extremes']>()
  const [driftError, setDriftError] = useState(false)
  const [state, setState] = useState<PlaybackState>({ time: 0, duration: 0, playing: false, error: false })
  const roles = ['speaker', 'listener'] as const
  const paired = roles.every(role => session.roles.includes(role) && !failed.includes(role))
  function updateSingleTime(video: HTMLVideoElement) {
    const time = video.currentTime
    setState(previous => ({ ...previous, time }))
  }

  useLayoutEffect(() => {
    if (!paired || !speaker.current || !listener.current) return
    let pending = Promise.resolve()
    const controller = syncVideos(speaker.current, listener.current, setState, (speaker_ms, listener_ms) => {
      pending = pending.then(async () => {
        const response = await fetch(`/api/review/sessions/${session.id}/timing`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ speaker_ms, listener_ms, playback: true }),
          keepalive: true,
        })
        if (!response.ok) throw new Error()
        const timing: VideoTiming = await response.json()
        setExtremes(timing.playback_extremes)
      }).catch(() => setDriftError(true))
    })
    playback.current = controller
    return () => {
      controller.dispose()
      playback.current = null
    }
  }, [paired, session.id])

  return (
    <>
      <div className="review-videos">
        {roles.map(role => (
          <div key={role}>
            <h3>{ROLE_LABELS[role]}</h3>
            {!session.roles.includes(role) ? (
              <p className="note">処理済みの動画がありません</p>
            ) : failed.includes(role) ? (
              <p className="status error">動画を再生できませんでした</p>
            ) : (
              <video
                ref={role === 'speaker' ? speaker : listener}
                aria-label={ROLE_LABELS[role]}
                controls={!paired}
                playsInline
                preload={paired ? 'auto' : 'metadata'}
                src={`/api/review/sessions/${session.id}/${role}`}
                onTimeUpdate={paired ? undefined : event => updateSingleTime(event.currentTarget)}
                onSeeking={paired ? undefined : event => updateSingleTime(event.currentTarget)}
                onError={() => setFailed(previous => [...previous, role])}
              />
            )}
          </div>
        ))}
      </div>
      {paired && (
        <div className="review-controls">
          <button type="button" disabled={!state.duration} onClick={() => playback.current?.toggle()}>
            {state.playing ? '一時停止' : '同時再生'}
          </button>
          <input
            type="range"
            aria-label="2本の再生位置"
            aria-valuetext={formatTime(state.time)}
            min={0}
            max={state.duration}
            step="any"
            disabled={!state.duration}
            value={state.time}
            onChange={event => playback.current?.seek(event.target.valueAsNumber)}
          />
          <span>{formatTime(state.time)} / {formatTime(state.duration)}</span>
        </div>
      )}
      {paired && state.error && <p className="status error">同時再生に失敗しました。もう一度再生してください。</p>}
      {driftError && <p role="alert" className="status error">再生補正前のずれを保存できませんでした。</p>}
      <ReviewTranscript sessionId={session.id} time={state.time} />
      <ReviewExclusions sessionId={session.id} time={state.time} extremes={extremes} seek={seconds => {
        if (playback.current) playback.current.seek(seconds)
        else {
          const video = speaker.current ?? listener.current
          if (video) video.currentTime = seconds
        }
      }} />
    </>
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
      {selected && <ReviewVideos key={selected.id} session={selected} />}
    </section>
  )
}
