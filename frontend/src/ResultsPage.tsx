import { useEffect, useState } from 'react'
import CheckTable from './CheckTable'
import { ReviewSummary } from './ReviewSummary'
import PhaseBadge from './PhaseBadge'
import QualityNotes from './QualityNotes'
import { TimeStatistics } from './TimeSummary'
import ParticipantPicker, { PARTICIPANT_LIST_ID, participantLabel } from './ParticipantPicker'
import { ROLE_LABELS, WORKER_STOPPED_MESSAGE } from './sessionState'
import type { Participant, SessionState, SessionsResponse } from './sessionState'

const POLL_MS = 2000

type ResultProps = {
  session: SessionState
  participants: Participant[]
  onParticipantsChanged: () => void
}

function SessionResult({ session, participants, onParticipantsChanged }: ResultProps) {
  return (
    <div className="session">
      <h3>
        {session.name}
        <PhaseBadge session={session} />
      </h3>
      {!session.ai_enabled && <p className="note">動作観察・発話との対応付けはOFFです。設定を変更して再投入すると追加実行できます。</p>}
      {session.halt_reason && <p className="status error">{session.halt_reason}</p>}
      <ul className="video-names">
        {session.videos.map((video) => (
          <li key={video.role}>
            {ROLE_LABELS[video.role]}: <span className="file-name">{video.original_name}</span>
            {video.warnings.map((warning) => (
              <span key={warning} className="detail warning">⚠ {warning}</span>
            ))}
            <QualityNotes session={session} role={video.role} />
            <ParticipantPicker
              sessionId={session.id}
              video={video}
              participants={participants}
              onChanged={onParticipantsChanged}
            />
          </li>
        ))}
      </ul>
      <CheckTable session={session} />
    </div>
  )
}

function DatasetExport({ sessions }: { sessions: SessionState[] }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState('')
  const count = sessions.filter(s => s.phase === 3 && !s.running && !s.excluded &&
    !s.halt_reason && s.status !== 'error' && s.videos.length === 2).length

  async function create() {
    setBusy(true)
    setError('')
    setResult('')
    try {
      const response = await fetch('/api/datasets', { method: 'POST' })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`)
      setResult(`${body.sessions}セッション・背景除去済み動画${body.backgrounds}本を保存しました。保存先　${body.path}`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '作成に失敗しました')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="review-summary">
      <h3>AI学習用データセット</h3>
      <p>全体確認済みの話し手・聞き手のペア（{count}件）を1つのZIPに保存します。</p>
      <p>話し手の30fps動画と、書き起こしをつないだ本文・時刻付きCSVも含みます。</p>
      <p className="note">除外区間の発話も本文と発話関連CSVに残ります。学習にはCSVの excluded が 0 の行を使ってください。除外区間は話し手の映像を黒くし、音声を無音にします。重なる聞き手のクリップ・解析フレームは省きます。</p>
      <button type="button" disabled={busy || !count} onClick={create}>
        {busy ? '作成中…' : '学習用ZIPを作成'}
      </button>
      {error && <p role="alert" className="status error">{error}</p>}
      {result && <p role="status" style={{ overflowWrap: 'anywhere' }}>{result}</p>}
    </div>
  )
}

//処理全体の確認画面
function ResultsPage() {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [workerAlive, setWorkerAlive] = useState(true)
  const [message, setMessage] = useState('')
  const [participants, setParticipants] = useState<Participant[]>([])

  //参加者の一覧情報を読み込む
  async function loadParticipants() {
    try {
      const response = await fetch('/api/participants')
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const body: { participants: Participant[] } = await response.json()
      setParticipants(body.participants)
    } catch {
      setMessage('参加者一覧を取得できませんでした')
    }
  }

  useEffect(() => {
    loadParticipants()
  }, [])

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
        <ReviewSummary sessions={sessions} />
        <DatasetExport sessions={sessions} />

        <h3 className="group-title">問題があり停止したセッション({halted.length})</h3>
        {halted.length === 0 && <p className="note">ありません</p>}
        {halted.map((session) => (
          <SessionResult key={session.id} session={session} participants={participants} onParticipantsChanged={loadParticipants} />
        ))}

        <h3 className="group-title">GPU処理まで終えたセッション({finished.length})</h3>
        {finished.length === 0 && <p className="note">ありません</p>}
        {finished.map((session) => (
          <SessionResult key={session.id} session={session} participants={participants} onParticipantsChanged={loadParticipants} />
        ))}

        <TimeStatistics sessions={[...halted, ...finished]} />
      </div>
      <datalist id={PARTICIPANT_LIST_ID}>
        {participants.map((participant) => (
          <option key={participant.id} value={participantLabel(participant)} />
        ))}
      </datalist>
    </section>
  )
}

export default ResultsPage
