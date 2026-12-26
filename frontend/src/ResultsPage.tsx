import { useEffect, useState } from 'react'
import { fetchJson } from './api'
import CheckTable from './CheckTable'
import { ReviewSummary } from './ReviewSummary'
import QualityNotes from './QualityNotes'
import { LoadStatus, SessionGroup, SessionTitle } from './SessionParts'
import { TimeStatistics } from './TimeSummary'
import ParticipantPicker, { PARTICIPANT_LIST_ID, participantLabel } from './ParticipantPicker'
import { ROLE_LABELS } from './sessionState'
import type { Participant, SessionState } from './sessionState'
import { useSessions } from './useSessions'

const POLL_MS = 2000

type ResultProps = {
  session: SessionState
  participants: Participant[]
  onParticipantsChanged: () => void
}

function SessionResult({ session, participants, onParticipantsChanged }: ResultProps) {
  return (
    <div className="session">
      <SessionTitle session={session} />
      {!session.ai_enabled && <p className="note">動作観察・発話との対応付けはOFFです。設定を変更して再投入すると追加実行できます。</p>}
      {session.halt_reason && <p className="status error">{session.halt_reason}</p>}
      <ul className="video-names">
        {session.videos.map((video) => (
          <li key={video.role}>
            {ROLE_LABELS[video.role]}: <span className="file-name">{video.original_name}</span>
            <QualityNotes session={session} video={video} />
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
    <div className="dataset-export">
      <h3>AI学習用データセット</h3>
      <button type="button" disabled={busy || !count} onClick={create}>
        {busy ? '作成中…' : `学習用ZIPを作成（${count}件）`}
      </button>
      {error && <p role="alert" className="status error">{error}</p>}
      {result && <p role="status" style={{ overflowWrap: 'anywhere' }}>{result}</p>}
    </div>
  )
}

//処理全体の確認画面
function ResultsPage() {
  const { sessions, workerAlive, message, setMessage } = useSessions({ pollMs: POLL_MS })
  const [participants, setParticipants] = useState<Participant[]>([])

  //参加者の一覧情報を読み込む
  async function loadParticipants() {
    try {
      const body = await fetchJson<{ participants: Participant[] }>('/api/participants')
      setParticipants(body.participants)
    } catch {
      setMessage('参加者一覧を取得できませんでした')
    }
  }

  useEffect(() => {
    loadParticipants()
  }, [])

  const halted = sessions.filter((session) => session.halt_reason)
  const finished = sessions.filter((session) => !session.halt_reason && session.phase >= 2)
  const renderSession = (session: SessionState) => (
    <SessionResult key={session.id} session={session} participants={participants} onParticipantsChanged={loadParticipants} />
  )

  return (
    <section id="results">
      <h2>処理結果全体の確認</h2>
      <div className="session-progress">
        <LoadStatus message={message} workerAlive={workerAlive} />
        <TimeStatistics sessions={[...halted, ...finished]} />
        <DatasetExport sessions={sessions} />
        <SessionGroup title="問題があり停止したセッション" sessions={halted} render={renderSession} />
        <SessionGroup title="GPU処理まで終えたセッション" sessions={finished} render={renderSession} />
        <ReviewSummary sessions={sessions} />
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
