import { useState } from 'react'
import type { Participant, VideoState } from './sessionState'

export const PARTICIPANT_LIST_ID = 'participant-options'

//候補に出す表記
export function participantLabel(participant: Pick<Participant, 'id' | 'name'>): string {
  return participant.id + ' ' + participant.name
}

//入力から参加者を探す
function findParticipant(participants: Participant[], text: string): Participant | undefined {
  return participants.find((participant) => participantLabel(participant) === text || participant.id === text)
}

async function sendJson(url: string, method: string, body: object) {
  const response = await fetch(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result.detail ?? '保存できませんでした')
  return result
}

type Props = {
  sessionId: string
  video: VideoState
  participants: Participant[]
  onChanged: () => void
}

//動画に参加者を割り当てる
function ParticipantPicker({ sessionId, video, participants, onChanged }: Props) {
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState('')
  const [submission, setSubmission] = useState('')
  const [message, setMessage] = useState('')

  function startEdit() {
    setText(video.participant_id ? participantLabel({ id: video.participant_id, name: video.participant_name ?? '' }) : '')
    setSubmission(video.submission_no?.toString() ?? '')
    setMessage('')
    setEditing(true)
  }

  //既存の参加者なら次の送信回数を入れる
  function changeText(value: string) {
    setText(value)
    const participant = findParticipant(participants, value)
    if (participant && participant.id !== video.participant_id) setSubmission(String(participant.video_count + 1))
  }

  async function save() {
    const name = text.trim()
    try {
      let participantId: string | null = null
      if (name) {
        const found = findParticipant(participants, name)
        if (found) {
          participantId = found.id
        } else {
          if (!window.confirm('「' + name + '」を新しい参加者として登録しますか？')) return
          participantId = (await sendJson('/api/participants', 'POST', { name })).id
        }
      }
      const submissionNo = submission.trim() ? Number(submission) : null
      await sendJson('/api/sessions/' + sessionId + '/videos/' + video.role + '/participant', 'PUT', {
        participant_id: participantId,
        submission_no: participantId ? submissionNo : null,
      })
      setEditing(false)
      onChanged()
    } catch (error) {
      setMessage(error instanceof Error ? error.message : '保存できませんでした')
    }
  }

  if (!editing) {
    return (
      <span className="participant">
        参加者:{' '}
        {video.participant_id ? (
          <>
            {video.participant_id} {video.participant_name}
            {video.submission_no !== null && ' (' + video.submission_no + '回目)'}
          </>
        ) : (
          <span className="note">未割り当て</span>
        )}{' '}
        <button type="button" onClick={startEdit}>{video.participant_id ? '変更' : '割り当て'}</button>
      </span>
    )
  }

  return (
    <span className="participant">
      <input
        list={PARTICIPANT_LIST_ID}
        value={text}
        placeholder="IDか名前（新しい名前なら新規登録）"
        onChange={(event) => changeText(event.target.value)}
      />
      <input
        type="number"
        min={1}
        value={submission}
        placeholder="送信回数"
        onChange={(event) => setSubmission(event.target.value)}
      />
      <button type="button" onClick={save}>保存</button>
      <button type="button" onClick={() => setEditing(false)}>取消</button>
      {message && <span className="status error">{message}</span>}
    </span>
  )
}

export default ParticipantPicker
