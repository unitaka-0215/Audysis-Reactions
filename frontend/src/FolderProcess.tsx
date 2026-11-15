import { useState } from 'react'
import JobProgress from './JobProgress'
import type { Job } from './JobProgress'

function FolderProcess() {
  const [speakerDir, setSpeakerDir] = useState('')
  const [listenerDir, setListenerDir] = useState('')
  const [job, setJob] = useState<Job | null>(null)
  const [starting, setStarting] = useState(false)
  const [message, setMessage] = useState('')

  const running = job?.status === 'processing'

  async function startProcess() {
    setStarting(true)
    setMessage('')
    try {
      const response = await fetch('/api/process-folders', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          speaker_dir: speakerDir,
          listener_dir: listenerDir,
        }),
      })
      const body = await response.json()
      if (!response.ok) {
        setMessage(body.detail ?? '処理を開始できませんでした')
        return
      }
      setJob({ job_id: body.job_id, status: 'processing', videos: body.videos })
    } catch {
      setMessage('処理を開始できませんでした')
    } finally {
      setStarting(false)
    }
  }

  return (
    <section id="folders">
      <h2>一気に前処理(フォルダ内の動画すべて)</h2>
      <div className="folder-inputs">
        <label>
          話し手のフォルダ
          <input
            type="text"
            value={speakerDir}
            placeholder="C:\videos\speaker"
            onChange={(event) => setSpeakerDir(event.target.value)}
          />
        </label>
        <label>
          聞き手のフォルダ
          <input
            type="text"
            value={listenerDir}
            placeholder="C:\videos\listener"
            onChange={(event) => setListenerDir(event.target.value)}
          />
        </label>
      </div>
      <button
        type="button"
        className="start-button"
        disabled={(!speakerDir.trim() && !listenerDir.trim()) || starting || running}
        onClick={startProcess}
      >
        {running ? '処理中…' : '一気に前処理'}
      </button>
      {message && <p className="status error">{message}</p>}

      {job && <JobProgress key={job.job_id} job={job} setJob={setJob} />}
    </section>
  )
}

export default FolderProcess