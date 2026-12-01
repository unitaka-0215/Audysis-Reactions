import { useState } from 'react'
import SessionProgress from './SessionProgress'
import type { StartResult } from './SessionProgress'

function FolderProcess() {
  const [speakerDir, setSpeakerDir] = useState('')
  const [listenerDir, setListenerDir] = useState('')
  const [start, setStart] = useState<StartResult | null>(null)
  const [startCount, setStartCount] = useState(0)
  const [running, setRunning] = useState(false)
  const [starting, setStarting] = useState(false)
  const [message, setMessage] = useState('')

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
      setStart(body)
      setStartCount((count) => count + 1)
    } catch {
      setMessage('処理を開始できませんでした')
    } finally {
      setStarting(false)
    }
  }

  return (
    <section id="folders">
      <h2>一気に前処理</h2>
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
        {starting ? '登録中…' : running ? '処理中…' : '一気に前処理'}
      </button>
      {message && <p className="status error">{message}</p>}

      {start && <SessionProgress key={startCount} start={start} onRunningChange={setRunning} />}
    </section>
  )
}

export default FolderProcess