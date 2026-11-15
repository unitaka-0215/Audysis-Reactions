import { useState, useRef, useMemo, useEffect } from 'react'
import type { ChangeEvent } from 'react'
import './App.css'
import FolderProcess from './FolderProcess'
import JobProgress from './JobProgress'
import type { Job } from './JobProgress'

type UploadStatus = 'idle' | 'uploading' | 'done' | 'error'

type VideoInputProps = {
  label: string
  file: File | null
  onSelect: (file: File | null) => void
}

function VideoInput({ label, file, onSelect }: VideoInputProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const previewUrl = useMemo(
    () => (file ? URL.createObjectURL(file) : null),
    [file],
  )

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null
    if (selected && !selected.type.startsWith('video/')) {
      onSelect(null)
      event.target.value = ''
      return
    }
    onSelect(selected)
  }

  return (
    <div className="video-input">
      <h3>{label}</h3>
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        hidden
        onChange={handleChange}
      />
      <button
        type="button"
        className="select-button"
        onClick={() => inputRef.current?.click()}
      >
        {file ? '別の動画を選択' : '動画を選択'}
      </button>
      {file && <p className="file-name">{file.name}</p>}
      {previewUrl && (
        <video className="preview" src={previewUrl} controls />
      )}
    </div>
  )
}

function App() {
  const [speakerMove, setSpeakerMove] = useState<File | null>(null)
  const [listenerMove, setListenerMove] = useState<File | null>(null)
  const [status, setStatus] = useState<UploadStatus>('idle')
  const [job, setJob] = useState<Job | null>(null)

  const running = job?.status === 'processing'

  async function uploadVideos() {
    if (!speakerMove && !listenerMove) return

    //選択された動画を送る
    const formData = new FormData()
    if (speakerMove) formData.append('speaker', speakerMove)
    if (listenerMove) formData.append('listener', listenerMove)

    setStatus('uploading')
    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const body = await response.json()
      setJob({ job_id: body.job_id, status: 'processing', videos: body.videos })
      setStatus('done')
    } catch {
      setStatus('error')
    }
  }

  let buttonLabel = '個別に前処理'
  if (status === 'uploading') buttonLabel = 'アップロード中…'
  else if (running) buttonLabel = '処理中…'

  return (
    <>
      <section id="upload">
        <h2>個別に前処理(動画を1本ずつ選択)</h2>
        <div className="video-inputs">
          <VideoInput
            label="話し手の動画"
            file={speakerMove}
            onSelect={setSpeakerMove}
          />
          <VideoInput
            label="聞き手の動画"
            file={listenerMove}
            onSelect={setListenerMove}
          />
        </div>
        <button
          type="button"
          className="upload-button"
          disabled={(!speakerMove && !listenerMove) || status === 'uploading' || running}
          onClick={uploadVideos}
        >
          {buttonLabel}
        </button>
        {status === 'error' && (
          <p className="status error">アップロードに失敗しました</p>
        )}
        {job && <JobProgress key={job.job_id} job={job} setJob={setJob} />}
      </section>
      <FolderProcess />
    </>
  )
}

export default App
