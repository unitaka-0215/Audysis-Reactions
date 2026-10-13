import { useState, useRef, useMemo, useEffect } from 'react'
import type { ChangeEvent } from 'react'
import './App.css'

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

  async function uploadVideos() {
    if (!speakerMove || !listenerMove) return

    const formData = new FormData()
    formData.append('speaker', speakerMove)
    formData.append('listener', listenerMove)

    setStatus('uploading')
    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      setStatus('done')
    } catch {
      setStatus('error')
    }
  }

  return (
    <>
      <section id="upload">
        <h2>動画アップロード</h2>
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
          disabled={!speakerMove || !listenerMove || status === 'uploading'}
          onClick={uploadVideos}
        >
          {status === 'uploading' ? 'アップロード中…' : 'アップロード'}
        </button>
        {status === 'done' && <p className="status">アップロードしました</p>}
        {status === 'error' && (
          <p className="status error">アップロードに失敗しました</p>
        )}
      </section>
    </>
  )
}

export default App
