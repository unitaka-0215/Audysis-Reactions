import { useState, useRef, useMemo, useEffect } from 'react'
import type { ChangeEvent } from 'react'
import './App.css'
import { fetchJson } from './api'
import FolderProcess from './FolderProcess'
import GpuPage from './GpuPage'
import HoldPage from './HoldPage'
import ResetData from './ResetData'
import ResultsPage from './ResultsPage'
import ReviewPage from './ReviewPage'
import SessionProgress from './SessionProgress'
import type { StartResult } from './SessionProgress'

type UploadStatus = 'idle' | 'uploading' | 'done' | 'error'

type Page = 'hold' | 'preprocess' | 'gpu' | 'results' | 'review'

const PAGES: { page: Page; hash: string; label: string }[] = [
  { page: 'hold', hash: '#/hold', label: '保留セッション' },
  { page: 'preprocess', hash: '#/', label: '前処理' },
  { page: 'gpu', hash: '#/gpu', label: 'GPU処理・結果の確認' },
  { page: 'results', hash: '#/results', label: '処理結果全体の確認' },
  { page: 'review', hash: '#/review', label: '動画確認' },
]

function pageFromHash(): Page {
  return PAGES.find((item) => item.hash === window.location.hash)?.page ?? 'preprocess'
}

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
  const [start, setStart] = useState<StartResult | null>(null)
  const [startCount, setStartCount] = useState(0)
  const [running, setRunning] = useState(false)
  const [page, setPage] = useState<Page>(pageFromHash)

  useEffect(() => {
    const onHashChange = () => setPage(pageFromHash())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  async function uploadVideos() {
    if (!speakerMove || !listenerMove) return

    //選択された動画を送る
    const formData = new FormData()
    formData.append('speaker', speakerMove)
    formData.append('listener', listenerMove)

    setStatus('uploading')
    try {
      setStart(await fetchJson<StartResult>('/api/upload', { method: 'POST', body: formData }))
      setStartCount((count) => count + 1)
      setStatus('done')
    } catch {
      setStatus('error')
    }
  }

  let buttonLabel = '個別に前処理'
  if (status === 'uploading') buttonLabel = 'アップロード・登録中…'
  else if (running) buttonLabel = '処理中…'

  return (
    <>
      <nav className="page-nav">
        {PAGES.map((item) => (
          <a key={item.page} href={item.hash} className={page === item.page ? 'active' : ''}>{item.label}</a>
        ))}
      </nav>
      <div hidden={page !== 'preprocess'}>
      <section id="upload">
        <h2>個別に前処理</h2>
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
          disabled={!speakerMove || !listenerMove || status === 'uploading' || running}
          onClick={uploadVideos}
        >
          {buttonLabel}
        </button>
        {(!speakerMove || !listenerMove) && (
          <p className="note">話し手と聞き手の動画を両方選んでください</p>
        )}
        {status === 'error' && (
          <p className="status error">アップロードに失敗しました</p>
        )}
        {start && <SessionProgress key={startCount} start={start} onRunningChange={setRunning} />}
      </section>
      <FolderProcess />
      <ResetData />
      </div>
      {page === 'hold' && <HoldPage />}
      {page === 'gpu' && <GpuPage />}
      {page === 'results' && <ResultsPage />}
      {page === 'review' && <ReviewPage />}
    </>
  )
}

export default App
