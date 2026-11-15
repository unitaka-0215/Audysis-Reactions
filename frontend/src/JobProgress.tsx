import { useEffect, useState } from 'react'
import type { Dispatch, SetStateAction } from 'react'
import VideoResult from './VideoResult'
import type { VideoResultData } from './VideoResult'

type Role = 'speaker' | 'listener'

type VideoStatus = 'waiting' | 'processing' | 'done' | 'skipped' | 'error'

type VideoEntry = {
  role: Role
  name: string
  stem: string
  status: VideoStatus
  step: string
  error?: string
}

export type Job = {
  job_id: string
  status: string
  videos: VideoEntry[]
}

type JobProgressProps = {
  job: Job
  setJob: Dispatch<SetStateAction<Job | null>>
}

const ROLE_LABELS: Record<Role, string> = {
  speaker: '話し手',
  listener: '聞き手',
}


//各動画の処理状態と結果を表示する
function JobProgress({ job, setJob }: JobProgressProps) {
  const [message, setMessage] = useState('')
  const [result, setResult] = useState<VideoResultData | null>(null)

  const jobId = job.job_id
  const running = job.status === 'processing'

  useEffect(() => {
    if (!running) return

    const timer = setInterval(async () => {
      try {
        const response = await fetch(`/api/results/${jobId}`)
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        setJob(await response.json())
      } catch {
        setMessage('処理状態を取得できませんでした')
        setJob((current) => current && { ...current, status: 'error' })
      }
    }, 1000)

    return () => clearInterval(timer)
  }, [jobId, running, setJob])

  async function showResult(video: VideoEntry) {
    setMessage('')
    try {
      const response = await fetch(
        `/api/video-results/${video.role}/${encodeURIComponent(video.stem)}`,
      )
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      setResult(await response.json())
    } catch {
      setMessage('結果を取得できませんでした')
    }
  }

  const videos = job.videos
  const finishedCount = videos.filter(
    (video) => video.status !== 'waiting' && video.status !== 'processing',
  ).length

  return (
    <div className="job-progress">
      {message && <p className="status error">{message}</p>}
      <p className="status">
        {finishedCount} / {videos.length} 本が終了
      </p>
      <table>
        <thead>
          <tr>
            <th>区分</th>
            <th>動画</th>
            <th>状態</th>
            <th>結果</th>
          </tr>
        </thead>
        <tbody>
          {videos.map((video) => (
            <tr key={video.role + '/' + video.name}>
              <td>{ROLE_LABELS[video.role]}</td>
              <td className="file-name">{video.name}</td>
              <td className={video.status === 'error' ? 'error' : ''}>
                {video.step}
                {video.error && <span className="detail">{video.error}</span>}
              </td>
              <td>
                {(video.status === 'done' || video.status === 'skipped') && (
                  <button
                    type="button"
                    className="result-button"
                    onClick={() => showResult(video)}
                  >
                    結果を見る
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {result && <VideoResult result={result} />}
    </div>
  )
}

export default JobProgress