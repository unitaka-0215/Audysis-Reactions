import { useEffect, useState } from 'react'
import type { Dispatch, SetStateAction } from 'react'

type Role = 'speaker' | 'listener'

type VideoStatus = 'waiting' | 'processing' | 'done' | 'skipped' | 'error'

type VideoEntry = {
  role: Role
  name: string
  stem: string
  status: VideoStatus
  step: string
  error?: string
  warnings?: string[]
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
                {video.warnings?.map((warning) => (
                  <span key={warning} className="detail warning">⚠ {warning}</span>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default JobProgress