import { useEffect, useState } from 'react'
import { exclusionTotalMs, reviewWarnings, type ReviewInterval, type SessionState, type VideoTiming } from './sessionState'

function timestamp(ms: number) {
  const seconds = (ms % 60000 / 1000).toFixed(3).padStart(6, '0')
  return Math.floor(ms / 60000) + ':' + seconds
}

type Summary = { warnings: string[], intervals: ReviewInterval[], timing: VideoTiming }

type ReviewProps = {
  sessionId: string, time: number, seek: (seconds: number) => void, extremes?: VideoTiming['playback_extremes']
}

export function ReviewSummary({ sessions }: { sessions: SessionState[] }) {
  if (!sessions.length) return null
  const rows = sessions.map(session => ({
    session,
    warnings: reviewWarnings(session),
    count: session.review_exclusions.length,
    durationMs: exclusionTotalMs(session.review_exclusions),
  }))
  return (
    <div className="review-summary">
      <table>
        <caption>自動確認の警告と除外区間</caption>
        <thead>
          <tr><th>セッション</th><th>警告・問題</th><th>登録区間数</th><th>除外時間（重複除外）</th></tr>
        </thead>
        <tbody>
          {rows.map(({ session, warnings, count, durationMs }) => (
            <tr key={session.id}>
              <th scope="row">{session.name}{session.excluded && '（全体除外）'}</th>
              <td>
                {warnings.length > 0 && (
                  <details>
                    <summary>{warnings.length}件</summary>
                    <ul>{warnings.map((warning, i) => <li key={i}>{warning}</li>)}</ul>
                  </details>
                )}
                {!warnings.length && session.checks.overall && 'なし'}
                {!session.checks.overall && <small>自動確認未完了</small>}
              </td>
              <td>{count}区間</td>
              <td>{timestamp(durationMs)}</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">合計</th>
            <td>{rows.reduce((sum, row) => sum + row.warnings.length, 0)}件</td>
            <td>{rows.reduce((sum, row) => sum + row.count, 0)}区間</td>
            <td>{timestamp(rows.reduce((sum, row) => sum + row.durationMs, 0))}</td>
          </tr>
        </tfoot>
      </table>
    </div>
  )
}

function signed(ms: number) {
  return `${ms > 0 ? '+' : ''}${ms} ms`
}

function TimingEditor({ timing, url, current, seek }: {
  timing: VideoTiming, url: string, current: number, seek: (seconds: number) => void
}) {
  const [anchors, setAnchors] = useState(timing.anchors)
  const [speaker, setSpeaker] = useState<number | ''>('')
  const [listener, setListener] = useState<number | ''>('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const extremes = Object.values(timing.playback_extremes)

  async function save(speaker_ms: number, listener_ms: number, remove = false) {
    setSaving(true)
    setError('')
    try {
      const response = await fetch(url + '/timing', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ speaker_ms, listener_ms, remove }),
      })
      const body = await response.json()
      if (!response.ok) throw new Error(response.status === 400 ? body.detail : '対応点を保存できませんでした')
      setAnchors(body.anchors)
      if (!remove) {
        setSpeaker('')
        setListener('')
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '対応点を保存できませんでした')
    } finally {
      setSaving(false)
    }
  }

  return (
    <details>
      <summary>動画のずれ（対応点 {anchors.length}件・長さの差 {signed(timing.duration_delta_ms ?? 0)}）</summary>
      <p>同じ出来事が映る時刻をそれぞれ指定してください。差は聞き手の時刻から話し手の時刻を引いた値です。再生や学習データの時刻は変更しません。</p>
      <form className="review-controls" onSubmit={event => {
        event.preventDefault()
        if (speaker !== '' && listener !== '') save(speaker, listener)
      }}>
        <label>話し手（ms）<input required type="number" min="0" max={timing.duration_ms.speaker ?? undefined}
          value={speaker} onChange={e => setSpeaker(e.target.value === '' ? '' : e.target.valueAsNumber)} /></label>
        <button type="button" onClick={() => setSpeaker(current)}>現在位置を話し手に設定</button>
        <label>聞き手（ms）<input required type="number" min="0" max={timing.duration_ms.listener ?? undefined}
          value={listener} onChange={e => setListener(e.target.value === '' ? '' : e.target.valueAsNumber)} /></label>
        <button type="button" onClick={() => setListener(current)}>現在位置を聞き手に設定</button>
        <button disabled={saving} type="submit">対応点を保存</button>
      </form>
      {error && <p role="alert" className="status error">{error}</p>}
      <ul>{anchors.map(point => (
        <li key={point.speaker_ms}>
          <button type="button" onClick={() => seek(point.speaker_ms / 1000)}>話し手 {timestamp(point.speaker_ms)}</button>
          {' '}<button type="button" onClick={() => seek(point.listener_ms / 1000)}>聞き手 {timestamp(point.listener_ms)}</button>
          {' '}差 {signed(point.delta_ms)}{' '}
          <button type="button" disabled={saving} onClick={() => save(point.speaker_ms, point.listener_ms, true)}>削除</button>
        </li>
      ))}</ul>
      <p>同時再生の補正前に観測した最大のずれ（方向別）</p>
      {!extremes.length && <p className="note">補正記録なし</p>}
      {extremes.map(point => <p key={point.delta_ms}>
        話し手 {timestamp(point.speaker_ms)} ／ 聞き手 {timestamp(point.listener_ms)}　差 {signed(point.delta_ms)}
      </p>)}
    </details>
  )
}

export function ReviewExclusions({ sessionId, time, seek, extremes }: ReviewProps) {
  const url = `/api/review/sessions/${sessionId}`
  const [summary, setSummary] = useState<Summary | null>(null)
  const [start, setStart] = useState<number | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch(url + '/summary', { signal: controller.signal })
        if (!response.ok) throw new Error()
        const session: SessionState = await response.json()
        if (!controller.signal.aborted) {
          setSummary({ warnings: reviewWarnings(session), intervals: session.review_exclusions, timing: session.video_timing })
        }
      } catch {
        if (!controller.signal.aborted) setError('警告と除外区間を取得できませんでした')
      }
    }
    load()
    return () => controller.abort()
  }, [url])

  async function save(interval: ReviewInterval, remove = false) {
    if (!summary || saving) return
    setError('')
    setSaving(true)
    try {
      const response = await fetch(url + '/exclusions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...interval, remove }),
      })
      if (!response.ok) {
        if (response.status !== 400) throw new Error()
        setError((await response.json()).detail)
        return
      }
      const intervals: ReviewInterval[] = await response.json()
      setSummary({ ...summary, intervals })
      if (!remove) setStart(null)
    } catch {
      setError('除外区間を保存できませんでした')
    } finally {
      setSaving(false)
    }
  }

  if (!summary) return <p className={error ? 'status error' : 'note'}>{error || '警告と除外区間を読み込み中…'}</p>
  const { warnings, intervals } = summary
  const current = Math.round(time * 1000)
  return (
    <section className="review-summary">
      <h3>自動確認の警告と除外区間</h3>
      <ul>
        <li><strong>自動確認の警告（{warnings.length}件）</strong>
          {warnings.length === 0 && ' なし'}
          {warnings.length > 0 && <ul>{warnings.map((warning, i) => <li key={i}>{warning}</li>)}</ul>}
        </li>
        <li><strong>除外する区間（{intervals.length}件）</strong>
          {' '}合計 {timestamp(exclusionTotalMs(intervals))}（重複を除く）
          {intervals.length > 0 && <ul>
            {intervals.map(interval => {
              const range = timestamp(interval.start_ms) + ' 〜 ' + timestamp(interval.end_ms)
              return (
                <li key={range}>
                  <button type="button" onClick={() => seek(interval.start_ms / 1000)}>{range}</button>
                  {' '}<button type="button" aria-label={range + ' の除外を解除'} disabled={saving}
                    onClick={() => save(interval, true)}>解除</button>
                </li>
              )
            })}
          </ul>}
        </li>
      </ul>
      <div className="review-controls">
        {start === null ? (
          <button type="button" disabled={saving} onClick={() => setStart(current)}>現在位置を除外開始に設定</button>
        ) : (
          <>
            <span>開始 {timestamp(start)}</span>
            <button type="button" disabled={saving || current <= start}
              onClick={() => save({ start_ms: start, end_ms: current })}>現在位置までを除外</button>
            <button type="button" disabled={saving} onClick={() => setStart(null)}>キャンセル</button>
          </>
        )}
      </div>
      {error && <p role="alert" className="status error">{error}</p>}
      {summary.timing.duration_delta_ms !== null && (
        <TimingEditor url={url} current={current} seek={seek}
          timing={{ ...summary.timing, playback_extremes: extremes ?? summary.timing.playback_extremes }} />
      )}
    </section>
  )
}
