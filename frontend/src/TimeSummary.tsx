import { DEVICE_LABELS, ROLE_LABELS, formatSeconds } from './sessionState'
import type { SessionState } from './sessionState'

import { stageTimes } from './stageTimes'

export function CompletedCpuStages({ session }: { session: SessionState }) {
  const completed = session.stages
    .filter((stage) => stage.device === 'cpu' && stage.status === 'done')
    .sort((a, b) => (a.finished_at ?? '').localeCompare(b.finished_at ?? '') || a.sort_order - b.sort_order)

  if (!completed.length) return null

  return (
    <table aria-label="完了したCPU工程">
      <thead>
        <tr>
          <th>完了したCPU工程</th>
          <th>区分</th>
          <th>処理時間</th>
        </tr>
      </thead>
      <tbody aria-live="polite" aria-relevant="additions">
        {completed.map((stage) => (
          <tr key={stage.stage_id + '/' + stage.role}>
            <td>{stage.label}</td>
            <td>{ROLE_LABELS[stage.role]}</td>
            <td className="progress">{stage.actual_sec === null ? '—' : formatSeconds(stage.actual_sec)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function duration(value: number | null) {
  return value === null ? '—' : formatSeconds(value)
}

export function TimeStatistics({ sessions }: { sessions: SessionState[] }) {
  const times = stageTimes(sessions)

  return (
    <>
      <h3 className="group-title">処理時間の統計</h3>
      {times.count === 0 ? (
        <p className="note">ありません</p>
      ) : (
        <>
          <div className="time-statistics">
            <table aria-label="処理時間の統計">
              <thead>
                <tr>
                  <th>区分</th>
                  <th>工程の累計</th>
                  <th>重複分</th>
                  <th>稼働時間（重複除外）</th>
                  <th>平均稼働時間 / セッション</th>
                </tr>
              </thead>
              <tbody>
                {(['cpu', 'gpu', 'all'] as const).map((key) => (
                  <tr key={key}>
                    <th scope="row">{key === 'all' ? '全体' : DEVICE_LABELS[key]}</th>
                    <td>{duration(times[key].total)}</td>
                    <td>{duration(times[key].overlap)}</td>
                    <td>{duration(times[key].active)}</td>
                    <td>{duration(times[key].average)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            {times.concurrent === null
              ? '開始・終了時刻が不足しているため、一部の時間を算出できません。'
              : <>CPUとGPUが同時に動いた時間は <strong>{duration(times.concurrent)}</strong> です。全体の重複分に含まれます。</>}
            稼働時間は同じ時間帯を1回だけ数え、工程間の待ち時間を除いています。
          </p>
        </>
      )}
    </>
  )
}
