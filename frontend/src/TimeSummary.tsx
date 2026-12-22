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

function deduction(value: number | null) {
  if (value === null || value < 1) return duration(value)
  const seconds = Math.floor(value)
  const minutes = Math.floor(seconds / 60)
  return minutes ? `-${minutes}分${seconds % 60}秒` : `-${seconds}秒`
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
                  <th>同一区分の重複</th>
                  <th>CPU・GPU同時稼働</th>
                  <th>稼働時間</th>
                  <th>平均 / セッション</th>
                </tr>
              </thead>
              <tbody>
                {(['cpu', 'gpu', 'all'] as const).map((key) => (
                  <tr key={key}>
                    <th scope="row">{key === 'all' ? '全体' : DEVICE_LABELS[key]}</th>
                    <td>{duration(times[key].total)}</td>
                    <td>{deduction(key === 'all' ? times.sameDeviceOverlap : times[key].overlap)}</td>
                    <td>{key === 'all' ? deduction(times.concurrent) : '—'}</td>
                    <td>{duration(times[key].active)}</td>
                    <td>{duration(times[key].average)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {times.concurrent === null && <p className="note">開始・終了時刻が不足しているため、一部の時間を算出できません。</p>}
        </>
      )}
    </>
  )
}
