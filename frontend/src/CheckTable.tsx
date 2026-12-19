import { CHECK_LABELS, CHECK_STATUS_LABELS, ROLE_LABELS, formatSeconds } from './sessionState'
import type { CheckStep, SessionState } from './sessionState'

const CHECK_STEPS: CheckStep[] = ['cpu', 'gpu', 'overall']

function stageTimes(session: SessionState): Map<string, number> {
  return new Map(
    session.stages
      .filter((stage) => stage.actual_sec !== null)
      .map((stage) => [stage.label + '(' + ROLE_LABELS[stage.role] + ')', stage.actual_sec!]),
  )
}

//確認結果の一覧
function CheckTable({ session }: { session: SessionState }) {
  const steps = CHECK_STEPS.filter((step) => session.checks[step])
  if (steps.length === 0) return <p className="note">確認結果はまだありません</p>
  const times = stageTimes(session)

  return (
    <table>
      <thead>
        <tr>
          <th>確認</th>
          <th>項目</th>
          <th>結果</th>
          <th>内容</th>
          <th>処理時間</th>
        </tr>
      </thead>
      <tbody>
        {steps.flatMap((step) =>
          session.checks[step]!.items.map((item, index) => (
            <tr key={step + '/' + index}>
              <td>
                {index === 0 ? CHECK_LABELS[step] : ''}
                {index === 0 && session.checks[step]!.continued_at && <span className="detail">続行済み</span>}
              </td>
              <td>{item.label}</td>
              <td className={'check ' + item.status}>{CHECK_STATUS_LABELS[item.status]}</td>
              <td className="detail-cell">{item.detail}</td>
              <td>{times.has(item.label) ? formatSeconds(times.get(item.label)!) : ''}</td>
            </tr>
          )),
        )}
      </tbody>
    </table>
  )
}

export default CheckTable
