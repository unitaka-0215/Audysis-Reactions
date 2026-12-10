import { qualityWarnings } from './sessionState'
import type { Role, SessionState } from './sessionState'

//各品質項目を取得する
function QualityNotes({ session, role }: { session: SessionState; role: Role }) {
  const items = qualityWarnings(session, role)
  if (items.length === 0) return null

  return (
    <details className="quality-notes">
      <summary>⚠ 品質の要確認 {items.length}件</summary>
      {items.map((item) => (
        <span key={item.label} className="detail warning">
          {item.label}: {item.detail}
        </span>
      ))}
    </details>
  )
}

export default QualityNotes
