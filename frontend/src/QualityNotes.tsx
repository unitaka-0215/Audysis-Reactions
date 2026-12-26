import { qualityWarnings } from './sessionState'
import type { SessionState, VideoState } from './sessionState'

//動画警告と品質項目
function QualityNotes({ session, video }: { session: SessionState; video: VideoState }) {
  const items = qualityWarnings(session, video.role)

  return (
    <>
      {video.warnings.map((warning) => (
        <span key={warning} className="detail warning">⚠ {warning}</span>
      ))}
      {items.length > 0 && (
        <details className="quality-notes">
          <summary>⚠ 品質の要確認 {items.length}件</summary>
          {items.map((item) => (
            <span key={item.label} className="detail warning">
              {item.label}: {item.detail}
            </span>
          ))}
        </details>
      )}
    </>
  )
}

export default QualityNotes
