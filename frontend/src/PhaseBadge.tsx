import type { SessionState } from './sessionState'

//停止・除外の表示
function PhaseBadge({ session }: { session: SessionState }) {
  if (session.excluded) return <span className="phase excluded">除外</span>
  return session.halt_reason ? <span className="phase halted">停止</span> : null
}

export default PhaseBadge
