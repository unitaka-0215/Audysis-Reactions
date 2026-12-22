import type { Device, SessionState, StageState } from './sessionState'

type Interval = { start: number; end: number }

// 同時に3工程以上が動いても、同じ時間帯は1回だけ数える。
function activeSeconds(intervals: Interval[]) {
  let end = -Infinity
  let duration = 0
  for (const span of intervals.sort((a, b) => a.start - b.start)) {
    duration += Math.max(0, span.end - Math.max(span.start, end))
    end = Math.max(end, span.end)
  }
  return duration / 1000
}

function summarize(stages: StageState[]) {
  const intervals: Interval[] = []
  let total = 0
  let complete = true
  for (const stage of stages) {
    const seconds = stage.actual_sec
    if (seconds === null || seconds === 0) continue
    total += seconds
    const start = Date.parse(stage.started_at ?? '')
    const end = Date.parse(stage.finished_at ?? '')
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      complete = false
      continue
    }
    intervals.push({ start, end })
  }
  const active = complete ? activeSeconds(intervals) : null
  return { total, active, overlap: active === null ? null : Math.max(0, total - active) }
}

export function stageTimes(sessions: SessionState[]) {
  const groups = sessions.map((session) => session.stages.filter((stage) =>
    stage.device !== 'manual' && (stage.status === 'done' || stage.status === 'error') && stage.actual_sec !== null,
  )).filter((group) => group.length > 0)

  function row(device?: Device) {
    const selected = groups.map((group) => group.filter((stage) => !device || stage.device === device))
    const summary = summarize(selected.flat())
    // 並行した別セッションの時間は、それぞれのセッションの平均には含める。
    const average = summary.active === null || !groups.length ? null :
      selected.reduce((sum, group) => sum + (summarize(group).active ?? 0), 0) / groups.length
    return { ...summary, average }
  }

  const cpu = row('cpu')
  const gpu = row('gpu')
  const all = row()
  const concurrent = cpu.active === null || gpu.active === null || all.active === null
    ? null : Math.max(0, cpu.active + gpu.active - all.active)
  const sameDeviceOverlap = cpu.overlap === null || gpu.overlap === null ? null : cpu.overlap + gpu.overlap
  return { cpu, gpu, all, concurrent, sameDeviceOverlap, count: groups.length }
}
