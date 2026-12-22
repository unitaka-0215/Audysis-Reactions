export type Segment = { start_ms: number, end_ms: number, text: string }

const MERGE_GAP_MS = 250
const DISPLAY_PAD_MS = 100
const MAX_DISPLAY_MS = 60_000


function displayParts(segment: Segment): Segment[] {
  const span = segment.end_ms - segment.start_ms
  if (span <= MAX_DISPLAY_MS) return [segment]
  const chars = Array.from(segment.text)
  const count = Math.min(chars.length, Math.ceil(span / MAX_DISPLAY_MS))
  if (count < 2) return [segment]
  return Array.from({ length: count }, (_, i) => ({
    start_ms: segment.start_ms + span * i / count,
    end_ms: segment.start_ms + span * (i + 1) / count,
    text: chars.slice(Math.floor(chars.length * i / count), Math.floor(chars.length * (i + 1) / count)).join(''),
  }))
}

export function mergeSpeechSegments(segments: Segment[]): Segment[] {
  const merged: Segment[] = []
  for (const segment of segments.flatMap(displayParts).sort((a, b) => a.start_ms - b.start_ms)) {
    const previous = merged.at(-1)
    if (previous && segment.start_ms <= previous.end_ms + MERGE_GAP_MS &&
        segment.end_ms - previous.start_ms <= MAX_DISPLAY_MS) {
      previous.end_ms = Math.max(previous.end_ms, segment.end_ms)
      previous.text += ' ' + segment.text
    } else {
      merged.push({ ...segment })
    }
  }
  let padStart = true
  for (const [i, segment] of merged.entries()) {
    if (padStart) segment.start_ms = Math.max(0, segment.start_ms - DISPLAY_PAD_MS)
    const next = merged[i + 1]
    padStart = !next || next.start_ms > segment.end_ms + MERGE_GAP_MS
    segment.end_ms = padStart ? segment.end_ms + DISPLAY_PAD_MS : next.start_ms
  }
  return merged
}

export function speechAt(segments: Segment[], seconds: number) {
  const ms = seconds * 1000
  return segments.find(segment => segment.start_ms <= ms && ms < segment.end_ms)?.text
}

export type PlaybackState = {
  time: number
  duration: number
  playing: boolean
  error: boolean
}

export function syncVideos(
  speaker: HTMLVideoElement,
  listener: HTMLVideoElement,
  update: (state: PlaybackState) => void,
  onDrift?: (speakerMs: number, listenerMs: number) => void,
) {
  const videos = [speaker, listener]
  const events = new AbortController()
  let duration = 0
  let time = 0
  let playing = false
  let error = false
  let attempt = 0
  let frame = 0
  let minDrift = 0
  let maxDrift = 0

  function publish() {
    update({ time, duration, playing, error })
  }

  function hold(position: number) {
    attempt++
    cancelAnimationFrame(frame)
    time = Math.min(duration, Math.max(0, position))
    for (const video of videos) {
      video.pause()
      if (video.currentTime !== time) video.currentTime = time
    }
    publish()
  }

  function finish() {
    playing = false
    hold(duration)
  }

  function tick() {
    time = speaker.currentTime
    if (time >= duration || listener.ended) return finish()
    if (Math.abs(listener.currentTime - time) > 1 / 30) {
      const speakerMs = Math.round(time * 1000)
      const listenerMs = Math.round(listener.currentTime * 1000)
      const drift = listenerMs - speakerMs
      if (drift < minDrift || drift > maxDrift) {
        minDrift = Math.min(minDrift, drift)
        maxDrift = Math.max(maxDrift, drift)
        onDrift?.(speakerMs, listenerMs)
      }
      hold(time)
      resume()
      return
    }
    publish()
    frame = requestAnimationFrame(tick)
  }

  function resume() {
    if (!playing || videos.some(video => !video.paused || video.seeking || video.readyState < 3)) return
    const id = ++attempt
    Promise.all(videos.map(video => video.play())).then(() => {
      if (id === attempt) tick()
    }).catch(() => {
      if (id !== attempt) return
      error = true
      playing = false
      hold(time)
    })
  }

  function measure() {
    const end = Math.min(speaker.duration, listener.duration)
    duration = Number.isFinite(end) ? end : 0
    publish()
  }

  for (const video of videos) {
    const options = { signal: events.signal }
    video.addEventListener('durationchange', measure, options)
    video.addEventListener('seeked', resume, options)
    video.addEventListener('canplay', resume, options)
    video.addEventListener('waiting', () => {
      if (playing && !video.paused && video.readyState < 3) hold(video.currentTime)
    }, options)
    video.addEventListener('pause', () => {
      if (playing && video.paused && !video.ended && videos.some(other => !other.paused)) {
        playing = false
        hold(video.currentTime)
      }
    }, options)
    video.addEventListener('ended', () => {
      if (playing && video.ended) finish()
    }, options)
  }
  measure()

  return {
    toggle() {
      error = false
      playing = !playing
      if (!playing) return hold(speaker.currentTime)
      if (time >= duration) hold(0)
      publish()
      resume()
    },
    seek(position: number) {
      if (position >= duration) return finish()
      hold(position)
      resume()
    },
    dispose() {
      events.abort()
      attempt++
      cancelAnimationFrame(frame)
      videos.forEach(video => video.pause())
    },
  }
}
