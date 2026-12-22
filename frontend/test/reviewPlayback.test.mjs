import assert from 'node:assert/strict'
import test from 'node:test'
import { mergeSpeechSegments, speechAt, syncVideos } from '../src/reviewPlayback.ts'

test('continuous speech switches at a segment boundary within a minute, including after a seek', () => {
  const source = Array.from({ length: 13 }, (_, i) => ({
    start_ms: i * 10000, end_ms: (i + 1) * 10000, text: String(i),
  }))
  const segments = mergeSpeechSegments(source)
  assert.equal(speechAt(segments, 59.99), '0 1 2 3 4 5')
  assert.equal(speechAt(segments, 60), '6 7 8 9 10 11')
  assert.equal(speechAt(segments, 120), '12')
  assert.equal(speechAt(segments, 15), '0 1 2 3 4 5')
  assert.equal(source[0].text, '0')
})

test('a single long recognition segment keeps every character across display pages', () => {
  const text = '長い発話です。🎙️'.repeat(50)
  const pages = mergeSpeechSegments([{ start_ms: 0, end_ms: 124000, text }])
  assert.equal(pages.length, 3)
  assert.equal(pages.map(page => page.text).join(''), text)
  assert.ok(pages.every(page => page.end_ms - page.start_ms <= 60200))
})

test('short pauses keep the combined transcript visible up to a 250 ms gap', () => {
  const segments = [
    { start_ms: 100, end_ms: 500, text: '今日は' },
    { start_ms: 750, end_ms: 1000, text: 'いい' },
    { start_ms: 1100, end_ms: 1500, text: '天気です' },
    { start_ms: 1751, end_ms: 2000, text: '次の発話' },
  ]
  const merged = mergeSpeechSegments(segments)
  assert.deepEqual(merged, [
    { start_ms: 0, end_ms: 1600, text: '今日は いい 天気です' },
    { start_ms: 1651, end_ms: 2100, text: '次の発話' },
  ])
  assert.equal(speechAt(merged, 0.6), '今日は いい 天気です')
  assert.equal(speechAt(merged, 1.6), undefined)
  assert.equal(segments[0].end_ms, 500)
})

test('overlapping segments retain the full interval in time order', () => {
  assert.deepEqual(mergeSpeechSegments([]), [])
  assert.deepEqual(mergeSpeechSegments([
    { start_ms: 200, end_ms: 300, text: '後' },
    { start_ms: 100, end_ms: 500, text: '先' },
  ]), [{ start_ms: 0, end_ms: 600, text: '先 後' }])
})

test('display extends by 100 ms on both sides without going before zero', () => {
  const segments = mergeSpeechSegments([
    { start_ms: 30, end_ms: 400, text: '冒頭' },
    { start_ms: 900, end_ms: 1300, text: '次' },
  ])
  assert.equal(segments[0].start_ms, 0)
  assert.equal(speechAt(segments, 0.499), '冒頭')
  assert.equal(speechAt(segments, 0.5), undefined)
  assert.equal(speechAt(segments, 0.799), undefined)
  assert.equal(speechAt(segments, 0.8), '次')
  assert.equal(speechAt(segments, 1.4), undefined)
})

test('speech follows playback across boundaries, silence and backward seeks', () => {
  const segments = [
    { start_ms: 500, end_ms: 1250, text: 'こんにちは' },
    { start_ms: 1250, end_ms: 2000, text: '次の発話' },
  ]
  assert.equal(speechAt(segments, 0), undefined)
  assert.equal(speechAt(segments, 0.5), 'こんにちは')
  assert.equal(speechAt(segments, 1.25), '次の発話')
  assert.equal(speechAt(segments, 2), undefined)
  assert.equal(speechAt(segments, 1), 'こんにちは')
  assert.equal(speechAt([], 1), undefined)
})

class Video extends EventTarget {
  paused = true
  currentTime = 0
  readyState = 4
  duration = 10

  async play() { this.paused = false }
  pause() { this.paused = true }
}

function setup(t, onDrift) {
  let frame
  globalThis.requestAnimationFrame = callback => { frame = callback }
  globalThis.cancelAnimationFrame = () => { frame = undefined }
  const a = new Video()
  const b = new Video()
  b.duration = 8
  let state
  const player = syncVideos(a, b, next => { state = next }, onDrift)
  t.after(() => {
    player.dispose()
    delete globalThis.requestAnimationFrame
    delete globalThis.cancelAnimationFrame
  })
  return { a, b, player, tick: () => frame(), state: () => state }
}

test('pause aligns both videos, the shorter end stops both and replay starts at zero', t => {
  const { a, b, player, state } = setup(t)
  assert.equal(state().duration, 8)
  player.toggle()
  a.currentTime = 2
  b.currentTime = 2.01
  player.toggle()
  assert.ok(a.paused && b.paused)
  assert.equal(b.currentTime, 2)
  player.seek(5)
  assert.ok(a.paused && b.paused)
  player.toggle()
  b.ended = true
  b.dispatchEvent(new Event('ended'))
  assert.ok(a.paused && b.paused)
  assert.deepEqual([a.currentTime, b.currentTime], [8, 8])
  b.ended = false
  player.toggle()
  assert.deepEqual([a.currentTime, b.currentTime], [0, 0])
  assert.ok(!a.paused && !b.paused)
})

test('rapid seeks and buffering wait for both videos before resuming', t => {
  const { a, b, player } = setup(t)
  player.toggle()
  b.seeking = true
  player.seek(2)
  player.seek(4)
  assert.deepEqual([a.currentTime, b.currentTime], [4, 4])
  assert.ok(a.paused && b.paused)
  b.seeking = false
  b.dispatchEvent(new Event('seeked'))
  assert.ok(!a.paused && !b.paused)
  b.readyState = 2
  b.dispatchEvent(new Event('waiting'))
  assert.ok(a.paused && b.paused)
  b.readyState = 4
  b.dispatchEvent(new Event('canplay'))
  assert.ok(!a.paused && !b.paused)
  player.dispose()
  b.dispatchEvent(new Event('canplay'))
  assert.ok(a.paused && b.paused)
})

test('only new signed drift extremes are captured before correction', async t => {
  const seen = []
  const { a, b, player, tick } = setup(t, (speaker, listener) => seen.push([speaker, listener]))
  player.toggle()
  await new Promise(resolve => setImmediate(resolve))
  for (const time of [3.01, 2.9, 2.95, 3.1, 3.2]) {
    a.currentTime = 3
    b.currentTime = time
    tick()
    await new Promise(resolve => setImmediate(resolve))
  }
  assert.deepEqual(seen, [[3000, 2900], [3000, 3100], [3000, 3200]])
})

test('drift is corrected and a failed restart stops both videos', async t => {
  const { a, b, player, tick, state } = setup(t)
  player.toggle()
  await new Promise(resolve => setImmediate(resolve))
  a.currentTime = 3
  b.currentTime = 2.9
  tick()
  assert.equal(b.currentTime, 3)
  b.play = async () => { throw new Error('play failed') }
  player.seek(1)
  await new Promise(resolve => setImmediate(resolve))
  assert.ok(a.paused && b.paused && state().error)
})
