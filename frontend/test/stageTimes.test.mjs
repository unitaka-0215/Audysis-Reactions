import assert from 'node:assert/strict'
import test from 'node:test'
import { stageTimes } from '../src/stageTimes.ts'

function stage(device, start, end) {
  return {
    device, status: 'done', actual_sec: end - start,
    started_at: new Date(start * 1000).toISOString(),
    finished_at: new Date(end * 1000).toISOString(),
  }
}

test('same-device overlap and CPU/GPU overlap are deducted exactly once', () => {
  const times = stageTimes([{ stages: [
    stage('cpu', 0, 355), stage('cpu', 60, 100), stage('gpu', 54, 452),
    stage('gpu', 70, 110), stage('manual', 0, 500),
  ] }])
  assert.equal(times.concurrent, 301)
  assert.equal(times.sameDeviceOverlap, 80)
  assert.equal(times.all.active, 452)
  assert.equal(times.all.total - times.sameDeviceOverlap - times.concurrent, times.all.active)
})

test('parallel sessions count once and gaps between stages do not count', () => {
  const times = stageTimes([{ stages: [stage('cpu', 0, 12)] },
    { stages: [stage('gpu', 6, 15), stage('cpu', 20, 30)] }])
  assert.equal(times.concurrent, 6)
  assert.equal(times.all.active, 25)
  assert.equal(times.all.average, 15.5)
  assert.equal(stageTimes([{ stages: [stage('cpu', 0, 10), stage('gpu', 10, 20)] }]).concurrent, 0)
})

test('missing timestamps do not imply zero overlap', () => {
  const times = stageTimes([{ stages: [{ ...stage('cpu', 1, 10), started_at: null }] }])
  assert.equal(times.concurrent, null)
  assert.equal(times.sameDeviceOverlap, null)
  assert.equal(times.all.active, null)
})
