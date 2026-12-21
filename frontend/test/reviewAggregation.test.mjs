import assert from 'node:assert/strict'
import test from 'node:test'
import { exclusionTotalMs, reviewWarnings } from '../src/sessionState.ts'

test('overlapping, nested and adjacent exclusions count each millisecond once', () => {
  const intervals = [[400, 600], [200, 500], [220, 300], [600, 750], [800, 900]]
    .map(([start_ms, end_ms]) => ({ start_ms, end_ms }))
  assert.equal(exclusionTotalMs(intervals), 650)
  assert.equal(intervals[0].start_ms, 400)
  assert.equal(exclusionTotalMs([]), 0)
})

test('review lists video and automatic warnings, skipping OK and pending checks', () => {
  const session = {
    videos: [{ role: 'speaker', warnings: ['低解像度'] }],
    checks: {
      cpu: { items: [{ status: 'ok' }, { status: 'pending' }] },
      gpu: { items: [{ status: 'warn', role: 'listener', label: '聞き手の顔', detail: '未検出' }] },
      overall: { items: [{ status: 'ng', label: '同期', detail: 'ずれ' }] },
    },
  }
  assert.deepEqual(reviewWarnings(session), [
    '話し手・低解像度', '聞き手の顔　未検出', '問題あり・全体の結果の確認・同期　ずれ',
  ])
})
