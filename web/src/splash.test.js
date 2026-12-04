// The cold-start splash's timing (splash.js) on fake timers: fast loads never see it, slow ones end when the server
// answers, the full show once per session, the give-up card, and the dev preview flags.
import assert from 'node:assert/strict'
import { afterEach, beforeEach, mock, test } from 'node:test'
import { sleep } from './chatTurn.js'
import { ENDING_MS, GIVE_UP_AFTER_MS, PREVIEW_MS, healthCheck, splashFlag, takeFullSplash, watchHealth } from './splash.js'

beforeEach(() => mock.timers.enable({ apis: ['setTimeout', 'Date'] }))
afterEach(() => mock.timers.reset())

const flush = () => new Promise((resolve) => setImmediate(resolve)) // setImmediate isn't faked
// Moves the fake clock forward in 50 ms steps (every interval here is a multiple of 50; the fake Date jumps to a
// tick's end before its timers run), letting promises settle between them. Returns [ms, phase] pairs.
async function run(check, ms, options = {}) {
  const seen = []
  const stop = watchHealth({ check, onPhase: (phase) => seen.push([Date.now(), phase]), ...options }) // the fake clock
  await flush()
  for (let now = 0; now < ms; now += 50) {
    mock.timers.tick(50)
    await flush()
  }
  stop()
  return seen
}
const answersAfter = (ms) => (signal) => sleep(ms, signal)
const neverUp = () => Promise.reject(new Error('down'))

test('a fast health check skips the splash', async () => {
  assert.deepEqual(await run(answersAfter(1000), 5000), [[1000, 'done']])
})

test('a slow one shows the splash at 1.2 s and ends when the server answers', async () => {
  assert.deepEqual(await run(answersAfter(8000), 12_000), [[1200, 'waiting'], [8000, 'ending'], [8000 + ENDING_MS, 'done']])
  assert.equal(ENDING_MS, 1750) // grow 0.6 + hold 0.7 + fade 0.45: the app is never held longer
})

test('reduced motion: no ending to wait for', async () => {
  assert.deepEqual(await run(answersAfter(3000), 4000, { endingMs: 0 }), [[1200, 'waiting'], [3000, 'done']])
})

test('no answer: retried every 3 s, then the down card after the timeout', async () => {
  let calls = 0
  const seen = await run(() => { calls += 1; return neverUp() }, GIVE_UP_AFTER_MS + 5000)
  assert.deepEqual(seen, [[1200, 'waiting'], [GIVE_UP_AFTER_MS, 'down']])
  assert.equal(calls, GIVE_UP_AFTER_MS / 3000 + 1) // at 0, 3 s, ... 120 s; none after giving up
})

test('the full splash once per session, then the short one; blocked storage never breaks it', () => {
  const store = new Map()
  const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) }
  assert.equal(takeFullSplash(() => storage), true)
  assert.equal(takeFullSplash(() => storage), false)
  assert.equal(takeFullSplash(() => { throw new DOMException('blocked', 'SecurityError') }), true)
})

test('?splash flags work only on the dev server', () => {
  assert.equal(splashFlag('?splash=slow', false), null) // production build: import.meta.env.DEV is false
  assert.equal(splashFlag('?splash=fail', false), null)
  assert.equal(splashFlag('?splash=slow', true), 'slow')
  assert.equal(splashFlag('?splash=fail', true), 'fail')
  assert.equal(splashFlag('?splash=other', true), null)
})

const realHealth = () => assert.fail('a preview must not run the real health check')

test('?splash=slow: no request; the server "answers" after 6 s', async () => {
  assert.deepEqual(await run(healthCheck('slow', realHealth), 9000),
    [[1200, 'waiting'], [PREVIEW_MS, 'ending'], [PREVIEW_MS + ENDING_MS, 'done']])
})

test('?splash=fail: no request; the down card after 6 s', async () => {
  assert.deepEqual(await run(healthCheck('fail', realHealth), 9000, { giveUpAfter: PREVIEW_MS }), [[1200, 'waiting'], [PREVIEW_MS, 'down']])
  assert.equal(healthCheck(null, realHealth), realHealth) // no flag: the real check
})
