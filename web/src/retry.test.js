// The one automatic retry on a 503 before the stream starts (chatTurn.openStream), on fake timers.
import assert from 'node:assert/strict'
import { afterEach, beforeEach, mock, test } from 'node:test'
import { errorView, openStream } from './chatTurn.js'

beforeEach(() => mock.timers.enable({ apis: ['setTimeout'] }))
afterEach(() => mock.timers.reset())

const flush = () => new Promise((resolve) => setImmediate(resolve))
const failure = (status, retryAfter = null) => Object.assign(new Error(`Request failed (${status})`), { status, retryAfter })
// A request that answers with each result in turn (an Error is thrown), recording when it was called.
function server(...results) {
  const calls = []
  let now = 0
  return {
    calls,
    // flush first: the wait is scheduled only once the failed request's promise has settled
    tick: async (ms) => { for (let t = 0; t < ms; t += 100) { await flush(); now += 100; mock.timers.tick(100) } await flush() },
    open: async () => {
      calls.push(now)
      const result = results.shift()
      if (result instanceof Error) throw result
      return result
    },
  }
}

test('a 503 waits Retry-After, says it is waking, and retries once', async () => {
  const s = server(failure(503, 3), 'stream')
  let waking = 0
  const opened = openStream(s.open, { onWaking: () => { waking += 1 } })
  await s.tick(3000)
  assert.equal(await opened, 'stream')
  assert.deepEqual(s.calls, [0, 3000])
  assert.equal(waking, 1)
})

test('without Retry-After it waits 5 s; never more than 10 s', async () => {
  for (const [retryAfter, wait] of [[null, 5000], [30, 10_000]]) {
    const s = server(failure(503, retryAfter), 'stream')
    const opened = openStream(s.open, { onWaking() {} })
    await s.tick(wait)
    await opened
    assert.deepEqual(s.calls, [0, wait], `Retry-After ${retryAfter}`)
  }
})

test('503 twice: the error goes to the card ("Waking up the server")', async () => {
  const s = server(failure(503), failure(503))
  const opened = openStream(s.open, { onWaking() {} })
  const result = assert.rejects(opened, (error) => errorView({ text: error.message, status: error.status }).heading === 'Waking up the server')
  await s.tick(5000)
  await result
  assert.equal(s.calls.length, 2)
})

test('a 500 (or any non-503) is not retried', async () => {
  for (const status of [500, 429, 0]) {
    const s = server(failure(status))
    let waking = 0
    await assert.rejects(openStream(s.open, { onWaking: () => { waking += 1 } }), { status })
    assert.deepEqual([s.calls.length, waking], [1, 0], `status ${status}`)
  }
})

test('cancelling during the wait stops it: no second request', async () => {
  const s = server(failure(503), 'stream')
  const controller = new AbortController()
  const opened = openStream(s.open, { onWaking() {}, signal: controller.signal })
  await s.tick(1000)
  controller.abort()
  await assert.rejects(opened, { name: 'AbortError' })
  assert.equal(s.calls.length, 1)
})
