// The turn as data (chatTurn.js) and the dev replay (demo.js): the error card's wording, the prod gate, and every
// recorded scenario run through the live path (runTurn + applyEvent) with the network unplugged.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { GENERIC_ERROR, clarifyParts, errorView, lastUserText } from './chatTurn.js'
import { DEMOS, demoName, replay } from './demo.js'
import { playScenario } from './replayHelper.js'

const SCENARIOS = JSON.parse(readFileSync(new URL('./demo/scenarios.json', import.meta.url)))
let fetchCalls = 0
const realFetch = globalThis.fetch
before(() => {
  globalThis.fetch = () => { fetchCalls += 1; throw new Error('demo mode must not use the network') }
})
after(() => { globalThis.fetch = realFetch })

test('the replay flag is ignored outside the dev server, and for unknown names', () => {
  assert.equal(demoName('?demo=plan', false), null) // production: import.meta.env.DEV is false
  assert.equal(demoName('?demo=plan', true), 'plan')
  assert.equal(demoName('?demo=nope', true), null)
  assert.equal(demoName('', true), null)
  assert.deepEqual(Object.keys(SCENARIOS).sort(), [...DEMOS].sort())
})

test('every scenario completes with fetch stubbed to throw: no network at all', async () => {
  for (const name of DEMOS) {
    const { turn, answered } = await playScenario(SCENARIOS[name])
    assert.ok(answered, name)
    assert.ok(turn.progress.status !== 'running', `${name}: the turn ended`)
  }
  assert.equal(fetchCalls, 0)
})

test('each scenario ends in its own outcome', async () => {
  const plan = (await playScenario(SCENARIOS.plan)).turn
  assert.equal(plan.plan.itinerary.destination, 'Bengaluru')
  assert.deepEqual([plan.plan.legs[0].departs, plan.plan.legs[0].arrives], ['07:40', '14:00'])
  assert.match(plan.plan.itinerary.notes, /^Demo data: placeholder activities/)
  const fix = (await playScenario(SCENARIOS.fix)).turn
  assert.deepEqual(fix.steps.slice(-3).map((s) => s.split(':')[0]), ['Checking the plan…', 'Fixing', 'Checking the fixed plan…'])
  assert.equal((await playScenario(SCENARIOS.picks)).turn.picks.picks.length, 3)
  assert.equal((await playScenario(SCENARIOS.clarify)).turn.progress.route, 'clarify')
  assert.equal(errorView((await playScenario(SCENARIOS.error)).turn).heading, 'Something went wrong')
  assert.equal(errorView((await playScenario(SCENARIOS.busy)).turn).heading, 'Our AI is busy')
  assert.equal(SCENARIOS.busy.pause_s, 50) // past STALL_MS (45 s): the busy note shows first
})

test('the replay paces steps and pauses before busy ends', async () => {
  const waits = []
  const realTimeout = globalThis.setTimeout
  globalThis.setTimeout = (fn, ms) => { waits.push(ms); return realTimeout(fn, 0) }
  try {
    for await (const item of replay(SCENARIOS.busy)) void item
  } finally {
    globalThis.setTimeout = realTimeout
  }
  assert.deepEqual(waits, [1200, 1200, 50_000]) // thread and route at once
})

test('the replay stops when the turn is cancelled', async () => {
  const controller = new AbortController()
  const events = replay(SCENARIOS.plan, { signal: controller.signal, stepMs: 10_000 })
  await events.next() // thread
  await events.next() // route
  const next = events.next()
  controller.abort()
  await assert.rejects(next, { name: 'AbortError' })
})

test('error card wording: 503, busy, bare status, anything else', () => {
  assert.deepEqual(errorView({ text: 'Server is waking up, please try again in a few seconds.', status: 503 }),
    { heading: 'Waking up the server', text: 'Please try again in a few seconds.' })
  assert.deepEqual(errorView({ text: 'Request failed (503)', status: 503 }).heading, 'Waking up the server')
  const busy = 'Our AI providers are busy right now. Please try again in a few minutes.'
  assert.deepEqual(errorView({ text: busy }), { heading: 'Our AI is busy', text: busy })
  assert.deepEqual(errorView({ text: 'Request failed (500)', status: 500 }), { heading: 'Something went wrong', text: GENERIC_ERROR })
  assert.deepEqual(errorView({ text: 'That message is too long.', status: 422 }), { heading: 'Something went wrong', text: 'That message is too long.' })
})

test('the busy pattern matches the backend constant', () => {
  const python = readFileSync(new URL('../../yatra/events.py', import.meta.url), 'utf8')
  const busy = python.match(/^PROVIDERS_BUSY = "(.+)"$/m)[1]
  assert.equal(errorView({ text: busy }).heading, 'Our AI is busy')
})

test('Try again resends the last user message', () => {
  const messages = [{ role: 'user', text: 'first' }, { role: 'assistant', text: 'x' }, { role: 'user', text: 'Goa, 4 days' },
    { role: 'assistant', text: 'Request failed (500)', error: true }]
  assert.equal(lastUserText(messages), 'Goa, 4 days')
})

test('clarify replies split into intro and questions', () => {
  assert.deepEqual(clarifyParts('Intro line:\n- How many?\n- Budget?'), { intro: ['Intro line:'], questions: ['How many?', 'Budget?'] })
  assert.deepEqual(clarifyParts('How many days is the trip?'), { intro: ['How many days is the trip?'], questions: [] })
})
