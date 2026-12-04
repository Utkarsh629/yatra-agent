import assert from 'node:assert/strict'
import { mock, test } from 'node:test'
import { initialProgress, progressReducer, rowsOf, STALL_MS, stageOf, vehicleOf, watchStall } from './progress.js'

// Every step text the backend sends (yatra/events.py, the graph nodes; see the step 0 audit).
test('stageOf maps every backend step text', () => {
  const cases = [
    ['Reading your message…', { stage: 'reading' }],
    ['Planning your trip to Shimla…', { stage: 'planning', destination: 'Shimla' }],
    ['Planning your trip to Mount Abu…', { stage: 'planning', destination: 'Mount Abu' }],
    ['Searching trains Delhi → Shimla…', { stage: 'trains', origin: 'Delhi', destination: 'Shimla' }],
    ['Searching flights Mumbai → Goa…', { stage: 'flights', origin: 'Mumbai', destination: 'Goa' }],
    ['Searching trains ? → ?…', { stage: 'trains', origin: undefined, destination: undefined }], // args missing
    ['Checking the plan…', { stage: 'checking' }],
    ['Fixing: Budget is over by ₹4,000 (+2 more)…', { stage: 'checking', sub: 'Fixing: Budget is over by ₹4,000 (+2 more)…' }],
    ['Fixing the plan…', { stage: 'checking', sub: 'Fixing the plan…' }],
    ['Checking the fixed plan…', { stage: 'checking', sub: 'Checking the fixed plan…' }],
    ['Finding destinations that fit…', { stage: 'places' }],
    ['Searching places that match…', { stage: 'places' }],
    ['Running some_tool…', null],
    ['embedded 3/5…', null],
  ]
  for (const [text, expected] of cases) assert.deepEqual(stageOf(text), expected, text)
})

// Run events through the reducer; returns [progress, statuses by stage key].
function run(events) {
  const progress = events.reduce(progressReducer, initialProgress)
  const rows = rowsOf(progress)
  return [progress, rows && Object.fromEntries(rows.map((r) => [r.key, r.status]))]
}
const step = (text) => ({ type: 'step', text })
const route = (r) => ({ type: 'route', route: r })
const END = { type: 'end' }

test('a full plan turn: each stage is done when a later one starts', () => {
  const events = [step('Reading your message…'), route('plan'), step('Planning your trip to Shimla…'),
    step('Searching trains Delhi → Shimla…'), step('Searching flights Delhi → Shimla…')]
  const [p, s] = run(events)
  assert.deepEqual(s, { reading: 'done', planning: 'done', trains: 'done', flights: 'active', checking: 'pending' })
  assert.equal(rowsOf(p)[1].label, 'Planning your trip to Shimla')
  assert.deepEqual([p.origin, p.destination], ['Delhi', 'Shimla'])
  const [, end] = run([...events, step('Checking the plan…'), END])
  assert.deepEqual(end, { reading: 'done', planning: 'done', trains: 'done', flights: 'done', checking: 'done' })
})

test('trains-only: flights stays neutral until checking starts, then "not needed"', () => {
  const start = [step('Reading your message…'), route('plan'), step('Planning your trip to Shimla…'),
    step('Searching trains Delhi → Shimla…')]
  assert.equal(run(start)[1].flights, 'pending')
  const [, s] = run([...start, step('Checking the plan…')])
  assert.equal(s.flights, 'skipped')
  assert.equal(s.trains, 'done')
})

test('flights-only: trains is "not needed" once the turn ends', () => {
  const [, s] = run([step('Reading your message…'), route('plan'), step('Planning your trip to Goa…'),
    step('Searching flights Mumbai → Goa…'), END])
  assert.equal(s.trains, 'skipped')
  assert.equal(s.flights, 'done')
  assert.equal(s.checking, 'skipped')
})

test('flights before trains: trains stays neutral (never "not needed"), then done; no moving backwards', () => {
  const start = [step('Reading your message…'), route('plan'), step('Planning your trip to Shimla…'),
    step('Searching flights Delhi → Shimla…')]
  const [p1, s1] = run(start)
  assert.equal(s1.trains, 'pending')
  assert.equal(p1.current, 'flights')
  const [p2, s2] = run([...start, step('Searching trains Delhi → Shimla…')])
  assert.equal(p2.current, 'flights') // stays on flights
  assert.equal(s2.trains, 'done')
  assert.equal(s2.flights, 'active')
})

test('fix loop: checking is active again and shows the fix text as its sub-line', () => {
  const base = [route('plan'), step('Planning your trip to Shimla…'), step('Searching trains Delhi → Shimla…'),
    step('Checking the plan…')]
  const fixing = run([...base, step('Fixing: Budget is over by ₹4,000…')])[0]
  assert.equal(fixing.current, 'checking')
  assert.equal(rowsOf(fixing).at(-1).status, 'active')
  assert.equal(rowsOf(fixing).at(-1).sub, 'Fixing: Budget is over by ₹4,000…')
  const rechecking = run([...base, step('Fixing: Budget is over by ₹4,000…'), step('Checking the fixed plan…')])[0]
  assert.equal(rowsOf(rechecking).at(-1).sub, 'Checking the fixed plan…')
  assert.equal(rowsOf(run([...base, step('Fixing the plan…'), END])[0]).at(-1).sub, null) // done: no sub-line
})

test('discover turn: reading then "Finding places"', () => {
  const [p, s] = run([step('Reading your message…'), route('discover'), step('Finding destinations that fit…'),
    step('Searching places that match…')])
  assert.deepEqual(s, { reading: 'done', places: 'active' })
  assert.equal(rowsOf(p)[1].label, 'Finding places')
  assert.equal(rowsOf(p)[1].icon, 'train')
})

test('clarify, unchanged and unknown turns show no progress card', () => {
  for (const r of ['clarify', 'unchanged', 'unknown']) assert.equal(run([step('Reading your message…'), route(r)])[1], null)
  assert.equal(run([step('Reading your message…')])[1], null) // no route yet
})

test('the stage never advances without an event', () => {
  const [p, s] = run([step('Reading your message…'), route('plan')])
  assert.deepEqual(s, { reading: 'active', planning: 'pending', trains: 'pending', flights: 'pending', checking: 'pending' })
  assert.equal(progressReducer(p, step('Running some_tool…')), p) // an unknown step changes nothing
  assert.equal(progressReducer(p, { type: 'noise' }), p)
})

test('an error stops the active stage; later stages stay unmarked', () => {
  const [p, s] = run([step('Reading your message…'), route('plan'), step('Planning your trip to Shimla…'), { type: 'error' }])
  assert.deepEqual(s, { reading: 'done', planning: 'stopped', trains: 'pending', flights: 'pending', checking: 'pending' })
  assert.equal(progressReducer(p, step('Checking the plan…')), p) // a finished turn never changes
})

test('the vehicle moves one position per stage and reaches the right end when the turn is done', () => {
  const events = [route('plan'), step('Reading your message…'), step('Planning your trip to Shimla…'),
    step('Searching trains Delhi → Shimla…')]
  assert.deepEqual(vehicleOf(run(events.slice(0, 2))[0]), { position: 0, icon: 'drop' })
  assert.deepEqual(vehicleOf(run(events.slice(0, 3))[0]), { position: 0.2, icon: 'bus' })
  assert.deepEqual(vehicleOf(run(events)[0]), { position: 0.4, icon: 'train' })
  assert.deepEqual(vehicleOf(run([...events, END])[0]), { position: 1, icon: 'train' })
  assert.equal(vehicleOf(run([route('clarify')])[0]), null)
})

test('a turn that ends with a plan: the vehicle that arrives is the trip\'s outbound mode, not the last stage\'s', () => {
  const checking = [route('plan'), step('Reading your message…'), step('Checking the plan…'), END]
  const lastStage = vehicleOf(run(checking)[0]).icon
  assert.notEqual(lastStage, 'flight')
  assert.deepEqual(vehicleOf(run(checking)[0], 'flight'), { position: 1, icon: 'flight' })
  assert.deepEqual(vehicleOf(run(checking)[0], 'train'), { position: 1, icon: 'train' })
  assert.equal(vehicleOf(run(checking)[0], undefined).icon, lastStage) // no priced outbound: unchanged
  assert.equal(vehicleOf(run(checking.slice(0, 3))[0], 'flight').icon, vehicleOf(run(checking.slice(0, 3))[0]).icon) // still running
})

test('busy note: fires after 45s without a step, not before; a new step restarts the wait', () => {
  mock.timers.enable({ apis: ['setTimeout'] })
  try {
    let stalls = 0
    let stop = watchStall(() => { stalls += 1 })
    mock.timers.tick(STALL_MS - 1)
    assert.equal(stalls, 0)
    stop() // a new step arrived: the component stops the old wait and starts a new one
    stop = watchStall(() => { stalls += 1 })
    mock.timers.tick(STALL_MS - 1)
    assert.equal(stalls, 0)
    mock.timers.tick(1)
    assert.equal(stalls, 1)
    stop()
    assert.equal(STALL_MS, 45_000)
  } finally {
    mock.timers.reset()
  }
})
