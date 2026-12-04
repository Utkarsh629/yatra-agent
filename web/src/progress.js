// Live planning progress, driven only by the turn's real SSE events (step, route, reply/itinerary, error).
// Pure functions, so `node --test` covers them: stageOf reads one step text, progressReducer folds events
// into a turn's progress, rowsOf turns that into the card's rows. No timers here except watchStall.

export const STALL_MS = 45_000 // no new step for this long: a slow provider and its fallbacks

const READING = { key: 'reading', icon: 'drop', label: 'Reading your trip' }
const PLAN_STAGES = [
  READING,
  { key: 'planning', icon: 'bus', label: 'Planning your trip' },
  { key: 'trains', icon: 'train', label: 'Finding real trains' },
  { key: 'flights', icon: 'flight', label: 'Checking flights' },
  { key: 'checking', icon: 'boat', label: 'Checking timings and budget' },
]
const DISCOVER_STAGES = [READING, { key: 'places', icon: 'train', label: 'Finding places' }]

// Which stages a route shows. Clarify, unchanged and unknown turns show none (just the reply).
export function stagesFor(route) {
  if (route === 'plan') return PLAN_STAGES
  if (route === 'discover') return DISCOVER_STAGES
  return null
}

const known = (name) => (name && name !== '?' ? name : undefined) // the backend writes "?" for a missing arg

// One step text (yatra/events.py, the graph nodes) -> {stage, sub?, origin?, destination?}, or null
// for a step that moves no stage (e.g. "Running some_tool…").
export function stageOf(text) {
  let m
  if (text.startsWith('Reading your message')) return { stage: 'reading' }
  if ((m = text.match(/^Planning your trip to (.+?)…?$/))) return { stage: 'planning', destination: known(m[1]) }
  if ((m = text.match(/^Searching (trains|flights) (.+?) → (.+?)…?$/))) {
    return { stage: m[1], origin: known(m[2]), destination: known(m[3]) }
  }
  if (text.startsWith('Finding destinations') || text.startsWith('Searching places')) return { stage: 'places' }
  if (text.startsWith('Checking the plan')) return { stage: 'checking' }
  // The fix loop: checking becomes active again, and says what it is doing.
  if (text.startsWith('Fixing') || text.startsWith('Checking the fixed plan')) return { stage: 'checking', sub: text }
  return null
}

// status: running -> done (reply or itinerary) | stopped (error, dropped stream)
export const initialProgress = { route: null, current: null, ran: [], sub: null, status: 'running' }

// A stage's place in its route's order (discover's "places" comes right after reading).
const rank = (key) => (key === 'places' ? 1 : PLAN_STAGES.findIndex((s) => s.key === key))

export function progressReducer(state, action) {
  if (state.status !== 'running') return state // a finished turn never changes
  if (action.type === 'waking') return { ...state, waking: true } // a 503: the one automatic retry is waiting
  if (state.waking) state = { ...state, waking: false } // any real event means the server answered (else: same object)
  switch (action.type) {
    case 'route':
      return { ...state, route: action.route }
    case 'step': {
      const found = stageOf(action.text)
      if (!found) return state
      const next = {
        ...state,
        ran: state.ran.includes(found.stage) ? state.ran : [...state.ran, found.stage],
        origin: found.origin ?? state.origin,
        destination: found.destination ?? state.destination,
      }
      // Never move backwards: a late "trains" after "flights" only marks trains as run. Checking can be
      // current again (the fix loop), which is the same stage, so its sub-line updates.
      if (state.current === null || rank(found.stage) >= rank(state.current)) {
        next.current = found.stage
        next.sub = found.sub ?? (found.stage === state.current ? state.sub : null)
      }
      return next
    }
    case 'end':
      return { ...state, status: 'done', sub: null }
    case 'error':
      return { ...state, status: 'stopped' }
    default:
      return state
  }
}

// The card's rows, or null when this route shows none. Row status:
//   active (current, turn running) | done (ran, not current) | stopped (current when the turn failed)
//   skipped ("not needed": never ran, and no search can still come: the turn ended or checking started)
//   pending (neutral: may still run)
export function rowsOf(progress) {
  const stages = stagesFor(progress.route)
  if (!stages) return null
  const searchesOver = progress.status === 'done' || progress.ran.includes('checking')
  return stages.map((stage) => {
    const label = stage.key === 'planning' && progress.destination ? `${stage.label} to ${progress.destination}` : stage.label
    const current = stage.key === progress.current
    let status = 'pending'
    if (current && progress.status === 'running') status = 'active'
    else if (current && progress.status === 'stopped') status = 'stopped'
    else if (progress.ran.includes(stage.key)) status = 'done'
    else if (searchesOver) status = 'skipped'
    return { ...stage, label, status, sub: current && progress.status === 'running' ? progress.sub : null }
  })
}

// Where the railway vehicle stands: 0 (left) .. 1 (right end, the turn is done), and which icon it shows.
// planMode: the finished plan's outbound mode ('train' | 'flight'); the vehicle that arrives is the trip's own,
// not the last stage's. Without one (no plan, or an unpriced outbound) it stays the last stage's.
export function vehicleOf(progress, planMode = null) {
  const rows = rowsOf(progress)
  if (!rows) return null
  const at = Math.max(0, rows.findIndex((r) => r.key === (progress.current ?? 'reading')))
  const done = progress.status === 'done'
  return { position: done ? 1 : at / rows.length, icon: done && planMode ? planMode : rows[at].icon }
}

// Calls onStall after ms with no new step. Returns stop; a new step is stop() + a fresh watchStall().
export function watchStall(onStall, ms = STALL_MS) {
  const timer = setTimeout(onStall, ms)
  return () => clearTimeout(timer)
}
