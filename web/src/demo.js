// Dev replay: /?demo=<name> on the dev server replays a recorded turn (src/demo/scenarios.json, written by
// scripts/export_demo.py) through the same runTurn/applyEvent as a live one. No network at all: no sign-in,
// no health check, no /api call. Production builds drop it: import.meta.env.DEV is the literal false there, so
// loadDemo's import() is dead code and the scenarios never reach the bundle (demo.test.js builds and checks).

export const DEMOS = ['plan', 'fix', 'picks', 'clarify', 'error', 'busy']
export const STEP_MS = 1200

// The scenario name to replay, or null. dev: import.meta.env.DEV (a parameter, so a test can pass false).
export function demoName(search, dev) {
  if (!dev) return null
  const name = new URLSearchParams(search).get('demo')
  return DEMOS.includes(name) ? name : null
}

export async function loadDemo(name) {
  if (!import.meta.env.DEV || !name) return null
  return (await import('./demo/scenarios.json')).default[name]
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'))
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener('abort', () => {
      clearTimeout(timer)
      reject(new DOMException('Aborted', 'AbortError'))
    }, { once: true })
  })
}

// The scenario's events, paced like a real turn: thread and route at once, then one event every stepMs, and
// pause_s (busy) before the last one. Aborting (new chat, log out) stops it like a cancelled fetch.
export async function* replay(scenario, { signal, stepMs = STEP_MS, pauseMs = (scenario.pause_s ?? 0) * 1000 } = {}) {
  const last = scenario.events.length - 1
  for (const [i, item] of scenario.events.entries()) {
    if (item.event !== 'thread' && item.event !== 'route') {
      await sleep(i === last && pauseMs ? pauseMs : stepMs, signal)
    }
    yield item
  }
}
