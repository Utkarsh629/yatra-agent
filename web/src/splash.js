// The cold-start splash as data: when to show it, when it ends, once per session, and the dev preview flags.
// Pure (timers only), so `node --test` drives it with fake timers; Splash.jsx only draws the phase.
//
// phase: checking -> done                      health answered within SHOW_AFTER_MS: no splash at all
//        checking -> waiting -> ending -> done  the splash shows; ending = vehicle -> wordmark, hold, fade
//        checking -> waiting -> down            no answer for GIVE_UP_AFTER_MS: the error card (Try again)
import { sleep } from './chatTurn.js'

export const SHOW_AFTER_MS = 1200 // a warm server answers well before this, so fast loads never see the splash
export const RETRY_EVERY_MS = 3000
export const GIVE_UP_AFTER_MS = 120_000 // a cold start on Render's free tier takes about 30-60 s
export const ENDING_MS = 600 + 700 + 450 // grow into the wordmark, hold, fade (index.css: splash-*)

export function watchHealth({ check, onPhase, showAfter = SHOW_AFTER_MS, retryEvery = RETRY_EVERY_MS,
  giveUpAfter = GIVE_UP_AFTER_MS, endingMs = ENDING_MS }) {
  const controller = new AbortController() // cancels a pending check when the app goes away (or Try again)
  const timers = []
  const later = (fn, ms) => timers.push(setTimeout(fn, ms))
  const started = Date.now()
  let phase = 'checking'
  const set = (next) => {
    phase = next
    onPhase(next)
  }

  later(() => { if (phase === 'checking') set('waiting') }, showAfter)

  async function ping() {
    try {
      await check(controller.signal)
    } catch {
      if (controller.signal.aborted) return
      if (Date.now() - started >= giveUpAfter) set('down')
      else later(ping, retryEvery)
      return
    }
    if (controller.signal.aborted) return
    if (phase === 'checking' || endingMs === 0) return set('done') // fast, or nothing to animate (reduced motion)
    set('ending')
    later(() => set('done'), endingMs)
  }
  ping()

  return () => {
    controller.abort()
    timers.forEach(clearTimeout)
  }
}

// The full splash (drop, vehicles) once per browser session; later slow loads get the short one (wordmark and
// status line). Marks the session as seen. Blocked storage: always the full one, never an error. A getter, because
// even reading window.sessionStorage throws when storage is blocked.
const SEEN_KEY = 'yatra.splash-seen'
export function takeFullSplash(getStorage = () => globalThis.sessionStorage) {
  try {
    const storage = getStorage()
    if (storage.getItem(SEEN_KEY)) return false
    storage.setItem(SEEN_KEY, '1')
  } catch {
    // storage blocked (private mode, settings): nothing to remember
  }
  return true
}

// Dev-only preview: ?splash=slow (health answers after 6 s) or ?splash=fail (it never does; gives up after 6 s).
// dev: import.meta.env.DEV, so production ignores the flag. Neither makes a request.
export function splashFlag(search, dev) {
  if (!dev) return null
  const flag = new URLSearchParams(search).get('splash')
  return flag === 'slow' || flag === 'fail' ? flag : null
}

export const PREVIEW_MS = 6000

// The health check to run: the real one, or the preview's stand-in.
export function healthCheck(flag, health) {
  if (flag === 'slow') return (signal) => sleep(PREVIEW_MS, signal)
  if (flag === 'fail') return () => Promise.reject(new Error('preview: the server is down'))
  return health
}
