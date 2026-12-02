import { useEffect, useState } from 'react'
import { health } from '../api.js'

const SHOW_AFTER_MS = 1500 // a warm server answers well before this, so the banner never flashes
const RETRY_EVERY_MS = 3000
const GIVE_UP_AFTER_MS = 120_000 // a cold start on Render's free tier takes about 30-60 s

// Pings /api/health on load. The free backend sleeps when idle; this wakes it and says so.
export default function ServerBanner() {
  // checking -> (waking) -> ready, or -> down after GIVE_UP_AFTER_MS
  const [status, setStatus] = useState('checking')
  const [attempt, setAttempt] = useState(0) // bumped by Retry to start the effect again

  useEffect(() => {
    const controller = new AbortController() // cancels the fetch if the component goes away
    const started = Date.now()
    let retryTimer

    const showBanner = setTimeout(() => setStatus((s) => (s === 'checking' ? 'waking' : s)), SHOW_AFTER_MS)

    async function ping() {
      try {
        await health(controller.signal)
        setStatus('ready')
      } catch (error) {
        if (error.name === 'AbortError') return
        if (Date.now() - started > GIVE_UP_AFTER_MS) setStatus('down')
        else retryTimer = setTimeout(ping, RETRY_EVERY_MS)
      }
    }
    ping()

    // Cleanup: runs when the component unmounts or before the effect re-runs (Retry).
    return () => {
      controller.abort()
      clearTimeout(showBanner)
      clearTimeout(retryTimer)
    }
  }, [attempt])

  if (status === 'checking' || status === 'ready') return null

  return (
    // role="status" + aria-live: screen readers announce the change without moving focus.
    <div role="status" aria-live="polite"
      className={`border-b px-4 py-2 text-sm ${status === 'down'
        ? 'border-danger/30 bg-danger-soft text-danger'
        : 'border-line bg-notice text-ink'}`}>
      <div className="mx-auto flex max-w-md items-center justify-between gap-3">
        {status === 'waking' ? (
          <p>Waking up the server. This can take about 30 seconds…</p>
        ) : (
          <>
            <p>The server isn't responding.</p>
            <button type="button"
              onClick={() => { setStatus('checking'); setAttempt((n) => n + 1) }}
              className="rounded-md border border-danger/40 px-3 py-1 font-medium hover:bg-raised focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-danger">
              Retry
            </button>
          </>
        )}
      </div>
    </div>
  )
}
