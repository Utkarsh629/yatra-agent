// The cold-start splash (splash.js decides when): the Scene, a drop that lands on the railway, then the planning
// vehicles looping along it, and one status line. When the server answers, the vehicle rises and becomes the
// wordmark, and the splash fades. Short (a later slow load this session) and reduced motion: the wordmark and the
// status line only. The app underneath is inert while this shows (App).
import { useEffect, useState } from 'react'
import { VehicleIcon } from './icons.jsx'
import Scene from './Scene.jsx'

export const WAKING_TEXT = 'Waking up the server — this can take up to a minute the first time.'
const LOOP = ['train', 'flight', 'boat', 'bus']
const DROP_MS = 900
const CROSS_MS = 1600
const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

function WordmarkBig({ grow }) {
  return (
    <p className={`font-heading text-[64px] leading-none sm:text-[88px] ${grow ? 'motion-safe:animate-splash-grow' : ''}`}>
      <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span>tra</span>
      <span className="sr-only">Yatra</span>
    </p>
  )
}

// Drop first, then one vehicle per crossing: a new key per crossing restarts the crossing and the swap.
function RailShow({ ending }) {
  const [crossing, setCrossing] = useState(-1) // -1: the drop
  useEffect(() => {
    if (ending) return // keep the current vehicle where it is; it rises from there
    const timer = setTimeout(() => setCrossing((n) => n + 1), crossing < 0 ? DROP_MS : CROSS_MS)
    return () => clearTimeout(timer)
  }, [crossing, ending])

  if (crossing < 0) {
    return (
      <div className="absolute bottom-0 left-1/2 size-10 -translate-x-1/2 text-accent">
        <span className="absolute inset-x-0 bottom-0 mx-auto size-10 rounded-full border-2 border-accent opacity-0 animate-splash-ripple" />
        <span className="block origin-bottom animate-splash-drop"><VehicleIcon name="drop" className="size-10" /></span>
      </div>
    )
  }
  return (
    <div key={crossing} className={`absolute bottom-0 size-10 -translate-x-1/2 text-accent animate-splash-cross ${ending ? '[animation-play-state:paused]' : ''}`}>
      <span className={`block origin-bottom ${ending ? 'animate-splash-lift' : 'animate-swap'}`}>
        <VehicleIcon name={LOOP[crossing % LOOP.length]} className="size-10" />
      </span>
    </div>
  )
}

// phase: waiting | ending | down (splash.js). full: the drop and the vehicles (first slow load this session).
// reduced: prefers-reduced-motion. onRetry: the down card's Try again.
export default function Splash({ phase, full, reduced, onRetry }) {
  const moving = full && !reduced
  const ending = phase === 'ending'
  return (
    <div className={`fixed inset-0 z-50 bg-sky ${ending && !reduced ? 'animate-splash-out' : ''}`}>
      <Scene orbShowFrom="">{moving && phase !== 'down' && <RailShow ending={ending} />}</Scene>

      {/* The wordmark: from the start when nothing moves; otherwise it grows out of the rising vehicle. */}
      <div className="absolute inset-x-0 top-[38%] flex -translate-y-1/2 justify-center">
        {(!moving || ending) && phase !== 'down' && <WordmarkBig grow={moving && ending} />}
      </div>

      {phase === 'down' ? (
        <div className="absolute inset-x-4 top-1/2 mx-auto max-w-md -translate-y-1/2">
          <section aria-label="The server isn't responding" className="glass rounded-2xl rounded-bl-sm px-4 py-3">
            <h2 className="text-xl leading-tight text-accent-text">The server isn't responding</h2>
            <p className="mt-1">It may still be starting up. Try again in a moment.</p>
            <button type="button" onClick={onRetry}
              className={`mt-3 min-h-11 rounded-xl bg-btn px-4 font-medium text-btn-text hover:opacity-90 ${focusRing}`}>
              Try again
            </button>
          </section>
        </div>
      ) : (
        // Above the hills (they start ~30% up the screen).
        <div className="absolute inset-x-4 bottom-[36%] flex justify-center">
          <p role="status" className="glass rounded-full px-4 py-2 text-center text-sm text-text">{WAKING_TEXT}</p>
        </div>
      )}
    </div>
  )
}
