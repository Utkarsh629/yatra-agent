// The agent's steps as stations on a train route: a vertical line, one dot per step.
// Passed stations are teal; the current one (while the turn runs) is marigold with a soft glow.
// Every animation sits behind motion-safe:, so "reduce motion" users get a still timeline.
import { useEffect, useState } from 'react'

// No new step for this long: the server is working through a slow provider and its fallbacks.
export const STALL_MS = 45_000
const STALL_NOTE = 'Our AI is busy — still trying…'

function Station({ text, current, note }) {
  return (
    <li className="relative pb-3 pl-6 last:pb-0 motion-safe:animate-arrive">
      {/* The dot sits on the route line (drawn by the <ol>'s left border); decorative, so hidden. */}
      <span aria-hidden="true"
        className={`absolute top-1 -left-[6px] size-2.5 rounded-full border-2 ${current
          ? 'border-marigold-strong bg-marigold motion-safe:animate-station'
          : 'border-accent bg-accent'}`} />
      <span className={current ? 'font-medium text-marigold-ink' : undefined}>{text}</span>
      {current && <span className="sr-only"> (in progress)</span>}
      {/* role="status": announced once, though the step list itself is aria-live="off" */}
      {note && <span role="status" className="block text-xs text-muted">{note}</span>}
    </li>
  )
}

export default function StepsTimeline({ steps, pending }) {
  // Which step the stall timer fired on. A new step (or the turn ending) restarts the timer, and the
  // note only shows while that same step is still the current one, so the next event removes it.
  const [stalledAt, setStalledAt] = useState(null)
  useEffect(() => {
    if (!pending) return
    const timer = setTimeout(() => setStalledAt(steps.length), STALL_MS)
    return () => clearTimeout(timer)
  }, [steps.length, pending])
  const stalled = pending && stalledAt === steps.length

  if (pending && steps.length === 0) return <p className="text-sm text-muted">Working…</p>
  if (steps.length === 0) return null
  return (
    // open while the turn runs; folded into "N steps" afterwards (the user can still open it).
    <details open={pending} className="text-sm text-muted">
      <summary className="cursor-pointer select-none rounded-sm focus-visible:outline-2 focus-visible:outline-accent">
        {pending ? 'On the way' : `${steps.length} ${steps.length === 1 ? 'step' : 'steps'}`}
      </summary>
      {/* aria-live="off": screen readers hear the finished reply, not every step */}
      <ol aria-live="off" className="mt-2 ml-1.5 border-l-2 border-line">
        {steps.map((step, i) => (
          <Station key={i} text={step} current={pending && i === steps.length - 1}
            note={stalled && i === steps.length - 1 ? STALL_NOTE : null} />
        ))}
      </ol>
    </details>
  )
}
