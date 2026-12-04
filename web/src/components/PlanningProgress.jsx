// A turn's live progress: a glass card of stages driven by the turn's real step events (progress.js),
// the busy note after STALL_MS without a step, and the raw steps folded inside for transparency.
// The rows are plain text; one visually hidden role="status" line announces the current stage.
import { Check } from 'lucide-react'
import { useEffect, useState } from 'react'
import { rowsOf, watchStall } from '../progress.js'
import { VehicleIcon } from './icons.jsx'

const STALL_NOTE = 'Our AI is busy — still trying…'

const STATUS_TEXT = { done: 'done', skipped: 'not needed', stopped: 'stopped' }

function Row({ row }) {
  const active = row.status === 'active'
  const quiet = row.status === 'skipped' || row.status === 'stopped'
  return (
    // Active: a soft accent tint, accent-text label and a 2px accent edge (every row keeps the edge's space).
    <li className={`flex items-start gap-3 rounded-xl border-l-2 px-3 py-2 ${active ? 'border-accent tint-strong text-accent-text motion-safe:animate-beacon' : 'border-transparent'}`}>
      <span className={`mt-0.5 shrink-0 ${quiet ? 'text-muted' : 'text-accent-text'}`}>
        <VehicleIcon name={row.icon} />
      </span>
      <span className="min-w-0 flex-1">
        <span className={`block text-sm font-medium ${quiet ? 'text-muted' : ''}`}>{row.label}</span>
        {row.sub && <span className="block text-xs">{row.sub}</span>}
      </span>
      {row.status === 'done' && (
        <span className="flex shrink-0 items-center gap-1 text-xs text-muted">
          <Check aria-hidden="true" className="size-4 text-accent-text" />done
        </span>
      )}
      {quiet && <span className="shrink-0 text-xs text-muted">{STATUS_TEXT[row.status]}</span>}
    </li>
  )
}

// What the hidden status line says.
function announcement(rows, status) {
  if (status === 'stopped') return 'Stopped'
  if (status === 'done') return 'All steps done'
  const at = rows.findIndex((r) => r.status === 'active')
  return at === -1 ? '' : `Step ${at + 1} of ${rows.length}: ${rows[at].label}`
}

export default function PlanningProgress({ progress, steps, pending }) {
  // Which step the stall timer fired on. A new step (or the turn ending) restarts it, and the note only
  // shows while that same step is still the latest, so the next event removes it.
  const [stalledAt, setStalledAt] = useState(null)
  useEffect(() => {
    if (!pending) return
    return watchStall(() => setStalledAt(steps.length))
  }, [steps.length, pending])
  const stalled = pending && stalledAt === steps.length

  if (!progress) return null // a seeded message (opened trip) has no turn behind it
  const rows = rowsOf(progress)
  // No route yet: one quiet line. Clarify / unchanged / unknown turns show nothing, just the reply.
  if (!rows && !(progress.route === null && pending)) return null

  // Everything sits on glass: the chat column can scroll over the hills, where muted text fails on its own.
  return (
    <section aria-label="Planning progress" className="glass rounded-2xl p-2 motion-safe:animate-arrive">
      {rows ? (
        <>
          <p role="status" className="sr-only">{announcement(rows, progress.status)}</p>
          <ol className="space-y-1">{rows.map((row) => <Row key={row.key} row={row} />)}</ol>
        </>
      ) : (
        <p className="px-3 py-2 text-sm text-muted">{progress.waking ? 'Waking up the server…' : 'Reading your trip…'}</p>
      )}
      {stalled && <p role="status" className="px-3 py-1 text-xs text-muted">{STALL_NOTE}</p>}
      {rows && steps.length > 0 && (
        <details className="px-3 pt-1 pb-1 text-xs text-muted">
          <summary className="cursor-pointer select-none rounded-sm focus-visible:outline-2 focus-visible:outline-accent">
            {steps.length === 1 ? '1 step' : `${steps.length} steps`}
          </summary>
          <ol className="mt-1 ml-4 list-decimal space-y-0.5">
            {steps.map((step, i) => <li key={i}>{step}</li>)}
          </ol>
        </details>
      )}
    </section>
  )
}
