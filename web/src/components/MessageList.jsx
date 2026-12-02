import { useEffect, useRef } from 'react'

// RULE: every text here comes from the server or the model. It is rendered as React text
// (escaped), never as HTML. whitespace-pre-wrap keeps the replies' line breaks and numbered lists.

function Steps({ steps, pending }) {
  if (pending && steps.length === 0) return <p className="text-sm text-muted">Working…</p>
  if (steps.length === 0) return null
  return (
    // open while the turn runs; folded afterwards (the user can still open it).
    <details open={pending} className="text-sm text-muted">
      <summary className="cursor-pointer select-none rounded-sm focus-visible:outline-2 focus-visible:outline-accent">
        {pending ? 'Working' : `${steps.length} ${steps.length === 1 ? 'step' : 'steps'}`}
      </summary>
      {/* aria-live="off": screen readers hear the finished reply, not every step */}
      <ol aria-live="off" className="mt-2 space-y-1 border-l border-line pl-3">
        {steps.map((step, i) => (
          <li key={i} className="flex items-center gap-2">
            {pending && i === steps.length - 1 && (
              <span aria-hidden="true" className="size-1.5 shrink-0 rounded-full bg-accent motion-safe:animate-pulse" />
            )}
            {step}
          </li>
        ))}
      </ol>
    </details>
  )
}

function Candidates({ candidates, disabled, onPick }) {
  return (
    <ul className="mt-3 grid gap-2 sm:grid-cols-2" aria-label="Pick a destination">
      {candidates.map((c) => (
        <li key={c.name}>
          <button type="button" disabled={disabled} onClick={() => onPick(c.name)}
            className="flex w-full flex-col items-start rounded-md border border-line bg-surface px-3 py-2 text-left hover:border-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60">
            <span className="font-medium">{c.name}</span>
            <span className="text-sm text-muted">{c.state} · {c.type}</span>
            <span className="mt-1 text-sm font-medium text-accent">Plan this trip</span>
          </button>
        </li>
      ))}
    </ul>
  )
}

// A turn that produced a plan shows this short card instead of the long plan text: the full plan
// lives in the plan panel. Each card keeps its own plan, so older plans can be reopened.
function PlanCard({ plan, shown, onShow }) {
  const { destination, cost } = plan.itinerary
  return (
    <div className="rounded-md border border-line bg-raised px-3 py-2">
      <p className="font-medium">
        {destination}: {cost.days}-day plan for {cost.people}
      </p>
      {plan.unfixable && plan.unfixable_text && <p className="text-sm">{plan.unfixable_text.headline}</p>}
      <p className="text-sm text-muted first-letter:uppercase">{plan.cost_text}</p>
      <button type="button" onClick={onShow}
        className="mt-2 inline-flex items-center gap-1 rounded-md bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent hover:bg-accent/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
        View plan<span aria-hidden="true">→</span>
      </button>
      {/* On wide screens the panel is already visible; say which card it is showing. */}
      {shown && <span className="ml-2 hidden text-xs text-muted lg:inline">Shown on the right</span>}
    </div>
  )
}

export default function MessageList({ messages, streaming, shownPlanId, onPick, onShowPlan }) {
  const endRef = useRef(null)

  // Keep the newest content in view as messages and steps arrive.
  useEffect(() => {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    endRef.current?.scrollIntoView({ block: 'end', behavior: reduceMotion ? 'auto' : 'smooth' })
  }, [messages])

  return (
    // role="log": new entries are announced; aria-busy holds them until the turn has finished.
    <div role="log" aria-label="Conversation" aria-busy={streaming} className="space-y-4">
      {messages.map((m) =>
        m.role === 'user' ? (
          <div key={m.id} className="ml-auto max-w-[85%] rounded-md bg-accent px-3 py-2 text-surface">
            <span className="sr-only">You: </span>
            <p className="whitespace-pre-wrap break-words">{m.text}</p>
          </div>
        ) : (
          <div key={m.id} className="space-y-2">
            <span className="sr-only">Yatra: </span>
            <Steps steps={m.steps} pending={m.pending} />
            {m.plan ? (
              <PlanCard plan={m.plan} shown={m.id === shownPlanId} onShow={() => onShowPlan(m.id)} />
            ) : m.text && (
              <div className={m.error
                ? 'rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-danger'
                : m.info
                  ? 'rounded-md border border-line bg-notice px-3 py-2 text-ink' // same as the waking banner
                  : 'rounded-md border border-line bg-raised px-3 py-2'}>
                <p className="whitespace-pre-wrap break-words">{m.text}</p>
                {m.candidates?.length > 0 && (
                  <Candidates candidates={m.candidates} disabled={streaming} onPick={onPick} />
                )}
              </div>
            )}
          </div>
        ),
      )}
      <div ref={endRef} />
    </div>
  )
}
