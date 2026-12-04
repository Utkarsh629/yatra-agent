import { useEffect, useRef } from 'react'
import PickCards from './PickCards.jsx'
import PlanningProgress from './PlanningProgress.jsx'

// RULE: every text here comes from the server or the model. It is rendered as React text
// (escaped), never as HTML. whitespace-pre-wrap keeps the replies' line breaks and numbered lists.

// A turn that produced a plan shows this short card instead of the long plan text: the full plan
// lives in the plan panel. Each card keeps its own plan, so older plans can be reopened.
function PlanCard({ plan, shown, onShow }) {
  const { destination, cost } = plan.itinerary
  return (
    <div className="rounded-md border border-line bg-raised px-3 py-2">
      <p className="font-heading text-lg font-semibold">
        {destination}: {cost.days}-day plan for {cost.people}
      </p>
      {plan.unfixable && plan.unfixable_text && <p className="text-sm">{plan.unfixable_text.headline}</p>}
      <p className="text-sm text-muted first-letter:uppercase">{plan.cost_text}</p>
      <button type="button" onClick={onShow}
        className="mt-2 inline-flex items-center gap-1 rounded-md bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent-text hover:bg-accent/15 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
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
    // role="log": new entries are announced. No aria-busy: it would hold back the progress card's status line.
    <div role="log" aria-label="Conversation" className="space-y-4">
      {messages.map((m) =>
        m.role === 'user' ? (
          // Narrow and lightly tinted: the assistant's content is the focus. Slides in from the right.
          <div key={m.id} className="ml-auto max-w-[75%] rounded-md bg-accent/10 px-3 py-2 text-ink sm:max-w-[60%] motion-safe:animate-from-right">
            <span className="sr-only">You: </span>
            <p className="whitespace-pre-wrap break-words">{m.text}</p>
          </div>
        ) : (
          <div key={m.id} className="space-y-2">
            <span className="sr-only">Yatra: </span>
            <PlanningProgress progress={m.progress} steps={m.steps} pending={m.pending} />
            {m.plan ? (
              <PlanCard plan={m.plan} shown={m.id === shownPlanId} onShow={() => onShowPlan(m.id)} />
            ) : m.picks?.picks.length > 0 ? (
              // The cards carry everything the numbered reply said, so the long text isn't shown.
              <PickCards picks={m.picks} disabled={streaming} onPick={onPick} />
            ) : m.text && (
              <div className={m.error
                ? 'rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-danger'
                : m.info
                  ? 'rounded-md border border-line bg-notice px-3 py-2 text-ink' // same as the waking banner
                  : 'rounded-md border border-line bg-raised px-3 py-2'}>
                <p className="whitespace-pre-wrap break-words">{m.text}</p>
              </div>
            )}
          </div>
        ),
      )}
      <div ref={endRef} />
    </div>
  )
}
