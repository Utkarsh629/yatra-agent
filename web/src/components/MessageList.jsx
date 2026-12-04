import { useEffect, useRef } from 'react'
import { FOLLOW_UPS, clarifyParts } from '../chatTurn.js'
import ErrorCard from './ErrorCard.jsx'
import PickCards from './PickCards.jsx'
import PlanningProgress from './PlanningProgress.jsx'

// RULE: every text here comes from the server or the model. It is rendered as React text
// (escaped), never as HTML. whitespace-pre-wrap keeps the replies' line breaks and numbered lists.
// Everything sits on glass (or the bubble colour): the column scrolls over the hills, where muted text
// on its own would fail contrast.

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'
const assistantCard = 'glass rounded-2xl rounded-bl-sm p-4' // tail corner bottom-left

// A turn that produced a plan shows this short card instead of the long plan text: the full plan
// lives in the plan panel. Each card keeps its own plan, so older plans can be reopened.
function PlanCard({ plan, shown, onShow }) {
  const { destination, cost } = plan.itinerary
  return (
    <div className={assistantCard}>
      <p className="font-heading text-xl leading-tight">
        {destination}: {cost.days}-day plan for {cost.people}
      </p>
      {plan.unfixable && plan.unfixable_text && <p className="mt-1 text-sm">{plan.unfixable_text.headline}</p>}
      <p className="mt-1 text-sm text-muted first-letter:uppercase">{plan.cost_text}</p>
      {/* From lg the panel sits beside the chat: the card it is showing needs no button. Older cards keep theirs,
          to bring their plan back. Below lg it always scrolls to the plan. */}
      <button type="button" onClick={onShow}
        className={`mt-2 inline-flex min-h-11 items-center gap-1 rounded-xl tint-soft px-4 text-sm font-medium text-accent-text hover:tint-strong ${focusRing} ${shown ? 'lg:hidden' : ''}`}>
        View plan<span aria-hidden="true">→</span>
      </button>
    </div>
  )
}

// Route "clarify": the reply's questions as a list. The composer has the focus (ChatPanel), ready for the answer.
export function ClarifyCard({ text }) {
  const { intro, questions } = clarifyParts(text)
  return (
    <section aria-label="A few quick questions" className={assistantCard}>
      <h2 className="text-xl leading-tight">A few quick questions</h2>
      {intro.map((line, i) => <p key={i} className="mt-1 text-sm text-muted">{line}</p>)}
      {questions.length > 0 && (
        <ul className="mt-2 list-disc space-y-1 pl-6">
          {questions.map((q, i) => <li key={i}>{q}</li>)}
        </ul>
      )}
    </section>
  )
}

export function FollowUps({ onSend }) {
  return (
    <ul aria-label="Change this plan" className="flex flex-wrap gap-2">
      {FOLLOW_UPS.map((text) => (
        <li key={text}>
          <button type="button" onClick={() => onSend(text)}
            className={`glass min-h-11 rounded-full px-4 text-sm text-text hover:bg-glass-solid ${focusRing}`}>
            {text}
          </button>
        </li>
      ))}
    </ul>
  )
}

function AssistantContent({ m, latest, streaming, shownPlanId, onPick, onShowPlan, onSend, onRetry }) {
  if (m.plan) {
    return (
      <>
        <PlanCard plan={m.plan} shown={m.id === shownPlanId} onShow={() => onShowPlan(m.id)} />
        {latest && !streaming && <FollowUps onSend={onSend} />}
      </>
    )
  }
  // The cards carry everything the numbered reply said, so the long text isn't shown.
  if (m.picks?.picks.length > 0) return <PickCards picks={m.picks} disabled={streaming} onPick={onPick} />
  if (!m.text) return null
  // onRetry: only on the newest turn, and not while another runs.
  if (m.error) return <ErrorCard message={m} onRetry={latest ? onRetry : null} disabled={streaming} tail />
  if (m.progress?.route === 'clarify') return <ClarifyCard text={m.text} />
  // info: the daily limit, an opened trip's note. Plain replies: the same glass, full-contrast text.
  return (
    <div className={assistantCard}>
      <p className={`whitespace-pre-wrap break-words ${m.info ? 'text-sm' : ''}`}>{m.text}</p>
    </div>
  )
}

export default function MessageList({ messages, streaming, shownPlanId, onPick, onShowPlan, onSend, onRetry }) {
  const endRef = useRef(null)

  // Keep the newest content in view as messages and steps arrive.
  useEffect(() => {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    endRef.current?.scrollIntoView({ block: 'end', behavior: reduceMotion ? 'auto' : 'smooth' })
  }, [messages])

  const latestId = messages.at(-1)?.id
  return (
    // role="log": new entries are announced. No aria-busy: it would hold back the progress card's status line.
    <div role="log" aria-label="Conversation" className="space-y-4">
      {messages.map((m) =>
        m.role === 'user' ? (
          // The bubble colour, tail corner bottom-right. Slides in from the right.
          <div key={m.id}
            className="ml-auto max-w-[75%] rounded-2xl rounded-br-sm border border-bubble-line bg-bubble px-4 py-2 text-text sm:max-w-[60%] motion-safe:animate-from-right">
            <span className="sr-only">You: </span>
            <p className="whitespace-pre-wrap break-words">{m.text}</p>
          </div>
        ) : (
          <div key={m.id} className="space-y-2">
            <span className="sr-only">Yatra: </span>
            <PlanningProgress progress={m.progress} steps={m.steps} pending={m.pending} planned={Boolean(m.plan)} />
            <AssistantContent m={m} latest={m.id === latestId} streaming={streaming} shownPlanId={shownPlanId}
              onPick={onPick} onShowPlan={onShowPlan} onSend={onSend} onRetry={onRetry} />
          </div>
        ),
      )}
      <div ref={endRef} />
    </div>
  )
}
