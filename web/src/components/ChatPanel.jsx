import { useEffect, useRef, useState } from 'react'
import { ApiError, endsSession, streamChat } from '../api.js'
import Composer from './Composer.jsx'
import ItineraryPanel from './ItineraryPanel.jsx'
import MessageList from './MessageList.jsx'
import Scene from './Scene.jsx'

const DROPPED = 'The connection dropped before the answer arrived. Send your message again to continue this chat.'

const EXAMPLES = [
  'Hill station in December for 4 of us from Delhi, budget ₹60k',
  'Goa jaana hai 4 din, budget 30k, 2 log, Mumbai se',
]

// An opened saved trip starts the chat with a note and its plan; the server thread carries the rest.
function seedMessages(trip) {
  if (!trip) return []
  const saved = new Date(trip.created_at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })
  return [
    { id: 'opened-note', role: 'assistant', steps: [], info: true,
      text: `Opened your saved trip from ${saved}. Earlier messages aren't shown; anything you send continues this chat.` },
    { id: trip.id, role: 'assistant', text: '', steps: [], plan: trip.plan },
  ]
}

// Owns one chat: its messages, its server thread id, the turn in progress, and which plan is shown.
// Wide screens (lg) show the chat and the plan side by side; narrow ones switch between them.
// App remounts it (a new `key`) for "New chat", which resets all of this state.
export default function ChatPanel({ token, initialTrip, theme, onToggleTheme, onUnauthorized, onOpenTrips }) {
  // useState(() => ...) runs once: an opened trip seeds the chat only when the panel is created.
  const [messages, setMessages] = useState(() => seedMessages(initialTrip))
  const [draft, setDraft] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [shownPlanId, setShownPlanId] = useState(initialTrip?.id ?? null) // the turn whose plan the panel shows
  const [view, setView] = useState(initialTrip ? 'plan' : 'chat') // narrow screens only: 'chat' or 'plan'
  // Refs hold values that must not trigger a re-render: the thread id is only read when sending.
  const threadId = useRef(initialTrip?.thread_id ?? null) // an opened trip continues its own chat
  const controller = useRef(null)
  const inputRef = useRef(null)
  const planHeadingRef = useRef(null)

  // Leaving the chat (log out, new chat) cancels a turn still streaming.
  useEffect(() => () => controller.current?.abort(), [])

  // Change one message by id. setMessages(fn) gets the latest list, even between quick events.
  function updateTurn(id, change) {
    setMessages((list) => list.map((m) => (m.id === id ? { ...m, ...change(m) } : m)))
  }

  async function send(text) {
    const message = text.trim()
    if (!message || streaming) return
    const turnId = crypto.randomUUID()
    setMessages((list) => [
      ...list,
      { id: crypto.randomUUID(), role: 'user', text: message },
      { id: turnId, role: 'assistant', text: '', steps: [], picks: null, pending: true },
    ])
    setDraft('')
    setStreaming(true)
    controller.current = new AbortController()
    let answered = false

    try {
      const events = await streamChat({ token, message, threadId: threadId.current, signal: controller.current.signal })
      for await (const { event, data } of events) {
        if (event === 'thread') threadId.current = data
        else if (event === 'step') updateTurn(turnId, (m) => ({ steps: [...m.steps, data] }))
        else if (event === 'reply') {
          answered = true
          updateTurn(turnId, (m) => ({ text: m.text ? `${m.text}\n\n${data}` : data }))
        } else if (event === 'candidates') updateTurn(turnId, () => ({ picks: data })) // picks + note, footnote, assumptions
        else if (event === 'itinerary') {
          updateTurn(turnId, () => ({ plan: data })) // each turn keeps its own plan
          setShownPlanId(turnId) // a new plan replaces the one in the panel
        }
        else if (event === 'error') {
          answered = true
          updateTurn(turnId, () => ({ text: data, error: true }))
        }
        // 'route' is only for the server's daily count.
      }
      if (!answered) updateTurn(turnId, () => ({ text: DROPPED, error: true })) // the stream just ended
    } catch (error) {
      if (error.name === 'AbortError') return // we cancelled it; this chat is going away
      if (endsSession(error)) {
        onUnauthorized(error) // expired token or access removed: back to sign-in
        return
      }
      let text = error instanceof ApiError && error.status !== 0 ? error.message : DROPPED
      if (error instanceof ApiError && error.status === 403) {
        threadId.current = null
        text = 'That chat belongs to another name, so this message starts a new chat. Send it again.'
      }
      // Any other failure keeps threadId: resending continues the same chat on the server.
      // The daily limit isn't a fault, so it gets the amber info style instead of red.
      const limit = error instanceof ApiError && error.status === 429
      updateTurn(turnId, () => (limit ? { text, info: true } : { text, error: true }))
    } finally {
      // Runs after return too. If the chat was unmounted these updates are simply ignored.
      updateTurn(turnId, () => ({ pending: false }))
      setStreaming(false)
    }
  }

  // requestAnimationFrame: focus after React has shown the new view (a hidden element can't take focus).
  function showPlan(turnId) {
    setShownPlanId(turnId)
    setView('plan')
    requestAnimationFrame(() => planHeadingRef.current?.focus())
  }

  function backToChat() {
    setView('chat')
    requestAnimationFrame(() => inputRef.current?.focus())
  }

  const shownPlan = messages.find((m) => m.id === shownPlanId)?.plan

  // Put the cursor back in the box once a turn finishes.
  useEffect(() => {
    if (!streaming) inputRef.current?.focus()
  }, [streaming])

  // An opened trip lands focus on its plan instead (this effect runs after the one above).
  useEffect(() => {
    if (initialTrip) planHeadingRef.current?.focus()
  }, [initialTrip])

  return (
    // Two columns from lg up. Below that, `view` hides one with CSS (not unmounting it), so a turn
    // keeps streaming and the draft survives while the plan is open.
    <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:items-start lg:gap-8">
      {/* Open sky until the first message: then the orb is decoration and the header toggle is the control. */}
      <Scene theme={theme} onToggleTheme={onToggleTheme} interactive={messages.length === 0} />
      <div className={`${view === 'plan' ? 'hidden' : 'flex'} flex-col gap-6 lg:flex`}>
        {messages.length === 0 ? (
          <section aria-labelledby="start-heading" className="space-y-3">
            <h2 id="start-heading" className="text-lg font-medium">Where do you want to go?</h2>
            <p className="text-muted">
              Say who's travelling, from where, your budget and the kind of place. English or Hinglish both work.
            </p>
            <p id="examples-label" className="pt-2 text-sm font-medium text-muted">Try:</p>
            {/* Full width on mobile; from sm up each button is only as wide as its text. */}
            <ul aria-labelledby="examples-label" className="flex flex-col gap-2 sm:items-start">
              {EXAMPLES.map((example) => (
                <li key={example} className="w-full sm:w-auto">
                  <button type="button" onClick={() => { setDraft(example); inputRef.current?.focus() }}
                    className="flex w-full items-center justify-between gap-3 rounded-md bg-accent/10 px-3 py-2 text-left text-sm text-ink transition-colors hover:bg-accent/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:w-auto">
                    {example}
                    <span aria-hidden="true" className="text-accent-text">→</span>
                  </button>
                </li>
              ))}
            </ul>
            <p className="pt-2 text-sm text-muted">
              Or{' '}
              <button type="button" onClick={onOpenTrips}
                className="rounded-sm font-medium text-accent-text underline underline-offset-2 hover:text-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
                open a saved trip
              </button>
            </p>
          </section>
        ) : (
          <MessageList messages={messages} streaming={streaming} shownPlanId={shownPlanId}
            onPick={(name) => send(`Plan a trip to ${name}`)} onShowPlan={showPlan} />
        )}
        <Composer value={draft} onChange={setDraft} onSend={() => send(draft)}
          disabled={streaming} inputRef={inputRef} />
      </div>

      {/* The plan column scrolls on its own beside the chat; tabIndex 0 lets keyboard users scroll it. */}
      <aside aria-label="Trip plan" tabIndex={0}
        className={`${view === 'plan' ? 'block' : 'hidden'} pb-8 focus-visible:outline-2 focus-visible:outline-accent lg:sticky lg:top-4 lg:block lg:max-h-[calc(100dvh-2rem)] lg:overflow-y-auto lg:pr-2`}>
        <button type="button" onClick={backToChat}
          className="mb-4 rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-raised focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent lg:hidden">
          <span aria-hidden="true">← </span>Back to chat
        </button>
        {shownPlan ? (
          <ItineraryPanel plan={shownPlan} headingRef={planHeadingRef} />
        ) : (
          <p className="rounded-md border border-dashed border-line p-6 text-center text-muted">
            Your day-by-day plan will appear here.
          </p>
        )}
      </aside>
    </div>
  )
}
