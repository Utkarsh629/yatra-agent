import { useEffect, useRef, useState } from 'react'
import { ApiError, endsSession, streamChat } from '../api.js'
import { initialProgress, progressReducer } from '../progress.js'
import Composer from './Composer.jsx'
import ItineraryPanel from './ItineraryPanel.jsx'
import Header from './Header.jsx'
import MessageList from './MessageList.jsx'
import RailVehicle from './RailVehicle.jsx'
import Scene from './Scene.jsx'
import TripSkeleton from './TripSkeleton.jsx'
import Welcome from './Welcome.jsx'

const LEAVE_MS = 550 // Welcome's exit on the first send (index.css: lift, sink, slide-away)

const DROPPED = 'The connection dropped before the answer arrived. Send your message again to continue this chat.'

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
// It also draws the screen's Scene and Header, because both depend on whether the chat is still empty.
// header: Header's props (name, onNewChat, onLogOut, theme…); onOpenTrips is shared with it.
export default function ChatPanel({ token, initialTrip, header, onUnauthorized, onOpenTrips }) {
  // useState(() => ...) runs once: an opened trip seeds the chat only when the panel is created.
  const [messages, setMessages] = useState(() => seedMessages(initialTrip))
  const [draft, setDraft] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [shownPlanId, setShownPlanId] = useState(initialTrip?.id ?? null) // the turn whose plan the panel shows
  const [view, setView] = useState(initialTrip ? 'plan' : 'chat') // narrow screens only: 'chat' or 'plan'
  const [leaving, setLeaving] = useState(false) // Welcome is playing its exit after the first send
  const [arrived, setArrived] = useState(false) // the chat replaced Welcome: the header wordmark pops in
  // Refs hold values that must not trigger a re-render: the thread id is only read when sending.
  const threadId = useRef(initialTrip?.thread_id ?? null) // an opened trip continues its own chat
  const controller = useRef(null)
  const inputRef = useRef(null)
  const planHeadingRef = useRef(null)
  const leaveTimer = useRef(null)

  // Leaving the chat (log out, new chat) cancels a turn still streaming.
  useEffect(() => () => {
    controller.current?.abort()
    clearTimeout(leaveTimer.current)
  }, [])

  // Change one message by id. setMessages(fn) gets the latest list, even between quick events.
  function updateTurn(id, change) {
    setMessages((list) => list.map((m) => (m.id === id ? { ...m, ...change(m) } : m)))
  }

  // Feed one event into a turn's planning progress (progress.js). Only real events move it.
  const advance = (id, action) => updateTurn(id, (m) => ({ progress: progressReducer(m.progress, action) }))

  // The first send from Welcome: keep Welcome on screen for its exit, then show the chat. The request
  // starts at once; events arriving meanwhile are kept. Reduced motion: straight to the chat.
  function leaveWelcome() {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setArrived(true)
      return
    }
    setLeaving(true)
    leaveTimer.current = setTimeout(() => {
      setLeaving(false)
      setArrived(true)
    }, LEAVE_MS)
  }

  async function send(text) {
    const message = text.trim()
    if (!message || streaming) return
    const turnId = crypto.randomUUID()
    if (messages.length === 0) leaveWelcome()
    setMessages((list) => [
      ...list,
      { id: crypto.randomUUID(), role: 'user', text: message },
      { id: turnId, role: 'assistant', text: '', steps: [], picks: null, pending: true, progress: initialProgress },
    ])
    setDraft('')
    setStreaming(true)
    controller.current = new AbortController()
    let answered = false

    try {
      const events = await streamChat({ token, message, threadId: threadId.current, signal: controller.current.signal })
      for await (const { event, data } of events) {
        if (event === 'thread') threadId.current = data
        else if (event === 'route') advance(turnId, { type: 'route', route: data }) // which stages to show
        else if (event === 'step') {
          updateTurn(turnId, (m) => ({ steps: [...m.steps, data] }))
          advance(turnId, { type: 'step', text: data })
        } else if (event === 'reply') {
          answered = true
          updateTurn(turnId, (m) => ({ text: m.text ? `${m.text}\n\n${data}` : data }))
          advance(turnId, { type: 'end' })
        } else if (event === 'candidates') updateTurn(turnId, () => ({ picks: data })) // picks + note, footnote, assumptions
        else if (event === 'itinerary') {
          updateTurn(turnId, () => ({ plan: data })) // each turn keeps its own plan
          setShownPlanId(turnId) // a new plan replaces the one in the panel
          advance(turnId, { type: 'end' })
        }
        else if (event === 'error') {
          answered = true
          updateTurn(turnId, () => ({ text: data, error: true }))
          advance(turnId, { type: 'error' })
        }
      }
      if (!answered) { // the stream just ended
        updateTurn(turnId, () => ({ text: DROPPED, error: true }))
        advance(turnId, { type: 'error' })
      }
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
      advance(turnId, { type: 'error' })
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
  // The latest turn with progress drives the railway vehicle; while it is a running plan turn, a skeleton
  // takes the trip panel. If it ends without an itinerary, shownPlanId never moved: the old plan returns.
  const turn = messages.findLast((m) => m.progress)
  const planRunning = Boolean(turn?.pending && turn.progress.route === 'plan')

  // Put the cursor back in the box once a turn finishes.
  useEffect(() => {
    if (!streaming) inputRef.current?.focus()
  }, [streaming])

  // An opened trip lands focus on its plan instead (this effect runs after the one above).
  useEffect(() => {
    if (initialTrip) planHeadingRef.current?.focus()
  }, [initialTrip])

  // Welcome replaces the columns until the first message (and while it plays its exit).
  const welcome = messages.length === 0 || leaving
  return (
    <>
      {/* The orb shows only where the content column clears it (Scene: Welcome 800px, chat 1120px). */}
      <Scene theme={header.theme} onToggleTheme={header.onToggleTheme}
        orbShowFrom={welcome ? 'min-[1280px]:block' : 'min-[1600px]:block'}>
        {!welcome && turn && <RailVehicle progress={turn.progress} />}
      </Scene>
      {/* Welcome shows the big wordmark, so the header's small one waits for the first message. */}
      <Header {...header} onOpenTrips={onOpenTrips} showWordmark={!welcome} popIn={arrived} />
      {welcome ? (
        <main>
          <Welcome draft={draft} onDraftChange={setDraft} onSend={send} sending={streaming || leaving}
            inputRef={inputRef} onOpenTrips={onOpenTrips} leaving={leaving} />
        </main>
      ) : (
        <main className="mx-auto max-w-6xl px-4 pt-6">
          {/* Two columns from lg up. Below that, `view` hides one with CSS (not unmounting it), so a turn
              keeps streaming and the draft survives while the plan is open. */}
          <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:items-start lg:gap-8">
            <div className={`${view === 'plan' ? 'hidden' : 'flex'} flex-col gap-6 lg:flex`}>
              <MessageList messages={messages} streaming={streaming} shownPlanId={shownPlanId}
                onPick={(name) => send(`Plan a trip to ${name}`)} onShowPlan={showPlan} />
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
              {planRunning ? (
                <TripSkeleton />
              ) : shownPlan ? (
                <ItineraryPanel plan={shownPlan} headingRef={planHeadingRef} />
              ) : (
                <p className="rounded-md border border-dashed border-line p-6 text-center text-muted">
                  Your day-by-day plan will appear here.
                </p>
              )}
            </aside>
          </div>
        </main>
      )}
    </>
  )
}
