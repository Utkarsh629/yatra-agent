import { useEffect, useRef, useState } from 'react'
import { ApiError, streamChat } from '../api.js'
import Composer from './Composer.jsx'
import MessageList from './MessageList.jsx'

const DROPPED = 'The connection dropped before the answer arrived. Send your message again to continue this chat.'

const EXAMPLES = [
  'Hill station in December for 4 of us from Delhi, budget ₹60k',
  'Goa jaana hai 4 din, budget 30k, 2 log, Mumbai se',
]

// Owns one chat: its messages, its server thread id, and the turn in progress.
// App remounts it (a new `key`) for "New chat", which resets all of this state.
export default function ChatPanel({ token, onUnauthorized }) {
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')
  const [streaming, setStreaming] = useState(false)
  // Refs hold values that must not trigger a re-render: the thread id is only read when sending.
  const threadId = useRef(null)
  const controller = useRef(null)
  const inputRef = useRef(null)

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
      { id: turnId, role: 'assistant', text: '', steps: [], candidates: null, pending: true },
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
        } else if (event === 'candidates') updateTurn(turnId, () => ({ candidates: data }))
        else if (event === 'error') {
          answered = true
          updateTurn(turnId, () => ({ text: data, error: true }))
        }
        // 'route' is for the server's daily count; 'itinerary' gets its own panel in step 25.
      }
      if (!answered) updateTurn(turnId, () => ({ text: DROPPED, error: true })) // the stream just ended
    } catch (error) {
      if (error.name === 'AbortError') return // we cancelled it; this chat is going away
      if (error instanceof ApiError && error.status === 401) {
        onUnauthorized() // expired or invalid token: back to sign-in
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

  // Put the cursor back in the box once a turn finishes.
  useEffect(() => {
    if (!streaming) inputRef.current?.focus()
  }, [streaming])

  return (
    <div className="flex flex-col gap-6">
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
                  <span aria-hidden="true" className="text-accent">→</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ) : (
        <MessageList messages={messages} streaming={streaming}
          onPick={(name) => send(`Plan a trip to ${name}`)} />
      )}
      <Composer value={draft} onChange={setDraft} onSend={() => send(draft)}
        disabled={streaming} inputRef={inputRef} />
    </div>
  )
}
