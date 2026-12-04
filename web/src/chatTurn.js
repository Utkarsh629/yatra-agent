// One chat turn as data: how each server event changes the assistant's message, how a turn ends, and how a
// failure reads. ChatPanel and the dev replay (demo.js) both go through runTurn + applyEvent, so a replayed turn
// takes exactly the live path. Pure functions, so `node --test` covers them.
import { progressReducer } from './progress.js'

export const DROPPED = 'The connection dropped before the answer arrived. Send your message again to continue this chat.'
export const GENERIC_ERROR = 'Something went wrong on our side. Please try again.' // = yatra/events.py's last resort
const PROVIDERS_BUSY = /^Our AI providers are busy/ // yatra/events.py PROVIDERS_BUSY

// After a plan arrives: each chip sends its own text as the next message.
export const FOLLOW_UPS = ['Make it cheaper', 'Add a day', 'Slower pace']

const progress = (m, action) => (m.progress ? progressReducer(m.progress, action) : m.progress)

// One SSE event -> the assistant message after it. ("thread" is the caller's: it isn't part of the message.)
export function applyEvent(m, { event, data }) {
  switch (event) {
    case 'route': return { ...m, progress: progress(m, { type: 'route', route: data }) } // which stages to show
    case 'step': return { ...m, steps: [...m.steps, data], progress: progress(m, { type: 'step', text: data }) }
    case 'reply': return { ...m, text: m.text ? `${m.text}\n\n${data}` : data, progress: progress(m, { type: 'end' }) }
    case 'candidates': return { ...m, picks: data } // picks + note, footnote, assumptions
    case 'itinerary': return { ...m, plan: data, progress: progress(m, { type: 'end' }) } // each turn keeps its plan
    case 'error': return { ...m, text: data, error: true, progress: progress(m, { type: 'error' }) }
    default: return m
  }
}

// Feeds every event to onEvent. Returns false when the stream ended without a reply or an error (it dropped).
export async function runTurn(events, onEvent) {
  let answered = false
  for await (const item of events) {
    onEvent(item)
    if (item.event === 'reply' || item.event === 'error') answered = true
  }
  return answered
}

// What the error card says. status: the HTTP status when the request itself failed (before the stream).
export function errorView({ text, status }) {
  if (status === 503) return { heading: 'Waking up the server', text: 'Please try again in a few seconds.' }
  if (PROVIDERS_BUSY.test(text)) return { heading: 'Our AI is busy', text }
  // api.js's fallback when the server sent no message: never show "Request failed (500)" on its own.
  if (/^Request failed \(\d+\)$/.test(text)) return { heading: 'Something went wrong', text: GENERIC_ERROR }
  return { heading: 'Something went wrong', text }
}

// A wait that a cancelled turn (new chat, log out) cuts short, like a cancelled fetch.
export function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'))
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener('abort', () => {
      clearTimeout(timer)
      reject(new DOMException('Aborted', 'AbortError'))
    }, { once: true })
  })
}

// The wait before the one automatic retry: Retry-After seconds, 5 when missing, never more than 10.
export const retryDelayMs = (retryAfter) => Math.min(10, retryAfter > 0 ? retryAfter : 5) * 1000

// open(): starts the request (streamChat). A 503 before the stream starts is our "server is waking up": wait and
// try once more, saying so (onWaking). Any other error, or a second failure, goes to the caller's error card. Errors
// after the stream has started arrive as events, never here, so they are never retried.
export async function openStream(open, { onWaking, signal }) {
  try {
    return await open()
  } catch (error) {
    if (error?.status !== 503) throw error
    onWaking()
    await sleep(retryDelayMs(error.retryAfter), signal)
    return open()
  }
}

// "Try again" resends this.
export const lastUserText = (messages) => messages.findLast((m) => m.role === 'user')?.text ?? ''

// A clarify reply: its "- " lines are the questions; other lines (the intro) stay as text.
export function clarifyParts(text) {
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean)
  return {
    intro: lines.filter((l) => !l.startsWith('- ')),
    questions: lines.filter((l) => l.startsWith('- ')).map((l) => l.slice(2)),
  }
}
