// The calm error card used everywhere (chat turns, sign-in, My trips): an accent-text heading, the friendly text
// (chatTurn.errorView maps 503, the busy message and bare "Request failed (NNN)"), and Try again.
import { errorView } from '../chatTurn.js'
import { btn } from '../ui.js'

// message: { text, status? }. onRetry: null hides the button. tail: the chat bubble's corner (bottom-left).
export default function ErrorCard({ message, onRetry, disabled = false, tail = false, headingLevel = 'h2' }) {
  const { heading, text } = errorView(message)
  const Heading = headingLevel
  return (
    <section aria-label={heading} className={`glass rounded-2xl px-4 py-3 ${tail ? 'rounded-bl-sm' : ''}`}>
      <Heading className="font-heading text-xl leading-tight text-accent-text">{heading}</Heading>
      <p className="mt-1 whitespace-pre-wrap break-words">{text}</p>
      {onRetry && <button type="button" onClick={onRetry} disabled={disabled} className={`mt-3 ${btn}`}>Try again</button>}
    </section>
  )
}
