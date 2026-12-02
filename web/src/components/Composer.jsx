const MAX_LENGTH = 2000 // same limit as the API (ChatIn.message)

// The message box. Enter sends; Shift+Enter adds a new line.
export default function Composer({ value, onChange, onSend, disabled, inputRef }) {
  function handleKeyDown(event) {
    // isComposing: the user is still choosing a character in an input method (e.g. Hindi
    // transliteration); Enter there confirms the character and must not send.
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      onSend()
    }
  }

  return (
    <form onSubmit={(event) => { event.preventDefault(); onSend() }}
      className="sticky bottom-0 -mx-4 border-t border-line bg-surface px-4 pt-3 pb-4">
      <label htmlFor="message" className="sr-only">Message</label>
      <div className="flex items-end gap-2">
        <textarea id="message" ref={inputRef} rows={2} maxLength={MAX_LENGTH}
          value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={handleKeyDown}
          aria-describedby="privacy-note"
          placeholder="Describe your trip…"
          className="block max-h-48 min-h-11 w-full resize-none rounded-md field-sizing-content border border-line bg-raised px-3 py-2 text-base text-ink placeholder:text-muted focus:border-accent focus:outline-2 focus:outline-offset-0 focus:outline-accent/30" />
        <button type="submit" disabled={disabled || !value.trim()}
          className="shrink-0 rounded-md bg-accent px-4 py-2 font-medium text-surface hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60">
          {disabled ? 'Working…' : 'Send'}
        </button>
      </div>
      <p id="privacy-note" className="mt-2 text-xs text-muted">
        Don't share personal details (phone, address, ID numbers). Messages go to free AI services that may use them.
      </p>
    </form>
  )
}
