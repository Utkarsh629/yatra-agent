const MAX_LENGTH = 2000 // same limit as the API (ChatIn.message)

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

// The message box. Enter sends; Shift+Enter adds a new line.
// large: Welcome's version, with a "Plan it" button and one input row. Same look and logic otherwise.
// className: placement from the parent (ChatPanel's grid).
export default function Composer({ value, onChange, onSend, disabled, inputRef, large = false, className = '' }) {
  function handleKeyDown(event) {
    // isComposing: the user is still choosing a character in an input method (e.g. Hindi
    // transliteration); Enter there confirms the character and must not send.
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      onSend()
    }
  }

  // A glass bar: the input row, then the privacy note as its footer. The chat's sits at the bottom of its column,
  // the same width as the cards above it.
  const look = {
    // The chat's stays reachable: pinned 16px above the bottom, or above an iPhone's home indicator (safe area).
    form: `glass rounded-2xl p-2 has-[textarea:focus]:outline-2 has-[textarea:focus]:outline-accent ${large ? '' : 'sticky bottom-[max(1rem,env(safe-area-inset-bottom))] z-10'} ${className}`,
    row: 'flex items-end gap-2',
    input: 'block max-h-48 min-h-11 w-full resize-none bg-transparent px-4 py-2 text-base text-text field-sizing-content placeholder:text-muted focus:outline-none',
    // Disabled: only the btn fill fades (60% light, 40% dark); the text keeps its colour.
    button: `min-h-11 shrink-0 rounded-xl bg-btn px-6 font-medium text-btn-text enabled:hover:opacity-90 ${focusRing} disabled:cursor-not-allowed disabled:bg-btn/60 dark:disabled:bg-btn/40`,
    note: 'px-4 pt-1 pb-2 text-[13px] text-muted', // pt-1: a half-step under the box's text
  }

  return (
    <form onSubmit={(event) => { event.preventDefault(); onSend() }} className={look.form}>
      <label htmlFor="message" className="sr-only">{large ? 'Describe your trip' : 'Message'}</label>
      <div className={look.row}>
        <textarea id="message" ref={inputRef} rows={large ? 1 : 2} maxLength={MAX_LENGTH}
          value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={handleKeyDown}
          aria-describedby="privacy-note"
          placeholder={large ? 'Where to, who’s going, and your budget…' : 'Describe your trip…'}
          className={look.input} />
        <button type="submit" disabled={disabled || !value.trim()} className={look.button}>
          {disabled ? 'Working…' : large ? 'Plan it' : 'Send'}
        </button>
      </div>
      <p id="privacy-note" className={look.note}>
        Don't share personal details (phone, address, ID numbers). Messages go to free AI services that may use them.
      </p>
    </form>
  )
}
