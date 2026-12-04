const MAX_LENGTH = 2000 // same limit as the API (ChatIn.message)

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

// The message box. Enter sends; Shift+Enter adds a new line.
// large: Welcome's version, a 56px glass bar with a "Plan it" button. Same logic either way.
export default function Composer({ value, onChange, onSend, disabled, inputRef, large = false }) {
  function handleKeyDown(event) {
    // isComposing: the user is still choosing a character in an input method (e.g. Hindi
    // transliteration); Enter there confirms the character and must not send.
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      onSend()
    }
  }

  // large: the glass container is the form itself: the 56px input row, then the privacy note as its footer line.
  const look = large ? {
    form: 'glass rounded-2xl p-1.5 has-[textarea:focus]:outline-2 has-[textarea:focus]:outline-accent',
    row: 'flex items-end gap-2',
    input: 'block max-h-48 min-h-11 w-full resize-none bg-transparent px-3 py-2.5 text-base text-text field-sizing-content placeholder:text-muted focus:outline-none',
    // Disabled: only the btn fill fades (60% light, 40% dark); the text keeps its colour.
    button: `min-h-11 shrink-0 rounded-xl bg-btn px-5 font-medium text-btn-text enabled:hover:opacity-90 ${focusRing} disabled:cursor-not-allowed disabled:bg-btn/60 dark:disabled:bg-btn/40`,
    note: 'px-3 pt-1 pb-1 text-[13px] text-muted',
  } : {
    // Glass, so the railway (and its vehicle) shows through under it. ! keeps only glass's top border.
    form: 'glass sticky bottom-0 -mx-4 border-x-0! border-b-0! px-4 pt-3 pb-4',
    row: 'flex items-end gap-2',
    input: 'block max-h-48 min-h-11 w-full resize-none rounded-md field-sizing-content border border-line bg-raised px-3 py-2 text-base text-ink placeholder:text-muted focus:border-accent focus:outline-2 focus:outline-offset-0 focus:outline-accent/30',
    button: `shrink-0 rounded-md bg-accent px-4 py-2 font-medium text-surface hover:bg-accent-strong ${focusRing} disabled:cursor-not-allowed disabled:opacity-60`,
    note: 'mt-2 text-xs text-muted',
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
