// Discovery's picks as mini boarding passes, replacing the long numbered reply text. Everything that text said is
// still here: the agent's note, each pick's cost (server text) and reason, the footnote that labels the estimates,
// and the assumptions. RULE: all of it is rendered as plain React text.
// The grid follows its own width (a container query), not the screen's: the chat column is ~490px beside the plan.

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

export default function PickCards({ picks, disabled, onPick }) {
  const { note, footnote, assumptions } = picks
  const count = picks.picks.length
  return (
    <div className="glass @container space-y-4 rounded-2xl rounded-bl-sm p-4">
      {note && <p className="whitespace-pre-wrap break-words">{note}</p>}
      <p className="font-medium">{count === 1 ? '1 place that fits:' : `${count} places that fit:`}</p>

      <ul className="grid gap-4 @[30rem]:grid-cols-2 @[48rem]:grid-cols-3" aria-label="Pick a destination">
        {picks.picks.map((c) => (
          // Solid inside the glass wrapper: glass on glass lightens the dark theme below 4.5:1 for muted text.
          <li key={c.name} className="flex flex-col rounded-2xl border border-line bg-glass-solid p-4">
            <span className="flex items-start justify-between gap-2">
              <span className="min-w-0">
                <span className="block font-heading text-[28px] leading-tight">{c.name}</span>
                <span className="block text-sm text-muted">{c.state}</span>
              </span>
              <span className="mt-1 shrink-0 rounded-full tint-soft px-2 text-xs leading-5 font-medium text-accent-text capitalize">
                {c.type}
              </span>
            </span>
            {/* Total first and larger, its breakdown small below. The * points at the footnote. */}
            <span className="mt-4 font-heading text-2xl leading-tight tabular-nums">{c.total_text}*</span>
            {c.breakdown_text && <span className="mt-1 text-[13px] text-muted">{c.breakdown_text}</span>}
            {c.reason && <span className="mt-2 text-sm">{c.reason}</span>}
            {/* mt-auto: the buttons line up at the bottom of a row of cards; pt-4 keeps the gap above */}
            <span className="mt-auto pt-4">
              <button type="button" disabled={disabled} onClick={() => onPick(c.name)}
                className={`min-h-11 rounded-xl bg-btn px-4 font-medium text-btn-text enabled:hover:opacity-90 ${focusRing} disabled:cursor-not-allowed disabled:bg-btn/60 dark:disabled:bg-btn/40`}>
                Plan this trip<span className="sr-only"> to {c.name}</span> <span aria-hidden="true">→</span>
              </button>
            </span>
          </li>
        ))}
      </ul>

      {footnote && <p className="text-[13px] text-muted">{footnote}</p>}
      {assumptions.length > 0 && (
        <div className="text-[13px] text-muted">
          <p className="font-medium">Assumptions</p>
          <ul className="list-disc pl-4">
            {assumptions.map((a, i) => <li key={i}>{a}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}
