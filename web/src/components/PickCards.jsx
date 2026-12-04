// Discovery's picks as cards, replacing the long numbered reply text. Everything that text said is
// still here: the agent's note, each pick's cost (server text) and reason, the footnote that labels
// the estimates, and the assumptions. RULE: all of it is rendered as plain React text.

export default function PickCards({ picks, disabled, onPick }) {
  const { note, footnote, assumptions } = picks
  const count = picks.picks.length
  return (
    <div className="space-y-3 rounded-md border border-line bg-raised px-3 py-3">
      {note && <p className="whitespace-pre-wrap break-words">{note}</p>}
      <p className="font-medium">{count === 1 ? '1 place that fits:' : `${count} places that fit:`}</p>

      <ul className="grid gap-2 sm:grid-cols-2" aria-label="Pick a destination">
        {picks.picks.map((c) => (
          <li key={c.name}>
            <button type="button" disabled={disabled} onClick={() => onPick(c.name)}
              className="group flex h-full w-full flex-col items-start gap-1 rounded-md border border-line bg-surface p-3 text-left transition-colors hover:border-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60">
              <span className="flex w-full items-baseline justify-between gap-2">
                <span className="font-heading text-lg leading-tight font-semibold">{c.name}</span>
                <span className="shrink-0 rounded-sm bg-marigold-soft px-1.5 py-0.5 text-xs font-medium text-marigold-ink capitalize">
                  {c.type}
                </span>
              </span>
              <span className="text-sm text-muted">{c.state}</span>
              {/* Total first and larger, its breakdown small below. The * points at the footnote. */}
              <span className="mt-1 text-base font-semibold">{c.total_text}*</span>
              {c.breakdown_text && <span className="text-xs text-muted">{c.breakdown_text}</span>}
              {c.reason && <span className="text-sm text-muted">{c.reason}</span>}
              <span className="mt-auto pt-1 text-sm font-medium text-accent-text group-hover:text-accent-strong">
                Plan this trip <span aria-hidden="true">→</span>
              </span>
            </button>
          </li>
        ))}
      </ul>

      {footnote && <p className="text-xs text-muted">{footnote}</p>}
      {assumptions.length > 0 && (
        <div className="text-xs text-muted">
          <p className="font-medium">Assumptions</p>
          <ul className="list-disc pl-4">
            {assumptions.map((a, i) => <li key={i}>{a}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}
