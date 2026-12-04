// The plan from one `itinerary` event. RULE: all text is server or model text, rendered as React
// text (escaped), never as HTML. Money and leg wording come ready-made from Python.
// Icons are decoration (aria-hidden): the words next to them already say train, flight or road.
import { CarFront, Plane, Sun, TrainFront } from 'lucide-react'

// Links come from our own code, but check anyway: only https links, never "javascript:" or others.
const safeUrl = (url) => (typeof url === 'string' && url.startsWith('https://') ? url : null)

const LINE_ICON = { train: TrainFront, flight: Plane }

function LineIcon({ kind, mode }) {
  const Icon = kind === 'road' ? CarFront : LINE_ICON[mode]
  return Icon ? <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-accent-text" /> : <span className="w-4 shrink-0" />
}

const days = (n) => (n === 1 ? '1 day' : `${n} days`)
const people = (n) => (n === 1 ? '1 person' : `${n} people`)

function UnfixableBanner({ text, problems }) {
  return (
    <section aria-labelledby="unfixable-heading" className="rounded-md border border-line bg-notice px-4 py-3">
      <h3 id="unfixable-heading" className="font-semibold">{text.headline}</h3>
      <ul className="mt-1 list-disc space-y-1 pl-5">
        {problems.map((p, i) => <li key={i}>{p.message}</li>)}
      </ul>
      <p className="mt-2">{text.suggestion}</p>
      <p className="mt-2 text-sm text-muted">The plan below is what it would look like if you can stretch the budget.</p>
    </section>
  )
}

function Leg({ leg }) {
  const url = safeUrl(leg.check_url)
  return (
    <li className="rounded-md border border-line bg-raised p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="font-medium">{leg.title}</h4>
        {leg.source_text && (
          <span className="rounded-sm border border-line bg-surface px-1.5 py-0.5 text-xs text-muted">{leg.source_text}</span>
        )}
      </div>
      {/* first-letter:uppercase: the first line may start lowercase (it continues "Title:" in the terminal) */}
      {leg.lines.map((line, i) => (
        <p key={i} className="mt-1.5 flex gap-2 text-sm">
          <LineIcon kind={line.kind} mode={leg.mode} />
          <span className="first-letter:uppercase">{line.text}</span>
        </p>
      ))}
      {url && (
        <a href={url} target="_blank" rel="noopener noreferrer"
          className="mt-2 inline-block rounded-sm text-sm font-medium text-accent-text underline underline-offset-2 hover:text-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Check live price<span aria-hidden="true"> ↗</span><span className="sr-only"> (opens in a new tab)</span>
        </a>
      )}
    </li>
  )
}

function Day({ day }) {
  return (
    <li className="rounded-md border border-line bg-raised p-3">
      <h4 className="flex items-center gap-2 font-medium">
        {/* The number is in the visible circle; the heading still reads "Day 2 · title" to screen readers. */}
        <span aria-hidden="true"
          className="flex size-7 shrink-0 items-center justify-center rounded-full bg-accent text-sm font-semibold text-surface">
          {day.day}
        </span>
        <span><span className="sr-only">Day {day.day} · </span>{day.title}</span>
      </h4>
      {day.activities.length === 0 ? (
        <p className="mt-2 text-sm text-muted">Nothing planned: a travel or rest day.</p>
      ) : (
        <ol className="mt-2 space-y-3">
          {day.activities.map((a, i) => (
            <li key={i} className="grid grid-cols-[1rem_5.5rem_1fr] gap-x-2 text-sm">
              <Sun aria-hidden="true" className="mt-0.5 size-4 text-marigold-strong" />
              <span className="text-muted tabular-nums">{a.start}–{a.end}</span>
              <div>
                <p>{a.title}</p>
                <p className="text-muted">
                  {/* effort as a word, not a colour */}
                  <span className="rounded-sm border border-line bg-surface px-1.5 py-0.5 text-xs">{a.effort}</span>
                  {' · '}For: {a.suits.length > 0 ? a.suits.join(', ') : 'everyone'}
                </p>
              </div>
            </li>
          ))}
        </ol>
      )}
    </li>
  )
}

function TextList({ title, items }) {
  if (items.length === 0) return null
  return (
    <section>
      <h3 className="font-semibold">{title}</h3>
      <ul className="mt-1 list-disc space-y-1 pl-5 text-sm">
        {items.map((item, i) => <li key={i}>{item}</li>)}
      </ul>
    </section>
  )
}

export default function ItineraryPanel({ plan, headingRef }) {
  const { itinerary, problems, legs } = plan
  const blocking = problems.filter((p) => p.severity === 'fail' && !p.fixable)
  // Everything else still open: fails before warnings, as finalize lists them for the user to decide.
  const toCheck = problems.filter((p) => !blocking.includes(p))
    .sort((a, b) => (a.severity === b.severity ? 0 : a.severity === 'fail' ? -1 : 1))

  return (
    <article className="space-y-5">
      <header className="space-y-3">
        <div>
          {/* tabIndex -1: "View plan" moves focus here (focusable from code, not a Tab stop) */}
          <h2 ref={headingRef} tabIndex={-1} className="text-3xl font-semibold tracking-tight outline-none">
            {itinerary.destination}
          </h2>
          <p className="text-muted">{days(itinerary.cost.days)} · {people(itinerary.cost.people)}</p>
        </div>
        {/* Right after the title (heading order: h2 before the banner's h3), above everything else */}
        {plan.unfixable && plan.unfixable_text && <UnfixableBanner text={plan.unfixable_text} problems={blocking} />}
        <div className="space-y-1">
          {/* The headline number: marigold highlight, ink-dark text (contrast 14.9:1) */}
          <p className="inline-block rounded-md bg-marigold-soft px-2.5 py-1 text-lg font-semibold text-ink first-letter:uppercase">
            {plan.per_person_text}
          </p>
          <p className="text-sm text-muted first-letter:uppercase">{plan.cost_text}</p>
        </div>
      </header>

      <section>
        <h3 className="sr-only">Travel</h3>
        <ul className="space-y-2">{legs.map((leg) => <Leg key={leg.title} leg={leg} />)}</ul>
      </section>

      <section>
        <h3 className="sr-only">Day by day</h3>
        <ol className="space-y-2">{itinerary.days.map((day) => <Day key={day.day} day={day} />)}</ol>
      </section>

      {itinerary.notes && <TextList title="Notes" items={[itinerary.notes]} />}
      <TextList title="Please check" items={toCheck.map((p) => p.message)} />
      <TextList title="Assumptions" items={itinerary.assumptions} />
    </article>
  )
}
