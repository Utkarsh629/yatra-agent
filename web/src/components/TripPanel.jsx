// The plan from one `itinerary` event, as a boarding pass, a day-by-day timeline and quiet notes.
// RULE: all text is server or model text, rendered as React text (escaped), never as HTML. Money, leg wording,
// clock times and the budget line come ready-made from Python; this file only lays them out.
// Fields added for the boarding pass (legs[].departs/arrives, budget_total_inr, budget_text, last_day_text) are
// optional: a plan without them (the old sample file) just hides those parts.
// Icons are decoration (aria-hidden): the words next to them already say train, flight or road.
import { CarFront, Plane, TrainFront } from 'lucide-react'
import { assumptionsWithoutLastDay, budgetShare, dayKind, plural, totalText } from '../tripText.js'

// Links come from our own code, but check anyway: only https links, never "javascript:" or others.
const safeUrl = (url) => (typeof url === 'string' && url.startsWith('https://') ? url : null)

const eyebrow = 'font-heading text-[13px] uppercase tracking-[.14em] text-accent-text'

// "~22:00" and "~06:30 (+1)" read as "about 22:00" and "about 06:30, next day".
function Clock({ value }) {
  const approx = value.startsWith('~')
  const [time, nextDay] = value.replace(/^~/, '').split(' ')
  return (
    <span className="whitespace-nowrap">
      {approx && <><span aria-hidden="true">~</span><span className="sr-only">about </span></>}
      {time}
      {nextDay && <><span aria-hidden="true"> {nextDay}</span><span className="sr-only">, next day</span></>}
    </span>
  )
}

const LINE_ICON = { train: TrainFront, flight: Plane }

function LineIcon({ kind, mode }) {
  const Icon = kind === 'road' ? CarFront : LINE_ICON[mode]
  // One text line tall, icon centred in it: lines up with the first line of the text beside it at any size.
  return (
    <span className="flex h-[1lh] w-4 shrink-0 items-center">
      {Icon && <Icon aria-hidden="true" className="size-4 text-accent-text" />}
    </span>
  )
}

function UnfixableBanner({ text, problems, headingRef }) {
  return (
    <section aria-labelledby="unfixable-heading" className="rounded-[24px] border border-bubble-line bg-bubble p-6">
      {/* Focus lands here when the plan opens: the push-back is read before the plan. */}
      <h2 id="unfixable-heading" ref={headingRef} tabIndex={-1} className="text-[22px] leading-tight text-accent-text outline-none">
        {text.headline}
      </h2>
      <ul className="mt-2 list-disc space-y-1 pl-6 text-[15px]">
        {problems.map((p, i) => <li key={i}>{p.message}</li>)}
      </ul>
      <p className="mt-4 text-[15px]">{text.suggestion}</p>
      <p className="mt-2 text-sm text-muted">The plan below is what it would look like if you can stretch the budget.</p>
    </section>
  )
}

function TearLine() {
  // Two notches in the sky's colour, half outside the card, so the card looks punched; a dashed line between.
  return (
    <div aria-hidden="true" className="relative -mx-8 my-8 h-6">
      <span className="absolute top-0 left-0 size-6 -translate-x-1/2 rounded-full bg-sky" />
      <span className="absolute inset-x-6 top-1/2 border-t-2 border-dashed border-track" />
      <span className="absolute top-0 right-0 size-6 translate-x-1/2 rounded-full bg-sky" />
    </div>
  )
}

function LegColumn({ label, leg }) {
  const url = safeUrl(leg.check_url)
  return (
    <section aria-label={leg.title} className="min-w-0">
      <p className={eyebrow}>{label}</p>
      <p className="mt-1 text-sm text-muted">{leg.title}</p>
      {leg.departs && leg.arrives && (
        <p className="mt-2 text-2xl font-semibold tabular-nums">
          <span className="sr-only">Departs </span><Clock value={leg.departs} />
          <span aria-hidden="true"> → </span><span className="sr-only">, arrives </span><Clock value={leg.arrives} />
        </p>
      )}
      {/* The train or flight: its one-line summary (name · class · fare) when the server sent one, else the full
          sentence of older trips. Road lines are always shown. first-letter:uppercase: a line may start lowercase
          (it continues "Title:" in the terminal). */}
      {leg.lines.map((line, i) => (
        <p key={i} className="mt-2 flex gap-2 text-[15px]">
          <LineIcon kind={line.kind} mode={leg.mode} />
          <span className="first-letter:uppercase">{line.kind === 'main' && leg.summary ? leg.summary : line.text}</span>
        </p>
      ))}
      {(leg.source_text || url) && (
        <p className="mt-2 flex flex-wrap items-center gap-x-4 text-sm">
          {leg.source_text && <span className="text-muted">{leg.source_text}</span>}
          {url && (
            <a href={url} target="_blank" rel="noopener noreferrer"
              className="inline-flex min-h-11 items-center rounded-sm font-medium text-accent-text underline underline-offset-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
              Check live price<span aria-hidden="true"> ↗</span><span className="sr-only"> (opens in a new tab)</span>
            </a>
          )}
        </p>
      )}
    </section>
  )
}

function BoardingPass({ plan, headingRef }) {
  const { itinerary, legs } = plan
  const { cost } = itinerary
  const share = budgetShare(cost, plan.budget_total_inr)
  const origin = itinerary.outbound?.from_city
  return (
    <section aria-labelledby="pass-city" className="glass relative rounded-[24px] p-8">
      <p className={eyebrow}>Boarding pass · {plural(cost.days, 'day')} · {plural(cost.people, 'traveller')}</p>
      <h2 id="pass-city" ref={headingRef} tabIndex={headingRef ? -1 : undefined}
        className="mt-2 text-[44px] leading-none outline-none min-[400px]:text-[64px] sm:text-[72px]">
        {itinerary.destination}
      </h2>
      {origin && <p className="mt-2 text-[15px] text-muted">from {origin}</p>}

      <div className="mt-6">
        <p className="font-heading text-[40px] leading-none tabular-nums sm:text-[44px]">{totalText(cost)}</p>
        <p className="mt-2 text-[15px] text-muted first-letter:uppercase">
          {plan.budget_text ?? plan.cost_text}
        </p>
        {/* cost_text names what the total leaves out (an unpriced leg); the budget line doesn't */}
        {plan.budget_text && cost.excludes.length > 0 && (
          <p className="mt-1 text-sm text-muted first-letter:uppercase">{plan.cost_text}</p>
        )}
        <p className="mt-1 text-sm text-muted first-letter:uppercase">{plan.per_person_text}</p>
        {share !== null && (
          // Decoration: budget_text above says the same in words.
          <div aria-hidden="true" className="mt-4 h-1.5 rounded-full bg-track">
            <div className="h-full rounded-full bg-accent" style={{ width: `${Math.round(share * 1000) / 10}%` }} />
          </div>
        )}
      </div>

      <TearLine />

      <div className="grid gap-8 sm:grid-cols-2">
        {legs.map((leg, i) => <LegColumn key={leg.title} label={i === 0 ? 'Outbound' : 'Return'} leg={leg} />)}
      </div>
    </section>
  )
}

function Day({ day, index, count, note }) {
  const last = index === count - 1
  const kind = dayKind(index, count)
  const delay = (extra = 0) => ({ animationDelay: `${(index * 0.3 + extra).toFixed(2)}s` })
  return (
    // Below sm (phones) there is no room for the 96px label column: the label goes above the day's content.
    <li className="grid grid-cols-[24px_minmax(0,1fr)] gap-x-4 pb-8 last:pb-0 sm:grid-cols-[96px_24px_minmax(0,1fr)]">
      <div aria-hidden="true" className="hidden motion-safe:animate-rise sm:block" style={delay()}>
        <p className="font-heading text-xl leading-tight">Day {String(day.day).padStart(2, '0')}</p>
        <p className="text-sm text-muted">{kind}</p>
      </div>
      <div aria-hidden="true" className="relative flex justify-center">
        <span style={delay()}
          className={`mt-1.5 size-3.5 rounded-full border-2 border-accent motion-safe:animate-pop ${last ? 'bg-accent' : 'bg-glass-solid'}`} />
        {/* Down to the next day's dot: through this row's 32px gap */}
        {!last && (
          <span style={delay(0.15)}
            className="absolute top-6 -bottom-[38px] left-1/2 w-0.5 -translate-x-1/2 origin-top bg-track motion-safe:animate-grow-line" />
        )}
      </div>
      <div className="min-w-0 motion-safe:animate-rise" style={delay(0.1)}>
        <p aria-hidden="true" className="mb-1 text-sm text-muted sm:hidden">
          <span className="font-heading text-base text-text">Day {String(day.day).padStart(2, '0')}</span> · {kind}
        </p>
        <h3 className="text-[20px] leading-tight sm:text-[22px]">
          <span className="sr-only">Day {day.day}, {kind}: </span>{day.title}
        </h3>
        {day.activities.length === 0 ? (
          <p className="mt-2 text-[15px] text-muted">Nothing planned: a travel or rest day.</p>
        ) : (
          <ol className="mt-4 space-y-2">
            {day.activities.map((a, i) => (
              <li key={i} className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4">
                <span className="text-sm text-muted tabular-nums">{a.start}–{a.end}</span>
                <div>
                  <p className="text-[15px]">{a.title}</p>
                  {/* effort as a word, not a colour */}
                  <p className="text-sm text-muted">{a.effort} · For: {a.suits.length > 0 ? a.suits.join(', ') : 'everyone'}</p>
                </div>
              </li>
            ))}
          </ol>
        )}
        {note && <p className="mt-4 border-t-2 border-dashed border-track pt-4 text-sm text-muted">{note}</p>}
      </div>
    </li>
  )
}

function Timeline({ days, lastDayText }) {
  return (
    <section aria-labelledby="timeline-heading" className="glass rounded-[24px] p-8">
      <h2 id="timeline-heading" className="text-[26px] leading-tight sm:text-[28px]">Day by day</h2>
      <ol className="mt-6">
        {days.map((day, i) => (
          <Day key={day.day} day={day} index={i} count={days.length} note={i === days.length - 1 ? lastDayText : null} />
        ))}
      </ol>
    </section>
  )
}

function TextList({ title, items }) {
  if (items.length === 0) return null
  return (
    <section>
      <h2 className="text-xl text-text">{title}</h2>
      <ul className="mt-2 list-disc space-y-1 pl-6">
        {items.map((item, i) => <li key={i}>{item}</li>)}
      </ul>
    </section>
  )
}

export default function TripPanel({ plan, headingRef }) {
  const { itinerary, problems } = plan
  const blocking = problems.filter((p) => p.severity === 'fail' && !p.fixable)
  // Everything else still open: fails before warnings, as finalize lists them for the user to decide.
  const toCheck = problems.filter((p) => !blocking.includes(p))
    .sort((a, b) => (a.severity === b.severity ? 0 : a.severity === 'fail' ? -1 : 1))
  const banner = plan.unfixable && plan.unfixable_text
  const lastDayText = plan.last_day_text ?? null
  const assumptions = assumptionsWithoutLastDay(itinerary.assumptions, lastDayText)

  return (
    <article className="space-y-6 break-words">
      {banner && <UnfixableBanner text={plan.unfixable_text} problems={blocking} headingRef={headingRef} />}
      <BoardingPass plan={plan} headingRef={banner ? undefined : headingRef} />
      <Timeline days={itinerary.days} lastDayText={lastDayText} />
      {/* On glass like the timeline, so the hills and the railway line never run through the text. */}
      {(itinerary.notes || toCheck.length > 0 || assumptions.length > 0) && (
        <div className="glass space-y-6 rounded-[24px] p-8 text-sm text-muted">
          {itinerary.notes && <TextList title="Notes" items={[itinerary.notes]} />}
          <TextList title="Please check" items={toCheck.map((p) => p.message)} />
          <TextList title="Assumptions" items={assumptions} />
        </div>
      )}
    </article>
  )
}
