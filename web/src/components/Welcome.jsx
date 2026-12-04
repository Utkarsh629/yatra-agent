// The empty chat: big wordmark, tagline, a large composer and example chips, over the open sky
// (the Scene's orb is the theme button here). The three groups rise in one after another (index.css, rise).
import Composer from './Composer.jsx'

const EXAMPLES = [
  'Chennai to Bengaluru, 3 days, 2 people, ₹25,000',
  'Hills from Delhi in December, 4 of us, ₹60,000',
  'Goa jaana hai 4 din, budget 30k, 2 log, Mumbai se',
]

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

// leaving: the first send's exit (0.55s, then ChatPanel shows the chat): the wordmark lifts and shrinks
// towards the header, the text and chips sink, the composer slides down-left; all fade.
export default function Welcome({ draft, onDraftChange, onSend, sending, inputRef, onOpenTrips, leaving = false }) {
  const anim = (enter, exit) => (leaving ? exit : enter)
  const sink = 'motion-safe:animate-sink'
  return (
    // Sits just under the header: the orb hides below 1280px (Scene), and from 1280px this 800px column clears it.
    // Heights (1280x800): starts at 76, chips end ~521, under the back hill's top over the column (545; 613 at 1440x900).
    // Lower on short screens it meets the hills, so everything from the composer down is on glass (passes 4.5:1); the privacy note is the composer's footer.
    <section aria-labelledby="welcome-heading" className="mx-auto max-w-[832px] px-4 pt-4 pb-16 text-center">
      <h1 id="welcome-heading" aria-label="Yatra"
        className={`font-heading text-[clamp(5.5rem,26vw,10rem)] leading-none ${anim('motion-safe:animate-rise', 'motion-safe:animate-lift')}`}>
        <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span><span className="text-text">tra</span></span>
      </h1>
      <p className={`mt-2 font-heading text-[28px] leading-tight text-text ${anim('motion-safe:animate-rise motion-safe:[animation-delay:.25s]', sink)}`}>
        Plan a trip across India you can actually book.
      </p>
      <p className={`mt-1 text-base text-muted ${anim('motion-safe:animate-rise motion-safe:[animation-delay:.25s]', sink)}`}>
        Real trains, honest prices, and every plan checked before you see it.
      </p>

      <div className={`mt-6 text-left ${anim('motion-safe:animate-rise motion-safe:[animation-delay:.5s]', '')}`}>
        <div className={anim('', 'motion-safe:animate-slide-away')}>
          <Composer large value={draft} onChange={onDraftChange} onSend={() => onSend(draft)}
            disabled={sending} inputRef={inputRef} />
        </div>
        <div className={anim('', sink)}>
          <p id="examples-label" className="sr-only">Examples to try</p>
          <ul aria-labelledby="examples-label" className="mt-4 flex flex-wrap justify-center gap-2">
            {EXAMPLES.map((example) => (
              <li key={example}>
                {/* Fills the box and sends at once. */}
                <button type="button" disabled={sending} onClick={() => onSend(example)}
                  className={`glass min-h-11 rounded-full px-4 py-2 text-sm text-text hover:bg-glass-solid disabled:cursor-not-allowed disabled:opacity-60 ${focusRing}`}>
                  {example}
                </button>
              </li>
            ))}
          </ul>
          {onOpenTrips && (
            // The whole pill is the button: a 44px target, like the landing's sample-trip pill.
            <p className="mt-4 text-center">
              <button type="button" onClick={onOpenTrips}
                className={`glass inline-flex min-h-11 items-center gap-1 rounded-full px-4 text-sm text-muted ${focusRing}`}>
                Or<span className="font-medium text-accent-text underline underline-offset-2">open a saved trip</span>
              </button>
            </p>
          )}
        </div>
      </div>
    </section>
  )
}
