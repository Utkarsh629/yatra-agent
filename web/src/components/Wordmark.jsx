// "Yatra" in the display font, with यात्रा (the same word in Devanagari) beside it.
// The Devanagari is decoration: aria-hidden so screen readers don't say the name twice, and
// lang="hi" so the browser shapes it as Hindi. It uses the system's Devanagari font (macOS,
// Windows and Android all have one), so no extra font is downloaded.
const DEVANAGARI = "font-['Kohinoor_Devanagari','Nirmala_UI','Noto_Sans_Devanagari',sans-serif]"

// A short route: stations joined by a dotted line, marigold stops between teal ends. Decoration.
function RouteLine() {
  return (
    <svg aria-hidden="true" viewBox="0 0 160 12" className="mt-3 h-3 w-40">
      <line x1="6" y1="6" x2="154" y2="6" className="stroke-marigold" strokeWidth="2" strokeDasharray="2 5"
        strokeLinecap="round" />
      <circle cx="6" cy="6" r="4.5" className="fill-accent" />
      <circle cx="58" cy="6" r="3" className="fill-marigold stroke-marigold-strong" strokeWidth="1" />
      <circle cx="104" cy="6" r="3" className="fill-marigold stroke-marigold-strong" strokeWidth="1" />
      <circle cx="154" cy="6" r="4.5" className="fill-accent" />
    </svg>
  )
}

export default function Wordmark({ large = false }) {
  return (
    <div>
      <h1 className={`flex items-baseline gap-2 font-semibold tracking-tight ${large ? 'text-4xl' : 'text-xl'}`}>
        Yatra
        <span lang="hi" aria-hidden="true"
          className={`${DEVANAGARI} font-medium text-marigold-ink ${large ? 'text-2xl' : 'text-base'}`}>
          यात्रा
        </span>
      </h1>
      {large && <RouteLine />}
    </div>
  )
}
