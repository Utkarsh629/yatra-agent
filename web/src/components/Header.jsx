// The signed-in header: wordmark, theme toggle, then My trips, New chat, Log out. Sticky glass bar.
import { themeToggleProps } from '../theme.js'

const iconProps = {
  'aria-hidden': true, viewBox: '0 0 24 24', className: 'size-5', fill: 'none',
  stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round',
}

// Shows what you switch to: the moon by day, the sun by night.
const MoonIcon = () => <svg {...iconProps}><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" /></svg>
const SunIcon = () => (
  <svg {...iconProps}>
    <circle cx="12" cy="12" r="4.5" />
    <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" />
  </svg>
)

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'
const quietButton = `rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-glass-solid ${focusRing}`

// The 44px round theme switch. Also used top-right on signed-out screens until they get their own layout.
export function ThemeToggle({ theme, onToggle, className = '' }) {
  return (
    <button {...themeToggleProps(theme, onToggle)}
      className={`flex size-11 shrink-0 items-center justify-center rounded-full hover:bg-glass-solid ${focusRing} ${className}`}>
      {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
    </button>
  )
}

// showWordmark false (Welcome): the wordmark keeps its space but is hidden, from screen readers too.
// popIn: it pops in as Welcome leaves (the first send).
export default function Header({ name, theme, onToggleTheme, onOpenTrips, onNewChat, onLogOut, showWordmark = true, popIn = false }) {
  return (
    // glass draws all four borders and is generated after border-x-0, so ! keeps only the bottom one.
    <header className="glass sticky top-0 z-10 border-x-0! border-t-0!">
      <div className="mx-auto flex max-w-6xl items-center gap-2 px-4 py-2 sm:gap-3">
        {/* Visible "याtra"; screen readers get the plain name once. */}
        <h1 className={`font-heading text-[30px] leading-none ${!showWordmark ? 'invisible' : popIn ? 'motion-safe:animate-pop' : ''}`}>
          <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span>tra</span>
          <span className="sr-only">Yatra</span>
        </h1>
        <p className="mr-auto ml-1 truncate text-sm text-muted">
          <span className="sr-only">Signed in as </span>{name}
        </p>
        <ThemeToggle theme={theme} onToggle={onToggleTheme} />
        {/* The dev replay (no account) leaves out My trips and Log out: both need the server. */}
        {onOpenTrips && <button type="button" onClick={onOpenTrips} className={quietButton}>My trips</button>}
        <button type="button" onClick={onNewChat} className={quietButton}>New chat</button>
        {onLogOut && <button type="button" onClick={onLogOut} className={quietButton}>Log out</button>}
      </div>
    </header>
  )
}
