// The signed-in header: wordmark, theme toggle, then My trips, New chat, Log out. Sticky glass bar.
import { useEffect, useId, useRef, useState } from 'react'
import { menuKey } from '../focus.js'
import { themeToggleProps } from '../theme.js'
import { focusRing, quietButton } from '../ui.js'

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
// From sm (640px) the actions sit in the bar; below, a Menu button opens them as a list (a disclosure, not an ARIA
// menu: plain buttons, Tab moves through them). Escape or a click outside closes it; choosing an item first moves
// focus back to the Menu button, so a dialog opened from it (My trips) returns focus there.
export default function Header({ name, theme, onToggleTheme, onOpenTrips, onNewChat, onLogOut, showWordmark = true, popIn = false }) {
  const [open, setOpen] = useState(false)
  const menuButton = useRef(null)
  const menuArea = useRef(null)
  const menuId = useId()

  const close = () => {
    setOpen(false)
    menuButton.current?.focus()
  }

  // While open: a click or tap outside closes the list (focus stays where the user pointed); Escape closes it from
  // anywhere and puts focus back on the Menu button.
  useEffect(() => {
    if (!open) return
    const outside = (event) => { if (!menuArea.current?.contains(event.target)) setOpen(false) }
    const escape = (event) => menuKey(event, close)
    document.addEventListener('pointerdown', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps -- close only uses refs and a state setter

  // The dev replay (no account) leaves out My trips and Log out: both need the server.
  const actions = [onOpenTrips && ['My trips', onOpenTrips], ['New chat', onNewChat], onLogOut && ['Log out', onLogOut]]
    .filter(Boolean)

  return (
    // glass draws all four borders and is generated after border-x-0, so ! keeps only the bottom one.
    <header className="glass sticky top-0 z-10 border-x-0! border-t-0!">
      <div className="mx-auto flex max-w-6xl items-center gap-2 px-4 py-2 sm:gap-3">
        {/* Visible "याtra"; screen readers get the plain name once. */}
        <h1 className={`font-heading text-[30px] leading-none ${!showWordmark ? 'invisible' : popIn ? 'motion-safe:animate-pop' : ''}`}>
          <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span>tra</span>
          <span className="sr-only">Yatra</span>
        </h1>
        <p className="mr-auto ml-1 min-w-0 truncate text-sm text-muted">
          <span className="hidden sm:inline"><span className="sr-only">Signed in as </span>{name}</span>
        </p>
        <ThemeToggle theme={theme} onToggle={onToggleTheme} />
        <div className="hidden items-center gap-2 sm:flex">
          {actions.map(([label, action]) => (
            <button key={label} type="button" onClick={action} className={quietButton}>{label}</button>
          ))}
        </div>
        <div ref={menuArea} className="relative sm:hidden">
          <button ref={menuButton} type="button" aria-expanded={open} aria-controls={menuId}
            onClick={() => setOpen((was) => !was)} className={quietButton}>
            Menu
          </button>
          <div id={menuId} hidden={!open} className="glass absolute top-full right-0 mt-2 w-60 rounded-2xl p-2">
            <p className="truncate px-3 py-2 text-sm text-muted">Signed in as {name}</p>
            <ul>
              {actions.map(([label, action]) => (
                <li key={label}>
                  <button type="button" onClick={() => { close(); action() }}
                    className={`min-h-11 w-full rounded-xl px-3 text-left font-medium text-text hover:bg-glass-solid ${focusRing}`}>
                    {label}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </header>
  )
}
