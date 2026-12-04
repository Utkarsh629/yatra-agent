// Light or dark. index.html's inline script picks the first theme before React loads (no flash),
// using the same rule as resolveTheme; theme.test.js runs that script to keep the two in step.
import { useCallback, useEffect, useState } from 'react'

export const THEME_KEY = 'yatra.theme'
const SWITCH_MS = 700 // matches the transition in index.css

// A saved choice wins; otherwise the OS setting. Anything else in storage counts as no choice.
export function resolveTheme(saved, systemDark) {
  if (saved === 'light' || saved === 'dark') return saved
  return systemDark ? 'dark' : 'light'
}

export const otherTheme = (theme) => (theme === 'dark' ? 'light' : 'dark')

// The same toggle semantics for every theme button (the Scene's orb and the header's round button).
export function themeToggleProps(theme, onToggle) {
  const dark = theme === 'dark'
  return {
    type: 'button',
    onClick: onToggle,
    'aria-pressed': dark,
    'aria-label': dark ? 'Switch to light mode' : 'Switch to dark mode',
  }
}

// localStorage throws when storage is blocked (some private modes): then the choice lasts only this visit.
function readSaved() {
  try { return localStorage.getItem(THEME_KEY) } catch { return null }
}

// Follows the OS while nothing is saved; a saved choice keeps winning (resolveTheme returns it).
// Returns the cleanup that stops listening.
// shortcut: with storage blocked, a choice made this visit isn't saved, so an OS change overrides it; track it in state if that matters.
export function watchSystemTheme(media, readChoice, setTheme) {
  const onChange = (event) => setTheme(resolveTheme(readChoice(), event.matches))
  media.addEventListener('change', onChange)
  return () => media.removeEventListener('change', onChange)
}

const DARK_QUERY = '(prefers-color-scheme: dark)'

export function useTheme() {
  const [theme, setTheme] = useState(() => resolveTheme(readSaved(), window.matchMedia(DARK_QUERY).matches))

  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  useEffect(() => watchSystemTheme(window.matchMedia(DARK_QUERY), readSaved, setTheme), [])

  const toggleTheme = useCallback(() => {
    const root = document.documentElement
    root.setAttribute('data-theme-switching', '') // fades colours for SWITCH_MS (see index.css)
    setTimeout(() => root.removeAttribute('data-theme-switching'), SWITCH_MS)
    setTheme((current) => {
      const next = otherTheme(current)
      try { localStorage.setItem(THEME_KEY, next) } catch { /* not saved; still switches */ }
      return next
    })
  }, [])

  return [theme, toggleTheme]
}
