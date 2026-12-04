import { Moon, Sun } from 'lucide-react'
import { useCallback, useState } from 'react'
import ChatPanel from './components/ChatPanel.jsx'
import GoogleSignIn from './components/GoogleSignIn.jsx'
import SampleTrip from './components/SampleTrip.jsx'
import ServerBanner from './components/ServerBanner.jsx'
import TripsDialog from './components/TripsDialog.jsx'
import Wordmark from './components/Wordmark.jsx'
import { useTheme } from './theme.js'

const SESSION_KEY = 'yatra.session'

// localStorage keeps the 7-day token across reloads. Safe only because the app never renders
// server or model text as HTML (see CLAUDE.md): an injected script could read it otherwise.
function loadSession() {
  try {
    const session = JSON.parse(localStorage.getItem(SESSION_KEY))
    return session?.token && session?.name ? session : null
  } catch {
    return null // missing or corrupted: just sign in again
  }
}

export default function App() {
  // A function passed to useState runs once, on the first render only.
  const [session, setSession] = useState(loadSession)
  // Changing a component's `key` makes React build a fresh one: "New chat" = an empty ChatPanel.
  const [chatKey, setChatKey] = useState(0)
  const [openedTrip, setOpenedTrip] = useState(null) // a saved trip the current chat continues
  const [tripsOpen, setTripsOpen] = useState(false)
  const [showSample, setShowSample] = useState(false) // signed out only
  const [notice, setNotice] = useState('') // why the last session ended, shown on the sign-in page
  const [theme, toggleTheme] = useTheme()

  function signIn(newSession) { // { token, name, email, role }
    localStorage.setItem(SESSION_KEY, JSON.stringify(newSession))
    setSession(newSession)
    setNotice('')
  }

  // Log out, and also ChatPanel's and TripsDialog's handler when a call ends the session (endsSession):
  // error is the ApiError then. Removed access says so on the sign-in page; an expired token just asks
  // to sign in again. useCallback keeps the same function between renders, so effects using it don't re-run.
  const signOut = useCallback((error = null) => {
    localStorage.removeItem(SESSION_KEY)
    setSession(null)
    setTripsOpen(false)
    setOpenedTrip(null)
    setNotice(error?.code === 'access_removed' ? error.message : error ? 'Your session ended. Please sign in again.' : '')
  }, [])

  function newChat(trip = null) {
    setOpenedTrip(trip)
    setChatKey((k) => k + 1) // a new key = a fresh ChatPanel, seeded from the trip if there is one
  }

  const quietButton =
    'rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-raised ' +
    'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

  if (!session && showSample) {
    return (
      <main className="mx-auto max-w-2xl px-4 py-8">
        <div className="mb-6"><Wordmark /></div>
        <SampleTrip onBack={() => setShowSample(false)} />
      </main>
    )
  }

  if (!session) {
    return (
      <div className="min-h-dvh">
        <ServerBanner />
        <main className="mx-auto max-w-md px-4 py-12 sm:py-20">
          <Wordmark large />
          <p className="mt-4 text-muted">
            Plan a family or group trip in India: places that fit your budget and season, then a
            day-by-day plan with trains, flights and costs.
          </p>
          <div className="mt-8 rounded-md border border-line bg-raised p-6">
            <h2 className="mb-4 text-lg font-medium">Sign in</h2>
            <GoogleSignIn onSignIn={signIn} notice={notice} />
          </div>
          <p className="mt-6 text-center text-sm text-muted">
            No invite yet?{' '}
            <button type="button" onClick={() => setShowSample(true)}
              className="rounded-sm font-medium text-accent-text underline underline-offset-2 hover:text-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
              View a sample trip
            </button>
          </p>
        </main>
      </div>
    )
  }

  return (
    <div className="min-h-dvh">
      <ServerBanner />
      <header className="border-b border-line">
        <div className="mx-auto flex max-w-6xl items-center gap-2 px-4 py-3 sm:gap-3">
          <Wordmark />
          <p className="mr-auto ml-1 truncate text-sm text-muted">
            <span className="sr-only">Signed in as </span>{session.name}
          </p>
          <button type="button" onClick={() => setTripsOpen(true)} className={quietButton}>My trips</button>
          <button type="button" onClick={() => newChat()} className={quietButton}>New chat</button>
          <button type="button" onClick={() => signOut()} className={quietButton}>Log out</button>
          {/* Interim switch until the Scene's sun/moon button replaces it. */}
          <button type="button" onClick={toggleTheme} aria-pressed={theme === 'dark'} aria-label="Dark theme"
            className={quietButton}>
            {theme === 'dark' ? <Moon aria-hidden="true" className="size-4" /> : <Sun aria-hidden="true" className="size-4" />}
          </button>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 pt-6">
        <ChatPanel key={chatKey} token={session.token} initialTrip={openedTrip}
          onUnauthorized={signOut} onOpenTrips={() => setTripsOpen(true)} />
      </main>
      {tripsOpen && (
        <TripsDialog token={session.token} onClose={() => setTripsOpen(false)} onUnauthorized={signOut}
          onOpenTrip={(trip) => { setTripsOpen(false); newChat(trip) }} />
      )}
    </div>
  )
}
