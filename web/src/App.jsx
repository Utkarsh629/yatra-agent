import { useCallback, useEffect, useState } from 'react'
import { health } from './api.js'
import ChatPanel from './components/ChatPanel.jsx'
import Landing from './components/Landing.jsx'
import { ThemeToggle } from './components/Header.jsx'
import SampleTrip from './components/SampleTrip.jsx'
import Scene from './components/Scene.jsx'
import Splash from './components/Splash.jsx'
import TripsDialog from './components/TripsDialog.jsx'
import { demoName, loadDemo } from './demo.js'
import { ENDING_MS, PREVIEW_MS, healthCheck, splashFlag, takeFullSplash, watchHealth } from './splash.js'
import { useTheme } from './theme.js'

const SESSION_KEY = 'yatra.session'

// Dev replay (demo.js): null in production builds and for unknown names. Read once, at load.
const SEARCH = typeof window === 'undefined' ? '' : window.location.search
const DEMO = demoName(SEARCH, import.meta.env.DEV)
// Dev-only splash preview (?splash=slow|fail), null in production builds.
const SPLASH_FLAG = splashFlag(SEARCH, import.meta.env.DEV)
const reducedMotion = () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

// The health check on load, and the cold-start splash over the app while it is slow (splash.js). The screens stay
// mounted under it, inert, so nothing they started is lost. Demo mode has no server: no check, no splash.
export default function App() {
  const [phase, setPhase] = useState(DEMO ? 'done' : 'checking')
  const [full, setFull] = useState(null) // full or short splash: decided when it first shows
  const [attempt, setAttempt] = useState(0) // bumped by the down card's Try again

  useEffect(() => {
    if (DEMO) return
    return watchHealth({
      check: healthCheck(SPLASH_FLAG, health),
      giveUpAfter: SPLASH_FLAG === 'fail' ? PREVIEW_MS : undefined,
      endingMs: reducedMotion() ? 0 : ENDING_MS, // never hold the app for an animation nobody sees
      onPhase: (next) => {
        if (next === 'waiting') setFull((decided) => decided ?? takeFullSplash())
        setPhase(next)
      },
    })
  }, [attempt])

  const covering = phase === 'waiting' || phase === 'ending' || phase === 'down'
  return (
    <>
      <div inert={covering} aria-hidden={covering || undefined}><Screens /></div>
      {covering && (
        <Splash phase={phase} full={full} reduced={reducedMotion()}
          onRetry={() => { setPhase('waiting'); setAttempt((n) => n + 1) }} />
      )}
    </>
  )
}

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

function Screens() {
  // A function passed to useState runs once, on the first render only.
  const [session, setSession] = useState(loadSession)
  // Changing a component's `key` makes React build a fresh one: "New chat" = an empty ChatPanel.
  const [chatKey, setChatKey] = useState(0)
  const [openedTrip, setOpenedTrip] = useState(null) // a saved trip the current chat continues
  const [tripsOpen, setTripsOpen] = useState(false)
  const [showSample, setShowSample] = useState(false) // signed out only
  const [notice, setNotice] = useState('') // why the last session ended, shown on the sign-in page
  const [theme, toggleTheme] = useTheme()
  const [demo, setDemo] = useState(null) // the loaded scenario
  useEffect(() => { if (DEMO) loadDemo(DEMO).then(setDemo) }, [])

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

  // Signed-out screens until step 7: the round toggle top-right wherever the orb is hidden.
  const cornerToggle = (className) => (
    <ThemeToggle theme={theme} onToggle={toggleTheme} className={`glass fixed top-3 right-3 z-20 ${className}`} />
  )

  // Dev replay: a chat with no session, no health check, no saved trips. Nothing here calls the API.
  if (DEMO) {
    if (!demo) return null // the scenario file is still loading (a local module, a few ms)
    return (
      <div className="min-h-dvh">
        <ChatPanel key={chatKey} token={null} demo={demo}
          header={{ name: `Demo: ${DEMO}`, theme, onToggleTheme: toggleTheme, onNewChat: () => newChat() }}
          onUnauthorized={() => {}} />
      </div>
    )
  }

  if (!session && showSample) {
    return (
      <>
        {/* No orb here: the top bar has the theme toggle. */}
        <Scene theme={theme} onToggleTheme={toggleTheme} orbShowFrom="" />
        <SampleTrip theme={theme} onToggleTheme={toggleTheme} onBack={() => setShowSample(false)} />
      </>
    )
  }

  if (!session) {
    return (
      <div className="min-h-dvh">
        {/* Orb from 900px, where the 416px column clears it (see Scene). */}
        <Scene theme={theme} onToggleTheme={toggleTheme} orbShowFrom="min-[900px]:block" />
        {cornerToggle('min-[900px]:hidden')}
        <Landing onSignIn={signIn} notice={notice} onShowSample={() => setShowSample(true)} />
      </div>
    )
  }

  return (
    <div className="min-h-dvh">
      <ChatPanel key={chatKey} token={session.token} initialTrip={openedTrip}
        header={{ name: session.name, theme, onToggleTheme: toggleTheme, onNewChat: () => newChat(), onLogOut: () => signOut() }}
        onUnauthorized={signOut} onOpenTrips={() => setTripsOpen(true)} />
      {tripsOpen && (
        <TripsDialog token={session.token} onClose={() => setTripsOpen(false)} onUnauthorized={signOut}
          onOpenTrip={(trip) => { setTripsOpen(false); newChat(trip) }} />
      )}
    </div>
  )
}
