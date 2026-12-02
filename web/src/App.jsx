import { useState } from 'react'
import LoginForm from './components/LoginForm.jsx'
import ServerBanner from './components/ServerBanner.jsx'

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

  function signIn(newSession) {
    localStorage.setItem(SESSION_KEY, JSON.stringify(newSession))
    setSession(newSession)
  }

  // Also the handler for a 401 from any later call (step 24): an expired token means sign in again.
  function signOut() {
    localStorage.removeItem(SESSION_KEY)
    setSession(null)
  }

  return (
    <div className="min-h-dvh">
      <ServerBanner />
      <main className="mx-auto max-w-md px-4 py-12 sm:py-20">
        <h1 className="text-3xl font-semibold tracking-tight">Yatra</h1>
        <p className="mt-2 text-muted">
          Plan a family or group trip in India: places that fit your budget and season, then a
          day-by-day plan with trains, flights and costs.
        </p>

        <div className="mt-8 rounded-md border border-line bg-raised p-6">
          {session ? (
            <div className="space-y-4">
              <p>
                Signed in as <span className="font-medium">{session.name}</span>.
              </p>
              <p className="text-sm text-muted">The chat arrives in the next step.</p>
              <button type="button" onClick={signOut}
                className="rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
                Log out
              </button>
            </div>
          ) : (
            <>
              <h2 className="mb-4 text-lg font-medium">Sign in</h2>
              <LoginForm onLogin={signIn} />
            </>
          )}
        </div>
      </main>
    </div>
  )
}
