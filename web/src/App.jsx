import { useState } from 'react'
import ChatPanel from './components/ChatPanel.jsx'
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
  // Changing a component's `key` makes React build a fresh one: "New chat" = an empty ChatPanel.
  const [chatKey, setChatKey] = useState(0)

  function signIn(newSession) {
    localStorage.setItem(SESSION_KEY, JSON.stringify(newSession))
    setSession(newSession)
  }

  // Also ChatPanel's 401 handler: an expired or invalid token means sign in again.
  function signOut() {
    localStorage.removeItem(SESSION_KEY)
    setSession(null)
  }

  const quietButton =
    'rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-raised ' +
    'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

  if (!session) {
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
            <h2 className="mb-4 text-lg font-medium">Sign in</h2>
            <LoginForm onLogin={signIn} />
          </div>
        </main>
      </div>
    )
  }

  return (
    <div className="min-h-dvh">
      <ServerBanner />
      <header className="border-b border-line">
        <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3">
          <h1 className="text-xl font-semibold tracking-tight">Yatra</h1>
          <p className="mr-auto truncate text-sm text-muted">
            <span className="sr-only">Signed in as </span>{session.name}
          </p>
          <button type="button" onClick={() => setChatKey((k) => k + 1)} className={quietButton}>New chat</button>
          <button type="button" onClick={signOut} className={quietButton}>Log out</button>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 pt-6">
        <ChatPanel key={chatKey} token={session.token} onUnauthorized={signOut} />
      </main>
    </div>
  )
}
