import { useEffect, useRef, useState } from 'react'
import { ApiError, devSignIn, getConfig, googleSignIn, requestAccess } from '../api.js'

// Google Identity Services. It must load from Google (it can't be self-hosted); loaded only on this
// sign-in page, so signed-in users and sample-trip visitors never fetch it.
const GIS_SRC = 'https://accounts.google.com/gsi/client'

function loadGoogleScript() {
  if (window.google?.accounts?.id) return Promise.resolve()
  return new Promise((resolve, reject) => {
    let script = document.querySelector(`script[src="${GIS_SRC}"]`)
    if (!script) {
      script = Object.assign(document.createElement('script'), { src: GIS_SRC, async: true })
      document.head.append(script)
    }
    script.addEventListener('load', () => resolve(), { once: true })
    script.addEventListener('error', () => reject(new Error("Couldn't load Google sign-in.")), { once: true })
  })
}

const linkButton =
  'rounded-sm font-medium text-accent-text underline underline-offset-2 hover:text-accent-strong ' +
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

// phase: ready -> signing-in -> (signed in) | not-invited | pending | requested | error
export default function GoogleSignIn({ onSignIn, notice }) {
  const [config, setConfig] = useState(null)
  const [phase, setPhase] = useState('ready')
  const [message, setMessage] = useState('')
  const [attempt, setAttempt] = useState(0) // bumped by "Try again" to reload config and the button
  const buttonRef = useRef(null)
  const credential = useRef(null) // Google's ID token, kept in memory for "Request access" (valid ~1 h)
  const statusRef = useRef(null)

  async function handleCredential(idToken) {
    credential.current = idToken
    setPhase('signing-in')
    try {
      const { token, user } = await googleSignIn(idToken)
      onSignIn({ token, ...user }) // { token, name, email, role }
    } catch (error) {
      if (error instanceof ApiError && error.code === 'not_invited') {
        setPhase(error.detail.requested ? 'pending' : 'not-invited')
      } else {
        setMessage(error.message)
        setPhase('error')
      }
    }
  }

  // Google's button gets its callback once (in the effect below), so it calls through this ref,
  // which this effect points at the latest handleCredential after every render.
  const onCredential = useRef(null)
  useEffect(() => { onCredential.current = handleCredential })

  useEffect(() => {
    let cancelled = false
    getConfig()
      .then(async (data) => {
        if (cancelled) return
        setConfig(data)
        await loadGoogleScript()
        if (cancelled || !buttonRef.current) return
        window.google.accounts.id.initialize({
          client_id: data.google_client_id,
          callback: (response) => onCredential.current(response.credential),
        })
        window.google.accounts.id.renderButton(buttonRef.current,
          { theme: 'outline', size: 'large', text: 'signin_with', shape: 'rectangular', width: 280 })
      })
      .catch((error) => {
        if (cancelled) return
        setMessage(error.message)
        setPhase('error')
      })
    return () => { cancelled = true }
  }, [attempt])

  // Screen readers hear each new outcome: focus moves to the message.
  useEffect(() => {
    if (phase !== 'ready' && phase !== 'signing-in') statusRef.current?.focus()
  }, [phase])

  async function askForAccess() {
    try {
      await requestAccess(credential.current)
      setPhase('requested')
    } catch (error) {
      // 401 here usually means the Google token (about an hour) has expired.
      setMessage(error.status === 401 ? 'Please sign in with Google again, then ask for access.' : error.message)
      setPhase('error')
    }
  }

  function tryAgain() {
    setMessage('')
    setPhase('ready')
    setAttempt((n) => n + 1)
  }

  async function devSubmit(event) {
    event.preventDefault() // stop the browser's own form submit (a page reload)
    setPhase('signing-in')
    try {
      const { token, user } = await devSignIn(new FormData(event.currentTarget).get('email'))
      onSignIn({ token, ...user })
    } catch (error) {
      if (error instanceof ApiError && error.code === 'not_invited') setPhase('not-invited')
      else {
        setMessage(error.message)
        setPhase('error')
      }
    }
  }

  const outcome = {
    'not-invited': (
      <>
        <p className="font-semibold">Yatra is invite-only.</p>
        <p className="mt-1">Ask for access and the owner will add you.</p>
        <button type="button" onClick={askForAccess}
          className="mt-3 rounded-md bg-accent px-4 py-2 text-sm font-medium text-surface hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Request access
        </button>
      </>
    ),
    pending: (
      <>
        <p className="font-semibold">Your request is pending.</p>
        <p className="mt-1">You can sign in as soon as the owner adds you.</p>
      </>
    ),
    requested: (
      <>
        <p className="font-semibold">Thanks, your request is in.</p>
        <p className="mt-1">You can sign in as soon as the owner adds you.</p>
      </>
    ),
    error: (
      <>
        <p>{message}</p>
        <button type="button" onClick={tryAgain} className={`mt-2 text-sm ${linkButton}`}>Try again</button>
      </>
    ),
  }[phase]

  return (
    <div className="space-y-4">
      {notice && <p role="status" className="rounded-md bg-marigold-soft px-3 py-2 text-sm text-ink">{notice}</p>}
      <p className="text-sm text-muted">Sign in with your Google account. Yatra is invite-only for now.</p>

      {/* Google draws its own button (an iframe) into this box. */}
      <div ref={buttonRef} className="flex min-h-11 justify-center" aria-busy={!config} />
      {!config && phase !== 'error' && <p role="status" className="text-center text-sm text-muted">Loading sign-in…</p>}
      {phase === 'signing-in' && <p role="status" className="text-center text-sm text-muted">Signing you in…</p>}

      {outcome && (
        // tabIndex -1: focusable from code (the effect above), not a Tab stop.
        <div ref={statusRef} tabIndex={-1} role="status"
          className={`rounded-md px-3 py-3 text-sm outline-none ${phase === 'error'
            ? 'bg-danger-soft text-danger' : 'bg-notice text-ink'}`}>
          {outcome}
        </div>
      )}

      {config?.dev_login && (
        <form onSubmit={devSubmit} className="border-t border-line pt-4">
          <label htmlFor="dev-email" className="block text-xs font-medium text-muted">
            Dev sign-in (fake mode only)
          </label>
          <div className="mt-1 flex gap-2">
            <input id="dev-email" name="email" type="email" required autoComplete="email"
              className="w-full rounded-md border border-line bg-raised px-3 py-1.5 text-sm focus:border-accent focus:outline-2 focus:outline-accent/30" />
            <button type="submit" className="shrink-0 rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
              Sign in
            </button>
          </div>
        </form>
      )}
    </div>
  )
}
