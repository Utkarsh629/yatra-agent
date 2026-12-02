import { useEffect, useRef, useState } from 'react'
import { login } from '../api.js'

// Messages written for people; a 422 shows the server's own name rule (the server is the only judge).
function errorText(error) {
  if (error.status === 401) return "That access code isn't right."
  return error.message
}

export default function LoginForm({ onLogin }) {
  const [code, setCode] = useState('')
  const [name, setName] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const errorRef = useRef(null)

  // Move focus to a new error so keyboard and screen-reader users land on it.
  useEffect(() => {
    if (error) errorRef.current?.focus()
  }, [error])

  async function handleSubmit(event) {
    event.preventDefault() // stop the browser's own form submit (a full page reload)
    setPending(true)
    setError('')
    try {
      onLogin(await login(code, name))
    } catch (err) {
      setError(errorText(err))
      setPending(false)
    }
  }

  const inputClass =
    'mt-1 block w-full rounded-md border border-line bg-raised px-3 py-2 text-base text-ink ' +
    'focus:border-accent focus:outline-2 focus:outline-offset-0 focus:outline-accent/30'

  return (
    <form onSubmit={handleSubmit} className="space-y-4" noValidate>
      <div>
        <label htmlFor="code" className="block text-sm font-medium">Access code</label>
        <input id="code" type="password" autoComplete="current-password" required
          value={code} onChange={(e) => setCode(e.target.value)} className={inputClass} />
      </div>

      <div>
        <label htmlFor="name" className="block text-sm font-medium">Your name</label>
        <input id="name" type="text" autoComplete="given-name" required maxLength={30}
          aria-describedby="name-hint"
          value={name} onChange={(e) => setName(e.target.value)} className={inputClass} />
        <p id="name-hint" className="mt-1 text-sm text-muted">
          Up to 30 characters: a–z, 0–9, spaces, . _ -. Not case-sensitive; your saved trips are kept under this name.
        </p>
      </div>

      {error && (
        // tabIndex={-1}: focusable from code (see the effect above) but not a Tab stop.
        <p ref={errorRef} tabIndex={-1} role="alert"
          className="rounded-md bg-danger-soft px-3 py-2 text-sm text-danger outline-none">
          {error}
        </p>
      )}

      <button type="submit" disabled={pending || !code || !name.trim()}
        className="w-full rounded-md bg-accent px-4 py-2 font-medium text-surface hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60">
        {pending ? 'Signing in…' : 'Sign in'}
      </button>
    </form>
  )
}
