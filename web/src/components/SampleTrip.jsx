import { useEffect, useRef, useState } from 'react'
import { quietButton } from '../ui.js'
import { ThemeToggle } from './Header.jsx'
import TripPanel from './TripPanel.jsx'

// The no-login sample: a real plan exported by scripts/export_sample.py into public/, served as a
// static file by Vite or Vercel. No API call, so it works even while the backend sleeps.
// A top bar like the signed-in header (wordmark, theme toggle, Sign in back to the landing), then the plan.
export default function SampleTrip({ theme, onToggleTheme, onBack }) {
  const [sample, setSample] = useState(null)
  const [status, setStatus] = useState('loading') // loading | ready | missing
  const headingRef = useRef(null)

  useEffect(() => {
    let cancelled = false
    fetch('/sample-trip.json')
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(response.status))))
      .then((data) => {
        if (cancelled) return
        setSample(data)
        setStatus('ready')
      })
      .catch(() => { if (!cancelled) setStatus('missing') })
    return () => { cancelled = true }
  }, [])

  // Land keyboard and screen-reader users on the plan once it has loaded.
  useEffect(() => {
    if (status === 'ready') headingRef.current?.focus()
  }, [status])

  const exported = sample && new Date(sample.exported_at).toLocaleDateString('en-IN',
    { day: 'numeric', month: 'short', year: 'numeric' })

  return (
    <>
      <header className="glass sticky top-0 z-10 border-x-0! border-t-0!">
        <div className="mx-auto flex max-w-[912px] items-center gap-2 px-4 py-2">
          <p className="mr-auto font-heading text-[30px] leading-none">
            <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span>tra</span>
            <span className="sr-only">Yatra</span>
          </p>
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          <button type="button" onClick={onBack} className={quietButton}>Sign in</button>
        </div>
      </header>
      <main className="mx-auto max-w-[912px] space-y-6 px-4 pt-6 pb-16">
        {status === 'loading' && <p role="status" className="glass rounded-2xl px-4 py-3 text-muted">Loading the sample trip…</p>}
        {status === 'missing' && <p role="status" className="glass rounded-2xl px-4 py-3 text-muted">The sample trip isn't available yet.</p>}
        {status === 'ready' && (
          <>
            <div className="glass rounded-2xl px-4 py-3">
              <p className="font-medium">This is a sample plan. Sign in to plan your own.</p>
              <p className="mt-1 text-sm text-muted">A real plan Yatra made on {exported}. Prices are estimates.</p>
            </div>
            <TripPanel plan={sample.plan} headingRef={headingRef} />
          </>
        )}
      </main>
    </>
  )
}
