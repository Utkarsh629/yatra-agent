import { useEffect, useRef, useState } from 'react'
import ItineraryPanel from './ItineraryPanel.jsx'

// The no-login sample: a real plan exported by scripts/export_sample.py into public/, served as a
// static file by Vite or Vercel. No API call, so it works even while the backend sleeps.
export default function SampleTrip({ onBack }) {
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
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" onClick={onBack}
          className="rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-raised focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          <span aria-hidden="true">← </span>Back
        </button>
        <button type="button" onClick={onBack}
          className="rounded-md bg-accent px-3 py-1.5 text-sm font-medium text-surface hover:bg-accent-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Sign in to plan your own
        </button>
      </div>

      {status === 'loading' && <p role="status" className="text-muted">Loading the sample trip…</p>}
      {status === 'missing' && <p role="status" className="text-muted">The sample trip isn't available yet.</p>}
      {status === 'ready' && (
        <>
          <p className="rounded-md border border-line bg-notice px-3 py-2 text-sm">
            Sample trip: a real plan Yatra made on {exported}. Prices are estimates.
          </p>
          <ItineraryPanel plan={sample.plan} headingRef={headingRef} />
        </>
      )}
    </div>
  )
}
