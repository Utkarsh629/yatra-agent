import { MapPin } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { ApiError, getTrip, listTrips } from '../api.js'

const formatDate = (iso) => new Date(iso).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })

// "My trips": a native <dialog> opened with showModal(). The browser keeps focus inside it,
// closes it on Esc, makes the page behind inert, and puts focus back on the opener when it closes.
// The parent mounts it only while open, so each opening starts with fresh state and a fresh list
// (a plan finished a moment ago is in it).
export default function TripsDialog({ token, onClose, onOpenTrip, onUnauthorized }) {
  const dialogRef = useRef(null)
  const [trips, setTrips] = useState(null) // null = loading
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0) // bumped by Retry
  const [opening, setOpening] = useState(null) // id of the trip being fetched

  // No cleanup that calls close(): in development React runs effects twice, and close() would fire
  // onClose and unmount the dialog at once. Unmounting removes the element, which ends the modal.
  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog.open) dialog.showModal()
  }, [])

  // attempt is in the dependencies, so Retry fetches again.
  useEffect(() => {
    let cancelled = false // ignore a late answer if the dialog closed meanwhile
    listTrips(token)
      .then((list) => { if (!cancelled) setTrips(list) })
      .catch((err) => {
        if (cancelled) return
        if (err instanceof ApiError && err.status === 401) onUnauthorized()
        else setError(err.message)
      })
    return () => { cancelled = true }
  }, [token, attempt, onUnauthorized])

  function fail(err) {
    if (err instanceof ApiError && err.status === 401) onUnauthorized()
    else setError(err.message)
  }

  async function openTrip(id) {
    setOpening(id)
    try {
      onOpenTrip(await getTrip(token, id)) // the parent swaps in the trip and closes the dialog
    } catch (err) {
      fail(err)
      setOpening(null)
    }
  }

  let body
  if (error) {
    body = (
      <div role="alert" className="space-y-2">
        <p className="text-danger">{error}</p>
        <button type="button" onClick={() => { setError(''); setTrips(null); setAttempt((n) => n + 1) }}
          className="rounded-md border border-line px-3 py-1.5 text-sm font-medium hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
          Retry
        </button>
      </div>
    )
  } else if (trips === null) {
    body = <p role="status" className="text-muted">Loading your trips…</p>
  } else if (trips.length === 0) {
    body = <p className="text-muted">No saved trips yet. A plan is saved when it's finished.</p>
  } else {
    body = (
      <ul className="divide-y divide-line">
        {trips.map((trip) => (
          <li key={trip.id}>
            <button type="button" onClick={() => openTrip(trip.id)} disabled={opening !== null}
              className="flex w-full items-baseline justify-between gap-3 rounded-sm px-2 py-3 text-left hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-wait disabled:opacity-60">
              <span className="flex items-baseline gap-2">
                <MapPin aria-hidden="true" className="size-4 shrink-0 self-center text-marigold-strong" />
                <span className="font-medium">{trip.destination}</span>
                <span className="text-muted"> · {trip.days === 1 ? '1 day' : `${trip.days} days`}</span>
              </span>
              <span className="shrink-0 text-sm text-muted">
                {opening === trip.id ? 'Opening…' : formatDate(trip.created_at)}
              </span>
            </button>
          </li>
        ))}
      </ul>
    )
  }

  return (
    // onClose also fires on Esc, so React's `open` state stays in step with the browser.
    <dialog ref={dialogRef} onClose={onClose} aria-labelledby="trips-heading"
      className="m-auto w-[calc(100%-2rem)] max-w-md rounded-md border border-line bg-raised p-0 text-ink backdrop:bg-ink/40">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <h2 id="trips-heading" className="text-xl font-semibold">My trips</h2>
        {/* close() fires the dialog's close event, which calls onClose: one path for ✕ and Esc */}
        <button type="button" onClick={() => dialogRef.current.close()} aria-label="Close"
          className="rounded-md px-2 py-1 text-muted hover:bg-surface hover:text-ink focus-visible:outline-2 focus-visible:outline-accent">
          <span aria-hidden="true">✕</span>
        </button>
      </div>
      <div className="max-h-[70dvh] overflow-y-auto px-4 py-3">{body}</div>
    </dialog>
  )
}
