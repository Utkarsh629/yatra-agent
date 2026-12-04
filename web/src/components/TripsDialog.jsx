import { useEffect, useRef, useState } from 'react'
import { endsSession, getTrip, listTrips } from '../api.js'
import { restoreFocus, trapTab } from '../focus.js'
import { tripDetails } from '../tripText.js'
import { focusRing, quietButton } from '../ui.js'
import ErrorCard from './ErrorCard.jsx'


// "My trips": a native <dialog> opened with showModal(). The browser keeps focus inside it, closes it on Esc and
// makes the page behind inert. Focus goes back to the opener explicitly (restoreFocus), not left to the browser:
// the dialog is unmounted on close, and on phones the opener is the header's Menu button.
// The parent mounts it only while open, so each opening starts with fresh state and a fresh list
// (a plan finished a moment ago is in it).
export default function TripsDialog({ token, onClose, onOpenTrip, onUnauthorized }) {
  const dialogRef = useRef(null)
  const [trips, setTrips] = useState(null) // null = loading
  const [error, setError] = useState(null) // { text, status } for ErrorCard
  const [attempt, setAttempt] = useState(0) // bumped by Retry
  const [opening, setOpening] = useState(null) // id of the trip being fetched
  // Whatever had focus when the dialog mounted (My trips, or the Menu button), read once.
  const opener = useRef(typeof document === 'undefined' ? null : document.activeElement)

  // No cleanup that calls close(): in development React runs effects twice, and close() would fire
  // onClose and unmount the dialog at once. Unmounting removes the element, which ends the modal.
  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog.open) dialog.showModal()
  }, [])

  // On unmount (closed by Esc, ✕ or opening a trip): back to the opener if it is still on the page.
  useEffect(() => () => { restoreFocus(opener.current) }, [])

  // attempt is in the dependencies, so Retry fetches again.
  useEffect(() => {
    let cancelled = false // ignore a late answer if the dialog closed meanwhile
    listTrips(token)
      .then((list) => { if (!cancelled) setTrips(list) })
      .catch((err) => {
        if (cancelled) return
        if (endsSession(err)) onUnauthorized(err)
        else setError({ text: err.message, status: err.status })
      })
    return () => { cancelled = true }
  }, [token, attempt, onUnauthorized])

  function fail(err) {
    if (endsSession(err)) onUnauthorized(err)
    else setError({ text: err.message, status: err.status })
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
      <div role="alert">
        <ErrorCard message={error} headingLevel="h3"
          onRetry={() => { setError(null); setTrips(null); setAttempt((n) => n + 1) }} />
      </div>
    )
  } else if (trips === null) {
    body = <p role="status" className="text-muted">Loading your trips…</p>
  } else if (trips.length === 0) {
    body = (
      <>
        <p>No saved trips yet.</p>
        <p className="mt-1 text-sm text-muted">A plan is saved when it's finished.</p>
      </>
    )
  } else {
    body = (
      <ul className="divide-y divide-line">
        {trips.map((trip) => (
          <li key={trip.id} className="flex items-center justify-between gap-4 py-4">
            <div className="min-w-0">
              <p className="truncate font-heading text-lg leading-tight">{trip.destination}</p>
              <p className="text-sm text-muted">{tripDetails(trip)}</p>
            </div>
            {/* The name says which trip, for a list of identical "Open" buttons. */}
            <button type="button" onClick={() => openTrip(trip.id)} disabled={opening !== null}
              className={`${quietButton} shrink-0 disabled:cursor-wait disabled:opacity-60`}>
              {opening === trip.id ? 'Opening…' : <>Open<span className="sr-only"> {trip.destination}</span></>}
            </button>
          </li>
        ))}
      </ul>
    )
  }

  return (
    // onClose also fires on Esc, so React's `open` state stays in step with the browser.
    // glass: blurred where supported, solid otherwise (and under reduced transparency).
    <dialog ref={dialogRef} onClose={onClose} aria-labelledby="trips-heading"
      onKeyDown={(event) => trapTab(event, [...dialogRef.current.querySelectorAll('button:not([disabled])')], document.activeElement)}
      className="glass m-auto w-[calc(100%-2rem)] max-w-md rounded-[24px] p-0 text-text backdrop:bg-sky/70 backdrop:backdrop-blur-sm reduce-transparency:backdrop:bg-sky">
      <div className="flex items-center justify-between gap-4 px-6 pt-6 pb-2">
        <h2 id="trips-heading" className="text-[26px] leading-tight">My trips</h2>
        {/* close() fires the dialog's close event, which calls onClose: one path for ✕ and Esc */}
        <button type="button" onClick={() => dialogRef.current.close()} aria-label="Close"
          className={`flex size-11 shrink-0 items-center justify-center rounded-full text-muted hover:bg-glass-solid hover:text-text ${focusRing}`}>
          <span aria-hidden="true">✕</span>
        </button>
      </div>
      <div className="max-h-[70dvh] overflow-y-auto px-6 pb-6">{body}</div>
    </dialog>
  )
}
