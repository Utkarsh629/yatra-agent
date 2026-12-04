// Every call to the FastAPI backend goes through here.
// RULE: server and model text is shown as plain text only (React escapes it). Never as HTML.

import { readEvents } from './sse.js'

// Empty in development (the Vite proxy forwards /api); the API's URL in production.
const BASE = import.meta.env.VITE_API_URL ?? ''

export class ApiError extends Error {
  constructor(status, message, detail = null, retryAfter = null) {
    super(message)
    this.status = status // 0 = the server couldn't be reached
    this.code = detail?.code ?? null // set by our structured errors, e.g. "not_invited", "access_removed"
    this.detail = detail // the whole structured detail, e.g. { code, message, requested }
    this.retryAfter = retryAfter // seconds, from a Retry-After header (the 503 "waking up"); null when absent
  }
}

// The session can't continue: the token expired (401) or the user's access was removed (403).
export const endsSession = (error) => error instanceof ApiError && (error.status === 401 || error.code === 'access_removed')

// FastAPI's `detail` is a string for most errors, a list of field errors for a 422, or our own
// { code, message, ... } object for the invite-only answers.
function detailText(detail) {
  if (typeof detail === 'string') return detail
  if (detail?.message) return detail.message
  if (Array.isArray(detail) && detail.length > 0) {
    // Pydantic prefixes a validator's message with "Value error, "; the rest is our sentence.
    return String(detail[0].msg ?? '').replace(/^Value error, /, '')
  }
  return ''
}

// Sends the request; returns the Response if it is OK, else throws an ApiError.
async function send(path, { token, body, signal } = {}) {
  const headers = {}
  if (body !== undefined) headers['content-type'] = 'application/json'
  if (token) headers.authorization = `Bearer ${token}`

  let response
  try {
    response = await fetch(BASE + path, {
      method: body === undefined ? 'GET' : 'POST',
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if (error.name === 'AbortError') throw error // the caller cancelled; not a server problem
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.")
  }
  if (!response.ok) {
    const data = await response.json().catch(() => null) // an error page from a proxy may not be JSON
    const detail = data?.detail
    const structured = detail && typeof detail === 'object' && !Array.isArray(detail) ? detail : null
    const retryAfter = Number.parseInt(response.headers.get('retry-after'), 10) // NaN for an HTTP date or none
    throw new ApiError(response.status, detailText(detail) || `Request failed (${response.status})`, structured,
      Number.isNaN(retryAfter) ? null : retryAfter)
  }
  return response
}

export async function request(path, options) {
  return (await send(path, options)).json()
}

export const health = (signal) => request('/api/health', { signal })

export const getConfig = () => request('/api/config') // { google_client_id, dev_login }

// credential: the ID token Google's button hands us. Our answer: { token, user: { name, email, role } }.
export const googleSignIn = (credential) => request('/api/session/google', { body: { credential } })

// The same Google ID token, so nobody can request access in someone else's name.
export const requestAccess = (credential) => request('/api/access-request', { body: { credential } })

// FAKE_GRAPH mode only (the server answers 404 otherwise): sign in as an invited email, no Google.
export const devSignIn = (email) => request('/api/session/dev', { body: { email } })

// One chat turn. Errors before the stream starts (401, 403, 422, 429) throw here; after that,
// events arrive one by one: thread, step, route, reply, candidates, itinerary, error.
export async function streamChat({ token, message, threadId, signal }) {
  const response = await send('/api/chat', { token, signal, body: { message, thread_id: threadId } })
  return readEvents(response)
}

export const listTrips = (token) => request('/api/trips', { token })

// encodeURIComponent: the id goes into the URL path; it should be a UUID, but never trust that.
export const getTrip = (token, id) => request(`/api/trips/${encodeURIComponent(id)}`, { token })
