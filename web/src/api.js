// Every call to the FastAPI backend goes through here.
// RULE: server and model text is shown as plain text only (React escapes it). Never as HTML.

import { readEvents } from './sse.js'

// Empty in development (the Vite proxy forwards /api); the API's URL in production.
const BASE = import.meta.env.VITE_API_URL ?? ''

export class ApiError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status // 0 = the server couldn't be reached
  }
}

// FastAPI's `detail` is a string for our own errors, or a list of field errors for a 422.
function detailText(detail) {
  if (typeof detail === 'string') return detail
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
    throw new ApiError(response.status, detailText(data?.detail) || `Request failed (${response.status})`)
  }
  return response
}

export async function request(path, options) {
  return (await send(path, options)).json()
}

export const health = (signal) => request('/api/health', { signal })

export const login = (code, name) => request('/api/session', { body: { code, name } })

// One chat turn. Errors before the stream starts (401, 403, 422, 429) throw here; after that,
// events arrive one by one: thread, step, route, reply, candidates, itinerary, error.
export async function streamChat({ token, message, threadId, signal }) {
  const response = await send('/api/chat', { token, signal, body: { message, thread_id: threadId } })
  return readEvents(response)
}

export const listTrips = (token) => request('/api/trips', { token })

// encodeURIComponent: the id goes into the URL path; it should be a UUID, but never trust that.
export const getTrip = (token, id) => request(`/api/trips/${encodeURIComponent(id)}`, { token })
