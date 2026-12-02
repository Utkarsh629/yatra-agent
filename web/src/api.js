// Every call to the FastAPI backend goes through here.
// RULE: server and model text is shown as plain text only (React escapes it). Never as HTML.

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

export async function request(path, { token, body, signal } = {}) {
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

  const data = await response.json().catch(() => null) // an error page from a proxy may not be JSON
  if (!response.ok) {
    throw new ApiError(response.status, detailText(data?.detail) || `Request failed (${response.status})`)
  }
  return data
}

export const health = (signal) => request('/api/health', { signal })

export const login = (code, name) => request('/api/session', { body: { code, name } })
