// Reads a text/event-stream response body. EventSource can't do this: it only sends GET with no
// headers, and /api/chat is a POST with a token. Plain JavaScript, no Vite or browser-only APIs,
// so `node --test` can run sse.test.js against it.

// One block of "field: value" lines -> {event, data}, or null for a block with no data
// (e.g. a ":" keep-alive comment). FastAPI JSON-encodes every data value.
function parseBlock(block) {
  let event = 'message' // the SSE default when a block names no event
  const data = []
  for (const line of block.split('\n')) {
    if (line.startsWith(':')) continue // comment / keep-alive
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    let value = colon === -1 ? '' : line.slice(colon + 1)
    if (value.startsWith(' ')) value = value.slice(1) // the spec strips one space after the colon
    if (field === 'event') event = value
    else if (field === 'data') data.push(value)
  }
  return data.length ? { event, data: JSON.parse(data.join('\n')) } : null
}

// An async generator: the caller writes `for await (const e of readEvents(response))`, and each
// loop waits until the next complete event has arrived over the network.
export async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    // Hold back a trailing "\r": its "\n" may come in the next chunk, and converting it now
    // would turn one "\r\n" into two line breaks (a false end of event).
    const carry = buffer.endsWith('\r') ? '\r' : ''
    const blocks = buffer.slice(0, buffer.length - carry.length).replace(/\r\n?/g, '\n').split('\n\n')
    buffer = blocks.pop() + carry // a network chunk can end mid-event: keep the unfinished tail
    for (const block of blocks) {
      const parsed = parseBlock(block)
      if (parsed) yield parsed
    }
  }
  const last = parseBlock(buffer.trim()) // a final event without the closing blank line
  if (last) yield last
}
