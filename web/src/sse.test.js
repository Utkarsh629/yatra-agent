// Run: npm test (Node's built-in test runner; no test library).
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readEvents } from './sse.js'

// A fake fetch Response whose body arrives in the given network chunks.
function responseFrom(chunks) {
  const bytes = new TextEncoder()
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(bytes.encode(chunk))
      controller.close()
    },
  })
  return { body }
}

async function collect(chunks) {
  const events = []
  for await (const e of readEvents(responseFrom(chunks))) events.push(e)
  return events
}

test('reads events in order and JSON-decodes data', async () => {
  const events = await collect(['event: thread\ndata: "ravi:1"\n\nevent: step\ndata: "Reading…"\n\n'])
  assert.deepEqual(events, [{ event: 'thread', data: 'ravi:1' }, { event: 'step', data: 'Reading…' }])
})

test('an event split across network chunks is joined', async () => {
  const events = await collect(['event: rep', 'ly\ndata: {"a":', ' [1, 2]}\n', '\nevent: step\ndata: "x"\n\n'])
  assert.deepEqual(events, [{ event: 'reply', data: { a: [1, 2] } }, { event: 'step', data: 'x' }])
})

test('several data lines are joined with a newline', async () => {
  // Each line alone is broken JSON; joined with "\n" they form [1,\n2].
  assert.deepEqual(await collect(['event: candidates\ndata: [1,\ndata: 2]\n\n']),
    [{ event: 'candidates', data: [1, 2] }])
})

test('keep-alive comments are skipped', async () => {
  assert.deepEqual(await collect([': ping\n\nevent: step\n: inside\ndata: "x"\n\n']), [{ event: 'step', data: 'x' }])
})

test('CRLF line ends work, even with \\r and \\n in different chunks', async () => {
  const events = await collect(['event: step\r\ndata: "a"\r', '\n\r\nevent: step\r\ndata: "b"\r\n\r\n'])
  assert.deepEqual(events, [{ event: 'step', data: 'a' }, { event: 'step', data: 'b' }])
})

test('a last event without the closing blank line is still read', async () => {
  assert.deepEqual(await collect(['event: reply\ndata: "done"']), [{ event: 'reply', data: 'done' }])
})
