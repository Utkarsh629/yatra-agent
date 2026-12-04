// The chat column for each recorded outcome (src/demo/scenarios.json, replayed through the live turn path), the
// buttons' handlers (called from the element tree: no DOM), and the production build without the replay.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { FOLLOW_UPS } from '../chatTurn.js'
import { playScenario } from '../replayHelper.js'
import { findAll, startVite } from './ssrHelper.js'

const SCENARIOS = JSON.parse(readFileSync(new URL('../demo/scenarios.json', import.meta.url)))
let vite, MessageList, ErrorCard, FollowUps

before(async () => {
  vite = await startVite()
  ;({ default: MessageList, FollowUps } = await vite.ssrLoadModule('/src/components/MessageList.jsx'))
  ;({ default: ErrorCard } = await vite.ssrLoadModule('/src/components/ErrorCard.jsx'))
})

after(() => vite?.close())

async function renderScenario(name) {
  const { turn } = await playScenario(SCENARIOS[name])
  const messages = [{ id: 'u', role: 'user', text: SCENARIOS[name].message }, turn]
  return renderToStaticMarkup(React.createElement(MessageList, {
    messages, streaming: false, shownPlanId: 't', onPick() {}, onShowPlan() {}, onSend() {}, onRetry() {},
  }))
}
const text = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const buttons = (html) => [...html.matchAll(/<button[^>]*>([\s\S]*?)<\/button>/g)].map((m) => text(m[1]).trim())

test('plan: the user bubble, the plan card and the follow-up chips', async () => {
  const html = await renderScenario('plan')
  assert.match(html, /class="[^"]*rounded-br-sm[^"]*bg-bubble/)
  assert.match(text(html), /Bengaluru: 3-day plan for 4/)
  assert.deepEqual(buttons(html).filter((b) => FOLLOW_UPS.includes(b)), FOLLOW_UPS)
  assert.ok(buttons(html).some((b) => b.startsWith('View plan')))
  // The plan shown beside the chat (lg): its card drops the button there; below lg it scrolls to the plan.
  assert.match(html, /<button type="button" class="[^"]* lg:hidden">View plan/)
  assert.doesNotMatch(html, /Shown on the right/)
})

test('an older plan card keeps View plan on desktop: it brings its plan back to the panel', async () => {
  const { turn } = await playScenario(SCENARIOS.plan)
  const html = renderToStaticMarkup(React.createElement(MessageList, {
    messages: [turn], streaming: false, shownPlanId: 'another', onPick() {}, onShowPlan() {}, onSend() {}, onRetry() {},
  }))
  assert.match(html, /<button type="button" class="[^"]*tint-soft[^"]*">View plan/)
  assert.doesNotMatch(html, /lg:hidden">View plan/)
})

test('fix: the progress card lists the fix steps', async () => {
  const words = text(await renderScenario('fix'))
  assert.match(words, /Fixing: Day 1: .*Checking the fixed plan…/)
})

test('picks: three passes, one button each, footnote', async () => {
  const html = await renderScenario('picks')
  const plan = buttons(html).filter((b) => b.startsWith('Plan this trip'))
  assert.deepEqual(plan, ['Plan this trip to Shimla →', 'Plan this trip to Mussoorie →', 'Plan this trip to Nainital →'])
  assert.equal((html.match(/rounded-full tint-soft/g) || []).length, 3) // type chips
  assert.match(text(html), /\* Estimates\./)
  assert.doesNotMatch(html, /<button[^>]*class="group/) // the card itself isn't a button any more
})

test('clarify: the questions card', async () => {
  const html = await renderScenario('clarify')
  assert.match(html, /<h2[^>]*>A few quick questions<\/h2>/)
  assert.equal((html.match(/<li>/g) || []).length, 4)
  assert.match(text(html), /How many people are travelling\?/)
})

test('error and busy: the error card with Try again', async () => {
  for (const [name, heading] of [['error', 'Something went wrong'], ['busy', 'Our AI is busy']]) {
    const html = await renderScenario(name)
    assert.match(html, new RegExp(`<h2[^>]*>${heading}</h2>`), name)
    assert.ok(buttons(html).includes('Try again'), name)
    assert.doesNotMatch(html, /Request failed/)
  }
})

test('a 503 before the stream reads as waking the server, never "Request failed" alone', () => {
  const html = renderToStaticMarkup(React.createElement(ErrorCard, { message: { text: 'Request failed (503)', status: 503 } }))
  assert.match(text(html), /Waking up the server Please try again in a few seconds\./)
  assert.doesNotMatch(html, /Request failed|<button/) // no onRetry: not the newest turn
})

test('the chips send their own text', () => {
  const sent = []
  for (const button of findAll(FollowUps({ onSend: (t) => sent.push(t) }), (n) => n.type === 'button')) button.props.onClick()
  assert.deepEqual(sent, FOLLOW_UPS)
})

test('Try again calls onRetry', () => {
  let retried = 0
  const [button] = findAll(ErrorCard({ message: { text: 'x', error: true }, onRetry: () => { retried += 1 }, disabled: false }),
    (n) => n.type === 'button')
  button.props.onClick()
  assert.equal(retried, 1)
})

// The real `vite build`, in its own process: this one runs a dev server (NODE_ENV=development), which would make an
// in-process build a dev build.
test('a production build leaves the replay and its scenarios out', () => {
  const root = new URL('../..', import.meta.url).pathname
  const out = mkdtempSync(join(tmpdir(), 'yatra-build-'))
  const env = { ...process.env }
  delete env.NODE_ENV
  let code
  try {
    execFileSync(process.execPath, [join(root, 'node_modules/vite/bin/vite.js'), 'build', '--outDir', out, '--emptyOutDir', '--logLevel', 'silent'],
      { cwd: root, env })
    code = readdirSync(join(out, 'assets')).filter((f) => f.endsWith('.js'))
      .map((f) => readFileSync(join(out, 'assets', f), 'utf8')).join('\n')
  } finally {
    rmSync(out, { recursive: true, force: true })
  }
  assert.ok(code.includes('Plan this trip')) // it is the real app bundle
  assert.ok(!code.includes('easy first walk'), 'scenario data in the bundle')
  assert.ok(!code.includes('scenarios.json'), 'the scenario import in the bundle')
})
