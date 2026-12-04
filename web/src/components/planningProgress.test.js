// The progress card as rendered: "not needed" (never a tick) for skipped stages, one hidden status line.
import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { initialProgress, progressReducer } from '../progress.js'
import { startVite } from './ssrHelper.js'

let vite, PlanningProgress

before(async () => {
  vite = await startVite()
  ;({ default: PlanningProgress } = await vite.ssrLoadModule('/src/components/PlanningProgress.jsx'))
})

after(() => vite?.close())

const steps = ['Reading your message…', 'Planning your trip to Goa…', 'Searching flights Mumbai → Goa…']
const progressAfter = (events) => events.reduce(progressReducer, initialProgress)
const render = (progress, pending, planned = false) =>
  renderToStaticMarkup(React.createElement(PlanningProgress, { progress, steps, pending, planned }))
// The <li> for one stage label.
const row = (html, label) => html.match(new RegExp(`<li[^>]*>(?:(?!</li>)[\\s\\S])*${label}(?:(?!</li>)[\\s\\S])*</li>`))?.[0]

const flightsOnly = [{ type: 'route', route: 'plan' }, ...steps.map((text) => ({ type: 'step', text }))]

test('a skipped stage says "not needed" and has no tick; a done stage has a tick', () => {
  const html = render(progressAfter([...flightsOnly, { type: 'end' }]), false)
  const trains = row(html, 'Finding real trains')
  assert.match(trains, /not needed/)
  assert.doesNotMatch(trains, /done/)
  assert.doesNotMatch(trains, /lucide-check/)
  assert.match(row(html, 'Checking flights'), /lucide-check[\s\S]*done/)
})

test('while running: un-run stages are neutral, and one hidden status line names the current stage', () => {
  const html = render(progressAfter(flightsOnly), true)
  assert.doesNotMatch(row(html, 'Finding real trains'), /not needed|done/)
  const status = html.match(/<p role="status" class="sr-only">([^<]*)<\/p>/g)
  assert.equal(status.length, 1)
  assert.match(status[0], /Step 4 of 5: Checking flights/)
  assert.doesNotMatch(html, /role="status"[^>]*>[^<]*<\/ol>/) // the rows themselves are not live
})

test('clarify turns render no card; before the route, one "Reading your trip…" line', () => {
  const clarify = progressAfter([{ type: 'step', text: 'Reading your message…' }, { type: 'route', route: 'clarify' }])
  assert.equal(render(clarify, true), '')
  assert.match(render(progressAfter([{ type: 'step', text: 'Reading your message…' }]), true), /Reading your trip…/)
})

test('a 503 being retried: the card says the server is waking, until the first real event', () => {
  const waking = progressReducer(initialProgress, { type: 'waking' })
  assert.match(render(waking, true), /Waking up the server…/)
  const answered = progressReducer(waking, { type: 'step', text: 'Reading your message…' })
  assert.equal(answered.waking, false)
  assert.doesNotMatch(render(answered, true), /Waking up/)
})

test('once the plan is in, the card folds to "Planned in N steps ✓" and opens to the full card', () => {
  const done = progressAfter([...flightsOnly, { type: 'end' }])
  const html = render(done, false, true)
  assert.match(html, /<details><summary class="[^"]*min-h-11[^"]*">Planned in 3 steps<svg[^>]*aria-hidden="true"/)
  assert.match(html, /<details><summary[^>]*>Planned in 3 steps[\s\S]*<ol class="space-y-1"><li/) // the rows, inside the fold
  assert.match(html, /^<section[^>]*><p role="status" class="sr-only">All steps done<\/p><details>/) // still announced
  assert.doesNotMatch(render(done, false), /Planned in/) // no plan (picks, a question, an error): the full card
})

test('the raw-steps toggle is a 44px target', () => {
  assert.match(render(progressAfter(flightsOnly), true), /<summary class="[^"]*min-h-11[^"]*">3 steps<\/summary>/)
})
