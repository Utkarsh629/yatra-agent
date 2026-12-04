// TripPanel: the boarding pass, timeline and notes from real itinerary event data (public/sample-trip.json, re-exported
// by Python's itinerary_event), plus legs and budget fields copied from the server's own output.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { assumptionsWithoutLastDay, budgetShare, dayKind, totalText } from '../tripText.js'
import { startVite } from './ssrHelper.js'

let vite, TripPanel

before(async () => {
  vite = await startVite()
  ;({ default: TripPanel } = await vite.ssrLoadModule('/src/components/TripPanel.jsx'))
})

after(() => vite?.close())

const SAMPLE = JSON.parse(readFileSync(new URL('../../public/sample-trip.json', import.meta.url))).plan
const render = (plan) => renderToStaticMarkup(React.createElement(TripPanel, { plan, headingRef: { current: null } }))
const text = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')

// From leg_view() for Delhi -> Leh (flight) and Haridwar -> Delhi (estimated train), 2026-12-04.
const FLIGHT = {
  title: 'Getting there by flight', mode: 'flight',
  lines: [{ kind: 'main', text: 'Flight (estimated), departs in the morning (assumed 08:00), about 1 h to Leh (Kushok Bakula Rimpochee, about 5 km), ₹2,893–6,750 per person (estimated).' }],
  source_text: 'Estimated fare', check_url: 'https://www.google.com/travel/flights?q=Flights%20from%20Delhi%20to%20Leh',
  departs: '~08:00', arrives: '~09:00',
}
const ESTIMATE = {
  title: 'Coming back by train', mode: 'train',
  lines: [{ kind: 'main', text: 'Train (estimated), SL, departs around 19:00 (assumed), about 4.5 h from Haridwar Junction (about 2 km) to Delhi, ₹209 per person (estimated).' }],
  source_text: 'Estimated fare', check_url: 'https://www.irctc.co.in/nget/train-search',
  departs: '~19:00', arrives: '~23:30',
}
const LAST_DAY = 'Last day ends by 15:30: about 80 km (~2.5 h) to Kalka, then 1 h at the station before the return train (assumed to leave around 19:00).'
const withCost = (plan, cost) => ({ ...plan, itinerary: { ...plan.itinerary, cost: { ...plan.itinerary.cost, ...cost } } })

test('the full sample trip: pass, both legs with times, every day, notes and assumptions', () => {
  const html = render(SAMPLE)
  const words = text(html)
  assert.match(words, /Boarding pass · 5 days · 4 travellers/)
  assert.match(html, /id="pass-city"[^>]*>Shimla</)
  assert.match(words, /from Delhi/)
  assert.match(words, /₹58,160/)
  assert.match(words, /about ₹58,160 for the group/) // no budget in the sample: the server's cost text instead
  assert.match(words, /Outbound Getting there by train/)
  assert.match(words, /Return Coming back by train/)
  assert.match(words, /Departs ~ about 22:00 → , arrives ~ about 04:00 \(\+1\) , next day/)
  // The train's one-line summary replaces its long sentence; the road lines stay; one fare label per leg.
  assert.match(words, /Kalka Mail \(12311\) · 3A \(AC 3 tier\) · ₹620 per person Then about 80 km by road/)
  assert.doesNotMatch(words, /departs overnight|per person \(estimated\)/)
  assert.match(words, /first about 80 km by road .* to Kalka\. Kalka Mail \(12311\) · 3A \(AC 3 tier\) · ₹620 per person Fare from our route list/)
  assert.equal((html.match(/Check live price/g) || []).length, 2)
  for (const day of SAMPLE.itinerary.days) assert.ok(html.includes(day.title.replace(/&/g, '&amp;')), day.title)
  assert.match(words, /Day 01 Arrival/)
  assert.match(words, /Day 05 Departure/)
  assert.match(words, /Day 03 Full day/)
  assert.match(words, /Notes .*pedestrian-only zones/)
  for (const line of SAMPLE.itinerary.assumptions) assert.ok(words.includes(line.split(' (')[0]), line)
  assert.doesNotMatch(html, /aria-hidden="true" class="mt-4 h-1.5/) // no budget: no bar
})

test('a flight leg: approximate times and the flights link', () => {
  const words = text(render({ ...SAMPLE, legs: [FLIGHT, SAMPLE.legs[1]] }))
  assert.match(words, /Getting there by flight/)
  assert.match(words, /about 08:00 → , arrives ~ about 09:00/)
  assert.ok(render({ ...SAMPLE, legs: [FLIGHT, SAMPLE.legs[1]] }).includes('href="https://www.google.com/travel/flights'))
})

test('an estimate leg says so', () => {
  const words = text(render({ ...SAMPLE, legs: [SAMPLE.legs[0], ESTIMATE] }))
  assert.match(words, /Estimated fare/)
  assert.match(words, /Train \(estimated\), SL, .*₹209 per person \(estimated\)/)
})

test('under budget: the budget line, a partial bar, and the last-day note moved under the last day', () => {
  const plan = {
    ...SAMPLE, budget_total_inr: 60000, budget_text: 'for 4 · ₹1,840 under your budget', last_day_text: LAST_DAY,
    itinerary: { ...SAMPLE.itinerary, assumptions: [...SAMPLE.itinerary.assumptions, LAST_DAY] },
  }
  const html = render(plan)
  assert.match(text(html), /for 4 · ₹1,840 under your budget/)
  assert.match(html, /width:96\.9%/)
  assert.equal(html.split(LAST_DAY.replace(/&/g, '&amp;')).length - 1, 1) // once: under day 5, not in Assumptions
  assert.ok(html.indexOf('Last day ends by') > html.indexOf('Souvenirs'))
})

test('over budget: a full bar and the over text', () => {
  const html = render({ ...SAMPLE, budget_total_inr: 40000, budget_text: 'for 4 · ₹18,160 over your budget' })
  assert.match(text(html), /₹18,160 over your budget/)
  assert.match(html, /width:100%/)
})

test('a range total shows the range; the bar uses the max', () => {
  const plan = withCost({ ...SAMPLE, budget_total_inr: 100000, budget_text: 'for 4 · ₹41,840 under your budget' },
    { total_min_inr: 50000, total_max_inr: 58160 })
  const html = render(plan)
  assert.match(text(html), /₹50,000–58,160/)
  assert.match(html, /width:58\.2%/)
})

test('the budget-infeasible banner comes first and gets the focus heading', () => {
  const plan = {
    ...SAMPLE, unfixable: true,
    unfixable_text: { headline: "This trip can't fit your budget.", suggestion: 'You could raise the budget, shorten the trip or pick somewhere nearer.' },
    problems: [{ severity: 'fail', check: 'budget', message: 'Even the cheapest version costs about ₹30,000.', fixable: false },
      { severity: 'warn', check: 'arrival_day', message: 'Day 1 starts early.', fixable: true }],
  }
  const html = render(plan)
  const words = text(html)
  assert.ok(html.indexOf("This trip can&#x27;t fit your budget.") < html.indexOf('Boarding pass'))
  assert.match(words, /Even the cheapest version costs about ₹30,000\. You could raise the budget/)
  assert.match(words, /Please check Day 1 starts early\./)
  assert.match(html, /<h2 id="unfixable-heading" tabindex="-1"/)
  assert.doesNotMatch(html, /id="pass-city" tabindex/) // one focus target: the banner
})

test('an old saved trip without the new fields renders without times, bar or note', () => {
  const old = JSON.parse(readFileSync(new URL('../../../tests/fixtures/trip-before-boarding-pass.json', import.meta.url))).plan
  const html = render(old)
  assert.match(text(html), /Shimla/)
  assert.doesNotMatch(text(html), /Departs/)
  assert.doesNotMatch(html, /width:/)
  assert.match(text(html), /Return departure time unknown; the last day ends by 16:00\./) // its own assumption stays
  assert.match(text(html), /Kalka Mail \(12311\), 3A, departs overnight/) // no summary: its full sentence
})

test('a leg with a summary: the summary replaces the main sentence; road lines stay', () => {
  const leg = { ...ESTIMATE, summary: 'Train (estimated) · SL · ₹209 per person',
    lines: [{ kind: 'road', text: 'first about 30 km by road (~1 h, ₹300 per person, estimated) to Haridwar.' }, ...ESTIMATE.lines] }
  const words = text(render({ ...SAMPLE, legs: [SAMPLE.legs[0], leg] }))
  assert.match(words, /First about 30 km by road|first about 30 km by road/)
  assert.match(words, /Train \(estimated\) · SL · ₹209 per person Estimated fare/)
  assert.doesNotMatch(words, /departs around 19:00 \(assumed\)/)
})

test('notes, checks and assumptions sit on one glass panel, like the timeline', () => {
  const html = render(SAMPLE)
  assert.match(html, /<div class="glass space-y-6 rounded-\[24px\] p-8 text-sm text-muted"><section><h2[^>]*>Notes<\/h2>/)
  const bare = { ...SAMPLE, problems: [], itinerary: { ...SAMPLE.itinerary, notes: '', assumptions: [] }, last_day_text: null }
  assert.doesNotMatch(render(bare), /space-y-6 rounded-\[24px\] p-8 text-sm/) // nothing to say: no empty panel
})

test('every "Check live price" link is a 44px target', () => {
  for (const link of render(SAMPLE).match(/<a [^>]*>/g)) assert.match(link, /inline-flex min-h-11 items-center/)
})

test('helpers', () => {
  assert.equal(totalText({ total_min_inr: 58160, total_max_inr: 58160 }), '₹58,160')
  assert.equal(totalText({ total_min_inr: 100000, total_max_inr: 125000 }), '₹100,000–125,000')
  assert.equal(budgetShare({ total_max_inr: 30000 }, 60000), 0.5)
  assert.equal(budgetShare({ total_max_inr: 90000 }, 60000), 1)
  assert.equal(budgetShare({ total_max_inr: 30000 }, null), null)
  assert.deepEqual([0, 1, 2].map((i) => dayKind(i, 3)), ['Arrival', 'Full day', 'Departure'])
  assert.equal(dayKind(0, 1), 'Arrival & departure')
  assert.deepEqual(assumptionsWithoutLastDay(['a', 'b'], 'b'), ['a'])
  assert.deepEqual(assumptionsWithoutLastDay(['a', 'b'], null), ['a', 'b'])
})
