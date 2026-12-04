// Step 7: the header's phone menu, the My trips dialog's focus and rows, and the signed-out landing.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { menuKey, restoreFocus, trapTab } from '../focus.js'
import { tripDetails } from '../tripText.js'
import { startVite } from './ssrHelper.js'

let vite, Header, Landing, ErrorCard, Scene
before(async () => {
  vite = await startVite()
  ;({ default: Header } = await vite.ssrLoadModule('/src/components/Header.jsx'))
  ;({ default: Landing } = await vite.ssrLoadModule('/src/components/Landing.jsx'))
  ;({ default: ErrorCard } = await vite.ssrLoadModule('/src/components/ErrorCard.jsx'))
  ;({ default: Scene } = await vite.ssrLoadModule('/src/components/Scene.jsx'))
})
after(() => vite?.close())

const fakeElement = (connected = true) => ({ isConnected: connected, focused: 0, focus() { this.focused += 1 } })

test('Escape closes the menu (and close() returns focus to the Menu button); other keys do nothing', () => {
  let closed = 0
  let prevented = 0
  const key = (k) => ({ key: k, preventDefault: () => { prevented += 1 } })
  assert.equal(menuKey(key('Escape'), () => { closed += 1 }), true)
  assert.equal(menuKey(key('Enter'), () => { closed += 1 }), false)
  assert.equal(menuKey(key('Tab'), () => { closed += 1 }), false)
  assert.deepEqual([closed, prevented], [1, 1])
})

test('closing My trips puts focus back on its opener, if still on the page', () => {
  const opener = fakeElement()
  assert.equal(restoreFocus(opener), opener)
  assert.equal(opener.focused, 1)
  const gone = fakeElement(false) // opening a trip remounted the chat: the chat focuses the plan instead
  assert.equal(restoreFocus(gone), null)
  assert.equal(gone.focused, 0)
  assert.equal(restoreFocus(null), null)
})

test('the header: inline actions from sm, a closed Menu disclosure below', () => {
  const html = renderToStaticMarkup(React.createElement(Header, {
    name: 'Ravi', theme: 'light', onToggleTheme() {}, onOpenTrips() {}, onNewChat() {}, onLogOut() {},
  }))
  const id = html.match(/aria-controls="([^"]+)"/)[1]
  assert.match(html, /<button type="button" aria-expanded="false" aria-controls="[^"]+"[^>]*>Menu<\/button>/)
  assert.match(html, new RegExp(`<div id="${id}" hidden=""`))
  assert.match(html, /class="hidden items-center gap-2 sm:flex"/)
  for (const label of ['My trips', 'New chat', 'Log out']) assert.equal(html.split(`>${label}</button>`).length - 1, 2, label)
  assert.match(html, /min-h-11/) // 44px targets
  // The dev replay has no account: no My trips or Log out, in either place.
  const demo = renderToStaticMarkup(React.createElement(Header, { name: 'Demo', theme: 'dark', onToggleTheme() {}, onNewChat() {} }))
  assert.doesNotMatch(demo, /My trips|Log out/)
})

test('a trip row: days, people and date; people left out when the server has no count', () => {
  const trip = { days: 5, people: 4, created_at: '2026-12-02T10:00:00Z' }
  assert.equal(tripDetails(trip), '5 days · 4 people · 2 Dec 2026')
  assert.equal(tripDetails({ ...trip, days: 1, people: 1 }), '1 day · 1 person · 2 Dec 2026')
  assert.equal(tripDetails({ days: 3, created_at: trip.created_at }), '3 days · 2 Dec 2026')
})

test('the landing: big wordmark, tagline, the sign-in card with a fixed-height Google box, the sample pill', () => {
  const html = renderToStaticMarkup(React.createElement(Landing, { onSignIn() {}, onShowSample() {} }))
  assert.match(html, /<h1 aria-label="Yatra" class="font-heading text-\[clamp\(4\.5rem,22vw,7\.5rem\)\]/)
  assert.match(html, /Plan a trip across India you can actually book\./)
  assert.match(html, /<h2 id="sign-in-heading"[^>]*>Sign in<\/h2>/)
  assert.match(html, /<div class="relative min-h-\[88px\]">/) // the card doesn't jump when Google's button loads
  assert.match(html, /No invite yet\?.*View a sample trip/)
  assert.doesNotMatch(html, /stroke-dasharray="2 5"|marigold/) // the old route-line dots are gone
})

test('Tab wraps inside the dialog: last to first, Shift+Tab first to last; in between the browser moves it', () => {
  const [first, middle, last] = [fakeElement(), fakeElement(), fakeElement()]
  const tab = (shiftKey = false) => ({ key: 'Tab', shiftKey, preventDefault() {} })
  assert.equal(trapTab(tab(), [first, middle, last], last), true)
  assert.equal(first.focused, 1)
  assert.equal(trapTab(tab(true), [first, middle, last], first), true)
  assert.equal(last.focused, 1)
  assert.equal(trapTab(tab(), [first, middle, last], middle), false)
  assert.equal(trapTab({ key: 'Enter' }, [first], first), false)
})

test('sign-in errors use the chat error card wording (errorView), with Try again', () => {
  const render = (message) => renderToStaticMarkup(React.createElement(ErrorCard, { message, onRetry() {}, headingLevel: 'h3' }))
  const waking = render({ text: 'Service Unavailable', status: 503 })
  assert.match(waking, /<h3[^>]*>Waking up the server<\/h3>/)
  assert.match(waking, /Please try again in a few seconds\./)
  assert.match(waking, />Try again<\/button>/)
  assert.match(render({ text: 'Request failed (500)', status: 500 }), /Something went wrong/)
  assert.match(render({ text: 'Google sign-in failed.' }), /Google sign-in failed\./)
})

test('the orb: a Tab stop where it is the only toggle; mouse-only where the header has one', () => {
  const orb = (props) => renderToStaticMarkup(React.createElement(Scene, { theme: 'light', onToggleTheme() {}, orbShowFrom: 'min-[900px]:block', ...props }))
    .match(/<button[^>]*>/)[0]
  assert.doesNotMatch(orb({}), /tabindex|aria-hidden/) // the landing: the orb is the control
  assert.match(orb({ orbMouseOnly: true }), /tabindex="-1"/) // the chat: the header toggle is
  assert.match(orb({ orbMouseOnly: true }), /aria-hidden="true"/)
})

test('no legacy colour tokens are left in the token file', () => {
  const css = readFileSync(new URL('../index.css', import.meta.url), 'utf8')
  assert.doesNotMatch(css, /legacy|marigold|--color-(surface|raised|ink|danger|notice|accent-strong)\b|bg-surface|text-ink/)
})
