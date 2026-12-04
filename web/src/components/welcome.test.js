// Welcome: the chips, Enter and the "Plan it" button all send; the header's small wordmark hides on Welcome.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { find, findAll, startVite } from './ssrHelper.js'

let vite, Welcome, Composer, ChatPanel

before(async () => {
  vite = await startVite()
  ;({ default: Welcome } = await vite.ssrLoadModule('/src/components/Welcome.jsx'))
  ;({ default: Composer } = await vite.ssrLoadModule('/src/components/Composer.jsx'))
  ;({ default: ChatPanel } = await vite.ssrLoadModule('/src/components/ChatPanel.jsx'))
})

after(() => vite?.close())

const noop = () => {}
const spy = () => {
  const calls = []
  const fn = (...args) => { calls.push(args) }
  fn.calls = calls
  return fn
}
const welcome = (props) => Welcome({ draft: '', onDraftChange: noop, onSend: noop, sending: false,
  inputRef: { current: null }, onOpenTrips: noop, ...props })

test('each chip sends its own text', () => {
  const onSend = spy()
  const chips = findAll(welcome({ onSend }), (el) => el.type === 'button' && el.props.className?.includes('glass'))
  chips.forEach((chip) => chip.props.onClick())
  assert.deepEqual(onSend.calls.map(([text]) => text), [
    'Chennai to Bengaluru, 3 days, 2 people, ₹25,000',
    'Hills from Delhi in December, 4 of us, ₹60,000',
    'Goa jaana hai 4 din, budget 30k, 2 log, Mumbai se',
  ])
})

test('chips are disabled while a turn is sending', () => {
  // The example chips: glass buttons with a disabled prop (the "open a saved trip" pill has none).
  const chips = findAll(welcome({ sending: true }), (el) => el.type === 'button' && el.props.className?.includes('glass') && 'disabled' in el.props)
  assert.equal(chips.length, 3)
  assert.ok(chips.every((chip) => chip.props.disabled))
})

test("Welcome's composer sends the typed draft", () => {
  const onSend = spy()
  find(welcome({ draft: 'Ooty, 2 people', onSend }), (el) => el.type === Composer).props.onSend()
  assert.deepEqual(onSend.calls, [['Ooty, 2 people']])
})

const composer = (props) => Composer({ value: 'Ooty, 2 people', onChange: noop, onSend: noop, disabled: false,
  inputRef: { current: null }, large: true, ...props })
const key = (overrides) => ({ key: 'Enter', shiftKey: false, nativeEvent: { isComposing: false }, preventDefault: noop, ...overrides })

test('Enter sends; Shift+Enter and Enter mid-IME do not', () => {
  const onSend = spy()
  const textarea = find(composer({ onSend }), (el) => el.type === 'textarea')
  textarea.props.onKeyDown(key({ shiftKey: true }))
  textarea.props.onKeyDown(key({ nativeEvent: { isComposing: true } }))
  assert.equal(onSend.calls.length, 0)
  textarea.props.onKeyDown(key())
  assert.equal(onSend.calls.length, 1)
})

test('the "Plan it" button submits the form, which sends', () => {
  const onSend = spy()
  const tree = composer({ onSend })
  const button = find(tree, (el) => el.type === 'button')
  assert.equal(button.props.type, 'submit')
  assert.equal(button.props.children, 'Plan it')
  assert.equal(button.props.disabled, false)
  find(tree, (el) => el.type === 'form').props.onSubmit({ preventDefault: noop })
  assert.equal(onSend.calls.length, 1)
})

test('the button is disabled with an empty box or while sending', () => {
  assert.equal(find(composer({ value: '  ' }), (el) => el.type === 'button').props.disabled, true)
  assert.equal(find(composer({ disabled: true }), (el) => el.type === 'button').props.disabled, true)
})

// The header's h1 inside a rendered ChatPanel.
const samplePlan = JSON.parse(readFileSync(new URL('../../public/sample-trip.json', import.meta.url), 'utf8')).plan
const headerHeading = (initialTrip) => renderToStaticMarkup(React.createElement(ChatPanel, {
  token: 't', initialTrip, onUnauthorized: noop, onOpenTrips: noop,
  header: { name: 'Asha', theme: 'light', onToggleTheme: noop, onNewChat: noop, onLogOut: noop },
})).match(/<header[\s\S]*?<h1 class="([^"]*)"/)[1]

test('the header wordmark is hidden on Welcome', () => {
  assert.match(headerHeading(null), /\binvisible\b/)
})

test('the header wordmark shows once a message exists', () => {
  const trip = { id: 'trip-1', thread_id: 'th-1', created_at: '2026-11-01T10:00:00Z', plan: samplePlan }
  assert.doesNotMatch(headerHeading(trip), /\binvisible\b/)
})
