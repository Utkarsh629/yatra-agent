// The orb and the header's round button both switch the theme and say so (aria-pressed, aria-label).
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { find, startVite } from './ssrHelper.js'

let vite, Header, ThemeToggle, OrbButton, Scene, ChatPanel

before(async () => {
  vite = await startVite()
  ;({ default: Header, ThemeToggle } = await vite.ssrLoadModule('/src/components/Header.jsx'))
  ;({ default: Scene, OrbButton } = await vite.ssrLoadModule('/src/components/Scene.jsx'))
  ;({ default: ChatPanel } = await vite.ssrLoadModule('/src/components/ChatPanel.jsx'))
})

after(() => vite?.close())

const themeButton = (tree) => find(tree, (el) => el.props && 'aria-pressed' in el.props)

const noop = () => {}
const headerProps = { name: 'Asha', onOpenTrips: noop, onNewChat: noop, onLogOut: noop }

const cases = [
  ['light', 'false', 'Switch to dark mode', 'Switch to night'],
  ['dark', 'true', 'Switch to light mode', 'Switch to day'],
]

for (const [theme, pressed, label, tip] of cases) {
  test(`header button in ${theme}: aria-pressed=${pressed}, "${label}"`, () => {
    const html = renderToStaticMarkup(React.createElement(Header, { ...headerProps, theme, onToggleTheme: noop }))
    assert.match(html, new RegExp(`aria-pressed="${pressed}" aria-label="${label}"`))
  })

  test(`orb in ${theme}: aria-pressed=${pressed}, "${label}", tooltip "${tip}"`, () => {
    const html = renderToStaticMarkup(React.createElement(Scene, { theme, onToggleTheme: noop, orbShowFrom: 'min-[1280px]:block' }))
    assert.match(html, new RegExp(`aria-pressed="${pressed}" aria-label="${label}"`))
    assert.ok(html.includes(tip))
  })
}

test('clicking either button toggles the theme', () => {
  let toggles = 0
  const onToggle = () => { toggles += 1 }
  themeButton(ThemeToggle({ theme: 'light', onToggle })).props.onClick()
  themeButton(OrbButton({ theme: 'dark', onToggle, clipId: 'c' })).props.onClick()
  assert.equal(toggles, 2)
})

test('two scenes get different clip-path ids', () => {
  const one = React.createElement(Scene, { theme: 'light', onToggleTheme: noop, orbShowFrom: 'min-[1280px]:block' })
  const html = renderToStaticMarkup(React.createElement(React.Fragment, null, one, React.cloneElement(one)))
  const ids = [...html.matchAll(/<clipPath id="([^"]+)"/g)].map((m) => m[1])
  assert.equal(ids.length, 2)
  assert.notEqual(ids[0], ids[1])
  assert.ok(html.includes(`url(#${ids[0]})`))
})

// The orb is always a real button; each screen only chooses from which width it shows (where its content
// column clears it). An opened saved trip is the one way to render a chat with messages without a DOM
// (sending needs effects and fetch). The plan is the real sample.
const samplePlan = JSON.parse(readFileSync(new URL('../../public/sample-trip.json', import.meta.url), 'utf8')).plan
const chat = (initialTrip) => renderToStaticMarkup(React.createElement(ChatPanel, {
  token: 't', initialTrip, onUnauthorized: noop, onOpenTrips: noop,
  header: { name: 'Asha', theme: 'light', onToggleTheme: noop, onNewChat: noop, onLogOut: noop },
}))
const withMessages = () => chat({ id: 'trip-1', thread_id: 'th-1', created_at: '2026-11-01T10:00:00Z', plan: samplePlan })
const orbClass = (html) => html.match(/<button[^>]*aria-label="Switch to dark mode"[^>]*class="(group fixed[^"]*)"/)?.[1]

// Every orb drawing (its shade circle) sits inside a <button>: never a non-clickable orb.
function assertOrbOnlyInButton(html) {
  assert.equal(html.match(/class="orb-shade/g)?.length, 1, 'exactly one orb')
  const scene = html.match(/<div aria-hidden="true" class="pointer-events-none fixed inset-0 -z-10[\s\S]*?data-railway/)
  assert.ok(scene, 'scene layer rendered')
  assert.doesNotMatch(scene[0], /orb-shade/)
  assert.match(html, /<button[^>]*class="group fixed[^"]*"[^>]*>(?:(?!<\/button>)[\s\S])*orb-shade/)
}

test('welcome (empty chat): the orb is a button, shown from 1280px (where the 800px column clears it)', () => {
  const html = chat(null)
  assert.match(html, /Plan a trip across India you can actually book\./)
  assert.match(orbClass(html), /\bhidden\b.*\bmin-\[1280px\]:block\b/)
  assertOrbOnlyInButton(html)
})

test('once a message exists: still a button, only from 1600px; never drawn as decoration', () => {
  const html = withMessages()
  assert.match(orbClass(html), /\bhidden\b.*\bmin-\[1600px\]:block\b/)
  assertOrbOnlyInButton(html)
})

test('header: the theme toggle is in the right-hand group, after the name and before My trips', () => {
  const html = renderToStaticMarkup(React.createElement(Header, { ...headerProps, theme: 'light', onToggleTheme: noop }))
  const at = (text) => html.indexOf(text)
  assert.ok(at('Asha') < at('aria-pressed') && at('aria-pressed') < at('My trips'))
})
