// The orb and the header's round button both switch the theme and say so (aria-pressed, aria-label).
// Node can't import .jsx, so Vite (already a dev dependency) loads the real components for SSR.
// No DOM here: markup checks use renderToStaticMarkup; clicks call the button's onClick from the element tree.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite, Header, ThemeToggle, OrbButton, Scene, ChatPanel

before(async () => {
  vite = await createServer({
    root: new URL('../..', import.meta.url).pathname,
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: 'custom',
    logLevel: 'silent',
  })
  ;({ default: Header, ThemeToggle } = await vite.ssrLoadModule('/src/components/Header.jsx'))
  ;({ default: Scene, OrbButton } = await vite.ssrLoadModule('/src/components/Scene.jsx'))
  ;({ default: ChatPanel } = await vite.ssrLoadModule('/src/components/ChatPanel.jsx'))
})

after(() => vite?.close())

// The first element in a tree (not expanding child components) that matches.
function find(node, match) {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = find(child, match)
      if (found) return found
    }
    return null
  }
  if (!node || typeof node !== 'object') return null
  return match(node) ? node : find(node.props?.children, match)
}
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
    const html = renderToStaticMarkup(React.createElement(Scene, { theme, onToggleTheme: noop, interactive: true }))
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
  const one = React.createElement(Scene, { theme: 'light', onToggleTheme: noop, interactive: true })
  const html = renderToStaticMarkup(React.createElement(React.Fragment, null, one, React.cloneElement(one)))
  const ids = [...html.matchAll(/<clipPath id="([^"]+)"/g)].map((m) => m[1])
  assert.equal(ids.length, 2)
  assert.notEqual(ids[0], ids[1])
  assert.ok(html.includes(`url(#${ids[0]})`))
})

// Open sky (empty chat) vs a chat with content. An opened saved trip is the one way to render a chat
// that already has messages without a DOM (sending needs effects and fetch). The plan is the real sample.
const samplePlan = JSON.parse(readFileSync(new URL('../../public/sample-trip.json', import.meta.url), 'utf8')).plan
const chat = (initialTrip) => renderToStaticMarkup(React.createElement(ChatPanel, {
  token: 't', initialTrip, theme: 'light', onToggleTheme: noop, onUnauthorized: noop, onOpenTrips: noop,
}))
const orbButton = /<button[^>]*aria-label="Switch to dark mode"[^>]*class="group fixed/

test('welcome (empty chat): the orb is a button', () => {
  const html = chat(null)
  assert.match(html, /Where do you want to go\?/)
  assert.match(html, orbButton)
})

test('once a message exists: the orb is decoration only, inside the hidden scene layer', () => {
  const html = chat({ id: 'trip-1', thread_id: 'th-1', created_at: '2026-11-01T10:00:00Z', plan: samplePlan })
  assert.doesNotMatch(html, orbButton)
  const scene = html.match(/<div aria-hidden="true" class="pointer-events-none fixed inset-0 -z-10[\s\S]*?data-railway/)
  assert.ok(scene, 'scene layer rendered')
  assert.match(scene[0], /class="orb-shade fill-sky"/) // the same drawing, behind the content
})
