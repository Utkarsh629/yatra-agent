// The splash as rendered: the status line, the moving parts only when they should move, and the down card.
import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { findAll, startVite } from './ssrHelper.js'

let vite, Splash, WAKING_TEXT

before(async () => {
  vite = await startVite()
  ;({ default: Splash, WAKING_TEXT } = await vite.ssrLoadModule('/src/components/Splash.jsx'))
})

after(() => vite?.close())

const render = (props) => renderToStaticMarkup(React.createElement(Splash, { onRetry() {}, ...props }))

test('full splash: the drop on the railway and the status line, no wordmark yet', () => {
  const html = render({ phase: 'waiting', full: true, reduced: false })
  assert.match(html, new RegExp(`<p role="status"[^>]*>${WAKING_TEXT}</p>`))
  assert.match(html, /animate-splash-drop/)
  assert.doesNotMatch(html, /Yatra/)
})

test('reduced motion and the short splash: a static wordmark and the status line, nothing moving', () => {
  for (const props of [{ full: true, reduced: true }, { full: false, reduced: false }]) {
    const html = render({ phase: 'waiting', ...props })
    assert.match(html, /Yatra/)
    assert.match(html, /role="status"/)
    assert.doesNotMatch(html, /animate-splash-(drop|cross|grow)/, JSON.stringify(props))
  }
  assert.doesNotMatch(render({ phase: 'ending', full: true, reduced: true }), /animate-splash-out/) // no fade either
})

test('ending: the wordmark grows and the splash fades', () => {
  const html = render({ phase: 'ending', full: true, reduced: false })
  assert.match(html, /animate-splash-grow/)
  assert.match(html, /animate-splash-out/)
})

test('down: the error card with Try again, no status line', () => {
  let retried = 0
  const html = render({ phase: 'down', full: true, reduced: false })
  assert.match(html, /<h2[^>]*>The server isn(&#x27;|')t responding<\/h2>/)
  assert.doesNotMatch(html, /role="status"/)
  const tree = Splash({ phase: 'down', full: true, reduced: false, onRetry: () => { retried += 1 } })
  findAll(tree, (n) => n.type === 'button')[0].props.onClick()
  assert.equal(retried, 1)
})
