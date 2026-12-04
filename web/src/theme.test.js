import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import vm from 'node:vm'
import { otherTheme, resolveTheme, THEME_KEY, watchSystemTheme } from './theme.js'

// A stand-in for matchMedia's MediaQueryList: holds listeners, fires a change on demand.
function fakeMedia() {
  const listeners = new Set()
  return {
    addEventListener: (type, fn) => type === 'change' && listeners.add(fn),
    removeEventListener: (type, fn) => type === 'change' && listeners.delete(fn),
    change: (matches) => listeners.forEach((fn) => fn({ matches })),
    count: () => listeners.size,
  }
}

test('with nothing saved, an OS change switches the theme live', () => {
  const media = fakeMedia()
  const seen = []
  watchSystemTheme(media, () => null, (t) => seen.push(t))
  media.change(true)
  media.change(false)
  assert.deepEqual(seen, ['dark', 'light'])
})

test('a saved choice ignores OS changes', () => {
  const media = fakeMedia()
  const seen = []
  watchSystemTheme(media, () => 'light', (t) => seen.push(t))
  media.change(true)
  assert.deepEqual(seen, ['light']) // stays on the saved theme
})

test('cleanup stops listening', () => {
  const media = fakeMedia()
  const stop = watchSystemTheme(media, () => null, () => {})
  assert.equal(media.count(), 1)
  stop()
  assert.equal(media.count(), 0)
})

test('no saved choice follows the system', () => {
  assert.equal(resolveTheme(null, true), 'dark')
  assert.equal(resolveTheme(null, false), 'light')
})

test('a saved choice wins over the system', () => {
  assert.equal(resolveTheme('light', true), 'light')
  assert.equal(resolveTheme('dark', false), 'dark')
})

test('junk in storage counts as no choice', () => {
  assert.equal(resolveTheme('purple', true), 'dark')
})

test('toggle flips the theme', () => {
  assert.equal(otherTheme('light'), 'dark')
  assert.equal(otherTheme('dark'), 'light')
})

// Runs index.html's real inline script in a sandbox: it must pick the same theme as resolveTheme.
const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
const script = html.match(/<script id="theme-init">([\s\S]*?)<\/script>/)[1]

function runInitScript(saved, systemDark, storageThrows = false) {
  const root = { dataset: {} }
  vm.runInNewContext(script, {
    localStorage: { getItem: (key) => { if (storageThrows) throw new Error('blocked'); return key === THEME_KEY ? saved : null } },
    matchMedia: () => ({ matches: systemDark }),
    document: { documentElement: root },
  })
  return root.dataset.theme
}

test('the inline script agrees with resolveTheme', () => {
  for (const saved of [null, 'light', 'dark', 'purple']) {
    for (const systemDark of [true, false]) {
      assert.equal(runInitScript(saved, systemDark), resolveTheme(saved, systemDark), `${saved}/${systemDark}`)
    }
  }
})

test('the inline script survives blocked storage', () => {
  assert.equal(runInitScript(null, true, true), 'dark')
})
