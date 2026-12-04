// Every star shows in open sky on Welcome and on the chat screen: on screen, below the header, beside the content
// column, clear of the orb and its tooltip, and above the back hill. Geometry mirrors Scene.jsx, Welcome.jsx and
// ChatPanel.jsx (max-w-6xl minus its px-4 padding).
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { STARS } from './scene.js'

const HEADER = 60 // Header height (44px toggle + py-2)
const COLUMNS = { welcome: 800, chat: 1120 } // content widths
const ORB = { right: 76, left: 204, top: 96, bottom: 218 } // orb + tooltip, from the viewport's right edge
const MARGIN = 12

// The back hill's top (viewBox y) at viewBox x, sampled from its path in Scene.jsx.
const BACK_HILL = [[[0, 900], [160, 830], [280, 860], [420, 805]], [[420, 805], [560, 750], [700, 770], [860, 830]],
  [[860, 830], [1020, 890], [1180, 790], [1440, 840]]]
const hillPoints = BACK_HILL.flatMap(([a, b, c, d]) => Array.from({ length: 201 }, (_, i) => {
  const t = i / 200, u = 1 - t
  return [0, 1].map((k) => u ** 3 * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t ** 3 * d[k])
}))
const hillTop = (x) => hillPoints.reduce((best, p) => (Math.abs(p[0] - x) < Math.abs(best[0] - x) ? p : best))[1]

// xMidYMax slice: scale to cover, centre horizontally, pin to the bottom.
function toScreen([x, y], width, height) {
  const s = Math.max(width / 1440, height / 1060)
  return [width / 2 + (x - 720) * s, height - (1060 - y) * s]
}

for (const [screen, COLUMN] of Object.entries(COLUMNS)) for (const [width, height] of [[1280, 800], [1440, 900], [1920, 1080]]) {
  test(`all ${STARS.length} stars are in open sky on ${screen} at ${width}x${height}`, () => {
    for (const star of STARS) {
      const [x, y] = toScreen(star, width, height)
      const where = `star at ${star[0]},${star[1]} -> ${x.toFixed(0)},${y.toFixed(0)}`
      assert.ok(x > MARGIN && x < width - MARGIN, `${where}: off screen`)
      assert.ok(y > HEADER + MARGIN, `${where}: behind the header`)
      const columnLeft = (width - COLUMN) / 2
      assert.ok(x < columnLeft - MARGIN || x > columnLeft + COLUMN + MARGIN, `${where}: behind the content`)
      const nearOrb = x > width - ORB.left - MARGIN && x < width - ORB.right + MARGIN
        && y > ORB.top - MARGIN && y < ORB.bottom + MARGIN
      assert.ok(!nearOrb, `${where}: behind the orb or its tooltip`)
      assert.ok(star[1] < hillTop(star[0]) - 40, `${where}: on the hill`)
    }
  })
}

test('stars keep their sizes and staggered delays', () => {
  assert.deepEqual(STARS.map(([, , r]) => r), [1.4, 1.1, 1.5, 1.1, 1.3, 1.1, 1, 1.1])
  assert.equal(new Set(STARS.map(([, , , delay]) => delay)).size, STARS.length)
})
