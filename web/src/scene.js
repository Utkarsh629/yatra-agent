// Scene data shared by Scene.jsx and its geometry test (scene.test.js).

// Stars as [cx, cy, r, transition delay in s], in the scene's 1440x1060 viewBox. With xMidYMax slice the top
// of the drawing is cropped (at 1920x1080 only y >= 250 shows) and the middle is behind Welcome's column,
// so they sit in the open sky at the sides: below the header, clear of the orb and its tooltip, above the hills.
// scene.test.js checks this at 1280x800, 1440x900 and 1920x1080.
export const STARS = [
  [60, 330, 1.4, 0.2], [190, 390, 1.1, 0.35], [110, 470, 1.5, 0.5], [230, 560, 1.1, 0.3],
  [1250, 470, 1.3, 0.45], [1390, 520, 1.1, 0.6], [1210, 600, 1, 0.4], [1340, 660, 1.1, 0.55],
]
