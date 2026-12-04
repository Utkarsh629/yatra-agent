// Scene data shared by Scene.jsx and its geometry test (scene.test.js).

// Stars as [cx, cy, r, transition delay in s], in the scene's 1440x1060 viewBox. With xMidYMax slice the top
// of the drawing is cropped (at 1920x1080 only y >= 250 shows) and the middle is behind the content, so they sit
// in the open sky at the far sides: outside both Welcome's 800px column and the chat's 1120px one, below the
// header, clear of the orb and its tooltip, above the hills. That leaves two narrow bands (viewBox x ~15-75 and
// ~1375-1425 at 1280px wide), so each side's four stars zig-zag inside its band.
// scene.test.js checks this at 1280x800, 1440x900 and 1920x1080, for both columns.
export const STARS = [
  [30, 340, 1.4, 0.2], [62, 440, 1.1, 0.35], [26, 540, 1.5, 0.5], [58, 650, 1.1, 0.3],
  [1405, 340, 1.3, 0.45], [1385, 470, 1.1, 0.6], [1415, 580, 1, 0.4], [1390, 700, 1.1, 0.55],
]
