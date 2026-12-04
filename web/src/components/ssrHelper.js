// Test helper (not a test). Node can't import .jsx, so Vite (already a dev dependency) loads the real
// components for SSR. No DOM: markup checks use renderToStaticMarkup; clicks call handlers from the element tree.
import { createServer } from 'vite'

export async function startVite() {
  return createServer({
    root: new URL('../..', import.meta.url).pathname,
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: 'custom',
    logLevel: 'silent',
  })
}

// Every element in a tree (not expanding child components) that matches, in order.
export function findAll(node, match, found = []) {
  if (Array.isArray(node)) node.forEach((child) => findAll(child, match, found))
  else if (node && typeof node === 'object') {
    if (match(node)) found.push(node)
    findAll(node.props?.children, match, found)
  }
  return found
}
export const find = (node, match) => findAll(node, match)[0] ?? null
