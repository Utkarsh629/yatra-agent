// Focus rules for the header menu and the My trips dialog. Pure, so `node --test` covers them without a DOM.

// The menu's keys: Escape closes it (close() also puts focus back on the menu button). True if handled.
export function menuKey(event, close) {
  if (event.key !== 'Escape') return false
  event.preventDefault()
  close()
  return true
}

// Tab inside the open dialog: from the last control back to the first, and Shift+Tab the other way, so focus never
// leaves it (Chrome's native modal lets Tab reach the browser's own toolbar). True if it moved focus.
export function trapTab(event, focusables, active) {
  if (event.key !== 'Tab' || focusables.length === 0) return false
  const first = focusables[0]
  const last = focusables[focusables.length - 1]
  const to = event.shiftKey ? (active === first ? last : null) : (active === last ? first : null)
  if (!to) return false
  event.preventDefault()
  to.focus()
  return true
}

// Where focus goes when the dialog closes: back to what opened it, if that is still on the page. (Opening a trip
// remounts the chat, so the opener is gone; the chat then focuses the plan itself.) Returns the element focused.
export function restoreFocus(opener) {
  if (!opener?.isConnected) return null
  opener.focus()
  return opener
}
