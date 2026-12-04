// Shared class strings (Tailwind finds them here: plain strings in a scanned file).
export const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'
// The primary button: btn colours, 44px; disabled fades only the fill (60% light, 40% dark).
export const btn = `min-h-11 rounded-xl bg-btn px-4 font-medium text-btn-text enabled:hover:opacity-90 ${focusRing} disabled:cursor-not-allowed disabled:bg-btn/60 dark:disabled:bg-btn/40`
// A quiet secondary button on glass, 44px.
export const quietButton = `min-h-11 rounded-xl border border-line px-4 text-sm font-medium text-text hover:bg-glass-solid ${focusRing}`
// A text field on glass (the dev sign-in).
export const field = 'min-h-11 w-full rounded-xl border border-line bg-glass-solid px-4 text-base text-text placeholder:text-muted focus:outline-2 focus:outline-accent'
