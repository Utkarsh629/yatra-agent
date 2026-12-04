// The landscape behind every screen: sky (the body's background), stars, two hills, a railway line,
// and the sun/moon orb that switches the theme. All decoration except the orb, which is always a real
// button when it shows: a screen hides it at widths where its content would cover it.
import { useId } from 'react'
import { STARS } from '../scene.js'
import { themeToggleProps } from '../theme.js'


// The railway sits RAIL_FROM_BOTTOM viewBox units above the bottom. With xMidYMax slice the SVG scales
// by max(width/1440, height/1060) and is pinned to the bottom, so this CSS puts a layer exactly on the line
// at any viewport size (cq units: the scene is a size container, so they measure the scene itself).
const RAIL_FROM_BOTTOM = 1060 - 1010
const RAIL_BOTTOM = `calc(max(100cqw / 1440, 100cqh / 1060) * ${RAIL_FROM_BOTTOM})`

// The orb's space: 88px at top/right 96px, plus its tooltip (128px wide, centred below, y 188-218).
// A column of width cw centred in a viewport w stays 24px clear of it when w >= cw + 456; add ~17px for a
// scrollbar (media queries count it, the layout doesn't). Each screen passes its own breakpoint as showFrom:
//   Welcome 800 -> min-[1280px]   chat 1120 -> min-[1600px]   sample trip 640 -> min-[1120px]   landing 416 -> min-[900px]
// (static class strings, so Tailwind finds them). Below it the orb is hidden and the header/corner toggle is the control.

// The sun/moon. A shade circle in the sky colour slides over the orb: off it by day, a crescent by night (index.css).
// mouseOnly: the screen has a header toggle, which is then the one Tab stop and screen-reader control; the orb
// stays visible and clickable, but out of the Tab order and the accessibility tree.
export function OrbButton({ theme, onToggle, clipId, showFrom, mouseOnly = false }) {
  return (
    <button {...themeToggleProps(theme, onToggle)} {...(mouseOnly && { tabIndex: -1, 'aria-hidden': true })}
      className={`group fixed top-24 right-24 z-20 hidden size-22 rounded-full ${showFrom} focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent`}>
      <svg aria-hidden="true" viewBox="0 0 88 88"
        className="size-22 transition-[scale,filter] duration-300 group-hover:scale-[1.07] group-hover:drop-shadow-[0_0_18px_var(--glow)] group-focus-visible:scale-[1.07] group-focus-visible:drop-shadow-[0_0_18px_var(--glow)] motion-reduce:transition-none">
        <clipPath id={clipId}><circle cx="44" cy="44" r="28" /></clipPath>
        <circle cx="44" cy="44" r="28" className="fill-orb" />
        <g clipPath={`url(#${clipId})`}>
          <circle className="orb-shade fill-sky" cx="44" cy="44" r="27" />
        </g>
      </svg>
      {/* aria-hidden: the button's aria-label already says this. Fixed width (w-32): Welcome's spacing relies on it. */}
      <span aria-hidden="true"
        className="glass pointer-events-none absolute top-full left-1/2 mt-2 w-32 -translate-x-1/2 rounded-lg px-2 py-2 text-center text-xs font-medium text-text opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100 motion-reduce:transition-none">
        {theme === 'dark' ? 'Switch to day' : 'Switch to night'}
      </span>
    </button>
  )
}

// children: placed on the railway line (step 4's vehicles). The layer is 0 high with its bottom on the
// rails, so a child with `absolute bottom-0` stands on the track.
// orbShowFrom: the breakpoint class from which the orb shows (see above). orbMouseOnly: see OrbButton.
export default function Scene({ theme, onToggleTheme, orbShowFrom, orbMouseOnly = false, children }) {
  const clipId = useId() // unique per scene, so two scenes' clip paths never clash
  return (
    <>
      <div aria-hidden="true" className="pointer-events-none fixed inset-0 -z-10 overflow-hidden [container-type:size]">
        <svg viewBox="0 0 1440 1060" preserveAspectRatio="xMidYMax slice" className="absolute inset-0 size-full">
          {STARS.map(([cx, cy, r, delay]) => (
            <circle key={`${cx}-${cy}`} className="star" cx={cx} cy={cy} r={r} fill="white"
              style={{ transitionDelay: `${delay}s` }} />
          ))}
          <path className="fill-hill-back"
            d="M0 900 C 160 830, 280 860, 420 805 S 700 770, 860 830 S 1180 790, 1440 840 L1440 1060 L0 1060 Z" />
          <path className="fill-hill-front"
            d="M0 960 C 200 905, 360 940, 560 895 S 900 930, 1100 885 S 1320 915, 1440 905 L1440 1060 L0 1060 Z" />
          <path d="M0 1010 L1440 1010" className="stroke-accent" strokeWidth="1.5" strokeDasharray="3 10" fill="none" />
        </svg>
        <div data-railway className="absolute inset-x-0 h-0" style={{ bottom: RAIL_BOTTOM }}>{children}</div>
      </div>
      <OrbButton theme={theme} onToggle={onToggleTheme} clipId={clipId} showFrom={orbShowFrom} mouseOnly={orbMouseOnly} />
    </>
  )
}
