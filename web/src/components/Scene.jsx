// The landscape behind every screen: sky (the body's background), stars, two hills, a railway line,
// and the sun/moon orb that switches the theme. All decoration except the orb, which is a real button.
import { useId } from 'react'
import { themeToggleProps } from '../theme.js'

// [cx, cy, r, transition delay in s]
const STARS = [
  [210, 110, 1.4, 0.2], [430, 190, 1.1, 0.35], [690, 100, 1.5, 0.5], [930, 170, 1.1, 0.3],
  [1110, 80, 1.3, 0.45], [90, 300, 1.1, 0.6], [1330, 290, 1, 0.4], [560, 320, 1.1, 0.55],
]

// The railway sits RAIL_FROM_BOTTOM viewBox units above the bottom. With xMidYMax slice the SVG scales
// by max(width/1440, height/1060) and is pinned to the bottom, so this CSS puts a layer exactly on the line
// at any viewport size (cq units: the scene is a size container, so they measure the scene itself).
const RAIL_FROM_BOTTOM = 1060 - 1010
const RAIL_BOTTOM = `calc(max(100cqw / 1440, 100cqh / 1060) * ${RAIL_FROM_BOTTOM})`

// The sun/moon drawing, shared by both modes so they always match. A shade circle in the sky colour
// slides over the orb: off it by day, a crescent by night (index.css, .orb-shade).
function OrbArt({ clipId, className = '' }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 88 88" className={`size-22 ${className}`}>
      <clipPath id={clipId}><circle cx="44" cy="44" r="28" /></clipPath>
      <circle cx="44" cy="44" r="28" className="fill-orb" />
      <g clipPath={`url(#${clipId})`}>
        <circle className="orb-shade fill-sky" cx="44" cy="44" r="27" />
      </g>
    </svg>
  )
}

const ORB_PLACE = 'top-24 right-24 hidden size-22 sm:block' // hidden on phones: the header toggle is there

// The orb as the theme switch: only on open-sky screens (welcome, signed-out landing), above the content.
export function OrbButton({ theme, onToggle, clipId }) {
  return (
    <button {...themeToggleProps(theme, onToggle)}
      className={`group fixed z-20 rounded-full ${ORB_PLACE} focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent`}>
      <OrbArt clipId={clipId}
        className="transition-[scale,filter] duration-300 group-hover:scale-[1.07] group-hover:drop-shadow-[0_0_18px_var(--glow)] group-focus-visible:scale-[1.07] group-focus-visible:drop-shadow-[0_0_18px_var(--glow)] motion-reduce:transition-none" />
      {/* aria-hidden: the button's aria-label already says this */}
      <span aria-hidden="true"
        className="glass pointer-events-none absolute top-full left-1/2 mt-1 -translate-x-1/2 rounded-lg px-2.5 py-1.5 text-xs font-medium whitespace-nowrap text-text opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100 motion-reduce:transition-none">
        {theme === 'dark' ? 'Switch to day' : 'Switch to night'}
      </span>
    </button>
  )
}

// children: placed on the railway line (step 4's vehicles). The layer is 0 high with its bottom on the
// rails, so a child with `absolute bottom-0` stands on the track.
// interactive: the orb is a button (open-sky screens). Otherwise it is drawn in the background layer,
// behind the panels, and the header's toggle is the control.
export default function Scene({ theme, onToggleTheme, interactive = false, children }) {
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
        {!interactive && <div className={`absolute ${ORB_PLACE}`}><OrbArt clipId={clipId} /></div>}
        <div data-railway className="absolute inset-x-0 h-0" style={{ bottom: RAIL_BOTTOM }}>{children}</div>
      </div>
      {interactive && <OrbButton theme={theme} onToggle={onToggleTheme} clipId={clipId} />}
    </>
  )
}
