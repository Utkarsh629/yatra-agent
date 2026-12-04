// The five vehicle icons, one per planning stage: used by the progress card and the railway vehicle.
// 24x24, stroked in currentColor, so the parent's text colour paints them. Decoration: aria-hidden.
const stroke = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.6, strokeLinecap: 'round', strokeLinejoin: 'round' }

const PATHS = {
  train: (
    <g {...stroke}>
      <rect x="6" y="3" width="12" height="13" rx="3" />
      <path d="M6 10h12M8.5 16l-2 4M15.5 16l2 4" />
    </g>
  ),
  flight: (
    <g {...stroke}>
      <path d="M2 12.5h17.5a2 2 0 0 0 0-1H2z" />
      <path d="M10.5 12L7 5h2.2l5 7M10.5 12L7 19h2.2l5-7M4 12L2.5 8.5h1.6L6.5 12" />
    </g>
  ),
  boat: (
    <g {...stroke}>
      <path d="M3 15h18l-2.5 4.5h-13z" />
      <path d="M12 15V4l6 8h-6" />
    </g>
  ),
  bus: (
    <g {...stroke}>
      <rect x="4" y="4" width="16" height="13" rx="2.5" />
      <path d="M4 11h16M12 4v7" />
      <circle cx="8" cy="19.5" r="1.5" />
      <circle cx="16" cy="19.5" r="1.5" />
    </g>
  ),
  drop: <path fill="currentColor" d="M12 3c3 4.5 5 7.5 5 10a5 5 0 0 1-10 0c0-2.5 2-5.5 5-10z" />,
}

export function VehicleIcon({ name, className = 'size-5' }) {
  return <svg aria-hidden="true" viewBox="0 0 24 24" className={className}>{PATHS[name]}</svg>
}
