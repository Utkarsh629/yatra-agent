// The current stage's vehicle riding Scene's railway (rendered as a Scene child, in its rail layer: a
// 0-high layer whose bottom is the track). One position per stage, the right end when the turn is done.
// Decoration only: Scene's layer is aria-hidden; PlanningProgress is the accessible version.
import { vehicleOf } from '../progress.js'
import { VehicleIcon } from './icons.jsx'

// The vehicle's centre travels between 48px from each edge of the viewport.
const leftAt = (position) => `calc(48px + ${position} * (100% - 96px))`
const station = 'glass absolute top-2 max-w-[40%] truncate rounded-full px-2 text-xs leading-5 text-text'

// planMode: the turn's plan's outbound mode, once it has one.
export default function RailVehicle({ progress, planMode }) {
  const vehicle = vehicleOf(progress, planMode)
  if (!vehicle) return null
  return (
    <>
      {/* Station names under the track at both ends, once the step text has given them. */}
      {progress.origin && <span className={`${station} left-4`}>{progress.origin}</span>}
      {progress.destination && <span className={`${station} right-4`}>{progress.destination}</span>}
      <div className="absolute bottom-0 size-10 -translate-x-1/2 text-accent motion-safe:transition-[left] motion-safe:duration-900 motion-safe:ease-[cubic-bezier(.4,0,.2,1)]"
        style={{ left: leftAt(vehicle.position) }}>
        {/* A new key per icon remounts it, so the squash-and-stretch swap plays when the vehicle changes. */}
        <span key={vehicle.icon} className="block origin-bottom motion-safe:animate-swap">
          <VehicleIcon name={vehicle.icon} className="size-10" />
        </span>
      </div>
    </>
  )
}
