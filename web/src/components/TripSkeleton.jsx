// What the trip panel shows while a plan turn runs: a boarding pass and a day timeline as bars in
// var(--track), pulsing opacity (no gradients; still under reduced motion). Hidden from screen readers:
// the progress card says what is happening.
const bar = 'rounded-full bg-track motion-safe:animate-skeleton'

export default function TripSkeleton() {
  return (
    <div aria-hidden="true" className="space-y-4 motion-safe:animate-rise">
      <div className="glass space-y-4 rounded-2xl p-8">
        <div className={`${bar} h-7 w-2/5`} />
        <div className={`${bar} h-3 w-1/4`} />
        <div className="flex items-center gap-4 pt-2">
          <div className={`${bar} h-4 w-16`} />
          <div className="h-px flex-1 border-t-2 border-dashed border-track" />
          <div className={`${bar} h-4 w-16`} />
        </div>
        <div className={`${bar} h-5 w-1/3`} />
      </div>
      <ol className="space-y-4">
        {[0, 1, 2].map((day) => (
          <li key={day} className="glass flex gap-4 rounded-2xl p-4">
            <div className={`${bar} size-7 shrink-0`} />
            <div className="flex-1 space-y-2">
              <div className={`${bar} h-4 w-1/2`} />
              <div className={`${bar} h-3 w-4/5`} />
              <div className={`${bar} h-3 w-3/5`} />
            </div>
          </li>
        ))}
      </ol>
    </div>
  )
}
