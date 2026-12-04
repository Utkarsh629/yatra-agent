// The signed-out page: the big wordmark, the tagline, the sign-in card and a way to the sample trip.
// App draws the Scene and the theme control around it.
import { focusRing } from '../ui.js'
import GoogleSignIn from './GoogleSignIn.jsx'

export default function Landing({ onSignIn, notice, onShowSample }) {
  return (
    <main className="mx-auto max-w-md px-4 pt-12 pb-16 text-center sm:pt-16">
      <h1 aria-label="Yatra" className="font-heading text-[clamp(4.5rem,22vw,7.5rem)] leading-none">
        <span aria-hidden="true"><span lang="hi" className="text-accent-text">या</span><span className="text-text">tra</span></span>
      </h1>
      <p className="mt-2 font-heading text-[28px] leading-tight text-text">Plan a trip across India you can actually book.</p>
      <section aria-labelledby="sign-in-heading" className="glass mt-8 rounded-[24px] p-6 text-left">
        <h2 id="sign-in-heading" className="mb-4 text-[22px] leading-tight">Sign in</h2>
        <GoogleSignIn onSignIn={onSignIn} notice={notice} />
      </section>
      <p className="mt-6">
        <button type="button" onClick={onShowSample}
          className={`glass inline-flex min-h-11 items-center gap-1 rounded-full px-4 text-sm text-text ${focusRing}`}>
          No invite yet?<span className="font-medium text-accent-text">View a sample trip<span aria-hidden="true"> →</span></span>
        </button>
      </p>
    </main>
  )
}
