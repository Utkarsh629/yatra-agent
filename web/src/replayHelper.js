// Test helper (not a test): what ChatPanel's send() does with a recorded scenario, minus React. The same events
// through the same runTurn + applyEvent, with the waits at 0.
import { applyEvent, runTurn } from './chatTurn.js'
import { replay } from './demo.js'
import { initialProgress } from './progress.js'

export async function playScenario(scenario) {
  let turn = { id: 't', role: 'assistant', text: '', steps: [], picks: null, pending: true, progress: initialProgress }
  const answered = await runTurn(replay(scenario, { stepMs: 0, pauseMs: 0 }), (item) => { turn = applyEvent(turn, item) })
  return { turn: { ...turn, pending: false }, answered }
}
