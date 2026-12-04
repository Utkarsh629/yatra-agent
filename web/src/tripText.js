// Formatting for the trip panel (components/TripPanel.jsx): layout numbers only. Money wording, times and the budget
// sentence come from Python; these just pick the total's form, the bar's width and the day's label.

export const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`
// The same grouping as Python's f"{n:,}" (₹58,160; ₹1,00,000 would clash with the server's text beside it).
const rupees = (n) => `₹${n.toLocaleString('en-US')}`

export function totalText(cost) {
  return cost.total_min_inr === cost.total_max_inr
    ? rupees(cost.total_max_inr)
    : `${rupees(cost.total_min_inr)}–${cost.total_max_inr.toLocaleString('en-US')}`
}

// Share of the budget the highest total uses, 0–1 (a range is judged by its max, like the Critic). null: no budget.
export function budgetShare(cost, budget) {
  if (!budget || budget <= 0) return null
  return Math.min(1, cost.total_max_inr / budget)
}

export function dayKind(index, count) {
  if (count === 1) return 'Arrival & departure'
  if (index === 0) return 'Arrival'
  return index === count - 1 ? 'Departure' : 'Full day'
}

// The last-day sentence is shown under the last day, so it isn't repeated under Assumptions.
export function assumptionsWithoutLastDay(assumptions, lastDayText) {
  return lastDayText ? assumptions.filter((a) => a !== lastDayText) : assumptions
}
