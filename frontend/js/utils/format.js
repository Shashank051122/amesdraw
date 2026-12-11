/** Formatting helpers for probabilities, labels, and chemical descriptors. */

/**
 * Format probability 0..1 as whole percentage string (e.g. "81%").
 * @param {number} prob
 * @returns {string}
 */
export function formatPercent(prob) {
  return `${Math.round(Number(prob || 0) * 100)}%`;
}

/**
 * Format probability 0..1 as 2-decimal string for tooltips.
 * @param {number} prob
 * @returns {string}
 */
export function formatDecimal(prob) {
  return Number(prob || 0).toFixed(2);
}

/**
 * Format threshold label for the sensitivity slider readout.
 * @param {number} threshold
 * @returns {string}
 */
export function formatThresholdLabel(threshold) {
  const pct = Math.round(threshold * 100);
  if (threshold <= 0.35) return `Cautious (${pct}%)`;
  if (threshold >= 0.65) return `Strict (${pct}%)`;
  return `Balanced (${pct}%)`;
}

/**
 * Format backend mode string to user-facing badge label.
 * @param {string|null} mode
 * @returns {string}
 */
export function formatModeBadge(mode) {
  if (mode === "trained_gnn_per_strain") return "Trained model (per-strain)";
  if (mode === "trained_gnn_overall") return "Trained model (overall)";
  return "Rule-based heuristic";
}
