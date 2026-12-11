/** Verdict banner with confidence gauge and mode badge. */

import { clearNode, el } from "../utils/dom.js";
import { formatModeBadge, formatPercent } from "../utils/format.js";

function createVerdictIcon(kind) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "28");
  svg.setAttribute("height", "28");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.75");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");

  if (kind === "positive") {
    const p1 = document.createElementNS(ns, "path");
    p1.setAttribute("d", "M12 3L21 19H3L12 3Z");
    const p2 = document.createElementNS(ns, "path");
    p2.setAttribute("d", "M12 9.5v4.5M12 16.8h.01");
    svg.append(p1, p2);
  } else if (kind === "caution") {
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", "12");
    c.setAttribute("cy", "12");
    c.setAttribute("r", "9");
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", "M12 8v5M12 16h.01");
    svg.append(c, p);
  } else {
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", "12");
    c.setAttribute("cy", "12");
    c.setAttribute("r", "9");
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", "M8.5 12.5l2.5 2.5 4.8-5.5");
    svg.append(c, p);
  }
  return svg;
}

function createGauge(prob) {
  const wrap = el("div", { className: "gauge-wrap" });
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "56");
  svg.setAttribute("height", "56");
  svg.setAttribute("viewBox", "0 0 56 56");
  svg.setAttribute("aria-hidden", "true");

  const r = 22;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(1, Number(prob || 0)));

  const bg = document.createElementNS(ns, "circle");
  bg.setAttribute("cx", "28");
  bg.setAttribute("cy", "28");
  bg.setAttribute("r", String(r));
  bg.setAttribute("fill", "none");
  bg.setAttribute("stroke", "currentColor");
  bg.setAttribute("stroke-opacity", "0.2");
  bg.setAttribute("stroke-width", "5");

  const fg = document.createElementNS(ns, "circle");
  fg.setAttribute("cx", "28");
  fg.setAttribute("cy", "28");
  fg.setAttribute("r", String(r));
  fg.setAttribute("fill", "none");
  fg.setAttribute("stroke", "currentColor");
  fg.setAttribute("stroke-width", "5");
  fg.setAttribute("stroke-linecap", "round");
  fg.setAttribute("stroke-dasharray", String(circ));
  fg.setAttribute("stroke-dashoffset", String(circ * (1 - clamped)));
  fg.setAttribute("transform", "rotate(-90 28 28)");

  svg.append(bg, fg);
  const label = el("span", { className: "gauge-label", text: formatPercent(clamped) });
  wrap.append(svg, label);
  return wrap;
}

/**
 * Render the verdict banner into `container`.
 * @param {HTMLElement} container
 * @param {object} prediction
 * @param {number} threshold
 */
export function renderVerdict(container, prediction, threshold) {
  clearNode(container);
  const taskMax = Math.max(
    prediction.overall.p,
    ...prediction.tasks.map((t) => Number(t.p || 0))
  );
  const borderline = Math.abs(taskMax - threshold) <= 0.1;

  let kind = "negative";
  let headline = "Likely not mutagenic";
  let sub = `Peak screening probability (${formatPercent(taskMax)}) is below your ${formatPercent(threshold)} threshold.`;

  if (borderline) {
    kind = "caution";
    headline = "Needs a closer look";
    sub = `Peak probability (${formatPercent(taskMax)}) is close to your ${formatPercent(threshold)} threshold.`;
  } else if (prediction.overall.positive) {
    kind = "positive";
    headline = "Likely mutagenic";
    sub = `Predicted Ames positive (${formatPercent(prediction.overall.p)} overall; peak ${formatPercent(taskMax)}).`;
  }

  const banner = el("div", { className: `verdict-banner is-${kind}` });
  const left = el("div", { className: "verdict-left" });
  const iconPill = el("div", { className: "verdict-icon-pill" });
  iconPill.appendChild(createVerdictIcon(kind));
  left.appendChild(iconPill);

  const copy = el("div");
  copy.appendChild(el("div", { className: "verdict-headline", text: headline }));
  copy.appendChild(el("div", { className: "verdict-sub", text: sub }));

  const badgeRow = el("div", { className: "input-row" });
  const isGnn = prediction.mode && prediction.mode.startsWith("trained_gnn");
  badgeRow.appendChild(
    el("span", {
      className: isGnn ? "badge is-gnn" : "badge",
      text: formatModeBadge(prediction.mode),
    })
  );
  copy.appendChild(badgeRow);
  left.appendChild(copy);

  banner.append(left, createGauge(prediction.overall.p));
  container.appendChild(banner);
}
