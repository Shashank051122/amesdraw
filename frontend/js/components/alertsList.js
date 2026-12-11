/** Inset-grouped alerts list and physicochemical property tiles. */

import { clearNode, el } from "../utils/dom.js";

function createAlertIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "18");
  svg.setAttribute("height", "18");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.5");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const tri = document.createElementNS(ns, "path");
  tri.setAttribute("d", "M10 3l7.5 13.5h-15L10 3z");
  const ln = document.createElementNS(ns, "path");
  ln.setAttribute("d", "M10 8v3.5M10 14h.01");
  svg.append(tri, ln);
  return svg;
}

/**
 * Render domain warnings, structural alerts, and descriptor tiles.
 */
export function renderAlertsAndProperties(domainContainer, alertsContainer, prediction) {
  clearNode(domainContainer);
  clearNode(alertsContainer);
  alertsContainer.classList.add("alerts-stack");

  for (const w of prediction.warnings || []) {
    domainContainer.appendChild(el("div", { className: "inline-banner is-warning", text: w }));
  }

  const alertsHead = el("div", { className: "section-subhead" });
  alertsHead.appendChild(el("h3", { text: "Structural alerts" }));
  alertsContainer.appendChild(alertsHead);

  const list = el("div", { className: "inset-list" });
  const alerts = prediction.alerts || [];
  if (alerts.length === 0) {
    const row = el("div", { className: "inset-row" });
    row.appendChild(el("div", { className: "inset-row-why", text: "No known structural alerts matched." }));
    list.appendChild(row);
  } else {
    for (const alert of alerts) {
      const row = el("div", { className: "inset-row" });
      const iconWrap = el("span", { className: "inset-row-icon" });
      iconWrap.appendChild(createAlertIcon());
      const body = el("div");
      body.appendChild(el("div", { className: "inset-row-title", text: alert.name }));
      body.appendChild(el("div", { className: "inset-row-why", text: alert.why }));
      row.append(iconWrap, body);
      list.appendChild(row);
    }
  }
  alertsContainer.appendChild(list);

  const propHead = el("div", { className: "section-subhead" });
  propHead.appendChild(el("h3", { text: "Properties" }));
  alertsContainer.appendChild(propHead);

  const d = prediction.descriptors || {};
  const tiles = [
    ["Molecular weight", `${d.mw ?? "-"} Da`],
    ["logP", `${d.logp ?? "-"}`],
    ["TPSA", `${d.tpsa ?? "-"} \u00c5\u00b2`],
    ["H-donors", `${d.hbd ?? "-"}`],
    ["H-acceptors", `${d.hba ?? "-"}`],
    ["Rotatable bonds", `${d.rotb ?? "-"}`],
  ];
  const grid = el("div", { className: "stat-grid" });
  for (const [k, v] of tiles) {
    const tile = el("div", { className: "stat-tile" });
    tile.appendChild(el("div", { className: "stat-tile-label", text: k }));
    tile.appendChild(el("div", { className: "stat-tile-val", text: v }));
    grid.appendChild(tile);
  }
  alertsContainer.appendChild(grid);
}
