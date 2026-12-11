/** Safe SVG molecule structure viewer. */

import { clearNode, el } from "../utils/dom.js";

/**
 * Render the highlighted 2D SVG returned by RDKit into `container`.
 * @param {HTMLElement} container
 * @param {string} svgMarkup
 * @param {number} alertCount
 */
export function renderStructureView(container, svgMarkup, alertCount) {
  clearNode(container);
  if (!svgMarkup) return;

  const plate = el("div", { className: "structure-plate" });
  const bar = el("div", { className: "structure-plate-bar" });
  bar.appendChild(el("span", { text: "2D Structure" }));
  bar.appendChild(
    el("span", {
      text: alertCount > 0 ? `${alertCount} alert highlighted` : "No risk motifs",
    })
  );
  plate.appendChild(bar);

  const box = el("div", {
    className: "structure-svg-box",
    attrs: {
      role: "img",
      "aria-label":
        alertCount > 0
          ? `2D chemical structure with ${alertCount} structural alert region(s) highlighted`
          : "2D chemical structure with no structural alerts highlighted",
    },
  });

  const parser = new DOMParser();
  const doc = parser.parseFromString(svgMarkup, "image/svg+xml");
  const svgEl = doc.documentElement;
  if (svgEl && svgEl.nodeName.toLowerCase() === "svg") {
    box.appendChild(document.importNode(svgEl, true));
  }
  plate.appendChild(box);
  container.appendChild(plate);
}
