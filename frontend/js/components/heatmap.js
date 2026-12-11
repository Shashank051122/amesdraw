/** Accessible 8x2 bacterial strain heatmap with macOS-style detail popover. */

import { clearNode, el } from "../utils/dom.js";
import { formatDecimal, formatPercent } from "../utils/format.js";

const STRAIN_ORDER = ["TA100", "TA102", "TA104", "TA1535", "TA97", "TA98", "TA1537", "TA1538"];

function cellPalette(prob) {
  if (prob >= 0.6) {
    return { bg: "#C92A22", fg: "#FFFFFF" };
  }
  if (prob >= 0.35) {
    return { bg: "#FFD68A", fg: "#4A2900" };
  }
  return { bg: "var(--control-bg)", fg: "var(--label)" };
}

/**
 * Render the 8x2 Bacterial strain results heatmap and "?" Ames test explainer.
 * @param {HTMLElement} container
 * @param {object} prediction
 */
export function renderHeatmap(container, prediction) {
  clearNode(container);

  const head = el("div", { className: "section-subhead" });
  const titleWrap = el("div", { className: "input-row" });
  titleWrap.appendChild(el("h3", { text: "Bacterial strain results" }));

  const helpBtn = el("button", {
    className: "btn btn-secondary btn-icon",
    text: "?",
    attrs: {
      type: "button",
      "aria-label": "What is the Ames test?",
      "aria-expanded": "false",
      title: "What is the Ames test?",
    },
  });
  titleWrap.appendChild(helpBtn);
  head.appendChild(titleWrap);

  if (prediction.mode === "trained_gnn_overall") {
    head.appendChild(el("span", { className: "badge", text: "Heuristic per-strain view" }));
  }
  container.appendChild(head);

  const helpPopover = el("div", { className: "popover is-hidden", attrs: { role: "region" } });
  helpPopover.appendChild(el("strong", { text: "What is the Ames test?" }));
  helpPopover.appendChild(
    el("p", {
      text: "The Ames test checks whether a chemical causes DNA mutations in eight specialized Salmonella bacterial strains. Each strain is tested without liver enzymes (-S9) and with liver enzymes (+S9) to catch chemicals that become mutagenic only after liver metabolism. Base-pair strains detect single-letter DNA swaps, while frameshift strains detect insertions or deletions.",
    })
  );
  container.appendChild(helpPopover);

  helpBtn.addEventListener("click", () => {
    const hidden = helpPopover.classList.toggle("is-hidden");
    helpBtn.setAttribute("aria-expanded", String(!hidden));
  });

  const heatmapCard = el("div", { className: "heatmap-card" });
  const scrollWrap = el("div", { className: "heatmap-scroll" });
  const table = el("table", { className: "heatmap-table" });

  const thead = el("thead");
  const groupRow = el("tr");
  groupRow.appendChild(el("th", { className: "heatmap-cond-th", attrs: { scope: "col" } }));
  groupRow.appendChild(
    el("th", {
      className: "heatmap-group-th",
      text: "Base-pair strains",
      attrs: { colspan: "4", scope: "colgroup" },
    })
  );
  groupRow.appendChild(
    el("th", {
      className: "heatmap-group-th",
      text: "Frameshift strains",
      attrs: { colspan: "4", scope: "colgroup" },
    })
  );
  thead.appendChild(groupRow);

  const strainRow = el("tr");
  strainRow.appendChild(el("th", { text: "Condition", attrs: { scope: "col" } }));
  for (const s of STRAIN_ORDER) {
    strainRow.appendChild(el("th", { text: s, attrs: { scope: "col" } }));
  }
  thead.appendChild(strainRow);
  table.appendChild(thead);

  const detailPopover = el("div", { className: "popover is-hidden", attrs: { role: "status" } });

  function showDetail(task) {
    clearNode(detailPopover);
    const cond = task.s9 ? "With liver enzymes (+S9)" : "Without liver enzymes (-S9)";
    const driversText =
      task.drivers && task.drivers.length > 0 ? task.drivers.join(", ") : "None matched";
    detailPopover.appendChild(
      el("div", {
        text: `${task.strain} (${task.type}) · ${cond}`,
      })
    );
    detailPopover.appendChild(
      el("div", {
        className: "helper-text",
        text: `Probability: ${formatPercent(task.p)} (${formatDecimal(task.p)}) · Drivers: ${driversText}`,
      })
    );
    detailPopover.classList.remove("is-hidden");
  }

  const tbody = el("tbody");
  const rowsSpec = [
    { s9: false, label: "Without liver enzymes (-S9)" },
    { s9: true, label: "With liver enzymes (+S9)" },
  ];

  let stagger = 0;
  for (const rowSpec of rowsSpec) {
    const tr = el("tr");
    tr.appendChild(el("th", { text: rowSpec.label, attrs: { scope: "row" } }));

    for (const strain of STRAIN_ORDER) {
      const task = prediction.tasks.find((t) => t.strain === strain && t.s9 === rowSpec.s9);
      const td = el("td");
      if (task) {
        const { bg, fg } = cellPalette(task.p);
        const btn = el("button", {
          className: task.positive ? "heatmap-cell-btn is-flagged" : "heatmap-cell-btn",
          text: formatPercent(task.p),
          attrs: {
            type: "button",
            "aria-label": `${strain} ${rowSpec.label}: ${formatPercent(task.p)}${task.positive ? ", flagged positive" : ""}`,
            title: `${strain} (${rowSpec.s9 ? "+S9" : "-S9"}): ${formatDecimal(task.p)}${task.drivers?.length ? " — " + task.drivers.join(", ") : ""}`,
          },
        });
        btn.style.setProperty("--cell-bg", bg);
        btn.style.setProperty("--cell-fg", fg);
        btn.style.setProperty("--stagger-index", String(stagger++));
        btn.addEventListener("click", () => showDetail(task));
        btn.addEventListener("focus", () => showDetail(task));
        td.appendChild(btn);
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.appendChild(tbody);
  scrollWrap.appendChild(table);
  heatmapCard.appendChild(scrollWrap);
  heatmapCard.appendChild(detailPopover);
  container.appendChild(heatmapCard);
}
