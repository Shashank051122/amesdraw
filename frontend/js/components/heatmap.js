/** Accessible 8x2 bacterial strain heatmap with macOS-style detail popover. */

import { clearNode, el } from "../utils/dom.js";
import { formatDecimal, formatPercent } from "../utils/format.js";

const STRAIN_GROUPS = [
  { label: "Base-pair strains", strains: ["TA100", "TA102", "TA104", "TA1535"] },
  { label: "Frameshift strains", strains: ["TA97", "TA98", "TA1537", "TA1538"] },
];
const STRAIN_ORDER = STRAIN_GROUPS.flatMap((g) => g.strains);

function cellPalette(prob) {
  if (prob >= 0.6) {
    return { bg: "#C92A22", fg: "#FFFFFF" };
  }
  if (prob >= 0.35) {
    return { bg: "#FFD68A", fg: "#4A2900" };
  }
  return { bg: "var(--control-bg)", fg: "var(--label)" };
}

function createCellButton(task, strain, rowSpec, staggerIndex, onSelect) {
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
  btn.style.setProperty("--stagger-index", String(staggerIndex));
  btn.addEventListener("click", () => onSelect(task));
  btn.addEventListener("focus", () => onSelect(task));
  return btn;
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
    { s9: false, label: "Without liver enzymes (-S9)", shortTag: "-S9", shortSub: "No liver" },
    { s9: true, label: "With liver enzymes (+S9)", shortTag: "+S9", shortSub: "With liver" },
  ];

  let stagger = 0;
  for (const rowSpec of rowsSpec) {
    const tr = el("tr");
    tr.appendChild(el("th", { text: rowSpec.label, attrs: { scope: "row" } }));

    for (const strain of STRAIN_ORDER) {
      const task = prediction.tasks.find((t) => t.strain === strain && t.s9 === rowSpec.s9);
      const td = el("td");
      if (task) {
        td.appendChild(createCellButton(task, strain, rowSpec, stagger++, showDetail));
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.appendChild(tbody);
  scrollWrap.appendChild(table);
  heatmapCard.appendChild(scrollWrap);

  const mobileWrap = el("div", { className: "heatmap-mobile" });
  let mobileStagger = 0;
  for (const group of STRAIN_GROUPS) {
    const groupTable = el("table", { className: "heatmap-mobile-table" });
    const gHead = el("thead");
    const gTitleRow = el("tr");
    gTitleRow.appendChild(el("th", { className: "heatmap-mobile-cond-th", attrs: { scope: "col" } }));
    gTitleRow.appendChild(
      el("th", {
        className: "heatmap-group-th",
        text: group.label,
        attrs: { colspan: String(group.strains.length), scope: "colgroup" },
      })
    );
    gHead.appendChild(gTitleRow);

    const gStrainRow = el("tr");
    gStrainRow.appendChild(el("th", { text: "Cond.", attrs: { scope: "col" } }));
    for (const strain of group.strains) {
      gStrainRow.appendChild(el("th", { text: strain, attrs: { scope: "col" } }));
    }
    gHead.appendChild(gStrainRow);
    groupTable.appendChild(gHead);

    const gBody = el("tbody");
    for (const rowSpec of rowsSpec) {
      const tr = el("tr");
      const condTh = el("th", { className: "heatmap-mobile-cond-cell", attrs: { scope: "row" } });
      condTh.appendChild(el("span", { className: "heatmap-cond-tag", text: rowSpec.shortTag }));
      condTh.appendChild(el("span", { className: "heatmap-cond-sub", text: rowSpec.shortSub }));
      tr.appendChild(condTh);

      for (const strain of group.strains) {
        const task = prediction.tasks.find((t) => t.strain === strain && t.s9 === rowSpec.s9);
        const td = el("td");
        if (task) {
          td.appendChild(createCellButton(task, strain, rowSpec, mobileStagger++, showDetail));
        }
        tr.appendChild(td);
      }
      gBody.appendChild(tr);
    }
    groupTable.appendChild(gBody);
    mobileWrap.appendChild(groupTable);
  }

  heatmapCard.appendChild(mobileWrap);
  heatmapCard.appendChild(detailPopover);
  container.appendChild(heatmapCard);
}
