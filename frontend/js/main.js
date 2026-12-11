/** Application entry point wiring sidebar, editor, results, explanation, chat, and settings. */

import { downloadReport, fetchStatus, lookupNameBySmiles, predictMutagenicity } from "./api.js";
import { renderAlertsAndProperties } from "./components/alertsList.js";
import { createChatController } from "./components/chat.js";
import { initEditor } from "./components/editor.js";
import { createExplanationController } from "./components/explanation.js";
import { renderHeatmap } from "./components/heatmap.js";
import { initSettings } from "./components/settings.js";
import { renderStructureView } from "./components/structureView.js";
import { showToast } from "./components/toast.js";
import { renderVerdict } from "./components/verdict.js";
import { createStore } from "./state.js";
import { clearNode, el, qs } from "./utils/dom.js";
import { formatModeBadge, formatPercent } from "./utils/format.js";

const EXAMPLES = [
  { name: "Nitrobenzene", smiles: "c1ccccc1[N+](=O)[O-]", hint: "known positive", positive: true },
  { name: "2-Naphthylamine", smiles: "Nc1ccc2ccccc2c1", hint: "known positive", positive: true },
  { name: "Ethylene oxide", smiles: "C1OC1", hint: "known positive", positive: true },
  { name: "Benzo[a]pyrene", smiles: "c1ccc2c(c1)ccc3c2ccc4ccccc43", hint: "known positive", positive: true },
  { name: "Paracetamol", smiles: "CC(=O)Nc1ccc(O)cc1", hint: "known negative", positive: false },
  { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O", hint: "known negative", positive: false },
];

const store = createStore();

const sidebar = qs("#sidebar");
const sidebarBackdrop = qs("#sidebar-backdrop");
const sidebarToggle = qs("#sidebar-toggle");
const examplesMenuBtn = qs("#examples-menu-btn");
const examplesDropdown = qs("#examples-dropdown");
const historyList = qs("#history-list");
const clearHistoryBtn = qs("#clear-history-btn");

const structureError = qs("#structure-error");
const resultEmpty = qs("#result-empty");
const resultLoading = qs("#result-loading");
const resultBody = qs("#result-body");
const emptyChips = qs("#empty-example-chips");

const verdictSlot = qs("#verdict-slot");
const resultMoleculeName = qs("#result-molecule-name");
const domainWarningSlot = qs("#domain-warning-slot");
const structureViewSlot = qs("#structure-view-slot");
const heatmapSlot = qs("#heatmap-slot");
const alertsSlot = qs("#alerts-slot");
const downloadReportBtn = qs("#download-report-btn");

const ollamaDot = qs("#ollama-dot");
const ollamaPillText = qs("#ollama-pill-text");
const statusModeBadge = qs("#status-mode-badge");
const statusModelText = qs("#status-model-text");

const explanationCtrl = createExplanationController(store);
const chatCtrl = createChatController(store);

let editorCtrl = null;
let settingsCtrl = null;
let predictSeq = 0;

function closeMobileSidebar() {
  sidebar.classList.remove("is-open");
  sidebarBackdrop.classList.remove("is-open");
}

sidebarToggle.addEventListener("click", () => {
  const open = sidebar.classList.toggle("is-open");
  sidebarBackdrop.classList.toggle("is-open", open);
});
sidebarBackdrop.addEventListener("click", closeMobileSidebar);

function updateStatusBar(status) {
  const { selectedProvider } = store.getState();
  const activeProv =
    selectedProvider && selectedProvider !== "auto"
      ? selectedProvider
      : status.active_provider || "ollama";
  const provInfo = status.providers?.[activeProv];
  const models = provInfo?.models?.length ? provInfo.models : status.models_available || [];

  let selected = store.getState().selectedModel;
  if (!models.includes(selected)) {
    selected =
      (provInfo?.default_model && models.includes(provInfo.default_model)
        ? provInfo.default_model
        : models[0]) ||
      provInfo?.default_model ||
      status.active_model ||
      status.ollama_model;
  }
  store.setState({ status, selectedModel: selected });

  const ready =
    selectedProvider && selectedProvider !== "auto"
      ? Boolean(provInfo?.available)
      : Boolean(status.ai_ready || status.ollama_up);

  const labelMap = { ollama: "Ollama", groq: "Groq", openrouter: "OpenRouter" };
  const provLabel = labelMap[activeProv] || "AI";
  ollamaDot.classList.toggle("is-ready", ready);
  ollamaPillText.textContent = ready ? `${provLabel}: ready` : "AI: not running";

  const modeStr = status.ml_available
    ? status.ml_mode === "per_strain"
      ? "trained_gnn_per_strain"
      : "trained_gnn_overall"
    : "rule_based";
  statusModeBadge.textContent = formatModeBadge(modeStr);
  statusModeBadge.classList.toggle("is-gnn", Boolean(status.ml_available));
  statusModelText.textContent = `${provLabel}: ${selected}`;

  if (settingsCtrl) settingsCtrl.populateModels();
  explanationCtrl.render();
  chatCtrl.render();
}

function closeExamplesMenu() {
  if (!examplesDropdown || !examplesMenuBtn) return;
  examplesDropdown.classList.add("is-hidden");
  examplesMenuBtn.setAttribute("aria-expanded", "false");
}

function renderExamplesMenu() {
  if (!examplesDropdown) return;
  clearNode(examplesDropdown);
  for (const ex of EXAMPLES) {
    const opt = el("button", {
      className: "combobox-option",
      attrs: { type: "button", role: "option" },
    });
    const left = el("div", { className: "combobox-option-left" });
    left.appendChild(
      el("span", {
        className: `hint-dot ${ex.positive ? "is-pos" : "is-neg"}`,
        attrs: { "aria-hidden": "true" },
      })
    );
    left.appendChild(el("span", { className: "combobox-option-name", text: ex.name }));
    opt.appendChild(left);
    opt.appendChild(el("span", { className: "combobox-option-hint", text: ex.hint }));
    opt.addEventListener("click", () => {
      closeExamplesMenu();
      editorCtrl.setSmiles(ex.smiles, { pushToJsme: true, triggerAnalyze: true, name: ex.name });
    });
    examplesDropdown.appendChild(opt);
  }
}

if (examplesMenuBtn && examplesDropdown) {
  examplesMenuBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const isHidden = examplesDropdown.classList.toggle("is-hidden");
    examplesMenuBtn.setAttribute("aria-expanded", String(!isHidden));
  });
  document.addEventListener("click", (ev) => {
    if (!examplesDropdown.contains(ev.target) && ev.target !== examplesMenuBtn) {
      closeExamplesMenu();
    }
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeExamplesMenu();
  });
}

function renderSidebar() {
  const { smiles, history } = store.getState();

  clearNode(historyList);
  if (history.length === 0) {
    historyList.appendChild(
      el("div", { className: "helper-text", text: "Analyzed molecules appear here." })
    );
  } else {
    for (const item of history) {
      const row = el("button", {
        className: item.smiles === smiles ? "sidebar-row is-active" : "sidebar-row",
        attrs: { type: "button" },
      });
      row.appendChild(
        el("span", {
          className: `hint-dot ${item.positive ? "is-pos" : "is-neg"}`,
          attrs: { "aria-hidden": "true" },
        })
      );
      const main = el("div", { className: "sidebar-row-main" });
      main.appendChild(el("div", { className: "sidebar-row-title", text: item.label }));
      main.appendChild(
        el("div", {
          className: "sidebar-row-sub",
          text: `${formatPercent(item.p)} · ${item.smiles}`,
        })
      );
      row.appendChild(main);
      row.addEventListener("click", () => {
        closeMobileSidebar();
        editorCtrl.setSmiles(item.smiles, {
          pushToJsme: true,
          triggerAnalyze: true,
          name: item.label,
        });
      });
      historyList.appendChild(row);
    }
  }
}

function renderEmptyChips() {
  clearNode(emptyChips);
  for (const ex of EXAMPLES.slice(0, 3)) {
    const chip = el("button", {
      className: "chip",
      text: ex.name,
      attrs: { type: "button" },
    });
    chip.addEventListener("click", () => {
      editorCtrl.setSmiles(ex.smiles, { pushToJsme: true, triggerAnalyze: true, name: ex.name });
    });
    emptyChips.appendChild(chip);
  }
}

function showInlineError(msg) {
  if (!msg) {
    structureError.classList.add("is-hidden");
    structureError.textContent = "";
    return;
  }
  structureError.textContent = msg;
  structureError.classList.remove("is-hidden");
}

function renderPredictionState() {
  const { loadingPrediction, prediction, predictionError } = store.getState();
  showInlineError(predictionError);

  if (loadingPrediction) {
    resultEmpty.classList.add("is-hidden");
    resultBody.classList.add("is-hidden");
    resultLoading.classList.remove("is-hidden");
    downloadReportBtn.classList.add("is-hidden");
    return;
  }

  resultLoading.classList.add("is-hidden");

  if (!prediction) {
    resultBody.classList.add("is-hidden");
    resultEmpty.classList.remove("is-hidden");
    downloadReportBtn.classList.add("is-hidden");
    return;
  }

  resultEmpty.classList.add("is-hidden");
  resultBody.classList.remove("is-hidden");
  downloadReportBtn.classList.remove("is-hidden");

  const { threshold } = store.getState();
  renderVerdict(verdictSlot, prediction, threshold);
  renderStructureView(structureViewSlot, prediction.svg, (prediction.alerts || []).length);
  renderHeatmap(heatmapSlot, prediction);
  renderAlertsAndProperties(domainWarningSlot, alertsSlot, prediction);
}

async function analyzeMolecule(smiles, displayName = "") {
  const seq = ++predictSeq;
  explanationCtrl.stop();
  chatCtrl.stop();
  store.setState({
    loadingPrediction: true,
    predictionError: "",
    chatMessages: [],
    explanation: "",
  });
  renderPredictionState();

  try {
    const { threshold } = store.getState();
    const prediction = await predictMutagenicity(smiles, threshold);
    if (seq !== predictSeq) return;

    store.setState({ loadingPrediction: false, prediction, smiles: prediction.smiles });
    let label = displayName || store.getState().activeName || "";
    resultMoleculeName.textContent = label ? `${label} · ${prediction.smiles}` : prediction.smiles;
    store.addHistoryItem({
      label: label || prediction.smiles,
      smiles: prediction.smiles,
      p: prediction.overall.p,
      positive: prediction.overall.positive,
    });
    renderSidebar();
    renderPredictionState();
    explanationCtrl.start(prediction);
    chatCtrl.render();

    if (!label) {
      lookupNameBySmiles(prediction.smiles)
        .then((res) => {
          if (seq !== predictSeq || !res?.name) return;
          store.setState({ activeName: res.name });
          resultMoleculeName.textContent = `${res.name} · ${prediction.smiles}`;
          store.addHistoryItem({
            label: res.name,
            smiles: prediction.smiles,
            p: prediction.overall.p,
            positive: prediction.overall.positive,
          });
          renderSidebar();
        })
        .catch(() => {});
    }
  } catch (err) {
    if (seq !== predictSeq) return;
    store.setState({
      loadingPrediction: false,
      predictionError:
        err instanceof Error
          ? err.message
          : "That structure could not be read. Check the SMILES or redraw the molecule.",
    });
    renderPredictionState();
  }
}

function clearAll() {
  ++predictSeq;
  explanationCtrl.stop();
  chatCtrl.stop();
  store.setState({
    smiles: "",
    activeName: "",
    prediction: null,
    predictionError: "",
    loadingPrediction: false,
    explanation: "",
    chatMessages: [],
  });
  resultMoleculeName.textContent = "";
  renderSidebar();
  renderPredictionState();
  explanationCtrl.render();
  chatCtrl.render();
}

clearHistoryBtn.addEventListener("click", () => {
  store.clearHistory();
  renderSidebar();
});

downloadReportBtn.addEventListener("click", async () => {
  const { prediction, explanation } = store.getState();
  if (!prediction) return;
  try {
    const blob = await downloadReport(prediction, explanation);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "amesdraw-report.html";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("Report downloaded");
  } catch (err) {
    showToast(err instanceof Error ? err.message : "Download failed");
  }
});

editorCtrl = initEditor({
  store,
  onAnalyze: analyzeMolecule,
  onClear: clearAll,
});

settingsCtrl = initSettings({
  store,
  onThresholdDefaultChange(val) {
    editorCtrl.updateThresholdUI(val);
    const cur = store.getState().smiles;
    if (cur) analyzeMolecule(cur, store.getState().activeName);
  },
  onStatusRefresh: updateStatusBar,
  onProviderChange() {
    updateStatusBar(store.getState().status);
  },
});

store.subscribe(() => {
  if (store.getState().predictionError) {
    showInlineError(store.getState().predictionError);
  }
});

renderEmptyChips();
renderExamplesMenu();
renderSidebar();
renderPredictionState();

fetchStatus()
  .then(updateStatusBar)
  .catch(() => {
    ollamaDot.classList.remove("is-ready");
    ollamaPillText.textContent = "Ollama: not running";
    explanationCtrl.render();
  });
