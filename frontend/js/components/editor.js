/** JSME structure editor wrapper and SMILES / chemical name input controller. */

import { resolveStructure } from "../api.js";
import { debounce } from "../utils/debounce.js";
import { qs } from "../utils/dom.js";
import { formatThresholdLabel } from "../utils/format.js";
import { showToast } from "./toast.js";

const LOCAL_JSME_URL = "/static/vendor/jsme/jsme.nocache.js";
const CDN_JSME_URL = "https://jsme-editor.github.io/dist/jsme/jsme.nocache.js";

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`Failed to load ${src}`));
    document.head.appendChild(s);
  });
}

/**
 * Initialize the structure editor, SMILES input, name lookup, and sensitivity slider.
 */
export function initEditor({ store, onAnalyze, onClear }) {
  const jsmeContainer = qs("#jsme-container");
  const jsmeHost = qs("#jsme-host");
  const jsmeFallback = qs("#jsme-fallback");
  const smilesInput = qs("#smiles-input");
  const copyBtn = qs("#copy-smiles-btn");
  const nameInput = qs("#name-input");
  const lookupBtn = qs("#lookup-btn");
  const resolveBanner = qs("#resolve-banner");
  const slider = qs("#sensitivity-slider");
  const thresholdReadout = qs("#threshold-readout");
  const analyzeBtn = qs("#analyze-btn");
  const clearBtn = qs("#clear-btn");
  const modeDrawBtn = qs("#mode-draw-btn");
  const modeTextBtn = qs("#mode-text-btn");
  const presetBtns = document.querySelectorAll(".sens-preset-btn");

  let jsmeApplet = null;
  let suppressJsmeEvent = false;

  const debouncedAnalyze = debounce((smiles) => {
    if (smiles.trim()) {
      onAnalyze(smiles.trim());
    }
  }, 350);

  const debouncedSyncFromText = debounce((smiles) => {
    if (jsmeApplet && smiles.trim()) {
      try {
        suppressJsmeEvent = true;
        jsmeApplet.readGenericMolecularInput(smiles.trim());
      } catch {
        // Ignore intermediate invalid SMILES while typing.
      } finally {
        setTimeout(() => {
          suppressJsmeEvent = false;
        }, 80);
      }
    }
    if (smiles.trim()) {
      onAnalyze(smiles.trim());
    }
  }, 350);

  function setResolveBanner(text, show) {
    if (!show) {
      resolveBanner.classList.add("is-hidden");
      resolveBanner.textContent = "";
      return;
    }
    resolveBanner.textContent = text;
    resolveBanner.classList.remove("is-hidden");
  }

  function updateThresholdUI(threshold) {
    // Slider runs left (Balanced/Strict) -> right (Cautious), so slider value = 1 - threshold.
    const sliderVal = Math.min(0.9, Math.max(0.1, +(1.0 - threshold).toFixed(2)));
    slider.value = sliderVal.toFixed(2);
    thresholdReadout.textContent = formatThresholdLabel(threshold);
    for (const btn of presetBtns) {
      const target = parseFloat(btn.getAttribute("data-sens-threshold") || "0");
      btn.setAttribute("aria-pressed", String(Math.abs(target - threshold) < 0.01));
    }
  }

  function setInputMode(mode) {
    store.setState({ inputMode: mode });
    const isDraw = mode === "draw";
    modeDrawBtn.setAttribute("aria-pressed", String(isDraw));
    modeTextBtn.setAttribute("aria-pressed", String(!isDraw));
    jsmeContainer.classList.toggle("is-hidden", !isDraw);
    if (!isDraw) {
      smilesInput.focus();
    }
  }

  function setSmiles(smiles, { pushToJsme = true, triggerAnalyze = true, name = "" } = {}) {
    smilesInput.value = smiles;
    if (name) {
      nameInput.value = name;
    }
    analyzeBtn.disabled = !smiles.trim();
    store.setState({ smiles, activeName: name });
    if (pushToJsme && jsmeApplet) {
      try {
        suppressJsmeEvent = true;
        if (smiles.trim()) {
          jsmeApplet.readGenericMolecularInput(smiles.trim());
        } else {
          jsmeApplet.reset();
        }
      } catch {
        // Ignore if JSME cannot parse.
      } finally {
        setTimeout(() => {
          suppressJsmeEvent = false;
        }, 80);
      }
    }
    if (triggerAnalyze && smiles.trim()) {
      onAnalyze(smiles.trim(), name);
    }
  }

  // Wire JSME loader with local-first, CDN fallback, graceful offline note.
  window.jsmeOnLoad = function jsmeOnLoad() {
    try {
      if (!window.JSApplet || !jsmeHost) return;
      jsmeHost.id = "jsme-host";
      jsmeApplet = new window.JSApplet.JSME("jsme-host", "100%", "230px", {
        options: "query,hydrogens,nozoom",
      });
      jsmeApplet.setCallBack("AfterStructureModified", () => {
        if (suppressJsmeEvent) return;
        const drawn = (jsmeApplet.smiles() || "").trim();
        smilesInput.value = drawn;
        analyzeBtn.disabled = !drawn;
        setResolveBanner("", false);
        store.setState({ smiles: drawn, activeName: "" });
        if (drawn) {
          debouncedAnalyze(drawn);
        }
      });
      if (store.getState().smiles) {
        setSmiles(store.getState().smiles, { pushToJsme: true, triggerAnalyze: false });
      }
    } catch {
      jsmeHost.classList.add("is-hidden");
      jsmeFallback.classList.remove("is-hidden");
    }
  };

  loadScript(LOCAL_JSME_URL)
    .catch(() => loadScript(CDN_JSME_URL))
    .catch(() => {
      jsmeHost.classList.add("is-hidden");
      jsmeFallback.classList.remove("is-hidden");
    });

  // Event listeners
  modeDrawBtn.addEventListener("click", () => setInputMode("draw"));
  modeTextBtn.addEventListener("click", () => setInputMode("text"));

  smilesInput.addEventListener("input", () => {
    const val = smilesInput.value;
    analyzeBtn.disabled = !val.trim();
    setResolveBanner("", false);
    store.setState({ smiles: val, activeName: "" });
    debouncedSyncFromText(val);
  });

  copyBtn.addEventListener("click", async () => {
    const val = smilesInput.value.trim();
    if (!val) return;
    try {
      await navigator.clipboard.writeText(val);
      showToast("SMILES copied");
    } catch {
      showToast("Copy unavailable");
    }
  });

  async function handleLookup() {
    const query = nameInput.value.trim();
    if (!query) return;
    setResolveBanner("", false);
    lookupBtn.disabled = true;
    const origText = lookupBtn.textContent;
    lookupBtn.textContent = "";
    const sp = document.createElement("span");
    sp.className = "spinner";
    lookupBtn.appendChild(sp);
    lookupBtn.append(" Looking up");

    try {
      const { selectedModel, selectedProvider } = store.getState();
      const res = await resolveStructure(query, selectedModel, selectedProvider);
      if (res.source === "pubchem") {
        showToast("Found on PubChem");
      } else if (res.source === "smiles") {
        showToast("Parsed as SMILES");
      } else if (res.source === "llm") {
        setResolveBanner(
          "Suggested by local AI, not verified; please check the drawing.",
          true
        );
      }
      setSmiles(res.smiles, { pushToJsme: true, triggerAnalyze: true, name: query });
    } catch (err) {
      store.setState({
        predictionError: err instanceof Error ? err.message : "Could not resolve chemical name.",
      });
    } finally {
      lookupBtn.disabled = false;
      lookupBtn.textContent = origText;
    }
  }

  lookupBtn.addEventListener("click", handleLookup);
  nameInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      handleLookup();
    }
  });

  slider.addEventListener("input", () => {
    const sens = parseFloat(slider.value);
    const threshold = +(1.0 - sens).toFixed(2);
    store.setState({ threshold });
    updateThresholdUI(threshold);
    const curSmiles = smilesInput.value.trim();
    if (curSmiles) {
      debouncedAnalyze(curSmiles);
    }
  });

  for (const btn of presetBtns) {
    btn.addEventListener("click", () => {
      const threshold = parseFloat(btn.getAttribute("data-sens-threshold") || "0.50");
      store.setState({ threshold });
      updateThresholdUI(threshold);
      const curSmiles = smilesInput.value.trim();
      if (curSmiles) {
        onAnalyze(curSmiles, store.getState().activeName);
      }
    });
  }

  analyzeBtn.addEventListener("click", () => {
    const val = smilesInput.value.trim();
    if (val) onAnalyze(val, store.getState().activeName);
  });

  clearBtn.addEventListener("click", () => {
    nameInput.value = "";
    setResolveBanner("", false);
    setSmiles("", { pushToJsme: true, triggerAnalyze: false });
    onClear();
  });

  updateThresholdUI(store.getState().threshold);

  return {
    setSmiles,
    updateThresholdUI,
    setInputMode,
  };
}
