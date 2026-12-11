/** Observable single-source-of-truth store with safe localStorage persistence. */

const HISTORY_KEY = "amesdraw_history_v1";
const THEME_KEY = "amesdraw_theme_v1";
const THRESHOLD_KEY = "amesdraw_default_threshold_v1";

function safeStorageGet(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw !== null ? raw : fallback;
  } catch {
    return fallback;
  }
}

function safeStorageSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota or private browsing errors.
  }
}

function loadHistory() {
  try {
    const raw = safeStorageGet(HISTORY_KEY, "[]");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 10) : [];
  } catch {
    return [];
  }
}

/**
 * Create the application state store.
 */
export function createStore() {
  const savedThreshold = parseFloat(safeStorageGet(THRESHOLD_KEY, "0.50"));
  const initialThreshold = Number.isFinite(savedThreshold) ? savedThreshold : 0.5;

  let state = {
    smiles: "",
    activeName: "",
    inputMode: "draw", // "draw" | "text"
    threshold: initialThreshold,
    defaultThreshold: initialThreshold,
    theme: safeStorageGet(THEME_KEY, "system"), // "system" | "light" | "dark"
    status: {
      ollama_up: false,
      ollama_model: "qwen3:8b",
      models_available: [],
      ai_ready: false,
      llm_provider: "auto",
      active_provider: null,
      active_model: "qwen3:8b",
      providers: {},
      ml_available: false,
      ml_mode: null,
      metrics_summary: null,
    },
    selectedProvider: "auto",
    selectedModel: "qwen3:8b",
    loadingPrediction: false,
    prediction: null,
    predictionError: "",
    explanation: "",
    explaining: false,
    chatMessages: [],
    chatting: false,
    history: loadHistory(),
  };

  const listeners = new Set();

  function getState() {
    return state;
  }

  function setState(patch) {
    state = { ...state, ...patch };
    for (const fn of listeners) {
      fn(state);
    }
  }

  function subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  function addHistoryItem(item) {
    const deduped = state.history.filter((h) => h.smiles !== item.smiles);
    const updated = [item, ...deduped].slice(0, 10);
    safeStorageSet(HISTORY_KEY, JSON.stringify(updated));
    setState({ history: updated });
  }

  function clearHistory() {
    safeStorageSet(HISTORY_KEY, "[]");
    setState({ history: [] });
  }

  function setTheme(theme) {
    safeStorageSet(THEME_KEY, theme);
    setState({ theme });
  }

  function setDefaultThreshold(val) {
    safeStorageSet(THRESHOLD_KEY, String(val));
    setState({ defaultThreshold: val, threshold: val });
  }

  return {
    getState,
    setState,
    subscribe,
    addHistoryItem,
    clearHistory,
    setTheme,
    setDefaultThreshold,
  };
}
