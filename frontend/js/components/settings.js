/** macOS-style Settings modal sheet with Ollama, Groq, and OpenRouter support. */

import { fetchStatus } from "../api.js";
import { clearNode, el, qs } from "../utils/dom.js";

/**
 * Apply theme choice ('system' | 'light' | 'dark') onto <html>.
 * @param {string} theme
 */
export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {
    root.setAttribute("data-theme", theme);
  } else {
    root.removeAttribute("data-theme");
  }
}

function getEffectiveProvider(status, selectedProvider) {
  if (selectedProvider && selectedProvider !== "auto") {
    return selectedProvider;
  }
  return status.active_provider || "ollama";
}

/**
 * Initialize the Settings modal sheet and toolbar theme toggle.
 */
export function initSettings({ store, onThresholdDefaultChange, onStatusRefresh, onProviderChange }) {
  const backdrop = qs("#settings-backdrop");
  const openBtn = qs("#settings-btn");
  const closeX = qs("#settings-close-x");
  const doneBtn = qs("#settings-done-btn");
  const providerSelect = qs("#settings-provider-select");
  const modelSelect = qs("#settings-model-select");
  const testConnBtn = qs("#test-conn-btn");
  const testConnResult = qs("#test-conn-result");
  const defaultSens = qs("#settings-default-sens");
  const themeButtons = document.querySelectorAll("[data-theme-choice]");
  const themeToggleBtn = qs("#theme-toggle-btn");

  function syncThemeButtons(theme) {
    for (const btn of themeButtons) {
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-theme-choice") === theme));
    }
  }

  function populateProvidersAndModels() {
    const { status, selectedProvider, selectedModel } = store.getState();
    const providers = status.providers || {};

    if (providerSelect) {
      providerSelect.value = selectedProvider || "auto";
      for (const opt of providerSelect.options) {
        if (opt.value === "auto") continue;
        const info = providers[opt.value];
        if (info) {
          const tag = info.available ? "ready" : "not configured";
          opt.textContent = `${info.label} (${tag})`;
        }
      }
    }

    const eff = getEffectiveProvider(status, selectedProvider);
    const info = providers[eff];
    const list = info?.models?.length
      ? info.models
      : status.models_available?.length
        ? status.models_available
        : [info?.default_model || selectedModel || "qwen3:8b"];

    const currentValid = list.includes(selectedModel)
      ? selectedModel
      : info?.default_model && list.includes(info.default_model)
        ? info.default_model
        : list[0];

    if (currentValid && currentValid !== selectedModel) {
      store.setState({ selectedModel: currentValid });
    }

    clearNode(modelSelect);
    for (const m of list) {
      const opt = el("option", { text: m, attrs: { value: m } });
      if (m === currentValid) opt.selected = true;
      modelSelect.appendChild(opt);
    }
  }

  function open() {
    populateProvidersAndModels();
    syncThemeButtons(store.getState().theme);
    defaultSens.value = store.getState().defaultThreshold.toFixed(2);
    testConnResult.textContent = "";
    backdrop.hidden = false;
    doneBtn.focus();
  }

  function close() {
    backdrop.hidden = true;
    openBtn.focus();
  }

  openBtn.addEventListener("click", open);
  closeX.addEventListener("click", close);
  doneBtn.addEventListener("click", close);
  backdrop.addEventListener("click", (ev) => {
    if (ev.target === backdrop) close();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !backdrop.hidden) {
      close();
    }
  });

  if (providerSelect) {
    providerSelect.addEventListener("change", () => {
      const nextProv = providerSelect.value;
      const { status } = store.getState();
      const eff = getEffectiveProvider(status, nextProv);
      const nextDefault = status.providers?.[eff]?.default_model || store.getState().selectedModel;
      store.setState({ selectedProvider: nextProv, selectedModel: nextDefault });
      populateProvidersAndModels();
      if (onProviderChange) onProviderChange();
    });
  }

  modelSelect.addEventListener("change", () => {
    store.setState({ selectedModel: modelSelect.value });
    if (onProviderChange) onProviderChange();
  });

  for (const btn of themeButtons) {
    btn.addEventListener("click", () => {
      const choice = btn.getAttribute("data-theme-choice") || "system";
      store.setTheme(choice);
      applyTheme(choice);
      syncThemeButtons(choice);
    });
  }

  themeToggleBtn.addEventListener("click", () => {
    const cur = store.getState().theme;
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const effectiveDark = cur === "dark" || (cur === "system" && prefersDark);
    const next = effectiveDark ? "light" : "dark";
    store.setTheme(next);
    applyTheme(next);
    syncThemeButtons(next);
  });

  defaultSens.addEventListener("change", () => {
    const val = parseFloat(defaultSens.value);
    store.setDefaultThreshold(val);
    onThresholdDefaultChange(val);
  });

  testConnBtn.addEventListener("click", async () => {
    testConnResult.textContent = "Testing...";
    try {
      const status = await fetchStatus();
      onStatusRefresh(status);
      populateProvidersAndModels();
      const prov = getEffectiveProvider(status, store.getState().selectedProvider);
      const pInfo = status.providers?.[prov];
      if (pInfo?.available) {
        testConnResult.textContent = `Connected to ${pInfo.label} (${pInfo.models.length} model(s) available)`;
      } else {
        testConnResult.textContent =
          "Selected provider is unavailable. Start Ollama locally or set GROQ_API_KEY / OPENROUTER_API_KEY.";
      }
    } catch (err) {
      testConnResult.textContent = err instanceof Error ? err.message : "Connection failed.";
    }
  });

  applyTheme(store.getState().theme);

  return { populateModels: populateProvidersAndModels };
}
