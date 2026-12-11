/** AI explanation panel with Ollama, Groq, and OpenRouter SSE streaming. */

import { streamExplanation } from "../api.js";
import { clearNode, el, qs } from "../utils/dom.js";

function appendBoldInline(container, text) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  for (const part of parts) {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      container.appendChild(strong);
    } else if (part) {
      container.appendChild(document.createTextNode(part));
    }
  }
}

export function renderStructuredMarkdown(container, text) {
  const lines = text.split("\n");
  let listEl = null;

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    const bulletMatch = line.match(/^\s*[-*]\s+(.*)$/);
    if (bulletMatch) {
      if (!listEl) {
        listEl = document.createElement("ul");
        listEl.className = "md-list";
        container.appendChild(listEl);
      }
      const li = document.createElement("li");
      appendBoldInline(li, bulletMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    listEl = null;
    if (!line.trim()) {
      continue;
    }
    const p = document.createElement("p");
    p.className = "md-para";
    appendBoldInline(p, line);
    container.appendChild(p);
  }
}

function getProviderLabel(status, selectedProvider) {
  const eff =
    selectedProvider && selectedProvider !== "auto"
      ? selectedProvider
      : status.active_provider || "ollama";
  if (eff === "groq") return "via Groq";
  if (eff === "openrouter") return "via OpenRouter";
  return "locally by Ollama";
}

function isProviderReady(status, selectedProvider) {
  if (selectedProvider && selectedProvider !== "auto") {
    return Boolean(status.providers?.[selectedProvider]?.available);
  }
  return Boolean(status.ai_ready || status.ollama_up);
}

/**
 * Controller for the AI explanation panel.
 */
export function createExplanationController(store) {
  const slot = qs("#explanation-slot");
  const caption = qs("#explain-caption");
  const stopBtn = qs("#stop-explain-btn");
  const regenBtn = qs("#regen-explain-btn");

  let activeAbort = null;

  function render() {
    const { status, selectedProvider, selectedModel, prediction, explanation, explaining } =
      store.getState();
    const ready = isProviderReady(status, selectedProvider);
    caption.textContent = `Generated ${getProviderLabel(status, selectedProvider)} (${selectedModel})`;
    clearNode(slot);

    if (!ready) {
      stopBtn.classList.add("is-hidden");
      regenBtn.classList.add("is-hidden");
      const empty = el("div", { className: "ollama-empty" });
      empty.appendChild(el("strong", { text: "Start Ollama or configure Groq / OpenRouter to enable AI explanations" }));
      const ol = el("ol");
      ol.appendChild(el("li", { text: "On your Mac: run ollama serve and ollama pull qwen3:8b" }));
      ol.appendChild(el("li", { text: "For cloud hosting: set GROQ_API_KEY or OPENROUTER_API_KEY in .env" }));
      ol.appendChild(el("li", { text: "Reload this page or switch provider in Settings" }));
      empty.appendChild(ol);
      slot.appendChild(empty);
      return;
    }

    stopBtn.classList.toggle("is-hidden", !explaining);
    regenBtn.classList.toggle("is-hidden", explaining || !prediction);

    if (!prediction) {
      slot.appendChild(
        el("p", {
          className: "helper-text",
          text: "Analyze a molecule above to generate a plain-language explanation.",
        })
      );
      return;
    }

    const box = el("div", { className: "explanation-box" });
    const body = el("div", { className: "explanation-text" });
    if (explanation) {
      renderStructuredMarkdown(body, explanation);
    } else if (!explaining) {
      body.textContent = "Ready to explain.";
    }
    if (explaining) {
      body.appendChild(el("span", { className: "caret", attrs: { "aria-hidden": "true" } }));
    }
    box.appendChild(body);
    slot.appendChild(box);
  }

  function stop() {
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    store.setState({ explaining: false });
    render();
  }

  function start(prediction) {
    stop();
    const { status, selectedProvider, selectedModel } = store.getState();
    if (!isProviderReady(status, selectedProvider) || !prediction) {
      render();
      return;
    }

    activeAbort = new AbortController();
    store.setState({ explanation: "", explaining: true });
    render();

    streamExplanation(
      prediction,
      selectedModel,
      {
        onChunk(chunk) {
          const cur = store.getState().explanation;
          store.setState({ explanation: cur + chunk });
          render();
        },
        onDone() {
          activeAbort = null;
          store.setState({ explaining: false });
          render();
        },
        onError(err) {
          activeAbort = null;
          store.setState({
            explaining: false,
            explanation: `Could not stream explanation: ${err.message}`,
          });
          render();
        },
      },
      activeAbort.signal,
      selectedProvider
    );
  }

  stopBtn.addEventListener("click", stop);
  regenBtn.addEventListener("click", () => {
    const pred = store.getState().prediction;
    if (pred) start(pred);
  });

  return { render, start, stop };
}
