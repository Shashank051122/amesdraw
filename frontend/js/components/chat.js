/** iMessage-style follow-up chat panel anchored on current prediction JSON. */

import { streamChat } from "../api.js";
import { clearNode, el, qs } from "../utils/dom.js";
import { renderStructuredMarkdown } from "./explanation.js";

const SUGGESTED_CHIPS = [
  "Why is this risky?",
  "Which strains matter most?",
  "What should a chemist do next?",
];

function appendFormattedText(container, text) {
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

/**
 * Controller for follow-up chat under the AI explanation.
 */
export function createChatController(store) {
  const slot = qs("#chat-slot");
  let activeAbort = null;

  function render() {
    const { status, selectedProvider, prediction, chatMessages, chatting } = store.getState();
    clearNode(slot);

    const ready =
      selectedProvider && selectedProvider !== "auto"
        ? Boolean(status.providers?.[selectedProvider]?.available)
        : Boolean(status.ai_ready || status.ollama_up);

    if (!ready || !prediction) {
      return;
    }

    const panel = el("div", { className: "chat-panel" });
    const header = el("div", { className: "chat-panel-header" });
    header.appendChild(el("span", { className: "chat-panel-title", text: "Follow-up Questions" }));

    const chips = el("div", { className: "chips-row" });
    for (const promptText of SUGGESTED_CHIPS) {
      const chip = el("button", {
        className: "chip",
        text: promptText,
        attrs: { type: "button" },
      });
      chip.disabled = chatting;
      chip.addEventListener("click", () => sendMessage(promptText));
      chips.appendChild(chip);
    }
    header.appendChild(chips);
    panel.appendChild(header);

    if (chatMessages.length > 0) {
      const thread = el("div", { className: "chat-thread", attrs: { "aria-live": "polite" } });
      for (const msg of chatMessages) {
        const bubble = el("div", {
          className: `chat-bubble ${msg.role === "user" ? "is-user" : "is-assistant"}`,
        });
        renderStructuredMarkdown(bubble, msg.content);
        thread.appendChild(bubble);
      }
      panel.appendChild(thread);
      thread.scrollTop = thread.scrollHeight;
    }

    const form = el("form", { className: "chat-composer" });
    const input = el("input", {
      className: "text-input",
      attrs: {
        type: "text",
        placeholder: "Ask a follow-up question about this molecule...",
        "aria-label": "Ask a follow-up question",
      },
    });
    const sendBtn = el("button", {
      className: "btn btn-primary",
      text: chatting ? "Sending..." : "Send",
      attrs: { type: "submit" },
    });
    input.disabled = chatting;
    sendBtn.disabled = chatting;

    form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const text = input.value.trim();
      if (text) {
        input.value = "";
        sendMessage(text);
      }
    });

    form.append(input, sendBtn);
    panel.appendChild(form);
    slot.appendChild(panel);
  }

  function stop() {
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    store.setState({ chatting: false });
    render();
  }

  function sendMessage(text) {
    const { prediction, chatMessages, selectedProvider, selectedModel, chatting } = store.getState();
    if (!prediction || chatting) return;

    const nextHistory = [
      ...chatMessages,
      { role: "user", content: text },
      { role: "assistant", content: "" },
    ];
    activeAbort = new AbortController();
    store.setState({ chatMessages: nextHistory, chatting: true });
    render();

    const payloadMessages = nextHistory.slice(0, -1).slice(-10);

    streamChat(
      prediction,
      payloadMessages,
      selectedModel,
      {
        onChunk(chunk) {
          const msgs = [...store.getState().chatMessages];
          const last = msgs[msgs.length - 1];
          if (last && last.role === "assistant") {
            msgs[msgs.length - 1] = { ...last, content: last.content + chunk };
            store.setState({ chatMessages: msgs });
            render();
          }
        },
        onDone() {
          activeAbort = null;
          store.setState({ chatting: false });
          render();
        },
        onError(err) {
          activeAbort = null;
          const msgs = [...store.getState().chatMessages];
          const last = msgs[msgs.length - 1];
          if (last && last.role === "assistant") {
            msgs[msgs.length - 1] = { ...last, content: `Error: ${err.message}` };
          }
          store.setState({ chatMessages: msgs, chatting: false });
          render();
        },
      },
      activeAbort.signal,
      selectedProvider
    );
  }

  return { render, stop };
}
