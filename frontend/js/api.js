/** Centralized HTTP and SSE client; the only frontend module that knows backend URLs. */

async function parseJsonOrThrow(resp) {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status}).`);
  }
  return data;
}

/**
 * Fetch backend status (Ollama availability, models, trained ML state).
 */
export async function fetchStatus() {
  const resp = await fetch("/api/status");
  return parseJsonOrThrow(resp);
}

/**
 * Resolve a SMILES or chemical name via RDKit -> PubChem -> Ollama fallback.
 * @param {string} query
 * @param {string} [model]
 */
export async function resolveStructure(query, model, provider) {
  const resp = await fetch("/api/resolve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, model, provider }),
  });
  return parseJsonOrThrow(resp);
}

/**
 * Look up a common chemical name for a SMILES string.
 * @param {string} smiles
 */
export async function lookupNameBySmiles(smiles) {
  const resp = await fetch("/api/name", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ smiles }),
  });
  return parseJsonOrThrow(resp);
}

/**
 * Run mutagenicity prediction for a SMILES string.
 * @param {string} smiles
 * @param {number} threshold
 */
export async function predictMutagenicity(smiles, threshold) {
  const resp = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ smiles, threshold }),
  });
  return parseJsonOrThrow(resp);
}

/**
 * Stream an SSE text endpoint (/api/explain or /api/chat).
 * @param {string} url
 * @param {object} body
 * @param {object} handlers
 * @param {(chunk: string) => void} handlers.onChunk
 * @param {() => void} handlers.onDone
 * @param {(err: Error) => void} handlers.onError
 * @param {AbortSignal} [signal]
 */
async function streamSse(url, body, { onChunk, onDone, onError }, signal) {
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.error || `Streaming request failed (${resp.status}).`);
    }
    if (!resp.body) {
      throw new Error("Empty stream response.");
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const block of parts) {
        for (const line of block.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw) continue;
          const ev = JSON.parse(raw);
          if (ev.error) throw new Error(ev.error);
          if (ev.chunk) onChunk(ev.chunk);
          if (ev.done) {
            onDone();
            return;
          }
        }
      }
    }
    onDone();
  } catch (err) {
    if (err && err.name === "AbortError") {
      onDone();
      return;
    }
    onError(err instanceof Error ? err : new Error(String(err)));
  }
}

/**
 * Stream AI explanation for a prediction payload.
 */
export function streamExplanation(prediction, model, handlers, signal, provider) {
  return streamSse("/api/explain", { prediction, model, provider }, handlers, signal);
}

/**
 * Stream follow-up chat response anchored on prediction JSON.
 */
export function streamChat(prediction, messages, model, handlers, signal, provider) {
  return streamSse("/api/chat", { prediction, messages, model, provider }, handlers, signal);
}

/**
 * Download standalone HTML report from backend.
 * @param {object} prediction
 * @param {string} explanation
 * @returns {Promise<Blob>}
 */
export async function downloadReport(prediction, explanation) {
  const resp = await fetch("/api/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prediction, explanation }),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.error || "Could not generate report.");
  }
  return resp.blob();
}
