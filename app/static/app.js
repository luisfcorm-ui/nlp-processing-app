const form = document.querySelector("#analysis-form");
const textInput = document.querySelector("#text");
const labelsInput = document.querySelector("#labels");
const sentenceInput = document.querySelector("#summary-sentences");
const submitButton = document.querySelector("#submit");
const results = document.querySelector("#results");
const errorBox = document.querySelector("#error");
const charCount = document.querySelector("#char-count");

const percentage = (value) => `${Math.round(value * 100)}%`;

function setText(selector, value) {
  document.querySelector(selector).textContent = value;
}

function renderBars(containerSelector, scores) {
  const container = document.querySelector(containerSelector);
  container.replaceChildren();
  Object.entries(scores).forEach(([label, score]) => {
    const row = document.createElement("div");
    row.className = "bar-row";

    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = percentage(score);
    const value = document.createElement("span");
    value.textContent = percentage(score);

    track.append(fill);
    row.append(name, track, value);
    container.append(row);
  });
}

function renderChips(containerSelector, items, valueKey, noteKey, emptyMessage) {
  const container = document.querySelector(containerSelector);
  container.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("span");
    empty.className = "empty";
    empty.textContent = emptyMessage;
    container.append(empty);
    return;
  }
  items.forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    const value = document.createElement("span");
    value.textContent = item[valueKey];
    const note = document.createElement("small");
    note.textContent = item[noteKey];
    chip.append(value, note);
    container.append(chip);
  });
}

function render(data) {
  setText("#sentiment-label", data.sentiment.label);
  setText("#sentiment-confidence", percentage(data.sentiment.confidence));
  setText("#sentiment-model", data.sentiment.model);
  renderBars("#sentiment-bars", data.sentiment.scores);

  setText("#classification-label", data.classification.label);
  setText("#classification-confidence", percentage(data.classification.confidence));
  setText("#classification-model", data.classification.model);
  renderBars("#classification-bars", data.classification.scores);

  setText("#summary", data.summary.text);
  setText("#entity-count", `${data.entities.length} detectadas`);
  renderChips("#entities", data.entities, "text", "label_name", "No se detectaron entidades.");
  renderChips("#keywords", data.keywords, "text", "score", "No hay suficientes términos relevantes.");

  const m = data.metrics;
  setText("#metrics", `${m.words} palabras · ${m.sentences} frases · ${m.chunks_analyzed} fragmentos`);
  setText("#processing-time", `${data.metadata.processing_ms} ms · ${data.analysis_id.slice(0, 8)}`);
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function errorMessage(body, status) {
  if (typeof body?.detail === "string") return body.detail;
  if (Array.isArray(body?.detail)) return body.detail.map((item) => item.msg).join(". ");
  return `No fue posible completar el análisis (${status}).`;
}

textInput.addEventListener("input", () => {
  const used = textInput.value.length.toLocaleString("es-MX");
  const limit = textInput.maxLength.toLocaleString("es-MX");
  charCount.textContent = `${used} / ${limit}`;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  results.hidden = true;
  submitButton.disabled = true;
  submitButton.classList.add("loading");

  const labels = labelsInput.value.split(",").map((item) => item.trim()).filter(Boolean);
  try {
    const response = await fetch("/api/v1/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: textInput.value,
        labels,
        summary_sentences: Number(sentenceInput.value),
      }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(errorMessage(body, response.status));
    render(body);
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.classList.remove("loading");
  }
});
