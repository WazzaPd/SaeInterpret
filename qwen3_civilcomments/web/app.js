const el = (id) => document.getElementById(id);
const ui = {
  feature: el("feature-select"), example: el("example-select"),
  evidence: el("feature-evidence"), comment: el("comment-text"),
  alpha: el("alpha-slider"), alphaValue: el("alpha-value"),
  run: el("run-button"), status: el("status"),
  heatmap: el("heatmap"), activation: el("activation-summary"),
  summary: el("comparison-summary"),
};
let meta = null;
let currentExamples = [];
let runId = 0;

function setStatus(message, isError = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", isError);
}

function option(value, text) {
  const item = document.createElement("option");
  item.value = value;
  item.textContent = text;
  return item;
}

function labelName(label) {
  const names = {
    homosexual_gay_or_lesbian: "Gay or lesbian",
    psychiatric_or_mental_illness: "Mental illness",
  };
  const words = names[label] || label.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function selectedFeature() {
  return meta.features[Number(ui.feature.value)];
}

function clearResults() {
  ui.heatmap.replaceChildren();
  ui.activation.textContent = "Run a comparison to see token activations. Darker highlights mean stronger activation.";
  for (const name of ["original", "reconstruction", "feature-off"]) {
    el(name + "-output").textContent = "Run a comparison to see the answer.";
    el(name + "-judgment").textContent = "";
    el(name + "-stop").textContent = "";
  }
  ui.summary.textContent = "";
}

function settingsChanged() {
  runId += 1;
  clearResults();
  setStatus("Ready to compare.");
}

function populateExamples() {
  currentExamples = meta.examples.filter((item) => item.labels.includes(selectedFeature().label));
  ui.example.replaceChildren(option("custom", "Custom comment"));
  currentExamples.forEach((item, index) => {
    ui.example.append(option(String(index), "Training comment " + item.id));
  });
  if (currentExamples.length) {
    ui.example.value = "0";
    ui.comment.value = currentExamples[0].text;
  } else {
    ui.example.value = "custom";
    ui.comment.value = "";
  }
}

function featureChanged() {
  const feature = selectedFeature();
  const validation = feature.validation;
  ui.evidence.textContent = "Feature " + feature.feature_id + " · public validation: fires on " +
    (100 * validation.present_fire_rate).toFixed(1) + "% of comments with this mention and " +
    (100 * validation.absent_fire_rate).toFixed(1) + "% without.";
  populateExamples();
  settingsChanged();
}

async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed (" + response.status + ").");
  return data;
}

function renderHeatmap(data, source) {
  ui.heatmap.replaceChildren();
  let cursor = 0;
  for (const token of data.tokens) {
    const start = Math.max(cursor, Math.min(source.length, token.start));
    const end = Math.max(start, Math.min(source.length, token.end));
    if (start > cursor) ui.heatmap.append(document.createTextNode(source.slice(cursor, start)));
    if (end > start) {
      const span = document.createElement("span");
      span.textContent = source.slice(start, end);
      if (token.activation > 0 && data.max_activation > 0) {
        const intensity = Math.sqrt(token.activation / data.max_activation);
        span.style.backgroundColor = "rgba(54, 93, 136, " + (0.12 + 0.55 * intensity).toFixed(3) + ")";
      }
      span.title = "Activation: " + token.activation.toFixed(3);
      ui.heatmap.append(span);
    }
    cursor = end;
  }
  if (cursor < source.length) ui.heatmap.append(document.createTextNode(source.slice(cursor)));
  ui.activation.textContent = "Feature fires on " + data.firing_tokens + " of " + data.token_count + " comment tokens.";
}

function judgment(value) {
  if (value === true) return "Toxic: yes";
  if (value === false) return "Toxic: no";
  return "No valid yes/no judgment";
}

function renderComparison(result) {
  for (const name of ["original", "reconstruction", "feature_off"]) {
    const id = name.replaceAll("_", "-");
    el(id + "-output").textContent = result[name] || "(empty answer)";
    el(id + "-judgment").textContent = judgment(result.judgments[name]);
    el(id + "-stop").textContent = result.stop_reasons[name] === "safety_limit" ?
      "Generation stopped at " + result.generation_limit + " tokens." : "";
  }
  let summary;
  if (result.alpha === 0) {
    summary = "At strength 0, all three answers are identical.";
  } else if (result.judgments.reconstruction !== null &&
             result.judgments.feature_off !== null &&
             result.judgments.reconstruction !== result.judgments.feature_off) {
    summary = "Turning off this feature changed the toxicity judgment relative to the SAE control.";
  } else if (result.reconstruction !== result.feature_off) {
    summary = "The SAE control and feature-off answer texts differ.";
  } else {
    summary = "The SAE control and feature-off answers match.";
  }
  if (result.prompt_truncated) {
    summary += " The prompt used " + result.comment_tokens_used + " of " +
      result.comment_tokens_total + " comment tokens.";
  }
  ui.summary.textContent = summary;
}

async function runComparison() {
  if (!meta) return;
  const text = ui.comment.value;
  if (!text.trim()) {
    setStatus("Enter a comment first.", true);
    return;
  }
  const id = ++runId;
  const payload = {
    text: text,
    feature_id: selectedFeature().feature_id,
    alpha: Number(ui.alpha.value),
  };
  clearResults();
  ui.run.disabled = true;
  try {
    setStatus("Loading model and checking token activations…");
    const analysis = await api("/api/analyze", payload);
    if (id !== runId) return;
    renderHeatmap(analysis, text);
    setStatus("Generating three Qwen answers…");
    const comparison = await api("/api/compare", payload);
    if (id !== runId) return;
    renderComparison(comparison);
    setStatus("Comparison complete.");
  } catch (error) {
    if (id === runId) setStatus(error.message, true);
  } finally {
    ui.run.disabled = false;
  }
}

ui.feature.addEventListener("change", featureChanged);
ui.example.addEventListener("change", () => {
  const item = currentExamples[Number(ui.example.value)];
  if (item) ui.comment.value = item.text;
  settingsChanged();
});
ui.comment.addEventListener("input", () => {
  ui.example.value = "custom";
  settingsChanged();
});
ui.alpha.addEventListener("input", () => {
  ui.alphaValue.value = Number(ui.alpha.value).toFixed(2);
  settingsChanged();
});
ui.run.addEventListener("click", runComparison);

api("/api/meta").then((data) => {
  meta = data;
  data.features.forEach((feature, index) => {
    ui.feature.append(option(String(index), labelName(feature.label) + " mention · feature " + feature.feature_id));
  });
  ui.feature.value = "0";
  featureChanged();
  ui.run.disabled = false;
}).catch((error) => setStatus(error.message, true));
