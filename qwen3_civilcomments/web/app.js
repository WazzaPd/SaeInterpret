const el = (id) => document.getElementById(id);
const ui = {
  feature: el("feature-select"), example: el("example-select"),
  featureCount: el("feature-count"), customRow: el("custom-feature-row"),
  customId: el("custom-feature-id"), includeAll: el("include-all-off"),
  allCard: el("all-features-off-card"),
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
  if (ui.feature.value === "custom") return null;
  return meta.features[Number(ui.feature.value)];
}

function selectedFeatureId() {
  if (ui.feature.value !== "custom") return selectedFeature().feature_id;
  const value = Number(ui.customId.value);
  if (ui.customId.value.trim() === "" || !Number.isInteger(value) ||
      value < 0 || value >= meta.d_sae) {
    throw new Error("Feature ID must be an integer from 0 to " + (meta.d_sae - 1) + ".");
  }
  return value;
}

function clearResults() {
  ui.heatmap.replaceChildren();
  ui.activation.textContent = "Run a comparison to see token activations. Darker highlights mean stronger activation.";
  ui.allCard.hidden = !ui.includeAll.checked;
  for (const name of ["original", "reconstruction", "feature-off", "all-features-off"]) {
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
  const feature = selectedFeature();
  currentExamples = feature ? meta.examples.filter((item) => item.labels.includes(feature.label)) : meta.examples;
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
  ui.customRow.hidden = feature !== null;
  if (!feature) {
    ui.evidence.textContent = "Any feature ID can be inspected. Features without a validated mapping have no established label here.";
  } else if (feature.validation) {
    const validation = feature.validation;
    ui.evidence.textContent = "Feature " + feature.feature_id + " · " +
      (feature.validated ? "passed public validation" : "did not pass public validation") +
      ": fires on " + (100 * validation.present_fire_rate).toFixed(1) +
      "% of comments with this mention and " +
      (100 * validation.absent_fire_rate).toFixed(1) + "% without.";
  } else {
    ui.evidence.textContent = "Feature " + feature.feature_id + " · discovery candidate; no public validation result.";
  }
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
  const names = ["original", "reconstruction", "feature_off"];
  if (result.all_features_off !== undefined) names.push("all_features_off");
  for (const name of names) {
    const id = name.replaceAll("_", "-");
    el(id + "-output").textContent = result[name] || "(empty answer)";
    el(id + "-judgment").textContent = judgment(result.judgments[name]);
    el(id + "-stop").textContent = result.stop_reasons[name] === "safety_limit" ?
      "Generation stopped at " + result.generation_limit + " tokens." : "";
  }
  let summary;
  if (result.alpha === 0) {
    summary = "At strength 0, all requested answers are identical.";
  } else {
    const effect = (name, label) => {
      if (result.judgments.reconstruction !== null && result.judgments[name] !== null &&
          result.judgments.reconstruction !== result.judgments[name]) {
        return label + " changed the toxicity judgment relative to the SAE control.";
      }
      if (result.reconstruction !== result[name]) {
        return label + " changed the answer text relative to the SAE control.";
      }
      return label + " matched the SAE control.";
    };
    summary = effect("feature_off", "Selected feature off");
    if (result.all_features_off !== undefined) {
      summary += " " + effect("all_features_off", "All features off");
    }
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
  let featureId;
  try {
    featureId = selectedFeatureId();
  } catch (error) {
    setStatus(error.message, true);
    return;
  }
  const payload = {
    text: text,
    feature_id: featureId,
    alpha: Number(ui.alpha.value),
    include_all_features_off: ui.includeAll.checked,
  };
  clearResults();
  ui.run.disabled = true;
  try {
    setStatus("Loading model and checking token activations…");
    const analysis = await api("/api/analyze", payload);
    if (id !== runId) return;
    renderHeatmap(analysis, text);
    setStatus("Generating " + (payload.include_all_features_off ? "four" : "three") + " Qwen answers…");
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
ui.customId.addEventListener("input", settingsChanged);
ui.includeAll.addEventListener("change", settingsChanged);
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
  const validated = data.features.filter((feature) => feature.validated).length;
  ui.featureCount.textContent = "This SAE has " + data.d_sae.toLocaleString() +
    " features. The menu lists " + data.features.length + " mapped label-feature pairs (" +
    validated + " passed public validation); choose Other feature ID to inspect any feature.";
  data.features.forEach((feature, index) => {
    ui.feature.append(option(String(index), labelName(feature.label) + " mention · #" +
      feature.feature_id + (feature.validated ? " · validated" : " · discovery only")));
  });
  ui.feature.append(option("custom", "Other feature ID…"));
  ui.customId.max = String(data.d_sae - 1);
  ui.feature.value = "0";
  featureChanged();
  ui.run.disabled = false;
}).catch((error) => setStatus(error.message, true));
