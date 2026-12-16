const el = (id) => document.getElementById(id);
const ui = {
  search: el("comment-search"), find: el("search-button"),
  comments: el("comment-list"), previous: el("previous-page"),
  next: el("next-page"), page: el("page-label"), pager: el("comment-pager"),
  chosen: el("chosen-comment"), commentMeta: el("comment-meta"),
  commentText: el("comment-text"),
  features: el("feature-list"), featureNote: el("feature-note"),
  clear: el("clear-features"),
  alpha: el("alpha"), alphaValue: el("alpha-value"),
  compare: el("compare-button"), status: el("status"),
  selectedCard: el("selected-card"),
};
let meta = null;
let featureWidth = null;
let measured = new Map();
let chosen = new Set();
let comment = null;
let pageStarts = [0];
let nextAfter = null;
let listRequest = 0;
let featureRequest = 0;
let compareRequest = 0;
let busy = false;
let heatmapRequest = 0;

function status(message, error = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", error);
}

function labelName(value) {
  const names = {
    homosexual_gay_or_lesbian: "Gay or lesbian",
    psychiatric_or_mental_illness: "Mental illness",
  };
  const label = names[value] || value.replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function resetAnswers() {
  el("results-panel").hidden = true;
  for (const name of ["original", "selected-off"]) {
    el(name + "-output").textContent = "";
    el(name + "-judgment").textContent = "";
  }
  ui.selectedCard.hidden = chosen.size === 0;
  el("effect-result").hidden = true;
  el("full-answers").open = false;
}

function updateSettingsHint() {
  const strength = Number(ui.alpha.value);
  const multiplier = Number(el("intervention-direction").value);
  el("settings-hint").textContent = !comment ? "" : chosen.size === 0 ? "Select at least one feature." :
    strength === 0 ? "Strength 0: no intervention." :
    multiplier === 1 ? "Multiplier +1: selected features are unchanged." :
    [...chosen].every((id) => measured.has(id) && measured.get(id).peak_activation === 0) ?
    "Selected features are inactive on this comment." : "";
}

function updateSelection() {
  updateSettingsHint();
  ui.compare.disabled = busy || !comment ||
    chosen.size === 0;
  resetAnswers();
  compareRequest += 1;
}

async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({...payload, feature_width: featureWidth}),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function renderComments(rows) {
  ui.comments.replaceChildren();
  if (!rows.length) {
    ui.comments.textContent = "No comments found.";
    return;
  }
  for (const row of rows) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "comment-option";
    button.textContent = row.id + " · " + row.preview;
    button.addEventListener("click", () => chooseComment(row.seq));
    ui.comments.append(button);
  }
}

async function loadComments() {
  const requestId = ++listRequest;
  ui.comments.textContent = "Loading…";
  const params = new URLSearchParams({
    q: ui.search.value.trim(),
    after: String(pageStarts[pageStarts.length - 1]),
  });
  try {
    const result = await api("/api/comments?" + params.toString());
    if (requestId !== listRequest) return;
    nextAfter = result.next_after;
    renderComments(result.comments);
    ui.previous.disabled = pageStarts.length === 1;
    ui.next.disabled = nextAfter === null;
    ui.page.textContent = "Page " + pageStarts.length;
    ui.pager.hidden = pageStarts.length === 1 && nextAfter === null;
  } catch (error) {
    if (requestId === listRequest) status(error.message, true);
  }
}

function resetBrowse() {
  pageStarts = [0];
  nextAfter = null;
  comment = null;
  ui.commentText.textContent = "";
  chosen.clear();
  measured.clear();
  ui.chosen.hidden = true;
  el("comment-placeholder").hidden = false;
  featureRequest += 1;
  updateSelection();
  renderFeatures();
  status("Choose a comment.");
  loadComments();
}

function rankedRemovalFeatures() {
  const grouped = new Map();
  for (const annotation of meta.annotations) {
    for (const candidate of annotation.candidates) {
      const id = candidate.feature_id;
      if (id >= featureWidth) continue;
      if (!grouped.has(id)) grouped.set(id, {feature_id: id, labels: [], evidence: []});
      const item = grouped.get(id);
      item.labels.push(labelName(annotation.label));
      item.evidence.push(labelName(annotation.label) + ": " +
        (candidate.validated === true ? "association repeated" : candidate.validated === false ? "not repeated" : "train only"));
    }
  }
  return [...grouped.values()].sort((a, b) => {
    const left = measured.get(a.feature_id)?.score_delta;
    const right = measured.get(b.feature_id)?.score_delta;
    const magnitude = (value) => typeof value === "number" ? Math.abs(value) : -1;
    return magnitude(right) - magnitude(left) || a.feature_id - b.feature_id;
  });
}

function renderFeatures() {
  ui.features.replaceChildren();
  if (!comment) {
    ui.features.textContent = "Choose a comment.";
    return;
  }
  for (const feature of rankedRemovalFeatures()) {
    const id = feature.feature_id;
    const info = measured.get(id);
    const row = document.createElement("label");
    row.className = "feature-option" + (info?.suggested ? " suggested" : "");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = chosen.has(id);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) chosen.add(id);
      else chosen.delete(id);
      updateSelection();
      renderFeatures();
      loadHeatmap();
    });
    row.append(checkbox, document.createTextNode(feature.labels.join(" / ")));
    const hint = document.createElement("small");
    const score = info?.score_delta;
    hint.textContent = typeof score === "number" ?
      "Δ logit " + (score > 0 ? "+" : "") + score.toFixed(3) :
      info ? "inactive" : "measuring…";
    row.append(hint);
    row.title = "Feature " + id + " · " + feature.evidence.join("; ");
    ui.features.append(row);
  }
}

async function loadFeatures() {
  if (!comment) return;
  const requestId = ++featureRequest;
  measured.clear();
  renderFeatures();
  status("Checking selected comment…");
  try {
    const result = await api("/api/features", {
      seq: comment.seq, alpha: Number(ui.alpha.value),
      direction: Number(el("intervention-direction").value),
    });
    if (requestId !== featureRequest) return;
    measured = new Map(result.features.map((item) => [item.feature_id, item]));
    updateSettingsHint();
    renderFeatures();
    status("Ready.");
  } catch (error) {
    if (requestId === featureRequest) {
      status(error.message, true);
    }
  }
}

async function chooseComment(seq) {
  const requestId = ++featureRequest;
  comment = null;
  ui.commentText.textContent = "";
  chosen.clear();
  measured.clear();
  updateSelection();
  ui.chosen.hidden = true;
  el("comment-placeholder").hidden = false;
  ui.features.textContent = "Loading…";
  status("Loading comment…");
  try {
    const row = await api("/api/comments/" + seq);
    if (requestId !== featureRequest) return;
    comment = row;
    for (const featureId of row.verified_feature_ids) {
      if (featureId < featureWidth) chosen.add(featureId);
    }
    el("intervention-direction").value = 0;
    el("intervention-direction-value").value = "0.00";
    ui.alpha.value = row.verified_alpha;
    ui.alphaValue.value = Number(row.verified_alpha).toFixed(2);

    ui.chosen.hidden = false;
    el("comment-placeholder").hidden = true;
    ui.commentMeta.textContent = row.id +
      (row.toxicity === null ? "" : " · toxicity " + row.toxicity.toFixed(2));
    ui.commentText.textContent = row.text;
    loadHeatmap();
    for (const button of ui.comments.querySelectorAll(".comment-option")) {
      button.classList.toggle("active", button.textContent.startsWith(row.id + " · "));
    }
    updateSelection();
    renderFeatures();
    loadFeatures();
  } catch (error) {
    if (requestId === featureRequest) status(error.message, true);
  }
}


async function loadHeatmap() {
  const requestId = ++heatmapRequest;
  if (!comment) return;
  const source = comment.text;
  const seq = comment.seq;
  ui.commentText.textContent = source;
  el("token-details").textContent = "Click a token for details.";
  if (!chosen.size) {
    el("heatmap-summary").textContent = "Select features below to highlight the comment.";
    return;
  }
  el("heatmap-summary").textContent = "Loading token activations…";
  try {
    const data = await api("/api/analyze", {
      seq, feature_ids: [...chosen].sort((a, b) => a - b),
    });
    if (requestId !== heatmapRequest || comment?.seq !== seq) return;
    ui.commentText.replaceChildren();
    let cursor = 0;
    for (const token of data.tokens) {
      // Byte-level tokens can share a character span; show each character once.
      const start = Math.max(cursor, token.start);
      const end = Math.min(source.length, token.end);
      if (end <= start) continue;
      if (start > cursor) ui.commentText.append(document.createTextNode(source.slice(cursor, start)));
      const span = document.createElement("button");
      span.type = "button";
      span.className = "heatmap-token";
      span.textContent = source.slice(start, end);
      const intensity = data.max_activation > 0 ? token.activation / data.max_activation : 0;
      span.style.backgroundColor = `rgba(234, 151, 35, ${intensity * 0.75})`;
      span.title = "Selected feature activation (sum): " + token.activation.toFixed(3);
      span.addEventListener("click", () => {
        ui.commentText.querySelectorAll(".selected").forEach((item) => item.classList.remove("selected"));
        span.classList.add("selected");
        const strongest = token.top_features.map((item) =>
          "#" + item.feature_id + " (" + item.activation.toFixed(2) + ")").join(", ");
        el("token-details").textContent = JSON.stringify(span.textContent) + " · " +
          span.title + " · Strongest features: " + (strongest || "none");
      });
      ui.commentText.append(span);
      cursor = end;
    }
    if (cursor < source.length) ui.commentText.append(document.createTextNode(source.slice(cursor)));
    el("heatmap-summary").textContent = data.firing_tokens + " / " + data.token_count +
      " tokens active · Peak " + data.max_activation.toFixed(2) +
      " · Sum of " + data.feature_ids.length + " selected feature(s)." +
      (source.slice(cursor).trim() ? " Unshaded tail: truncated." : "");
  } catch (error) {
    if (requestId === heatmapRequest && comment?.seq === seq)
      el("heatmap-summary").textContent = "Heatmap unavailable: " + error.message;
  }
}

function renderEffect(result) {
  const shift = result.probability_shifts?.selected_off * 100;
  const available = typeof shift === "number" && Number.isFinite(shift);
  const limit = available ? Math.max(1, Math.ceil(Math.abs(shift))) : 1;
  const width = available ? Math.abs(shift) / limit * 50 : 0;
  const direction = !available ? "Score unavailable" : shift < 0 ? "↓ Lower" : shift > 0 ? "↑ Higher" : "No change";
  el("effect-direction").textContent = direction + (available ? " · " + (shift > 0 ? "+" : shift < 0 ? "−" : "") + (shift !== 0 && Math.abs(shift) < 0.01 ? Math.abs(shift).toExponential(2) : Math.abs(shift).toFixed(2)) + " pp" : "");
  for (const [id, key] of [["before", "reconstruction"], ["after", "selected_off"]]) {
    const value = result.toxic_probabilities?.[key];
    el("probability-" + id).value = value ?? 0;
    const output = el("probability-" + id + "-value");
    output.textContent = typeof value !== "number" ? "Unavailable" :
      value > 0.9999 && value < 1 ? ((value * 100).toFixed(6) === "100.000000" ? ">99.999999%" : (value * 100).toFixed(6) + "%") :
      value > 0 && value < 0.0001 ? (value * 100).toExponential(2) + "%" : (value * 100).toFixed(2) + "%";
    output.title = typeof value === "number" ? (value * 100).toFixed(8) + "%" : "";
  }
  const bar = el("effect-bar");
  bar.style.width = width + "%";
  bar.style.left = (available && shift < 0 ? 50 - width : 50) + "%";
  bar.dataset.direction = available && shift < 0 ? "lower" : "higher";
  el("effect-low").textContent = "−" + limit + " pp · Less toxic";
  el("effect-high").textContent = "+" + limit + " pp · More toxic";
  el("effect-axis").setAttribute("aria-label", available ? "Toxic probability change " + shift.toFixed(2) + " percentage points; scale minus " + limit + " to plus " + limit : "Score unavailable");
  const control = result.judgments.reconstruction;
  const edited = result.judgments.selected_off;
  const valid = typeof control === "boolean" && typeof edited === "boolean";
  el("decision-change").textContent = !valid ? "Decision unavailable" : control === edited ? "Decision unchanged" : "Decision changed";
  const label = (value) => value === true ? "Toxic" : value === false ? "Non-toxic" : "Unparsed";
  el("decision-path").textContent = label(control) + " → " + label(edited);
  const original = result.judgments.original;
  const note = el("control-note");
  note.hidden = original === control;
  note.textContent = "Original → before intervention: " + label(original) + " → " + label(control);
  el("effect-result").hidden = false;
}

function renderAnswer(result, name) {
  const id = name.replaceAll("_", "-");
  let answer = result.explanations?.[name] || result[name] || "(empty answer)";
  try {
    const parsed = JSON.parse(answer);
    if (typeof parsed.reason === "string") answer = parsed.reason;
  } catch (_) { /* Keep raw text if the model did not return valid JSON. */ }
  el(id + "-output").textContent = answer;
  const verdict = result.judgments[name];
  const stop = result.stop_reasons[name] === "safety_limit" ? " · limit reached" :
    result.answer_formats?.[name] === "recovered_reason_quotes" ? " · quote formatting recovered" : "";
  const shift = result.probability_shifts?.[name];
  const score = typeof shift === "number" ?
    " · " + (shift > 0 ? "+" : "") + (shift * 100).toFixed(2) + " pp" : "";
  el(id + "-judgment").textContent =
    (verdict === true ? "Toxic: yes" : verdict === false ? "Toxic: no" : "No yes/no") +
    score + stop;
  if (score) el(id + "-judgment").title =
    "Change in true-versus-false probability from intervention, in percentage points.";
}

async function compare() {
  if (busy || !comment || chosen.size === 0) return;
  const requestId = ++compareRequest;
  const payload = {
    seq: comment.seq, feature_ids: [...chosen].sort((a, b) => a - b),
    alpha: Number(ui.alpha.value),
    direction: Number(el("intervention-direction").value),
  };
  busy = true;
  ui.compare.disabled = true;
  resetAnswers();
  status("Comparing…");
  el("compare-progress").hidden = false;
  el("intervention-panel").setAttribute("aria-busy", "true");
  el("intervention-panel").disabled = true;
  ui.compare.textContent = "Comparing…";
  const started = Date.now();
  const updateProgress = () => {
    el("compare-progress-label").textContent = "Comparing… " + Math.floor((Date.now() - started) / 1000) + "s";
  };
  updateProgress();
  const progressTimer = setInterval(updateProgress, 1000);
  try {
    const result = await api("/api/compare", payload);
    if (requestId !== compareRequest) return;
    for (const name of ["original", "selected_off"]) {
      if (result[name] !== undefined) renderAnswer(result, name);
    }
    renderEffect(result);
    el("results-panel").hidden = false;
    el("full-answers").open = true;
    el("result-context").textContent = comment.id + " · strength " + payload.alpha.toFixed(2) +
      " · multiplier " + payload.direction.toFixed(2) + " · " + result.feature_width.toLocaleString() + " features";
    const logitShift = result.score_shifts?.selected_off;
    const textChanged = result.selected_off !== result.reconstruction;
    el("intervention-outcome").textContent = (textChanged ? "Explanation changed" : "Explanation unchanged") +
      (typeof logitShift === "number" ? " · logit change " + (logitShift > 0 ? "+" : "") + logitShift.toFixed(4) : "");
    el("results-panel").scrollIntoView({behavior: "smooth", block: "start"});
    status(result.prompt_truncated ? "Done · long comment shortened for Qwen." : "Done.");
  } catch (error) {
    if (requestId === compareRequest) status(error.message, true);
  } finally {
    clearInterval(progressTimer);
    el("compare-progress").hidden = true;
    el("intervention-panel").setAttribute("aria-busy", "false");
    el("intervention-panel").disabled = false;
    ui.compare.textContent = "Compare";
    busy = false;
    ui.compare.disabled = !comment ||
      chosen.size === 0;
  }
}

ui.find.addEventListener("click", resetBrowse);
ui.search.addEventListener("keydown", (event) => {
  if (event.key === "Enter") resetBrowse();
});
ui.previous.addEventListener("click", () => {
  if (pageStarts.length > 1) pageStarts.pop();
  loadComments();
});
ui.next.addEventListener("click", () => {
  if (nextAfter !== null) pageStarts.push(nextAfter);
  loadComments();
});
ui.clear.addEventListener("click", () => {
  chosen.clear();
  updateSelection();
  renderFeatures();
  loadHeatmap();
});
ui.alpha.addEventListener("input", () => {
  updateSettingsHint();
  featureRequest += 1;
  ui.alphaValue.value = Number(ui.alpha.value).toFixed(2);
  measured.clear();
  renderFeatures();
  resetAnswers();
  compareRequest += 1;
});
ui.alpha.addEventListener("change", loadFeatures);
el("intervention-direction").addEventListener("input", () => {
  updateSettingsHint();
  const value = Number(el("intervention-direction").value);
  el("intervention-direction-value").value = (value > 0 ? "+" : "") + value.toFixed(2);
  featureRequest += 1;
  measured.clear();
  renderFeatures();
  resetAnswers();
  compareRequest += 1;
});
el("intervention-direction").addEventListener("change", loadFeatures);
ui.compare.addEventListener("click", compare);
el("feature-width").addEventListener("change", () => {
  featureWidth = Number(el("feature-width").value);
  featureRequest += 1;
  heatmapRequest += 1;
  chosen = new Set([...chosen].filter((id) => id < featureWidth));
  measured.clear();
  updateSelection();
  renderFeatures();
  loadHeatmap();
  loadFeatures();
});

api("/api/meta").then((data) => {
  meta = data;
  featureWidth = data.default_feature_width;
  const selector = el("feature-width");
  for (const width of data.feature_widths) {
    const option = document.createElement("option");
    option.value = width;
    option.textContent = width.toLocaleString();
    selector.append(option);
  }
  selector.value = featureWidth;
  selector.disabled = false;
  el("model-version").textContent = data.model + " · " + data.sae_name;
  el("example-note").textContent = data.example_kind === "feature_effects" ?
    Object.values(data.counts).reduce((sum, count) => sum + count, 0) + " selected examples · saved heatmap and settings preselected" :
    "Selected answer-flip examples · saved settings preselected";
  ui.featureNote.textContent = Math.round(data.tau * 100) +
    "% firing rule · Largest absolute logit change first";
  if (data.prompt_version !== data.reference_prompt_version) {
    el("example-note").textContent = Object.values(data.counts).reduce((sum, count) => sum + count, 0) +
      " examples · descriptive prompt · saved examples and report use " + data.reference_prompt_version;
  }
  loadComments();
}).catch((error) => status(error.message, true));
