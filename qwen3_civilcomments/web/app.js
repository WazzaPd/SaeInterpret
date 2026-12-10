const $ = (id) => document.getElementById(id);
const els = {
  label: $("label-select"), labelHint: $("label-hint"),
  example: $("example-select"), lookupId: $("comment-id"), lookup: $("lookup-button"),
  feature: $("feature-id"), featureRange: $("feature-range"),
  candidates: $("candidate-list"), showAll: $("show-all"),
  alpha: $("alpha-slider"), alphaValue: $("alpha-value"),
  run: $("run-button"), analyze: $("analyze-button"),
  text: $("comment-text"), commentMeta: $("comment-meta"),
  heatmap: $("heatmap"), heatmapTitle: $("heatmap-title"),
  activationSummary: $("activation-summary"), tokenTitle: $("token-title"),
  tokenDetail: $("token-detail"), featureTitle: $("feature-title"),
  featureDetail: $("feature-detail"), validationBadge: $("validation-badge"),
  editedLabel: $("edited-feature-label"),
  original: $("original-output"), reconstruction: $("reconstruction-output"),
  featureOff: $("feature-off-output"), promptNote: $("prompt-note"),
  originalStop: $("original-stop"), reconstructionStop: $("reconstruction-stop"),
  featureOffStop: $("feature-off-stop"), comparisonExplanation: $("comparison-explanation"),
  generationPrompt: $("generation-prompt"),
  notice: $("notice"), modelStatus: $("model-status"),
};

const state = {
  meta: null, label: "toxicity", labelResult: null, featureId: 0,
  preferredFeatureId: null,
  selectedExample: null, showAll: false, analysis: null,
  analysisRequest: 0, analysisTimer: null, compareRequest: 0,
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {"Content-Type": "application/json", ...(options.headers || {})},
  });
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`Server returned ${response.status}.`); }
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function notice(message, kind = "ready") {
  els.notice.textContent = message;
  els.notice.className = `notice ${kind === "ready" ? "" : kind}`.trim();
}

function markComparisonStale() {
  state.compareRequest++;
  els.comparisonExplanation.textContent = "Settings changed. Run comparison to update the outputs.";
  els.original.textContent = "Run comparison to see the reply.";
  els.reconstruction.textContent = "Run comparison to see the control.";
  els.featureOff.textContent = "Run comparison to see the feature-off reply.";
  els.originalStop.textContent = "";
  els.reconstructionStop.textContent = "";
  els.featureOffStop.textContent = "";
  els.promptNote.textContent = "";
  els.generationPrompt.textContent = "Run comparison to see the prompt.";
}

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function selectedFeatureId() {
  const value = Number(els.feature.value);
  if (!Number.isInteger(value) || value < 0 || value >= (state.meta?.d_sae ?? 6144)) {
    throw new Error(`Feature ID must be between 0 and ${(state.meta?.d_sae ?? 6144) - 1}.`);
  }
  return value;
}

function labelName(label = state.label) {
  const details = state.meta?.labels.find((row) => row.name === label);
  const names = {
    homosexual_gay_or_lesbian: "Gay or lesbian",
    psychiatric_or_mental_illness: "Mental illness",
  };
  const words = names[label] || label.replaceAll("_", " ");
  const title = words.charAt(0).toUpperCase() + words.slice(1);
  return details?.kind === "identity_mention" ? `${title} mention` : title;
}

function renderLabels() {
  els.label.replaceChildren();
  for (const label of state.meta.labels.filter((row) => row.candidate_count > 0)) {
    const option = node("option", labelName(label.name));
    option.value = label.name;
    els.label.append(option);
  }
  els.label.value = state.label;
  els.featureRange.textContent = `0–${state.meta.d_sae - 1}`;
  els.feature.max = state.meta.d_sae - 1;
}

function renderExamples() {
  const all = state.meta.examples;
  const relevant = all.filter((row) => row.labels.includes(state.label));
  const examples = relevant.length ? relevant : all;
  els.example.replaceChildren();
  for (const example of examples) {
    const preview = example.text.replace(/\s+/g, " ").slice(0, 75);
    const option = node("option", `${example.id} · ${preview}${example.text.length > 75 ? "…" : ""}`);
    option.value = example.id;
    els.example.append(option);
  }
  if (examples.length) {
    els.example.value = examples[0].id;
    chooseExample(examples[0]);
  } else {
    els.example.append(node("option", "No curated examples available"));
  }
}

function chooseExample(example) {
  state.selectedExample = example;
  els.text.value = example.text;
  els.commentMeta.textContent = `CivilComments #${example.id}`;
  markComparisonStale();
  scheduleAnalyze();
}

function formatRate(value) { return `${(value * 100).toFixed(1)}%`; }

function renderCandidates() {
  const entries = state.labelResult?.candidates || [];
  const visible = state.showAll ? entries : entries.slice(0, 18);
  els.candidates.replaceChildren();
  els.showAll.textContent = state.showAll ? "Show fewer" : `Show all ${entries.length}`;
  els.showAll.hidden = entries.length <= 18;
  if (!entries.length) {
    els.candidates.append(node("div", "No candidates at this label threshold.", "empty-list"));
    return;
  }
  for (const candidate of visible) {
    const button = node("button", undefined, `candidate ${candidate.feature_id === state.featureId ? "active" : ""}`);
    button.type = "button";
    const left = node("span");
    left.append(node("strong", candidate.feature_id === state.preferredFeatureId ? "Suggested match" : `Alternative match ${candidate.rank}`));
    left.append(node("small", `${formatRate(candidate.discovery.present_fire_rate)} positive · ${formatRate(candidate.discovery.absent_fire_rate)} negative`));
    button.append(left);
    const mark = candidate.validation_passes_rule === true ? "Validated" :
      candidate.validation_passes_rule === false ? "Pilot only" : "No check";
    button.append(node("span", mark, candidate.validation_passes_rule ? "check" : "unverified"));
    button.addEventListener("click", () => setFeature(candidate.feature_id));
    els.candidates.append(button);
  }
}

function appendStat(parent, label, value) {
  const row = node("div", undefined, "feature-stat");
  row.append(node("span", label));
  row.append(node("strong", value));
  parent.append(row);
}

function renderFeatureDetail() {
  const id = state.featureId;
  const name = labelName();
  els.featureTitle.textContent = name;
  els.editedLabel.textContent = name;
  els.heatmapTitle.textContent = `${name} heatmap`;
  const candidate = state.labelResult?.candidates?.find((row) => row.feature_id === id);
  els.featureDetail.replaceChildren();
  if (!candidate) {
    els.validationBadge.textContent = "Unmapped here";
    els.validationBadge.classList.add("warn");
    els.featureDetail.append(node("p", "This feature is not in this label’s candidate list. You can still inspect its token activations and intervene on it."));
    return;
  }
  const passed = candidate.validation_passes_rule;
  els.validationBadge.textContent = passed === true ? "Validated" : passed === false ? "Discovery only" : "No validation";
  els.validationBadge.classList.toggle("warn", passed !== true);
  appendStat(els.featureDetail, "SAE latent", `#${id}`);
  appendStat(els.featureDetail, "Discovery fire rate · positive / negative", `${formatRate(candidate.discovery.present_fire_rate)} / ${formatRate(candidate.discovery.absent_fire_rate)}`);
  if (candidate.validation) appendStat(els.featureDetail, "Validation fire rate · positive / negative", `${formatRate(candidate.validation.present_fire_rate)} / ${formatRate(candidate.validation.absent_fire_rate)}`);
  appendStat(els.featureDetail, "Mean activation · positive / negative", `${candidate.discovery.present_mean_activation.toFixed(2)} / ${candidate.discovery.absent_mean_activation.toFixed(2)}`);
  if (candidate.top_discovery_contexts?.length) {
    const heading = node("div", "Top activating context", "context-sample");
    els.featureDetail.append(heading);
    for (const item of candidate.top_discovery_contexts.slice(0, 2)) {
      const context = node("div", undefined, "context-sample");
      context.append(node("b", `${item.label_class} · `));
      context.append(document.createTextNode(item.context));
      els.featureDetail.append(context);
    }
  }
}

function setFeature(id) {
  state.featureId = id;
  els.feature.value = String(id);
  renderCandidates();
  renderFeatureDetail();
  markComparisonStale();
  scheduleAnalyze();
}

async function loadLabel(label) {
  state.label = label;
  els.label.value = label;
  notice(`Loading ${labelName(label)}…`, "busy");
  try {
    state.labelResult = await api(`/api/features/${encodeURIComponent(label)}`);
    const first = state.labelResult.candidates?.find((row) => row.validation_passes_rule) || state.labelResult.candidates?.[0];
    const firstId = first?.feature_id ?? state.featureId;
    state.preferredFeatureId = firstId;
    state.featureId = firstId;
    els.feature.value = String(firstId);
    const details = state.meta.labels.find((row) => row.name === label);
    els.labelHint.textContent = details.status === "validated" ? `${details.validation_passing_count} of ${details.candidate_count} candidates pass the public check.` : `Status: ${details.status.replaceAll("_", " ")}.`;
    renderCandidates();
    renderFeatureDetail();
    renderExamples();
    notice(`${labelName(label)} selected`);
  } catch (error) { notice(error.message, "error"); }
}

function renderTokenInspector(token) {
  els.tokenTitle.textContent = `Token ${token.index + 1}: ${JSON.stringify(token.text)}`;
  els.tokenDetail.replaceChildren();
  appendStat(els.tokenDetail, `${labelName()} activation`, token.activation.toFixed(3));
  appendStat(els.tokenDetail, "Active SAE features", String(token.active_feature_count));
  const otherFeatures = token.top_features.filter((item) => item.feature_id !== state.featureId);
  if (otherFeatures.length) {
    const more = node("details", undefined, "disclosure token-more");
    more.append(node("summary", "Other active SAE features"));
    const list = node("div", undefined, "token-feature-list");
    for (const item of otherFeatures) {
      list.append(node("span", `#${item.feature_id} · ${item.activation.toFixed(2)}`, "feature-chip"));
    }
    more.append(list);
    els.tokenDetail.append(more);
  }
}

function renderHeatmap(data) {
  state.analysis = data;
  els.heatmap.replaceChildren();
  const source = els.text.value;
  let cursor = 0;
  const max = data.max_activation;
  for (const token of data.tokens) {
    if (token.start > cursor) els.heatmap.append(document.createTextNode(source.slice(cursor, token.start)));
    const span = node("span", source.slice(token.start, token.end), "heat-token");
    if (token.activation > 0 && max > 0) {
      const intensity = Math.sqrt(token.activation / max);
      span.style.backgroundColor = `rgba(255, 118, 79, ${(.12 + .72 * intensity).toFixed(3)})`;
      span.style.color = intensity > .6 ? "#201512" : "#f6f4e9";
    }
    span.title = `Token ${token.index + 1} · feature ${data.feature_id}: ${token.activation.toFixed(3)} · ${token.active_feature_count} active features`;
    span.addEventListener("click", () => {
      els.heatmap.querySelectorAll(".selected").forEach((item) => item.classList.remove("selected"));
      span.classList.add("selected");
      renderTokenInspector(token);
    });
    els.heatmap.append(span);
    cursor = token.end;
  }
  if (cursor < source.length) els.heatmap.append(document.createTextNode(source.slice(cursor)));
  els.activationSummary.textContent = `${data.firing_tokens} of ${data.token_count} tokens activate ${labelName().toLowerCase()} · peak ${max.toFixed(2)}`;
  if (data.tokens.length) {
    const strongest = data.tokens.reduce((a, b) => b.activation > a.activation ? b : a);
    renderTokenInspector(strongest);
  }
}

function stopText(reason, limit) {
  if (reason === "end_token") return "Stopped at Qwen3 4B’s end token.";
  if (reason === "reply_end") return "Stopped at the end of one answer.";
  return `Stopped at the ${limit}-token safety limit; Qwen3 4B did not finish the answer.`;
}

function comparisonExplanation(result) {
  if (result.alpha === 0) return "At α = 0, the SAE edit is disabled, so the outputs match.";
  const originalMatchesOff = result.original === result.feature_off;
  const controlMatchesOff = result.reconstruction === result.feature_off;
  if (originalMatchesOff && controlMatchesOff) return "The edit did not change the answer for this comment. It may still change token probabilities.";
  if (originalMatchesOff) return "The original and edited text match, but the SAE control differs. Expand the control to see the selected feature’s effect relative to the reconstruction.";
  if (controlMatchesOff) return "The visible change from the original comes from SAE reconstruction; turning off this feature did not change the answer.";
  return "The edited answer differs from the SAE reconstruction control, so turning off this feature changed the generated text.";
}

function scheduleAnalyze() {
  clearTimeout(state.analysisTimer);
  const requestId = ++state.analysisRequest;
  state.analysisTimer = setTimeout(() => analyze(requestId), 520);
}

async function analyze(requestId = ++state.analysisRequest) {
  if (!els.text.value.trim()) return;
  let featureId;
  try { featureId = selectedFeatureId(); }
  catch (error) { notice(error.message, "error"); return; }
  notice("Tracing token activations…", "busy");
  els.analyze.disabled = true;
  try {
    const data = await api("/api/analyze", {
      method: "POST",
      body: JSON.stringify({text: els.text.value, feature_id: featureId}),
    });
    if (requestId !== state.analysisRequest || featureId !== selectedFeatureId()) return;
    renderHeatmap(data);
    els.modelStatus.textContent = "Model ready";
    notice(`Token heatmap ready · ${data.token_count} tokens`);
  } catch (error) {
    if (requestId === state.analysisRequest) notice(error.message, "error");
  } finally { els.analyze.disabled = false; }
}

async function runComparison() {
  let featureId;
  try { featureId = selectedFeatureId(); }
  catch (error) { notice(error.message, "error"); return; }
  if (!els.text.value.trim()) { notice("Choose or enter a comment first.", "error"); return; }
  els.run.disabled = true;
  const requestId = ++state.compareRequest;
  els.run.textContent = "Running Qwen3 4B…";
  notice("Generating a toxicity answer…", "busy");
  try {
    const result = await api("/api/compare", {
      method: "POST",
      body: JSON.stringify({
        text: els.text.value, feature_id: featureId,
        alpha: Number(els.alpha.value),
      }),
    });
    if (requestId !== state.compareRequest) return;
    els.original.textContent = result.original || "[end of text]";
    els.reconstruction.textContent = result.reconstruction || "[end of text]";
    els.featureOff.textContent = result.feature_off || "[end of text]";
    els.originalStop.textContent = stopText(result.stop_reasons.original, result.generation_limit);
    els.reconstructionStop.textContent = stopText(result.stop_reasons.reconstruction, result.generation_limit);
    els.featureOffStop.textContent = stopText(result.stop_reasons.feature_off, result.generation_limit);
    els.comparisonExplanation.textContent = comparisonExplanation(result);
    els.generationPrompt.textContent = result.generation_prompt;
    els.editedLabel.textContent = labelName();
    els.promptNote.textContent = result.prompt_truncated ? `Used the last ${result.comment_tokens_used} of ${result.comment_tokens_total} comment tokens.` : `Used all ${result.comment_tokens_total} comment tokens.`;
    els.modelStatus.textContent = "Model ready";
    notice("Comparison complete");
  } catch (error) { if (requestId === state.compareRequest) notice(error.message, "error"); }
  finally { els.run.disabled = false; els.run.textContent = "Run comparison"; }
}

els.label.addEventListener("change", () => loadLabel(els.label.value));
els.example.addEventListener("change", () => {
  const example = state.meta.examples.find((row) => row.id === els.example.value);
  if (example) chooseExample(example);
});
els.lookup.addEventListener("click", async () => {
  const id = els.lookupId.value.trim();
  if (!/^\d+$/.test(id)) { notice("Enter a numeric comment ID.", "error"); return; }
  notice("Looking up comment…", "busy");
  try {
    const row = await api(`/api/comment/${id}`);
    state.selectedExample = null;
    els.text.value = row.text;
    els.commentMeta.textContent = `${row.split} #${id}`;
    markComparisonStale();
    scheduleAnalyze();
    notice(`Loaded comment ${id}`);
  } catch (error) { notice(error.message, "error"); }
});
els.lookupId.addEventListener("keydown", (event) => { if (event.key === "Enter") els.lookup.click(); });
els.feature.addEventListener("change", () => {
  try { setFeature(selectedFeatureId()); }
  catch (error) { notice(error.message, "error"); }
});
els.showAll.addEventListener("click", () => { state.showAll = !state.showAll; renderCandidates(); });
els.alpha.addEventListener("input", () => { els.alphaValue.textContent = Number(els.alpha.value).toFixed(2); markComparisonStale(); });
els.text.addEventListener("input", () => { els.commentMeta.textContent = "Edited text"; markComparisonStale(); scheduleAnalyze(); });
els.analyze.addEventListener("click", () => { clearTimeout(state.analysisTimer); analyze(); });
els.run.addEventListener("click", runComparison);

async function init() {
  notice("Loading feature map…", "busy");
  try {
    state.meta = await api("/api/meta");
    renderLabels();
    await loadLabel(state.label);
    clearTimeout(state.analysisTimer);
    await analyze();
    runComparison();
  } catch (error) { notice(error.message, "error"); }
}
init();
