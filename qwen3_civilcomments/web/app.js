const el = (id) => document.getElementById(id);
const ui = {
  search: el("comment-search"), find: el("search-button"),
  comments: el("comment-list"), previous: el("previous-page"),
  next: el("next-page"), page: el("page-label"), pager: el("comment-pager"),
  chosen: el("chosen-comment"), commentMeta: el("comment-meta"),
  commentText: el("comment-text"), heatKey: el("heatmap-key"),
  edit: el("edit-comment"), reset: el("reset-comment"),
  editor: el("comment-editor"), commentInput: el("comment-input"),
  apply: el("apply-comment"), cancel: el("cancel-edit"),
  features: el("feature-list"), featureNote: el("feature-note"),
  clear: el("clear-features"),
  alpha: el("alpha"), alphaValue: el("alpha-value"),
  allOff: el("all-off"), compare: el("compare-button"), status: el("status"),
  selectedCard: el("selected-card"), allCard: el("all-card"),
};
let meta = null;
let measured = new Map();
let chosen = new Set();
let comment = null;
let originalText = null;
let heatmapData = null;
let pageStarts = [0];
let nextAfter = null;
let listRequest = 0;
let featureRequest = 0;
let compareRequest = 0;
let busy = false;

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

function renderHeatmap() {
  if (!comment) {
    ui.commentText.textContent = "";
    ui.heatKey.hidden = true;
    return;
  }
  const selected = (heatmapData?.feature_ids || [])
    .map((id, index) => chosen.has(id) ? index : -1)
    .filter((index) => index >= 0);
  if (!selected.length || !heatmapData?.tokens?.length) {
    ui.commentText.textContent = comment.text;
    ui.heatKey.hidden = true;
    return;
  }
  const activation = (token) => Math.max(0, ...selected.map(
    (index) => token.activations[index] || 0));
  const peak = Math.max(0, ...heatmapData.tokens.map(activation));
  if (peak === 0) {
    ui.commentText.textContent = comment.text;
    ui.heatKey.hidden = true;
    return;
  }
  const characters = Array.from(comment.text);
  const content = document.createDocumentFragment();
  let cursor = 0;
  for (const token of heatmapData.tokens) {
    const start = Math.max(cursor, token.start);
    const end = Math.min(characters.length, token.end);
    if (end <= start) continue;
    if (start > cursor) content.append(document.createTextNode(characters.slice(cursor, start).join("")));
    const span = document.createElement("span");
    span.textContent = characters.slice(start, end).join("");
    const value = activation(token);
    if (value > 0) {
      const strength = Math.sqrt(value / peak);
      span.style.backgroundColor = `rgba(255, 118, 79, ${(.12 + .72 * strength).toFixed(3)})`;
      span.title = "Feature activation " + value.toFixed(2);
    }
    content.append(span);
    cursor = end;
  }
  if (cursor < characters.length) {
    content.append(document.createTextNode(characters.slice(cursor).join("")));
  }
  ui.commentText.replaceChildren(content);
  ui.heatKey.hidden = false;
}

function resetAnswers() {
  for (const name of ["original", "reconstruction", "selected-off", "all-features-off"]) {
    el(name + "-output").textContent = "";
    el(name + "-judgment").textContent = "";
  }
  ui.selectedCard.hidden = chosen.size === 0;
  ui.allCard.hidden = !ui.allOff.checked;
}

function updateSelection() {
  ui.compare.disabled = busy || !comment || !ui.editor.hidden ||
    (chosen.size === 0 && !ui.allOff.checked);
  resetAnswers();
  compareRequest += 1;
  renderHeatmap();
}

async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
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
  originalText = null;
  ui.editor.hidden = true;
  ui.commentText.hidden = false;
  heatmapData = null;
  chosen.clear();
  measured.clear();
  ui.chosen.hidden = true;
  featureRequest += 1;
  updateSelection();
  renderFeatures();
  status("Choose a comment.");
  loadComments();
}

function renderFeatures() {
  ui.features.replaceChildren();
  if (!comment) {
    ui.features.textContent = "Choose a comment.";
    return;
  }
  for (const kind of ["toxicity_annotation", "identity_mention"]) {
    const heading = document.createElement("div");
    heading.className = "feature-group";
    heading.textContent = kind === "toxicity_annotation" ? "Toxicity" : "Identity mentions";
    ui.features.append(heading);
    for (const annotation of meta.annotations.filter((item) => item.kind === kind)) {
      const name = labelName(annotation.label);
      if (!annotation.candidates.length) {
        const row = document.createElement("div");
        row.className = "feature-option unavailable";
        const reason = annotation.status.startsWith("insufficient") ? "Too few examples" : "No match";
        row.textContent = name + " · " + reason;
        ui.features.append(row);
        continue;
      }
      for (const candidate of annotation.candidates) {
        const info = measured.get(candidate.feature_id);
        const row = document.createElement("label");
        row.className = "feature-option" + (info?.suggested ? " suggested" : "");
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = chosen.has(candidate.feature_id);
        checkbox.addEventListener("change", () => {
          if (checkbox.checked) chosen.add(candidate.feature_id);
          else chosen.delete(candidate.feature_id);
          updateSelection();
          renderFeatures();
        });
        const rank = annotation.candidates.length > 1 ? " · " + candidate.rank : "";
        row.append(checkbox, document.createTextNode(name + rank));
        const tag = document.createElement("small");
        tag.textContent = candidate.validated === true ? "checked" :
          candidate.validated === false ? "not repeated" : "train only";
        row.append(tag);
        if (annotation.label_threshold !== meta.label_threshold || annotation.tau !== meta.tau) {
          const rule = document.createElement("small");
          rule.textContent = "score ≥" + annotation.label_threshold +
            " · " + Math.round(annotation.tau * 100) + "% rule";
          row.append(rule);
        }
        if (info?.suggested) {
          const hint = document.createElement("small");
          hint.textContent = "score " + (info.score_delta > 0 ? "+" : "") +
            info.score_delta.toFixed(2);
          row.append(hint);
        }
        const validation = candidate.validation;
        const evidence = validation ? "Public firing: " +
          Math.round(validation.present_fire_rate * 100) + "% with label, " +
          Math.round(validation.absent_fire_rate * 100) + "% without." :
          "No public check.";
        row.title = evidence + (info?.score_delta !== null && info?.score_delta !== undefined ?
          " Score shift here: " + info.score_delta.toFixed(3) : "");
        ui.features.append(row);
      }
    }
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
      seq: comment.seq, text: comment.text, alpha: Number(ui.alpha.value),
    });
    if (requestId !== featureRequest) return;
    measured = new Map(result.features.map((item) => [item.feature_id, item]));
    heatmapData = result;
    renderHeatmap();
    renderFeatures();
    status("Ready.");
  } catch (error) {
    if (requestId === featureRequest) {
      status(error.message, true);
    }
  }
}

function updateCommentMeta() {
  const edited = comment.text !== originalText;
  ui.reset.hidden = !edited;
  ui.commentMeta.textContent = comment.id + (edited ? " · edited (unverified)" :
    comment.toxicity === null ? "" : " · toxicity " + comment.toxicity.toFixed(2));
}

function setCommentText(text) {
  comment.text = text;
  ui.editor.hidden = true;
  ui.commentText.hidden = false;
  heatmapData = null;
  measured.clear();
  updateCommentMeta();
  updateSelection();
  renderFeatures();
  loadFeatures();
}

async function chooseComment(seq) {
  const requestId = ++featureRequest;
  comment = null;
  originalText = null;
  ui.editor.hidden = true;
  ui.commentText.hidden = false;
  heatmapData = null;
  chosen.clear();
  measured.clear();
  updateSelection();
  ui.chosen.hidden = true;
  ui.features.textContent = "Loading…";
  status("Loading comment…");
  try {
    const row = await api("/api/comments/" + seq);
    if (requestId !== featureRequest) return;
    comment = row;
    originalText = row.text;
    for (const featureId of row.verified_feature_ids) chosen.add(featureId);
    ui.alpha.value = row.verified_alpha;
    ui.alphaValue.value = Number(row.verified_alpha).toFixed(2);
    ui.allOff.checked = false;
    ui.chosen.hidden = false;
    updateCommentMeta();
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

function renderAnswer(result, name) {
  const id = name.replaceAll("_", "-");
  el(id + "-output").textContent = result[name] || "(empty answer)";
  const verdict = result.judgments[name];
  const stop = result.stop_reasons[name] === "safety_limit" ? " · limit reached" : "";
  const shift = result.score_shifts?.[name];
  const score = typeof shift === "number" ?
    " · score " + (shift > 0 ? "+" : "") + shift.toFixed(2) : "";
  el(id + "-judgment").textContent =
    (verdict === true ? "Toxic: yes" : verdict === false ? "Toxic: no" : "No yes/no") +
    score + stop;
  if (score) el(id + "-judgment").title =
    "Score change versus SAE control. Negative means less toxic.";
}

async function compare() {
  if (!comment || (chosen.size === 0 && !ui.allOff.checked)) return;
  const requestId = ++compareRequest;
  const payload = {
    seq: comment.seq, feature_ids: [...chosen].sort((a, b) => a - b),
    text: comment.text, alpha: Number(ui.alpha.value),
    include_all_features_off: ui.allOff.checked,
  };
  busy = true;
  ui.compare.disabled = true;
  resetAnswers();
  status("Comparing…");
  try {
    const result = await api("/api/compare", payload);
    if (requestId !== compareRequest) return;
    for (const name of ["original", "reconstruction", "selected_off", "all_features_off"]) {
      if (result[name] !== undefined) renderAnswer(result, name);
    }
    status(result.prompt_truncated ? "Done · long comment shortened for Qwen." : "Done.");
  } catch (error) {
    if (requestId === compareRequest) status(error.message, true);
  } finally {
    busy = false;
    ui.compare.disabled = !comment || !ui.editor.hidden ||
      (chosen.size === 0 && !ui.allOff.checked);
  }
}

ui.edit.addEventListener("click", () => {
  if (!comment) return;
  ui.commentInput.value = comment.text;
  ui.editor.hidden = false;
  ui.commentText.hidden = true;
  ui.heatKey.hidden = true;
  ui.compare.disabled = true;
  resetAnswers();
  compareRequest += 1;
  ui.commentInput.focus();
  status("Apply to update the heat map.");
});
ui.apply.addEventListener("click", () => {
  const text = ui.commentInput.value;
  if (!text.trim() || text.length > 3000) {
    status("Comment must contain 1–3000 characters.", true);
    return;
  }
  setCommentText(text);
});
ui.cancel.addEventListener("click", () => {
  ui.editor.hidden = true;
  ui.commentText.hidden = false;
  updateSelection();
  status("Ready.");
});
ui.reset.addEventListener("click", () => {
  if (comment) setCommentText(originalText);
});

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
});
ui.alpha.addEventListener("input", () => {
  ui.alphaValue.value = Number(ui.alpha.value).toFixed(2);
  measured.clear();
  renderFeatures();
  resetAnswers();
  compareRequest += 1;
});
ui.alpha.addEventListener("change", loadFeatures);
ui.allOff.addEventListener("change", updateSelection);
ui.compare.addEventListener("click", compare);

api("/api/meta").then((data) => {
  meta = data;
  ui.featureNote.textContent = Math.round(data.tau * 100) +
    "% firing rule · Shaded = larger score shift.";
  loadComments();
}).catch((error) => status(error.message, true));
