const QUESTION_META = {
  agent_single_heegnet: { eyebrow: "HEEGNET · CONCEPT", title: "What is HHSW?", tone: "concept" },
  agent_single_conformer: { eyebrow: "EEG CONFORMER · ARCHITECTURE", title: "What makes up EEG Conformer?", tone: "concept" },
  agent_single_latte_attention: { eyebrow: "LATTE · ATTENTION", title: "What does Lorentz attention do?", tone: "concept" },
  agent_compare_heegnet_latte: { eyebrow: "HEEGNET × LATTE · COMPARISON", title: "How do their alignment strategies compare?", tone: "comparison" },
  agent_negative_stop: { eyebrow: "HEEGNET · EVIDENCE LIMIT", title: "When should the system decline?", tone: "refusal" },
};

const PAPER_TITLES = {
  "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf": "HEEGNet: Hyperbolic Embeddings for EEG",
  "EEG_Conformer_Convolutional_Transformer_for_EEG_Decoding_and_Visualization.pdf": "EEG Conformer",
  "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification-W7135088472.pdf": "LAtte: Hyperbolic Lorentz Attention",
};

const panel = document.querySelector("#answer-panel");
const questionList = document.querySelector("#question-list");
let examples = [];
let activeId = null;

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function paperTitle(filename) {
  return PAPER_TITLES[filename] || filename.replace(/\.pdf$/i, "").replaceAll("_", " ");
}

function renderInlineCitations(text, evidenceByLabel) {
  const fragment = document.createDocumentFragment();
  const labelPattern = /\[Evidence (\d+)\]/g;
  let cursor = 0;
  for (const match of text.matchAll(labelPattern)) {
    fragment.append(document.createTextNode(text.slice(cursor, match.index)));
    const label = `Evidence ${match[1]}`;
    const source = evidenceByLabel.get(label);
    if (source) {
      const link = element("button", "citation-link", `[${label}]`);
      link.type = "button";
      link.title = `${paperTitle(source.document)}, page ${source.page}`;
      link.setAttribute("aria-label", `Open ${label}, ${paperTitle(source.document)}, page ${source.page}`);
      link.addEventListener("click", () => {
        const detail = document.getElementById(`source-${match[1]}`);
        if (!detail) return;
        detail.open = true;
        detail.scrollIntoView({ behavior: "smooth", block: "center" });
        detail.classList.remove("evidence-flash");
        void detail.offsetWidth;
        detail.classList.add("evidence-flash");
        detail.querySelector("summary").focus({ preventScroll: true });
      });
      fragment.append(link);
    } else {
      fragment.append(document.createTextNode(match[0]));
    }
    cursor = match.index + match[0].length;
  }
  fragment.append(document.createTextNode(text.slice(cursor)));
  return fragment;
}

function renderAnswerText(answer, evidence) {
  const container = element("div", "answer-copy");
  const evidenceByLabel = new Map(evidence.map((item) => [item.label, item]));
  const lines = answer.trim().split("\n");
  let list = null;
  const headings = new Set([
    "Question:", "Papers considered:", "Per-paper evidence:", "Shared findings:",
    "Key differences:", "Limitations / insufficient evidence:", "Sources:",
  ]);

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      list = null;
      continue;
    }
    if (headings.has(line)) {
      container.append(element("h4", "answer-subheading", line.replace(/:$/, "")));
      list = null;
      continue;
    }
    if (line.startsWith("- ")) {
      if (!list) {
        list = element("ul", "answer-list");
        container.append(list);
      }
      const item = element("li");
      item.append(renderInlineCitations(line.slice(2), evidenceByLabel));
      list.append(item);
      continue;
    }
    list = null;
    const paragraph = element("p");
    paragraph.append(renderInlineCitations(line, evidenceByLabel));
    container.append(paragraph);
  }
  return container;
}

function renderEvidence(evidence) {
  const section = element("section", "evidence-section");
  section.id = "evidence";
  const headingRow = element("div", "evidence-heading-row");
  headingRow.append(element("h3", "evidence-title", "Source evidence"));
  headingRow.append(element("span", "evidence-count", `${evidence.length} cited passages`));
  section.append(headingRow);
  section.append(element("p", "evidence-intro", "Open a citation to inspect the original extracted passage and its PDF page."));

  for (const source of evidence) {
    const number = source.label.replace("Evidence ", "");
    const detail = element("details", "evidence-card");
    detail.id = `source-${number}`;
    const summary = element("summary", "evidence-summary");
    const label = element("span", "evidence-label", `[${source.label}]`);
    const sourceInfo = element("span", "evidence-source-info");
    sourceInfo.append(element("strong", "", paperTitle(source.document)));
    sourceInfo.append(element("small", "", `PDF page ${source.page} · ${source.document}`));
    summary.append(label, sourceInfo, element("span", "evidence-chevron", "+"));
    const body = element("div", "evidence-body");
    body.append(element("p", "passage-text", source.text));
    body.append(element("div", "chunk-meta", `Chunk ID: ${source.chunk_id}`));
    detail.append(summary, body);
    section.append(detail);
  }
  return section;
}

function renderQuestionList() {
  questionList.replaceChildren();
  for (const example of examples) {
    const meta = QUESTION_META[example.id] || { eyebrow: example.kind, title: example.question, tone: "concept" };
    const button = element("button", `question-option ${meta.tone}`);
    button.type = "button";
    button.dataset.exampleId = example.id;
    button.setAttribute("aria-pressed", String(example.id === activeId));
    button.append(element("span", "option-eyebrow", meta.eyebrow));
    button.append(element("span", "option-title", meta.title));
    button.append(element("span", "option-indicator", "+"));
    button.addEventListener("click", () => selectExample(example.id));
    questionList.append(button);
  }
  document.querySelector("#question-count").textContent = `${String(examples.length).padStart(2, "0")} CASES`;
}

function selectExample(id) {
  const example = examples.find((item) => item.id === id);
  if (!example) return;
  activeId = id;
  if (!questionList.querySelector("button")) renderQuestionList();
  questionList.querySelectorAll("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.exampleId === id));
  });
  panel.replaceChildren();
  panel.setAttribute("aria-busy", "false");

  const top = element("div", "panel-topline");
  top.append(element("span", "panel-record", "RECORDED AGENT RUN"));
  top.append(element("span", "panel-id", example.route === "multi_hop" ? "TWO-PAPER ROUTE" : "SINGLE-PAPER ROUTE"));
  panel.append(top);

  const questionBlock = element("div", "panel-question-block");
  questionBlock.append(element("div", "panel-eyebrow", "SELECTED QUESTION"));
  questionBlock.append(element("h3", "panel-question", example.question));
  panel.append(questionBlock);

  if (example.id === "agent_compare_heegnet_latte") {
    const note = element("aside", "context-note");
    note.append(element("strong", "", "Reading note · demo commentary"));
    const interpretation = element("p");
    const evidenceByLabel = new Map(example.evidence.map((source) => [source.label, source]));
    interpretation.append(renderInlineCitations(
      "Within HEEGNet, the ablation reports worse performance when moment alignment is removed [Evidence 1]. The retrieved LAtte passage describes how the model separates patterns shared across subjects from variability specific to each subject [Evidence 7]. Comparing their alignment strategies or performance would require additional evidence.",
      evidenceByLabel,
    ));
    note.append(interpretation);
    panel.append(note);
  }

  const answerHead = element("div", "answer-heading-row");
  answerHead.append(element("div", "", "RECORDED ANSWER"));
  const status = example.kind === "insufficient_evidence" ? "EVIDENCE INSUFFICIENT" : example.kind === "limited_comparison" ? "LIMITED COMPARISON" : "CITATION CHECKS PASSED";
  answerHead.append(element("span", `status-badge ${example.kind}`, status));
  panel.append(answerHead);
  panel.append(renderAnswerText(example.answer, example.evidence));

  if (example.evidence.length) {
    panel.append(renderEvidence(example.evidence));
  } else {
    const refusalNote = element("div", "refusal-note");
    refusalNote.append(element("strong", "", "Why no citations?"));
    refusalNote.append(element("p", "", "The recorded run declined to answer because the retrieved material did not support the requested hardware claim. No passage is presented as supporting evidence."));
    panel.append(refusalNote);
  }

}

async function loadExamples() {
  try {
    const response = await fetch("./data/examples.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (data.schema_version !== 1 || !Array.isArray(data.examples) || !data.examples.length) {
      throw new Error("Invalid demo data");
    }
    examples = data.examples;
    selectExample(examples[0].id);
  } catch (error) {
    questionList.replaceChildren(element("p", "load-error", "Examples could not be loaded."));
    panel.replaceChildren();
    panel.append(element("h3", "", "Demo data unavailable"));
    panel.append(element("p", "", "Serve the built dist directory over HTTP so the page can load its local JSON file."));
    panel.setAttribute("aria-busy", "false");
    console.error("Failed to load demo examples:", error);
  }
}

loadExamples();
