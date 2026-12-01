const QUESTION_META = {
  agent_single_conformer: { label: "Architecture breakdown", title: "What makes up EEG Conformer?" },
  agent_single_heegnet: { label: "Concept explanation", title: "What is HHSW?" },
  agent_single_latte_attention: { label: "Method explanation", title: "What does Lorentz attention do?" },
  agent_compare_heegnet_latte: { label: "Cross-paper comparison", title: "How do their alignment strategies compare?" },
  agent_negative_stop: { label: "Insufficient evidence", title: "When should the system decline?" },
};

const EXAMPLE_ORDER = Object.keys(QUESTION_META);

const KEY_EXCERPTS = {
  "558f5270-72de-5e73-8353-51b53012d55d": "As shown in Fig. 1, EEG Conformer consists of three steps in the end-to-end process: convolution module, self-attention module, and fully-connected classiﬁer.",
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
  section.append(element("p", "evidence-intro", "Passages are reflowed for reading and may start mid-sentence. Open the source details to inspect the original extraction."));

  for (const source of evidence) {
    const number = source.label.replace("Evidence ", "");
    const detail = element("details", "evidence-card");
    detail.id = `source-${number}`;
    const summary = element("summary", "evidence-summary");
    const label = element("span", "evidence-label", `[${source.label}]`);
    const sourceInfo = element("span", "evidence-source-info");
    sourceInfo.append(element("strong", "", paperTitle(source.document)));
    sourceInfo.append(element("span", "evidence-page", `PDF page ${source.page}`));
    summary.append(label, sourceInfo, element("span", "evidence-chevron", "+"));
    const body = element("div", "evidence-body");
    const readableText = source.text.trim().split(/\r?\n[\t ]*\r?\n/).map((paragraph) =>
      paragraph.replace(/\u00ad/g, "").replace(/[^\S\r\n]*\r?\n[^\S\r\n]*/g, " "),
    ).join("\n\n");
    const keyExcerpt = KEY_EXCERPTS[source.chunk_id];
    if (keyExcerpt && readableText.includes(keyExcerpt)) {
      const highlight = element("div", "key-excerpt");
      highlight.append(
        element("strong", "", "Key excerpt"),
        element("blockquote", "passage-text", keyExcerpt),
      );
      body.append(highlight);
    }
    body.append(element("p", "passage-text", readableText));

    const original = element("details", "source-details");
    original.append(element("summary", "", "Original extract and source details"));
    original.append(element("p", "chunk-meta", `File: ${source.document}`));
    original.append(element("p", "chunk-meta", `Chunk ID: ${source.chunk_id}`));
    original.append(element("pre", "passage-text raw-passage", source.text));
    body.append(original);
    detail.append(summary, body);
    section.append(detail);
  }
  return section;
}

function renderQuestionList() {
  questionList.replaceChildren();
  for (const example of examples) {
    const meta = QUESTION_META[example.id] || { label: "Recorded case", title: example.question };
    const button = element("button", "question-option");
    button.type = "button";
    button.dataset.exampleId = example.id;
    button.setAttribute("aria-pressed", String(example.id === activeId));
    button.append(element("span", "option-eyebrow", meta.label));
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

  const isComparisonAnalysis = example.id === "agent_compare_heegnet_latte";
  if (isComparisonAnalysis) {
    const note = element("aside", "context-note");
    note.append(element("strong", "", "Model error analysis"));
    const evidenceByLabel = new Map(example.evidence.map((source) => [source.label, source]));
    const interpretation = element("p");
    interpretation.append(renderInlineCitations(
      "The model inferred that HEEGNet outperforms standard moment alignment under large distribution shifts. The cited ablation shows that removing moment alignment worsened performance within HEEGNet [Evidence 1]. That result shows the component contributed in the tested setup. The broader claim needs a direct comparison with standard moment alignment under those shifts.",
      evidenceByLabel,
    ));
    const comparisonLimit = element("p");
    comparisonLimit.append(renderInlineCitations(
      "The retrieved LAtte passage describes how the model separates shared EEG patterns from variability specific to each subject [Evidence 7]. A direct comparison of alignment strategies would require evidence about how LAtte handles alignment.",
      evidenceByLabel,
    ));
    note.append(interpretation, comparisonLimit);
    panel.append(note);
  }

  const answer = renderAnswerText(example.answer, example.evidence);
  if (isComparisonAnalysis) {
    const original = element("details", "original-answer");
    original.append(element("summary", "", "View original model answer"), answer);
    panel.append(original);
  } else {
    const answerHead = element("div", "answer-heading-row");
    answerHead.append(element("div", "", "RECORDED ANSWER"));
    const status = example.kind === "insufficient_evidence" ? "EVIDENCE INSUFFICIENT" : example.kind === "limited_comparison" ? "LIMITED COMPARISON" : "CITATION CHECKS PASSED";
    answerHead.append(element("span", `status-badge ${example.kind}`, status));
    panel.append(answerHead, answer);
  }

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
    const rank = new Map(EXAMPLE_ORDER.map((id, index) => [id, index]));
    examples = [...data.examples].sort((a, b) =>
      (rank.get(a.id) ?? rank.size) - (rank.get(b.id) ?? rank.size),
    );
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
