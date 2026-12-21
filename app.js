(function () {
  "use strict";

  const MODEL_URL = "./assets/jawa_ppocrv6_small.onnx";
  const DICT_URL = "./assets/jawa_dict.txt";
  const ORT_WASM_PATH = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const TARGET_H = 48;
  const MAX_W = 1024;
  const MIN_W = 32;
  const MIN_CROP_DISPLAY_PX = 8;

  const SAMPLES = [
    {
      id: "banyuraden",
      src: "./samples/sign_banyuraden.jpg",
      label: "Kalurahan Banyuraden sign",
      source: "Outdoor photo, Yogyakarta",
      expectedGt: "ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦭꦸꦫꦃꦲꦤ꧀ꦧꦚꦸꦫꦢꦺꦤ꧀",
    },
    {
      id: "baluwarti",
      src: "./samples/sign_baluwarti.jpg",
      label: "Kelurahan Baluwarti sign",
      source: "Outdoor photo, Surakarta",
      expectedGt: "꧋ꦏꦼꦭꦸꦫꦃꦲꦤ꧀ꦧꦭꦸꦮꦂꦠꦶ꧉",
    },
    {
      id: "surakarta",
      src: "./samples/sign_surakarta.jpg",
      label: "Pemkot Surakarta sign",
      source: "Outdoor photo, Surakarta",
      expectedGt: "꧋ꦥꦼꦩꦼꦫꦶꦤ꧀ꦠꦃꦏꦺꦴꦠꦱꦸꦫꦏꦂꦠ",
    },
    {
      id: "slamet_riyadi",
      src: "./samples/sign_slamet_riyadi.jpg",
      label: "Jl. Slamet Riyadi sign",
      source: "White-on-green street sign",
      expectedGt: "ꦢꦭꦤ꧀ꦧꦿꦶꦒ꧀ꦗꦺꦤ꧀ꦱ꧀ꦭꦩꦼꦠ꧀ꦫꦶꦪꦢꦶ",
    },
    {
      id: "val_noto_01",
      src: "./samples/val_noto_01.jpg",
      label: "Printed Noto line",
      source: "Held-out dataset crop",
      expectedGt: "ꦩꦠꦲꦫꦶꦲꦶꦏꦸꦠꦼꦒꦼꦱ꧀",
    },
  ];

  const SAMPLES_BY_ID = new Map(SAMPLES.map((s) => [s.id, s]));

  const CONSONANTS = {
    "\uA9B2": "ha",
    "\uA9A4": "na",
    "\uA995": "ca",
    "\uA9AB": "ra",
    "\uA98F": "ka",
    "\uA9A2": "da",
    "\uA9A0": "ta",
    "\uA9B1": "sa",
    "\uA9AE": "wa",
    "\uA9AD": "la",
    "\uA9A5": "pa",
    "\uA99D": "dha",
    "\uA997": "ja",
    "\uA9AA": "ya",
    "\uA99A": "nya",
    "\uA9A9": "ma",
    "\uA992": "ga",
    "\uA9A7": "ba",
    "\uA99B": "tha",
    "\uA994": "nga",
    "\uA99F": "na",
    "\uA991": "ka",
    "\uA9A1": "ta",
    "\uA9AF": "sa",
    "\uA9A6": "pa",
    "\uA998": "nya",
    "\uA993": "ga",
    "\uA9A8": "ba",
    "\uA996": "ca",
    "\uA9B0": "sa",
    "\uA99E": "dha",
    "\uA999": "ja",
    "\uA99C": "tha",
    "\uA9A3": "da",
    "\uA990": "ka",
    "\uA9AC": "ra",
    "\uA989": "re",
    "\uA98A": "le",
    "\uA98B": "leu",
  };

  const REKAN = {
    "\uA98F": "kha",
    "\uA9A2": "dza",
    "\uA9A5": "fa",
    "\uA997": "za",
    "\uA992": "gha",
    "\uA9B1": "sya",
    "\uA9B2": "ha",
    "\uA994": "a",
    "\uA995": "ca",
    "\uA9A0": "ta",
  };

  const SWARA = {
    "\uA984": "a",
    "\uA985": "i",
    "\uA986": "i",
    "\uA987": "i",
    "\uA988": "u",
    "\uA98C": "\u00E9",
    "\uA98D": "ai",
    "\uA98E": "o",
  };

  const COMPOUND_VOWELS = {
    "\uA9BA\uA9B4": "o",
    "\uA9BB\uA9B4": "au",
    "\uA9BC\uA9B4": "eu",
  };

  const VOWEL_SIGNS = {
    "\uA9B6": "i",
    "\uA9B7": "i",
    "\uA9B8": "u",
    "\uA9B9": "u",
    "\uA9BA": "\u00E9",
    "\uA9BB": "ai",
    "\uA9BC": "e",
    "\uA9B4": "a",
    "\uA9B5": "o",
  };

  const WYANJANA = {
    "\uA9BF": "ra",
    "\uA9BD": "re",
    "\uA9BE": "ya",
  };

  const PANYIGEG = {
    "\uA980": "ng",
    "\uA981": "ng",
    "\uA982": "r",
    "\uA983": "h",
  };

  const DIGITS = {
    "\uA9D0": "0",
    "\uA9D1": "1",
    "\uA9D2": "2",
    "\uA9D3": "3",
    "\uA9D4": "4",
    "\uA9D5": "5",
    "\uA9D6": "6",
    "\uA9D7": "7",
    "\uA9D8": "8",
    "\uA9D9": "9",
  };

  const PUNCT = {
    "\uA9C8": ", ",
    "\uA9C9": ". ",
    "\uA9CA": "",
    "\uA9CB": "",
    "\uA9CC": "(",
    "\uA9CD": ")",
    "\uA9CF": "2",
    "\uA9C1": "",
    "\uA9C2": "",
    "\uA9C3": "",
    "\uA9C4": "",
    "\uA9C5": "",
    "\uA9C6": "",
    "\uA9C7": "",
  };

  const REKAN_SIGN = "\uA9B3";
  const PANGKON = "\uA9C0";
  const HA_CHAR = "\uA9B2";

  function stripTrailingA(tokens) {
    if (tokens.length === 0) return;
    const last = tokens[tokens.length - 1];
    if (last.endsWith("a")) {
      tokens[tokens.length - 1] = last.slice(0, -1);
    }
  }

  function jawaToLatin(text) {
    if (!text) return "";
    const normalized = text.normalize("NFC");
    const chars = Array.from(normalized);
    const hasPairedPiseleh = normalized.includes("\uA9CC") && normalized.includes("\uA9CD");
    const out = [];

    for (let i = 0; i < chars.length; i += 1) {
      const c = chars[i];
      const next = i + 1 < chars.length ? chars[i + 1] : "";

      if (c === "\u200C" || c === "\u200D" || c === REKAN_SIGN) {
        continue;
      }

      if (next === REKAN_SIGN && Object.prototype.hasOwnProperty.call(REKAN, c)) {
        out.push(REKAN[c]);
        i += 1;
        continue;
      }

      if (c === HA_CHAR) {
        const prevToken = out.length > 0 ? out[out.length - 1] : "";
        const nextIsModifier =
          next === PANGKON ||
          Object.prototype.hasOwnProperty.call(VOWEL_SIGNS, next) ||
          Object.prototype.hasOwnProperty.call(WYANJANA, next);
        out.push(prevToken.endsWith("a") && !nextIsModifier ? "ha" : "a");
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(CONSONANTS, c)) {
        out.push(CONSONANTS[c]);
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(SWARA, c)) {
        out.push(SWARA[c]);
        continue;
      }

      if (next && Object.prototype.hasOwnProperty.call(COMPOUND_VOWELS, c + next)) {
        stripTrailingA(out);
        out.push(COMPOUND_VOWELS[c + next]);
        i += 1;
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(VOWEL_SIGNS, c)) {
        stripTrailingA(out);
        out.push(VOWEL_SIGNS[c]);
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(WYANJANA, c)) {
        stripTrailingA(out);
        out.push(WYANJANA[c]);
        continue;
      }

      if (c === PANGKON) {
        stripTrailingA(out);
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(PANYIGEG, c)) {
        out.push(PANYIGEG[c]);
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(DIGITS, c)) {
        out.push(DIGITS[c]);
        continue;
      }

      if (Object.prototype.hasOwnProperty.call(PUNCT, c)) {
        if ((c === "\uA9CC" || c === "\uA9CD") && !hasPairedPiseleh) {
          continue;
        }
        const mapped = PUNCT[c];
        if (mapped) {
          out.push(mapped);
        }
        continue;
      }

      out.push(c);
    }

    return out.join("").replace(/[ \t]{2,}/g, " ").trim();
  }

  const state = {
    model: {
      status: "idle",
      loadedBytes: 0,
      totalBytes: 0,
      errorMessage: "",
      session: null,
      vocab: [],
      inputName: "",
      outputName: "",
    },
    image: {
      element: null,
      name: "",
      width: 0,
      height: 0,
      sampleId: null,
      crop: null,
      objectUrl: null,
    },
    xScale: 1.35,
    inference: {
      status: "empty",
      text: "",
      latinText: "",
      latencyMs: 0,
      tensorShape: [1, 3, TARGET_H, MIN_W],
      expectedGt: null,
      similarity: null,
      editDistance: null,
      errorMessage: "",
    },
    running: false,
    pendingRerun: false,
    drag: {
      active: false,
      pointerId: null,
      startX: 0,
      startY: 0,
      currentX: 0,
      currentY: 0,
    },
    canvasTransform: {
      drawX: 0,
      drawY: 0,
      drawW: 0,
      drawH: 0,
      scale: 1,
    },
    codepointsOpen: false,
  };

  const dom = {
    themeToggle: document.getElementById("theme-toggle"),
    themeToggleLabel: document.getElementById("theme-toggle-label"),
    modelStatusText: document.getElementById("model-status-text"),
    retryModelBtn: document.getElementById("retry-model-btn"),
    progressTrack: document.getElementById("model-progress-track"),
    progressFill: document.getElementById("model-progress-fill"),
    dropzone: document.getElementById("dropzone"),
    canvas: document.getElementById("crop-canvas"),
    canvasEmptyHint: document.getElementById("canvas-empty-hint"),
    imageName: document.getElementById("image-name"),
    cropDimensions: document.getElementById("crop-dimensions"),
    runOcrBtn: document.getElementById("run-ocr-btn"),
    fileInput: document.getElementById("file-input"),
    resetCropBtn: document.getElementById("reset-crop-btn"),
    scaleRadios: Array.from(document.querySelectorAll('input[name="x-scale"]')),
    sampleButtons: Array.from(document.querySelectorAll(".sample-btn")),
    inferenceStateLabel: document.getElementById("inference-state-label"),
    stateEmpty: document.getElementById("state-empty"),
    stateLoading: document.getElementById("state-loading"),
    loadingDetail: document.getElementById("loading-detail"),
    stateError: document.getElementById("state-error"),
    errorMessage: document.getElementById("error-message"),
    errorRetryBtn: document.getElementById("error-retry-btn"),
    stateResult: document.getElementById("state-result"),
    ocrOutput: document.getElementById("ocr-output"),
    ocrEmptyNotice: document.getElementById("ocr-empty-notice"),
    latinBlock: document.getElementById("latin-block"),
    latinOutput: document.getElementById("latin-output"),
    telemetryLatency: document.getElementById("telemetry-latency"),
    telemetryShape: document.getElementById("telemetry-shape"),
    telemetryChars: document.getElementById("telemetry-chars"),
    copyBtn: document.getElementById("copy-btn"),
    copyLatinBtn: document.getElementById("copy-latin-btn"),
    downloadBtn: document.getElementById("download-btn"),
    codepointsBtn: document.getElementById("codepoints-btn"),
    actionFeedback: document.getElementById("action-feedback"),
    gtComparison: document.getElementById("gt-comparison"),
    gtScore: document.getElementById("gt-score"),
    gtText: document.getElementById("gt-text"),
    gtLatin: document.getElementById("gt-latin"),
    gtSummary: document.getElementById("gt-summary"),
    codepointPanel: document.getElementById("codepoint-panel"),
    codepointCount: document.getElementById("codepoint-count"),
    codepointTbody: document.getElementById("codepoint-tbody"),
  };

  function formatMb(bytes) {
    return (bytes / 1e6).toFixed(1);
  }

  function formatCodepoint(char) {
    const cp = char.codePointAt(0);
    return "U+" + cp.toString(16).toUpperCase().padStart(4, "0");
  }

  function describeBlock(char) {
    const cp = char.codePointAt(0);
    if (cp >= 0xa980 && cp <= 0xa9df) {
      return "Javanese";
    }
    if (cp === 0x0020) {
      return "Space";
    }
    return "Unicode";
  }

  function levenshteinDistance(a, b) {
    const arrA = Array.from(a);
    const arrB = Array.from(b);
    const lenA = arrA.length;
    const lenB = arrB.length;
    if (lenA === 0) return lenB;
    if (lenB === 0) return lenA;

    let prev = new Array(lenB + 1);
    let curr = new Array(lenB + 1);
    for (let j = 0; j <= lenB; j += 1) {
      prev[j] = j;
    }

    for (let i = 1; i <= lenA; i += 1) {
      curr[0] = i;
      for (let j = 1; j <= lenB; j += 1) {
        const cost = arrA[i - 1] === arrB[j - 1] ? 0 : 1;
        const del = prev[j] + 1;
        const ins = curr[j - 1] + 1;
        const sub = prev[j - 1] + cost;
        curr[j] = Math.min(del, ins, sub);
      }
      const swap = prev;
      prev = curr;
      curr = swap;
    }
    return prev[lenB];
  }

  function computeSimilarity(pred, gt) {
    const normPred = pred.normalize("NFC");
    const normGt = gt.normalize("NFC");
    const maxLen = Math.max(Array.from(normPred).length, Array.from(normGt).length);
    const dist = levenshteinDistance(normPred, normGt);
    const similarity = maxLen === 0 ? 1.0 : Math.max(0, 1 - dist / maxLen);
    return { similarity, editDistance: dist };
  }

  function syncThemeUi() {
    const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    dom.themeToggle.setAttribute("aria-pressed", current === "dark" ? "true" : "false");
    dom.themeToggleLabel.textContent = current === "dark" ? "Light" : "Dark";
    dom.themeToggle.setAttribute(
      "aria-label",
      current === "dark" ? "Switch to light theme" : "Switch to dark theme"
    );
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("jawa-ocr-theme", next);
    } catch (_err) {
      // Storage unavailable in private browsing contexts.
    }
    syncThemeUi();
    renderCanvas();
  }

  function updateModelStatusUi() {
    const m = state.model;
    dom.retryModelBtn.hidden = m.status !== "error";

    if (m.status === "downloading") {
      if (m.totalBytes > 0) {
        const pct = Math.min(100, Math.round((m.loadedBytes / m.totalBytes) * 100));
        dom.modelStatusText.textContent =
          "Downloading model: " + formatMb(m.loadedBytes) + " / " + formatMb(m.totalBytes) + " MB";
        dom.progressTrack.setAttribute("aria-valuenow", String(pct));
        dom.progressFill.style.width = pct + "%";
      } else {
        dom.modelStatusText.textContent = "Downloading model: " + formatMb(m.loadedBytes) + " MB";
        dom.progressTrack.setAttribute("aria-valuenow", "40");
        dom.progressFill.style.width = "40%";
      }
      dom.progressTrack.hidden = false;
    } else if (m.status === "initializing") {
      dom.modelStatusText.textContent = "Compiling WebAssembly session...";
      dom.progressTrack.setAttribute("aria-valuenow", "100");
      dom.progressFill.style.width = "100%";
      dom.progressTrack.hidden = false;
    } else if (m.status === "ready") {
      const sizeText = m.totalBytes > 0 ? formatMb(m.totalBytes) + " MB" : "12.1 MB";
      dom.modelStatusText.textContent = "Model ready (WASM, FP32, " + sizeText + ")";
      dom.progressTrack.hidden = true;
      dom.progressFill.style.width = "0%";
    } else if (m.status === "error") {
      dom.modelStatusText.textContent = "Model load failed: " + m.errorMessage;
      dom.progressTrack.hidden = true;
      dom.progressFill.style.width = "0%";
    } else {
      dom.modelStatusText.textContent = "Preparing WebAssembly runtime...";
      dom.progressTrack.hidden = false;
    }

    dom.runOcrBtn.disabled = !state.image.element || m.status !== "ready" || state.running;
  }

  function updateImageMetaUi() {
    const img = state.image;
    if (!img.element) {
      dom.imageName.textContent = "No image selected";
      dom.cropDimensions.textContent = "0 x 0 px";
      dom.resetCropBtn.disabled = true;
      dom.canvasEmptyHint.hidden = false;
    } else {
      dom.imageName.textContent = img.name;
      dom.canvasEmptyHint.hidden = true;
      if (img.crop) {
        dom.cropDimensions.textContent =
          "Crop: " + Math.round(img.crop.w) + " x " + Math.round(img.crop.h) + " px";
        dom.resetCropBtn.disabled = false;
      } else {
        dom.cropDimensions.textContent = img.width + " x " + img.height + " px, full image";
        dom.resetCropBtn.disabled = true;
      }
    }

    for (const btn of dom.sampleButtons) {
      const isSelected = Boolean(img.sampleId && btn.dataset.sampleId === img.sampleId);
      btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
    }

    dom.runOcrBtn.disabled = !img.element || state.model.status !== "ready" || state.running;
  }

  function renderCodepointsTable(text) {
    const chars = Array.from(text);
    dom.codepointCount.textContent = chars.length + (chars.length === 1 ? " codepoint" : " codepoints");
    dom.codepointTbody.textContent = "";

    const fragment = document.createDocumentFragment();
    chars.forEach((ch, idx) => {
      const tr = document.createElement("tr");

      const tdIdx = document.createElement("td");
      tdIdx.className = "mono";
      tdIdx.textContent = String(idx + 1);

      const tdGlyph = document.createElement("td");
      tdGlyph.className = "cp-glyph";
      tdGlyph.lang = "jv";
      tdGlyph.textContent = ch === " " ? "(space)" : ch;

      const tdHex = document.createElement("td");
      tdHex.className = "mono";
      tdHex.textContent = formatCodepoint(ch);

      const tdBlock = document.createElement("td");
      tdBlock.textContent = describeBlock(ch);

      tr.appendChild(tdIdx);
      tr.appendChild(tdGlyph);
      tr.appendChild(tdHex);
      tr.appendChild(tdBlock);
      fragment.appendChild(tr);
    });
    dom.codepointTbody.appendChild(fragment);
  }

  function updateOutputUi() {
    const inf = state.inference;

    dom.stateEmpty.hidden = inf.status !== "empty";
    dom.stateLoading.hidden = inf.status !== "queued" && inf.status !== "running";
    dom.stateError.hidden = inf.status !== "error";
    dom.stateResult.hidden = inf.status !== "result";

    if (inf.status === "empty") {
      dom.inferenceStateLabel.textContent = "Idle";
      return;
    }

    if (inf.status === "queued") {
      dom.inferenceStateLabel.textContent = "Queued";
      dom.loadingDetail.textContent =
        state.model.status === "downloading"
          ? "Downloading ONNX weights; OCR will run automatically when ready."
          : "Initializing WebAssembly runtime; OCR will run automatically when ready.";
      return;
    }

    if (inf.status === "running") {
      dom.inferenceStateLabel.textContent = "Running";
      dom.loadingDetail.textContent = "Running client-side WebAssembly inference...";
      return;
    }

    if (inf.status === "error") {
      dom.inferenceStateLabel.textContent = "Error";
      dom.errorMessage.textContent = inf.errorMessage || "Unable to complete OCR.";
      dom.errorRetryBtn.textContent = state.model.status === "error" ? "Retry model load" : "Run OCR";
      return;
    }

    dom.inferenceStateLabel.textContent = "Complete";
    const charCount = Array.from(inf.text).length;
    const latinText = inf.latinText || "";
    dom.ocrOutput.textContent = inf.text;
    dom.ocrEmptyNotice.hidden = charCount > 0;
    dom.latinOutput.textContent = latinText;
    dom.latinBlock.hidden = latinText.length === 0;
    dom.telemetryLatency.textContent = inf.latencyMs.toFixed(1) + " ms";
    dom.telemetryShape.textContent = inf.tensorShape.join("x");
    dom.telemetryChars.textContent = String(charCount);

    dom.copyBtn.disabled = charCount === 0;
    dom.copyLatinBtn.disabled = latinText.length === 0;
    dom.downloadBtn.disabled = charCount === 0;
    dom.codepointsBtn.disabled = charCount === 0;

    if (inf.expectedGt) {
      dom.gtComparison.hidden = false;
      dom.gtText.textContent = inf.expectedGt;
      dom.gtLatin.textContent = jawaToLatin(inf.expectedGt);
      dom.gtScore.textContent = "NormED " + inf.similarity.toFixed(4);
      if (inf.editDistance === 0) {
        dom.gtSummary.textContent = "Exact match against ground truth (0 character edits).";
      } else {
        dom.gtSummary.textContent =
          inf.editDistance + (inf.editDistance === 1 ? " character edit" : " character edits") + " from ground truth at x_scale=" + state.xScale + ".";
      }
    } else {
      dom.gtComparison.hidden = true;
      dom.gtLatin.textContent = "";
    }

    if (state.codepointsOpen && charCount > 0) {
      dom.codepointPanel.hidden = false;
      dom.codepointsBtn.setAttribute("aria-expanded", "true");
      renderCodepointsTable(inf.text);
    } else {
      dom.codepointPanel.hidden = true;
      dom.codepointsBtn.setAttribute("aria-expanded", "false");
    }
  }

  function renderCanvas() {
    const canvas = dom.canvas;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    const img = state.image.element;
    if (!img) {
      ctx.restore();
      return;
    }

    const pad = 14;
    const availW = Math.max(1, cssW - pad * 2);
    const availH = Math.max(1, cssH - pad * 2);
    const scale = Math.min(availW / state.image.width, availH / state.image.height);
    const drawW = state.image.width * scale;
    const drawH = state.image.height * scale;
    const drawX = (cssW - drawW) / 2;
    const drawY = (cssH - drawH) / 2;

    state.canvasTransform = { drawX, drawY, drawW, drawH, scale };

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, drawX, drawY, drawW, drawH);

    let activeRect = null;
    if (state.drag.active) {
      const x1 = Math.min(state.drag.startX, state.drag.currentX);
      const y1 = Math.min(state.drag.startY, state.drag.currentY);
      const x2 = Math.max(state.drag.startX, state.drag.currentX);
      const y2 = Math.max(state.drag.startY, state.drag.currentY);
      if (x2 - x1 >= 3 && y2 - y1 >= 3) {
        activeRect = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
      }
    } else if (state.image.crop) {
      const c = state.image.crop;
      activeRect = {
        x: drawX + c.x * scale,
        y: drawY + c.y * scale,
        w: c.w * scale,
        h: c.h * scale,
      };
    }

    if (activeRect) {
      const styles = getComputedStyle(document.documentElement);
      const maskColor = styles.getPropertyValue("--crop-mask").trim() || "rgba(34, 27, 12, 0.48)";
      const accentColor = styles.getPropertyValue("--gold-fill").trim() || "#E2A91B";

      ctx.fillStyle = maskColor;
      ctx.beginPath();
      ctx.rect(drawX, drawY, drawW, drawH);
      ctx.rect(activeRect.x, activeRect.y, activeRect.w, activeRect.h);
      ctx.fill("evenodd");

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(activeRect.x + 1, activeRect.y + 1, Math.max(1, activeRect.w - 2), Math.max(1, activeRect.h - 2));

      const tick = 8;
      ctx.fillStyle = accentColor;
      ctx.fillRect(activeRect.x - 1, activeRect.y - 1, tick, 3);
      ctx.fillRect(activeRect.x - 1, activeRect.y - 1, 3, tick);
      ctx.fillRect(activeRect.x + activeRect.w - tick + 1, activeRect.y + activeRect.h - 2, tick, 3);
      ctx.fillRect(activeRect.x + activeRect.w - 2, activeRect.y + activeRect.h - tick + 1, 3, tick);
    }

    ctx.restore();
  }

  function clampToImageDisplay(clientX, clientY) {
    const rect = dom.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const t = state.canvasTransform;
    return {
      x: Math.max(t.drawX, Math.min(t.drawX + t.drawW, x)),
      y: Math.max(t.drawY, Math.min(t.drawY + t.drawH, y)),
    };
  }

  function handlePointerDown(event) {
    if (!state.image.element || event.button > 0) return;
    const pt = clampToImageDisplay(event.clientX, event.clientY);
    state.drag = {
      active: true,
      pointerId: event.pointerId,
      startX: pt.x,
      startY: pt.y,
      currentX: pt.x,
      currentY: pt.y,
    };
    dom.canvas.setPointerCapture(event.pointerId);
    renderCanvas();
  }

  function handlePointerMove(event) {
    if (!state.drag.active || event.pointerId !== state.drag.pointerId) return;
    const pt = clampToImageDisplay(event.clientX, event.clientY);
    state.drag.currentX = pt.x;
    state.drag.currentY = pt.y;
    renderCanvas();
  }

  function finishPointerDrag(event) {
    if (!state.drag.active || event.pointerId !== state.drag.pointerId) return;
    const pt = clampToImageDisplay(event.clientX, event.clientY);
    const x1 = Math.min(state.drag.startX, pt.x);
    const y1 = Math.min(state.drag.startY, pt.y);
    const x2 = Math.max(state.drag.startX, pt.x);
    const y2 = Math.max(state.drag.startY, pt.y);

    state.drag.active = false;
    state.drag.pointerId = null;

    if (dom.canvas.hasPointerCapture(event.pointerId)) {
      dom.canvas.releasePointerCapture(event.pointerId);
    }

    if (x2 - x1 >= MIN_CROP_DISPLAY_PX && y2 - y1 >= MIN_CROP_DISPLAY_PX) {
      const t = state.canvasTransform;
      const cropX = Math.max(0, Math.floor((x1 - t.drawX) / t.scale));
      const cropY = Math.max(0, Math.floor((y1 - t.drawY) / t.scale));
      const cropW = Math.max(1, Math.min(state.image.width - cropX, Math.ceil((x2 - x1) / t.scale)));
      const cropH = Math.max(1, Math.min(state.image.height - cropY, Math.ceil((y2 - y1) / t.scale)));
      state.image.crop = { x: cropX, y: cropY, w: cropW, h: cropH };
      updateImageMetaUi();
      renderCanvas();
      requestInference();
    } else {
      renderCanvas();
    }
  }

  function buildInputTensor(sourceImage, crop, xScale) {
    const sx = crop ? Math.round(crop.x) : 0;
    const sy = crop ? Math.round(crop.y) : 0;
    const sw = crop ? Math.max(1, Math.round(crop.w)) : sourceImage.naturalWidth || sourceImage.width;
    const sh = crop ? Math.max(1, Math.round(crop.h)) : sourceImage.naturalHeight || sourceImage.height;

    const scaledMaxW = Math.max(MIN_W, Math.ceil((MAX_W * Math.max(1.0, xScale)) / 8) * 8);
    const resizedW = Math.max(1, Math.min(scaledMaxW, Math.ceil(TARGET_H * xScale * (sw / sh))));
    const padW = Math.max(MIN_W, Math.ceil(resizedW / 8) * 8);

    const offscreen = document.createElement("canvas");
    offscreen.width = resizedW;
    offscreen.height = TARGET_H;
    const ctx = offscreen.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, resizedW, TARGET_H);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sourceImage, sx, sy, sw, sh, 0, 0, resizedW, TARGET_H);

    const rgba = ctx.getImageData(0, 0, resizedW, TARGET_H).data;
    const planeSize = TARGET_H * padW;
    const data = new Float32Array(3 * planeSize);
    const gOffset = planeSize;
    const rOffset = 2 * planeSize;

    for (let y = 0; y < TARGET_H; y += 1) {
      const rowOut = y * padW;
      const rowIn = y * resizedW;
      for (let x = 0; x < resizedW; x += 1) {
        const p = (rowIn + x) * 4;
        const idx = rowOut + x;
        data[idx] = (rgba[p + 2] / 255.0 - 0.5) / 0.5;
        data[gOffset + idx] = (rgba[p + 1] / 255.0 - 0.5) / 0.5;
        data[rOffset + idx] = (rgba[p] / 255.0 - 0.5) / 0.5;
      }
    }

    const shape = [1, 3, TARGET_H, padW];
    return {
      tensor: new window.ort.Tensor("float32", data, shape),
      shape,
    };
  }

  function decodeCtcGreedy(outputTensor, vocab) {
    const dims = outputTensor.dims;
    const timeSteps = dims[1];
    const numClasses = dims[2];
    const logits = outputTensor.data;
    const chars = [];
    let prev = -1;

    for (let t = 0; t < timeSteps; t += 1) {
      const base = t * numClasses;
      let bestIdx = 0;
      let bestVal = logits[base];
      for (let c = 1; c < numClasses; c += 1) {
        const val = logits[base + c];
        if (val > bestVal) {
          bestVal = val;
          bestIdx = c;
        }
      }
      if (bestIdx !== 0 && bestIdx !== prev && bestIdx < vocab.length) {
        chars.push(vocab[bestIdx]);
      }
      prev = bestIdx;
    }

    return chars.join("").normalize("NFC");
  }

  async function fetchModelWithProgress(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error("HTTP " + response.status + " while fetching " + url);
    }

    const contentLengthHeader = response.headers.get("Content-Length");
    const totalBytes = contentLengthHeader ? parseInt(contentLengthHeader, 10) : 0;
    state.model.totalBytes = Number.isFinite(totalBytes) ? totalBytes : 0;
    state.model.loadedBytes = 0;
    updateModelStatusUi();

    if (!response.body || typeof response.body.getReader !== "function") {
      const buffer = await response.arrayBuffer();
      state.model.loadedBytes = buffer.byteLength;
      state.model.totalBytes = buffer.byteLength;
      updateModelStatusUi();
      return new Uint8Array(buffer);
    }

    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
      const result = await reader.read();
      if (result.done) break;
      chunks.push(result.value);
      received += result.value.byteLength;
      state.model.loadedBytes = received;
      updateModelStatusUi();
    }

    const combined = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    state.model.totalBytes = received;
    return combined;
  }

  async function loadModel() {
    if (state.model.status === "downloading" || state.model.status === "initializing") {
      return;
    }

    state.model.status = "downloading";
    state.model.errorMessage = "";
    state.model.loadedBytes = 0;
    state.model.totalBytes = 0;
    updateModelStatusUi();
    if (state.image.element) {
      state.inference.status = "queued";
      updateOutputUi();
    }

    try {
      if (!window.ort) {
        throw new Error("onnxruntime-web failed to load from CDN.");
      }

      window.ort.env.logLevel = "error";
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.wasmPaths = ORT_WASM_PATH;

      const [dictResponse, modelBytes] = await Promise.all([
        fetch(DICT_URL),
        fetchModelWithProgress(MODEL_URL),
      ]);

      if (!dictResponse.ok) {
        throw new Error("HTTP " + dictResponse.status + " while fetching " + DICT_URL);
      }

      const dictText = await dictResponse.text();
      const dictLines = dictText
        .replace(/\r\n/g, "\n")
        .replace(/\r/g, "\n")
        .split("\n")
        .filter((line) => line.length > 0);
      const vocab = ["<blank>", ...dictLines, " "];

      state.model.status = "initializing";
      updateModelStatusUi();
      if (state.image.element) {
        state.inference.status = "queued";
        updateOutputUi();
      }

      const session = await window.ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        logSeverityLevel: 3,
      });

      state.model.session = session;
      state.model.vocab = vocab;
      state.model.inputName = session.inputNames[0];
      state.model.outputName = session.outputNames[0];
      state.model.status = "ready";
      updateModelStatusUi();

      if (state.image.element) {
        requestInference();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      state.model.status = "error";
      state.model.errorMessage = msg;
      updateModelStatusUi();

      state.inference.status = "error";
      state.inference.errorMessage = "Could not load the ONNX model (" + msg + ").";
      updateOutputUi();
    }
  }

  async function requestInference() {
    if (!state.image.element) {
      state.inference.status = "empty";
      updateOutputUi();
      return;
    }

    if (state.model.status === "error") {
      state.inference.status = "error";
      state.inference.errorMessage = "Model is not loaded (" + state.model.errorMessage + ").";
      updateOutputUi();
      return;
    }

    if (state.model.status !== "ready") {
      state.inference.status = "queued";
      updateOutputUi();
      return;
    }

    if (state.running) {
      state.pendingRerun = true;
      return;
    }

    state.running = true;
    state.pendingRerun = false;
    state.inference.status = "running";
    dom.actionFeedback.textContent = "";
    updateImageMetaUi();
    updateOutputUi();

    // Yield one frame so the Running state paints before synchronous WASM execution.
    await new Promise((resolve) => window.requestAnimationFrame(resolve));

    const snapImage = state.image.element;
    const snapCrop = state.image.crop ? { ...state.image.crop } : null;
    const snapSampleId = state.image.sampleId;
    const snapScale = state.xScale;

    try {
      const { tensor, shape } = buildInputTensor(snapImage, snapCrop, snapScale);
      const t0 = performance.now();
      const outputs = await state.model.session.run({ [state.model.inputName]: tensor });
      const latencyMs = performance.now() - t0;
      const outTensor = outputs[state.model.outputName];
      const text = decodeCtcGreedy(outTensor, state.model.vocab);
      const latinText = jawaToLatin(text);

      let expectedGt = null;
      let similarity = null;
      let editDistance = null;

      if (snapSampleId && !snapCrop) {
        const sample = SAMPLES_BY_ID.get(snapSampleId);
        if (sample) {
          expectedGt = sample.expectedGt;
          const metrics = computeSimilarity(text, expectedGt);
          similarity = metrics.similarity;
          editDistance = metrics.editDistance;
        }
      }

      state.inference = {
        status: "result",
        text,
        latinText,
        latencyMs,
        tensorShape: shape,
        expectedGt,
        similarity,
        editDistance,
        errorMessage: "",
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      state.inference.status = "error";
      state.inference.errorMessage = "Inference failed: " + msg;
    } finally {
      state.running = false;
      updateImageMetaUi();
      updateOutputUi();

      if (state.pendingRerun) {
        state.pendingRerun = false;
        requestInference();
      }
    }
  }

  function loadImageFromSource(src, name, sampleId, revokeUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => {
        if (state.image.objectUrl && state.image.objectUrl !== revokeUrl) {
          URL.revokeObjectURL(state.image.objectUrl);
        }
        state.image = {
          element: img,
          name,
          width: img.naturalWidth,
          height: img.naturalHeight,
          sampleId: sampleId || null,
          crop: null,
          objectUrl: revokeUrl || null,
        };
        updateImageMetaUi();
        renderCanvas();
        requestInference();
        resolve();
      };
      img.onerror = () => {
        if (revokeUrl) {
          URL.revokeObjectURL(revokeUrl);
        }
        reject(new Error("Could not decode image: " + name));
      };
      img.src = src;
    });
  }

  async function selectSample(sampleId) {
    const sample = SAMPLES_BY_ID.get(sampleId);
    if (!sample) return;
    try {
      await loadImageFromSource(sample.src, sample.label, sample.id, null);
    } catch (err) {
      state.inference.status = "error";
      state.inference.errorMessage = err instanceof Error ? err.message : String(err);
      updateOutputUi();
    }
  }

  async function loadUserFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      state.inference.status = "error";
      state.inference.errorMessage = "Please provide a valid image file (PNG, JPEG, or WebP).";
      updateOutputUi();
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      await loadImageFromSource(url, file.name || "Pasted image", null, url);
    } catch (err) {
      state.inference.status = "error";
      state.inference.errorMessage = err instanceof Error ? err.message : String(err);
      updateOutputUi();
    }
  }

  async function copyTextToClipboard(text, successMessage) {
    if (!text) return;

    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        document.body.removeChild(area);
      }
      dom.actionFeedback.textContent = successMessage;
    } catch (_err) {
      dom.actionFeedback.textContent = "Clipboard copy was blocked by the browser. Select the text box to copy manually.";
    }
  }

  function copyRecognizedText() {
    return copyTextToClipboard(state.inference.text, "Copied Unicode text to clipboard.");
  }

  function copyLatinText() {
    return copyTextToClipboard(state.inference.latinText, "Copied Latin transliteration to clipboard.");
  }

  function downloadRecognizedText() {
    const text = state.inference.text;
    if (!text) return;
    const baseName = (state.image.name || "aksara-jawa")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "aksara-jawa";
    const blob = new Blob([text + "\n"], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = baseName + "-ocr.txt";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    dom.actionFeedback.textContent = "Downloaded " + baseName + "-ocr.txt.";
  }

  function toggleCodepoints() {
    state.codepointsOpen = !state.codepointsOpen;
    updateOutputUi();
  }

  function bindEvents() {
    dom.themeToggle.addEventListener("click", toggleTheme);

    dom.retryModelBtn.addEventListener("click", () => {
      loadModel();
    });

    dom.errorRetryBtn.addEventListener("click", () => {
      if (state.model.status === "error") {
        loadModel();
      } else {
        requestInference();
      }
    });

    dom.runOcrBtn.addEventListener("click", () => {
      requestInference();
    });

    dom.resetCropBtn.addEventListener("click", () => {
      if (!state.image.element || !state.image.crop) return;
      state.image.crop = null;
      updateImageMetaUi();
      renderCanvas();
      requestInference();
    });

    dom.fileInput.addEventListener("change", (event) => {
      const file = event.target.files && event.target.files[0];
      if (file) {
        loadUserFile(file);
      }
      dom.fileInput.value = "";
    });

    for (const radio of dom.scaleRadios) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        const parsed = parseFloat(radio.value);
        if (Number.isFinite(parsed)) {
          state.xScale = parsed;
          if (state.image.element) {
            requestInference();
          }
        }
      });
    }

    for (const btn of dom.sampleButtons) {
      btn.addEventListener("click", () => {
        selectSample(btn.dataset.sampleId);
      });
    }

    dom.copyBtn.addEventListener("click", copyRecognizedText);
    dom.copyLatinBtn.addEventListener("click", copyLatinText);
    dom.downloadBtn.addEventListener("click", downloadRecognizedText);
    dom.codepointsBtn.addEventListener("click", toggleCodepoints);

    dom.canvas.addEventListener("pointerdown", handlePointerDown);
    dom.canvas.addEventListener("pointermove", handlePointerMove);
    dom.canvas.addEventListener("pointerup", finishPointerDrag);
    dom.canvas.addEventListener("pointercancel", finishPointerDrag);

    dom.dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dom.dropzone.classList.add("is-dragover");
    });

    dom.dropzone.addEventListener("dragleave", (event) => {
      if (!dom.dropzone.contains(event.relatedTarget)) {
        dom.dropzone.classList.remove("is-dragover");
      }
    });

    dom.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dom.dropzone.classList.remove("is-dragover");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        loadUserFile(file);
      }
    });

    window.addEventListener("paste", (event) => {
      const items = event.clipboardData && event.clipboardData.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            event.preventDefault();
            loadUserFile(file);
            return;
          }
        }
      }
    });

    window.addEventListener("resize", () => {
      renderCanvas();
    });
  }

  function init() {
    syncThemeUi();
    bindEvents();
    updateModelStatusUi();
    updateImageMetaUi();
    updateOutputUi();
    selectSample("banyuraden");
    loadModel();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
