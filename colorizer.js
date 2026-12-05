const COLORIZER_STORAGE_KEY = "colorizer_session_v1";
const ONNX_MODEL_PATH = "colorizer.onnx";

let cachedOrtSession = null;

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not reconst COLORIZER_STORAGE_KEY = "colorizer_session_v1";
const ONNX_MODEL_PATH = "colorizer.onnx";

let cachedOrtSession = null;

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read image file."));
    reader.readAsDataURL(file);
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image data."));
    img.src = src;
  });
}

function decolorizeImageData(imageData) {
  const d = imageData.data;
  for (let i = 0; i < d.length; i += 4) {
    const gray = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    d[i] = gray;
    d[i + 1] = gray;
    d[i + 2] = gray;
  }
}

/**
 * Converts sRGB [0..255] to CIE Lab (L in [0..100], a, b roughly [-128..127]).
 */
function rgbPixelToLab(r8, g8, b8) {
  let r = r8 / 255;
  let g = g8 / 255;
  let b = b8 / 255;

  r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92;
  g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92;
  b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;

  // sRGB to XYZ (D65)
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;

  const eps = 216 / 24389;
  const kappa = 24389 / 27;

  const fx = x > eps ? Math.cbrt(x) : (kappa * x + 16) / 116;
  const fy = y > eps ? Math.cbrt(y) : (kappa * y + 16) / 116;
  const fz = z > eps ? Math.cbrt(z) : (kappa * z + 16) / 116;

  const L = 116 * fy - 16;
  const a = 500 * (fx - fy);
  const bLab = 200 * (fy - fz);
  return [L, a, bLab];
}

/**
 * Converts CIE Lab (L in [0..100], a, b roughly [-128..127]) back to sRGB [0..255].
 */
function labPixelToRgb(L, a, bLab) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - bLab / 200;

  const eps = 216 / 24389;
  const kappa = 24389 / 27;

  const fx3 = Math.pow(fx, 3);
  const fz3 = Math.pow(fz, 3);

  const xr = fx3 > eps ? fx3 : (116 * fx - 16) / kappa;
  const yr = L > kappa * eps ? Math.pow((L + 16) / 116, 3) : L / kappa;
  const zr = fz3 > eps ? fz3 : (116 * fz - 16) / kappa;

  const X = xr * 0.95047;
  const Y = yr * 1.00000;
  const Z = zr * 1.08883;

  // XYZ to linear sRGB
  let rLin = X *  3.2404542 + Y * -1.5371385 + Z * -0.4985314;
  let gLin = X * -0.9692660 + Y *  1.8760108 + Z *  0.0415560;
  let bLin = X *  0.0556434 + Y * -0.2040259 + Z *  1.0572252;

  const toGamma = (u) => {
    const clamped = Math.max(0, Math.min(1, u));
    return clamped <= 0.0031308
      ? 12.92 * clamped
      : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
  };

  return [
    Math.round(toGamma(rLin) * 255),
    Math.round(toGamma(gLin) * 255),
    Math.round(toGamma(bLin) * 255)
  ];
}

async function getOnnxSession() {
  if (cachedOrtSession) return cachedOrtSession;
  if (typeof ort === "undefined") return null;

  try {
    const resp = await fetch(ONNX_MODEL_PATH, { cache: "force-cache" });
    if (!resp.ok) return null;
    cachedOrtSession = await ort.InferenceSession.create(ONNX_MODEL_PATH, {
      executionProviders: ["wasm"]
    });
    return cachedOrtSession;
  } catch (err) {
    console.warn("ONNX model not loaded; using fallback LAB synthesis:", err);
    return null;
  }
}

/**
 * Runs CNN colorization via ONNX Runtime Web if models/colorizer.onnx is available,
 * otherwise uses local-contrast + LAB chromatic synthesis (never a single flat tint).
 */
async function colorizeWithCnnOrLab(ctx, width, height) {
  const imageData = ctx.getImageData(0, 0, width, height);
  const d = imageData.data;
  const numPixels = width * height;

  // Pad dimensions to multiples of 4 for encoder-decoder CNN stride compatibility
  const padW = (4 - (width % 4)) % 4;
  const padH = (4 - (height % 4)) % 4;
  const netW = width + padW;
  const netH = height + padH;

  const lNormInput = new Float32Array(netW * netH);
  const lRaw = new Float32Array(numPixels);

  for (let y = 0; y < netH; y++) {
    const sy = Math.min(y, height - 1);
    for (let x = 0; x < netW; x++) {
      const sx = Math.min(x, width - 1);
      const idx = (sy * width + sx) * 4;
      const [L] = rgbPixelToLab(d[idx], d[idx + 1], d[idx + 2]);
      const normL = Math.max(-1, Math.min(1, L / 50.0 - 1.0));
      lNormInput[y * netW + x] = normL;
      if (x < width && y < height) {
        lRaw[y * width + x] = L;
      }
    }
  }

  const session = await getOnnxSession();

  if (session) {
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const tensor = new ort.Tensor("float32", lNormInput, [1, 1, netH, netW]);
    const results = await session.run({ [inputName]: tensor });
    const abOut = results[outputName].data; // shape [1, 2, netH, netW] in [-1, 1]
    const planeSize = netH * netW;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const pIdx = y * width + x;
        const netIdx = y * netW + x;
        const aVal = Math.max(-128, Math.min(127, abOut[netIdx] * 128.0));
        const bVal = Math.max(-128, Math.min(127, abOut[planeSize + netIdx] * 128.0));
        const [outR, outG, outB] = labPixelToRgb(lRaw[pIdx], aVal, bVal);
        const rgbaIdx = pIdx * 4;
        d[rgbaIdx] = outR;
        d[rgbaIdx + 1] = outG;
        d[rgbaIdx + 2] = outB;
      }
    }

    ctx.putImageData(imageData, 0, 0);
    return "CNN (ONNX Runtime Web in browser)";
  }

  // Fallback when models/colorizer.onnx has not been exported yet:
  // Estimate local texture/detail vs. smooth background in Lab space for multi-region hue variation
  const detailMap = new Float32Array(numPixels);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx = Math.abs(lRaw[idx + 1] - lRaw[idx - 1]);
      const gy = Math.abs(lRaw[idx + width] - lRaw[idx - width]);
      detailMap[idx] = Math.min(1, (gx + gy) / 35.0);
    }
  }

  for (let i = 0; i < numPixels; i++) {
    const L = lRaw[i];
    const det = detailMap[i];
    const normL = L / 100.0;

    // Bright/smooth upper/open regions lean cooler blue-cyan; textured/mid-dark regions lean warm earth/amber
    const aPred = (det * 16.0 - (1.0 - det) * 7.0) * (1.0 - Math.abs(normL - 0.5) * 0.6);
    const bPred = ((1.0 - normL) * 18.0 - normL * 14.0) * 0.75 + det * 12.0;

    const [outR, outG, outB] = labPixelToRgb(L, aPred, bPred);
    const rgbaIdx = i * 4;
    d[rgbaIdx] = outR;
    d[rgbaIdx + 1] = outG;
    d[rgbaIdx + 2] = outB;
  }

  ctx.putImageData(imageData, 0, 0);
  return "LAB Heuristic Fallback (export models/colorizer.onnx for trained CNN weights)";
}

async function processImageToDataUrl(dataUrl, mode) {
  const img = await loadImage(dataUrl);

  const maxDim = 900;
  let width = img.naturalWidth || img.width;
  let height = img.naturalHeight || img.height;

  if (width > maxDim || height > maxDim) {
    const scale = Math.min(maxDim / width, maxDim / height);
    width = Math.max(4, Math.round(width * scale));
    height = Math.max(4, Math.round(height * scale));
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);

  const beforeUrl = canvas.toDataURL("image/jpeg", 0.9);
  let engineUsed = "Decolorize (Grayscale)";

  if (mode === "decolorize") {
    const imgData = ctx.getImageData(0, 0, width, height);
    decolorizeImageData(imgData);
    ctx.putImageData(imgData, 0, 0);
  } else {
    engineUsed = await colorizeWithCnnOrLab(ctx, width, height);
  }

  const afterUrl = canvas.toDataURL("image/jpeg", 0.9);
  return { beforeUrl, afterUrl, engineUsed };
}

function initIndexPage() {
  const form = document.getElementById("colorizer-form");
  const fileInput = document.getElementById("image-input");
  const modeSelect = document.getElementById("mode-select");
  const submitBtn = document.getElementById("submit-btn");
  const statusMsg = document.getElementById("status-msg");

  if (!form) return;

  modeSelect.addEventListener("change", () => {
    submitBtn.textContent = modeSelect.value === "colorize" ? "Colorize" : "Decolorize";
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      statusMsg.textContent = "Please choose an image file first.";
      return;
    }

    submitBtn.disabled = true;
    statusMsg.textContent = "Processing image in your browser...";

    try {
      const rawDataUrl = await readFileAsDataUrl(file);
      const mode = modeSelect.value;
      const { beforeUrl, afterUrl, engineUsed } = await processImageToDataUrl(rawDataUrl, mode);

      sessionStorage.setItem(
        COLORIZER_STORAGE_KEY,
        JSON.stringify({
          beforeUrl,
          afterUrl,
          mode,
          engineUsed,
          fileName: file.name
        })
      );

      window.location.href = "results.html";
    } catch (err) {
      console.error(err);
      statusMsg.textContent = "Error processing image. Try a smaller image or another format.";
      submitBtn.disabled = false;
    }
  });
}

function initResultsPage() {
  const beforeImg = document.getElementById("before-img");
  const afterImg = document.getElementById("after-img");
  const engineNote = document.getElementById("engine-note");
  const downloadLink = document.getElementById("download-link");
  const emptyNotice = document.getElementById("empty-notice");
  const comparisonGrid = document.getElementById("comparison-grid");

  if (!beforeImg || !afterImg) return;

  const raw = sessionStorage.getItem(COLORIZER_STORAGE_KEY);
  if (!raw) {
    comparisonGrid.style.display = "none";
    if (downloadLink) downloadLink.style.display = "none";
    if (emptyNotice) emptyNotice.style.display = "block";
    return;
  }

  try {
    const payload = JSON.parse(raw);
    beforeImg.src = payload.beforeUrl;
    afterImg.src = payload.afterUrl;

    if (engineNote && payload.engineUsed) {
      engineNote.textContent = `Mode: ${payload.engineUsed}`;
    }

    if (downloadLink && payload.afterUrl) {
      const baseName = (payload.fileName || "image").replace(/\.[^/.]+$/, "");
      downloadLink.href = payload.afterUrl;
      downloadLink.download = `${baseName}_${payload.mode || "converted"}.jpg`;
    }
  } catch (err) {
    console.error(err);
    comparisonGrid.style.display = "none";
    if (emptyNotice) emptyNotice.style.display = "block";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initIndexPage();
  initResultsPage();
});
// =========================================
// COLORIZER — Upload interaction
// =========================================

document.addEventListener("DOMContentLoaded", () => {
  const uploadInput = document.getElementById("image-input");
  const uploadZone = document.querySelector(".upload-zone");
  const uploadTitle = document.querySelector(".upload-title");
  const uploadSubtitle = document.querySelector(".upload-subtitle");

  if (!uploadInput || !uploadZone) return;

  function updateUploadLabel(file) {
    if (!file) return;

    uploadTitle.textContent = file.name;
    uploadSubtitle.textContent = "Your photograph is ready for the lab.";
  }

  uploadInput.addEventListener("change", () => {
    updateUploadLabel(uploadInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(eventName => {
    uploadZone.addEventListener(eventName, event => {
      event.preventDefault();
      uploadZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach(eventName => {
    uploadZone.addEventListener(eventName, event => {
      event.preventDefault();
      uploadZone.classList.remove("dragover");
    });
  });

  uploadZone.addEventListener("drop", event => {
    const files = event.dataTransfer.files;

    if (files.length && files[0].type.startsWith("image/")) {
      uploadInput.files = files;
      updateUploadLabel(files[0]);
    }
  });
});ad image file."));
    reader.readAsDataURL(file);
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image data."));
    img.src = src;
  });
}

function decolorizeImageData(imageData) {
  const d = imageData.data;
  for (let i = 0; i < d.length; i += 4) {
    const gray = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    d[i] = gray;
    d[i + 1] = gray;
    d[i + 2] = gray;
  }
}

/**
 * Converts sRGB [0..255] to CIE Lab (L in [0..100], a, b roughly [-128..127]).
 */
function rgbPixelToLab(r8, g8, b8) {
  let r = r8 / 255;
  let g = g8 / 255;
  let b = b8 / 255;

  r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92;
  g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92;
  b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;

  // sRGB to XYZ (D65)
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;

  const eps = 216 / 24389;
  const kappa = 24389 / 27;

  const fx = x > eps ? Math.cbrt(x) : (kappa * x + 16) / 116;
  const fy = y > eps ? Math.cbrt(y) : (kappa * y + 16) / 116;
  const fz = z > eps ? Math.cbrt(z) : (kappa * z + 16) / 116;

  const L = 116 * fy - 16;
  const a = 500 * (fx - fy);
  const bLab = 200 * (fy - fz);
  return [L, a, bLab];
}

/**
 * Converts CIE Lab (L in [0..100], a, b roughly [-128..127]) back to sRGB [0..255].
 */
function labPixelToRgb(L, a, bLab) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - bLab / 200;

  const eps = 216 / 24389;
  const kappa = 24389 / 27;

  const fx3 = Math.pow(fx, 3);
  const fz3 = Math.pow(fz, 3);

  const xr = fx3 > eps ? fx3 : (116 * fx - 16) / kappa;
  const yr = L > kappa * eps ? Math.pow((L + 16) / 116, 3) : L / kappa;
  const zr = fz3 > eps ? fz3 : (116 * fz - 16) / kappa;

  const X = xr * 0.95047;
  const Y = yr * 1.00000;
  const Z = zr * 1.08883;

  // XYZ to linear sRGB
  let rLin = X *  3.2404542 + Y * -1.5371385 + Z * -0.4985314;
  let gLin = X * -0.9692660 + Y *  1.8760108 + Z *  0.0415560;
  let bLin = X *  0.0556434 + Y * -0.2040259 + Z *  1.0572252;

  const toGamma = (u) => {
    const clamped = Math.max(0, Math.min(1, u));
    return clamped <= 0.0031308
      ? 12.92 * clamped
      : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
  };

  return [
    Math.round(toGamma(rLin) * 255),
    Math.round(toGamma(gLin) * 255),
    Math.round(toGamma(bLin) * 255)
  ];
}

async function getOnnxSession() {
  if (cachedOrtSession) return cachedOrtSession;
  if (typeof ort === "undefined") return null;

  try {
    const resp = await fetch(ONNX_MODEL_PATH, { cache: "force-cache" });
    if (!resp.ok) return null;
    cachedOrtSession = await ort.InferenceSession.create(ONNX_MODEL_PATH, {
      executionProviders: ["wasm"]
    });
    return cachedOrtSession;
  } catch (err) {
    console.warn("ONNX model not loaded; using fallback LAB synthesis:", err);
    return null;
  }
}

/**
 * Runs CNN colorization via ONNX Runtime Web if models/colorizer.onnx is available,
 * otherwise uses local-contrast + LAB chromatic synthesis (never a single flat tint).
 */
async function colorizeWithCnnOrLab(ctx, width, height) {
  const imageData = ctx.getImageData(0, 0, width, height);
  const d = imageData.data;
  const numPixels = width * height;

  // Pad dimensions to multiples of 4 for encoder-decoder CNN stride compatibility
  const padW = (4 - (width % 4)) % 4;
  const padH = (4 - (height % 4)) % 4;
  const netW = width + padW;
  const netH = height + padH;

  const lNormInput = new Float32Array(netW * netH);
  const lRaw = new Float32Array(numPixels);

  for (let y = 0; y < netH; y++) {
    const sy = Math.min(y, height - 1);
    for (let x = 0; x < netW; x++) {
      const sx = Math.min(x, width - 1);
      const idx = (sy * width + sx) * 4;
      const [L] = rgbPixelToLab(d[idx], d[idx + 1], d[idx + 2]);
      const normL = Math.max(-1, Math.min(1, L / 50.0 - 1.0));
      lNormInput[y * netW + x] = normL;
      if (x < width && y < height) {
        lRaw[y * width + x] = L;
      }
    }
  }

  const session = await getOnnxSession();

  if (session) {
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const tensor = new ort.Tensor("float32", lNormInput, [1, 1, netH, netW]);
    const results = await session.run({ [inputName]: tensor });
    const abOut = results[outputName].data; // shape [1, 2, netH, netW] in [-1, 1]
    const planeSize = netH * netW;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const pIdx = y * width + x;
        const netIdx = y * netW + x;
        const aVal = Math.max(-128, Math.min(127, abOut[netIdx] * 128.0));
        const bVal = Math.max(-128, Math.min(127, abOut[planeSize + netIdx] * 128.0));
        const [outR, outG, outB] = labPixelToRgb(lRaw[pIdx], aVal, bVal);
        const rgbaIdx = pIdx * 4;
        d[rgbaIdx] = outR;
        d[rgbaIdx + 1] = outG;
        d[rgbaIdx + 2] = outB;
      }
    }

    ctx.putImageData(imageData, 0, 0);
    return "CNN (ONNX Runtime Web in browser)";
  }

  // Fallback when models/colorizer.onnx has not been exported yet:
  // Estimate local texture/detail vs. smooth background in Lab space for multi-region hue variation
  const detailMap = new Float32Array(numPixels);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx = Math.abs(lRaw[idx + 1] - lRaw[idx - 1]);
      const gy = Math.abs(lRaw[idx + width] - lRaw[idx - width]);
      detailMap[idx] = Math.min(1, (gx + gy) / 35.0);
    }
  }

  for (let i = 0; i < numPixels; i++) {
    const L = lRaw[i];
    const det = detailMap[i];
    const normL = L / 100.0;

    // Bright/smooth upper/open regions lean cooler blue-cyan; textured/mid-dark regions lean warm earth/amber
    const aPred = (det * 16.0 - (1.0 - det) * 7.0) * (1.0 - Math.abs(normL - 0.5) * 0.6);
    const bPred = ((1.0 - normL) * 18.0 - normL * 14.0) * 0.75 + det * 12.0;

    const [outR, outG, outB] = labPixelToRgb(L, aPred, bPred);
    const rgbaIdx = i * 4;
    d[rgbaIdx] = outR;
    d[rgbaIdx + 1] = outG;
    d[rgbaIdx + 2] = outB;
  }

  ctx.putImageData(imageData, 0, 0);
  return "LAB Heuristic Fallback (export models/colorizer.onnx for trained CNN weights)";
}

async function processImageToDataUrl(dataUrl, mode) {
  const img = await loadImage(dataUrl);

  const maxDim = 900;
  let width = img.naturalWidth || img.width;
  let height = img.naturalHeight || img.height;

  if (width > maxDim || height > maxDim) {
    const scale = Math.min(maxDim / width, maxDim / height);
    width = Math.max(4, Math.round(width * scale));
    height = Math.max(4, Math.round(height * scale));
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);

  const beforeUrl = canvas.toDataURL("image/jpeg", 0.9);
  let engineUsed = "Decolorize (Grayscale)";

  if (mode === "decolorize") {
    const imgData = ctx.getImageData(0, 0, width, height);
    decolorizeImageData(imgData);
    ctx.putImageData(imgData, 0, 0);
  } else {
    engineUsed = await colorizeWithCnnOrLab(ctx, width, height);
  }

  const afterUrl = canvas.toDataURL("image/jpeg", 0.9);
  return { beforeUrl, afterUrl, engineUsed };
}

function initIndexPage() {
  const form = document.getElementById("colorizer-form");
  const fileInput = document.getElementById("image-input");
  const modeSelect = document.getElementById("mode-select");
  const submitBtn = document.getElementById("submit-btn");
  const statusMsg = document.getElementById("status-msg");

  if (!form) return;

  modeSelect.addEventListener("change", () => {
    submitBtn.textContent = modeSelect.value === "colorize" ? "Colorize" : "Decolorize";
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      statusMsg.textContent = "Please choose an image file first.";
      return;
    }

    submitBtn.disabled = true;
    statusMsg.textContent = "Processing image in your browser...";

    try {
      const rawDataUrl = await readFileAsDataUrl(file);
      const mode = modeSelect.value;
      const { beforeUrl, afterUrl, engineUsed } = await processImageToDataUrl(rawDataUrl, mode);

      sessionStorage.setItem(
        COLORIZER_STORAGE_KEY,
        JSON.stringify({
          beforeUrl,
          afterUrl,
          mode,
          engineUsed,
          fileName: file.name
        })
      );

      window.location.href = "results.html";
    } catch (err) {
      console.error(err);
      statusMsg.textContent = "Error processing image. Try a smaller image or another format.";
      submitBtn.disabled = false;
    }
  });
}

function initResultsPage() {
  const beforeImg = document.getElementById("before-img");
  const afterImg = document.getElementById("after-img");
  const engineNote = document.getElementById("engine-note");
  const downloadLink = document.getElementById("download-link");
  const emptyNotice = document.getElementById("empty-notice");
  const comparisonGrid = document.getElementById("comparison-grid");

  if (!beforeImg || !afterImg) return;

  const raw = sessionStorage.getItem(COLORIZER_STORAGE_KEY);
  if (!raw) {
    comparisonGrid.style.display = "none";
    if (downloadLink) downloadLink.style.display = "none";
    if (emptyNotice) emptyNotice.style.display = "block";
    return;
  }

  try {
    const payload = JSON.parse(raw);
    beforeImg.src = payload.beforeUrl;
    afterImg.src = payload.afterUrl;

    if (engineNote && payload.engineUsed) {
      engineNote.textContent = `Mode: ${payload.engineUsed}`;
    }

    if (downloadLink && payload.afterUrl) {
      const baseName = (payload.fileName || "image").replace(/\.[^/.]+$/, "");
      downloadLink.href = payload.afterUrl;
      downloadLink.download = `${baseName}_${payload.mode || "converted"}.jpg`;
    }
  } catch (err) {
    console.error(err);
    comparisonGrid.style.display = "none";
    if (emptyNotice) emptyNotice.style.display = "block";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initIndexPage();
  initResultsPage();
});
