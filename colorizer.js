const COLORIZER_STORAGE_KEY = "colorizer_session_v1";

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

/**
 * Decolorizes an image into grayscale (luminance preserved).
 */
function decolorizeCanvas(ctx, width, height) {
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const gray = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    data[i] = gray;
    data[i + 1] = gray;
    data[i + 2] = gray;
  }

  ctx.putImageData(imageData, 0, 0);
}

/**
 * Client-side colorizer fallback for static GitHub Pages hosting:
 * Converts luminance into a warm/natural palette across shadows, midtones, and highlights.
 * Replace or extend this function with a browser ML model (e.g. ONNX / TF.js) when desired.
 */
function colorizeCanvas(ctx, width, height, palette = "warm_vintage") {
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;

  const palettes = {
    warm_vintage: {
      shadow: [28, 36, 52],     // deep slate-indigo shadows
      midtone: [176, 128, 86],  // warm ochre/terracotta midtones
      highlight: [246, 232, 198] // soft sunlit cream highlights
    },
    ocean_breeze: {
      shadow: [18, 42, 66],     // deep sea navy
      midtone: [56, 148, 168],  // coastal teal-blue
      highlight: [232, 244, 240] // bright seafoam/sand
    },
    botanical: {
      shadow: [24, 44, 32],     // deep forest shadow
      midtone: [98, 142, 76],   // natural foliage green
      highlight: [244, 236, 196] // warm daylight
    }
  };

  const p = palettes[palette] || palettes.warm_vintage;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];

    // Extract luminance in [0, 1]
    const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;

    let outR, outG, outB;
    if (lum < 0.5) {
      const t = lum / 0.5;
      outR = p.shadow[0] + (p.midtone[0] - p.shadow[0]) * t;
      outG = p.shadow[1] + (p.midtone[1] - p.shadow[1]) * t;
      outB = p.shadow[2] + (p.midtone[2] - p.shadow[2]) * t;
    } else {
      const t = (lum - 0.5) / 0.5;
      outR = p.midtone[0] + (p.highlight[0] - p.midtone[0]) * t;
      outG = p.midtone[1] + (p.highlight[1] - p.midtone[1]) * t;
      outB = p.midtone[2] + (p.highlight[2] - p.midtone[2]) * t;
    }

    // Subtle saturation boost while preserving tonal structure
    const avg = (outR + outG + outB) / 3;
    const sat = 1.18;
    data[i] = Math.max(0, Math.min(255, Math.round(avg + (outR - avg) * sat)));
    data[i + 1] = Math.max(0, Math.min(255, Math.round(avg + (outG - avg) * sat)));
    data[i + 2] = Math.max(0, Math.min(255, Math.round(avg + (outB - avg) * sat)));
  }

  ctx.putImageData(imageData, 0, 0);
}

async function processImageToDataUrl(dataUrl, mode, palette) {
  const img = await loadImage(dataUrl);

  // Cap max dimension slightly for fast browser processing & sessionStorage reliability
  const maxDim = 1400;
  let width = img.naturalWidth || img.width;
  let height = img.naturalHeight || img.height;

  if (width > maxDim || height > maxDim) {
    const scale = Math.min(maxDim / width, maxDim / height);
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);

  const beforeUrl = canvas.toDataURL("image/jpeg", 0.92);

  if (mode === "decolorize") {
    decolorizeCanvas(ctx, width, height);
  } else {
    colorizeCanvas(ctx, width, height, palette);
  }

  const afterUrl = canvas.toDataURL("image/jpeg", 0.92);
  return { beforeUrl, afterUrl };
}

function initIndexPage() {
  const form = document.getElementById("colorizer-form");
  const fileInput = document.getElementById("image-input");
  const modeSelect = document.getElementById("mode-select");
  const paletteSelect = document.getElementById("palette-select");
  const paletteGroup = document.getElementById("palette-group");
  const submitBtn = document.getElementById("submit-btn");
  const statusMsg = document.getElementById("status-msg");

  if (!form) return;

  function syncControls() {
    const isColorize = modeSelect.value === "colorize";
    paletteGroup.style.display = isColorize ? "flex" : "none";
    submitBtn.textContent = isColorize ? "Colorize" : "Decolorize";
  }

  modeSelect.addEventListener("change", syncControls);
  syncControls();

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      statusMsg.textContent = "Please choose an image file first.";
      return;
    }

    submitBtn.disabled = true;
    statusMsg.textContent = "Converting your image...";

    try {
      const rawDataUrl = await readFileAsDataUrl(file);
      const mode = modeSelect.value;
      const palette = paletteSelect.value;
      const { beforeUrl, afterUrl } = await processImageToDataUrl(rawDataUrl, mode, palette);

      sessionStorage.setItem(
        COLORIZER_STORAGE_KEY,
        JSON.stringify({
          beforeUrl,
          afterUrl,
          mode,
          palette,
          fileName: file.name
        })
      );

      window.location.href = "results.html";
    } catch (err) {
      console.error(err);
      statusMsg.textContent = "Something went wrong processing that image. Try another file.";
      submitBtn.disabled = false;
    }
  });
}

function initResultsPage() {
  const beforeImg = document.getElementById("before-img");
  const afterImg = document.getElementById("after-img");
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
