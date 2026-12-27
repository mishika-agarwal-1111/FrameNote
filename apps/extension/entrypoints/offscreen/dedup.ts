export interface DedupConfig {
  diffThreshold: number;
  settleDurationMs: number;
  maxPendingDurationMs: number;
  sampleWidth: number;
  sampleHeight: number;
  stabilityRatio: number;
}

export interface DedupFrameInput {
  grayscale: Uint8Array;
  nowMs: number;
  forceSnap?: boolean;
}

export interface DedupDecision {
  status: 'unchanged' | 'settling' | 'locked';
  diffScore: number;
  pixelDelta: number;
  histogramDelta: number;
  settledForMs: number;
}

export interface FrameDiffResult {
  pixelDelta: number;
  histogramDelta: number;
  changedCellRatio: number;
  combinedDelta: number;
}

export const DEFAULT_DEDUP_CONFIG: DedupConfig = {
  diffThreshold: 0.03,
  settleDurationMs: 1600,
  maxPendingDurationMs: 8000,
  sampleWidth: 64,
  sampleHeight: 36,
  stabilityRatio: 0.45,
};

const HISTOGRAM_BINS = 16;
const PIXEL_WEIGHT = 0.65;
const HISTOGRAM_WEIGHT = 0.35;
const CELL_CHANGE_THRESHOLD = 8;
const CHANGED_CELL_BOOST = 1.8;

/**
 * Downsample an RGBA image buffer to a compact grayscale grid using Rec.709 luminance
 * and area-box averaging (falling back to nearest pixel when upsampling).
 */
export function downsampleToGrayscale(
  rgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number = DEFAULT_DEDUP_CONFIG.sampleWidth,
  dstHeight: number = DEFAULT_DEDUP_CONFIG.sampleHeight,
): Uint8Array {
  const safeDstW = Math.max(0, Math.floor(dstWidth));
  const safeDstH = Math.max(0, Math.floor(dstHeight));
  const out = new Uint8Array(safeDstW * safeDstH);

  if (safeDstW === 0 || safeDstH === 0 || srcWidth <= 0 || srcHeight <= 0) {
    return out;
  }

  const maxAvailablePixels = Math.floor(rgba.length / 4);
  if (maxAvailablePixels === 0) {
    return out;
  }

  const scaleX = srcWidth / safeDstW;
  const scaleY = srcHeight / safeDstH;

  for (let dy = 0; dy < safeDstH; dy++) {
    let syStart = Math.floor(dy * scaleY);
    let syEnd = Math.floor((dy + 1) * scaleY);
    if (syEnd <= syStart) {
      syStart = Math.min(srcHeight - 1, Math.floor((dy + 0.5) * scaleY));
      syEnd = syStart + 1;
    }
    syStart = Math.max(0, Math.min(srcHeight - 1, syStart));
    syEnd = Math.max(syStart + 1, Math.min(srcHeight, syEnd));

    const dstRowOffset = dy * safeDstW;

    for (let dx = 0; dx < safeDstW; dx++) {
      let sxStart = Math.floor(dx * scaleX);
      let sxEnd = Math.floor((dx + 1) * scaleX);
      if (sxEnd <= sxStart) {
        sxStart = Math.min(srcWidth - 1, Math.floor((dx + 0.5) * scaleX));
        sxEnd = sxStart + 1;
      }
      sxStart = Math.max(0, Math.min(srcWidth - 1, sxStart));
      sxEnd = Math.max(sxStart + 1, Math.min(srcWidth, sxEnd));

      let sumLum = 0;
      let count = 0;

      for (let sy = syStart; sy < syEnd; sy++) {
        const srcRowOffset = sy * srcWidth;
        for (let sx = sxStart; sx < sxEnd; sx++) {
          const pixelIndex = srcRowOffset + sx;
          if (pixelIndex >= maxAvailablePixels) continue;
          const offset = pixelIndex * 4;
          const r = rgba[offset];
          const g = rgba[offset + 1];
          const b = rgba[offset + 2];
          sumLum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
          count++;
        }
      }

      if (count > 0) {
        const lum = Math.round(sumLum / count);
        out[dstRowOffset + dx] = lum < 0 ? 0 : lum > 255 ? 255 : lum;
      }
    }
  }

  return out;
}

/**
 * Compute normalized visual difference between two equal-sized grayscale buffers.
 * Combines pixel-wise mean absolute difference with a 16-bin histogram L1/2 delta.
 */
export function computeFrameDiff(prev: Uint8Array, next: Uint8Array): FrameDiffResult {
  const len = Math.min(prev.length, next.length);
  if (len === 0) {
    if (prev.length === next.length) {
      return { pixelDelta: 0, histogramDelta: 0, changedCellRatio: 0, combinedDelta: 0 };
    }
    return { pixelDelta: 1, histogramDelta: 1, changedCellRatio: 1, combinedDelta: 1 };
  }

  let absDiffSum = 0;
  let changedCells = 0;
  const histPrev = new Uint32Array(HISTOGRAM_BINS);
  const histNext = new Uint32Array(HISTOGRAM_BINS);

  for (let i = 0; i < len; i++) {
    const a = prev[i];
    const b = next[i];
    const diff = Math.abs(a - b);
    absDiffSum += diff;
    if (diff >= CELL_CHANGE_THRESHOLD) {
      changedCells++;
    }
    histPrev[a >> 4]++;
    histNext[b >> 4]++;
  }

  const pixelDelta = Math.min(1, Math.max(0, absDiffSum / (len * 255)));
  const changedCellRatio = Math.min(1, Math.max(0, changedCells / len));

  let histL1 = 0;
  for (let bin = 0; bin < HISTOGRAM_BINS; bin++) {
    histL1 += Math.abs(histPrev[bin] - histNext[bin]);
  }
  const histogramDelta = Math.min(1, Math.max(0, histL1 / (2 * len)));

  const globalDelta = PIXEL_WEIGHT * pixelDelta + HISTOGRAM_WEIGHT * histogramDelta;
  const combinedDelta = Math.min(
    1,
    Math.max(0, Math.max(globalDelta, changedCellRatio * CHANGED_CELL_BOOST)),
  );

  return { pixelDelta, histogramDelta, changedCellRatio, combinedDelta };
}

/**
 * Pure deterministic frame deduplicator with a settle/debounce window.
 * Filters out animations, scrolling code, cursor jitter, and mid-transition frames.
 */
export class FrameDeduplicator {
  private config: DedupConfig;
  private lastCommitted: Uint8Array | null = null;
  private pendingCandidate: Uint8Array | null = null;
  private pendingSinceMs: number | null = null;
  private changeStartedAtMs: number | null = null;

  constructor(config?: Partial<DedupConfig>) {
    this.config = { ...DEFAULT_DEDUP_CONFIG };
    if (config) {
      this.updateConfig(config);
    }
  }

  updateConfig(partial: Partial<DedupConfig>): void {
    if (typeof partial.diffThreshold === 'number' && Number.isFinite(partial.diffThreshold)) {
      this.config.diffThreshold = Math.min(1, Math.max(0, partial.diffThreshold));
    }
    if (typeof partial.settleDurationMs === 'number' && Number.isFinite(partial.settleDurationMs)) {
      this.config.settleDurationMs = Math.max(0, partial.settleDurationMs);
    }
    if (
      typeof partial.maxPendingDurationMs === 'number' &&
      Number.isFinite(partial.maxPendingDurationMs)
    ) {
      this.config.maxPendingDurationMs = Math.max(0, partial.maxPendingDurationMs);
    }
    if (typeof partial.sampleWidth === 'number' && Number.isFinite(partial.sampleWidth)) {
      this.config.sampleWidth = Math.max(1, Math.floor(partial.sampleWidth));
    }
    if (typeof partial.sampleHeight === 'number' && Number.isFinite(partial.sampleHeight)) {
      this.config.sampleHeight = Math.max(1, Math.floor(partial.sampleHeight));
    }
    if (typeof partial.stabilityRatio === 'number' && Number.isFinite(partial.stabilityRatio)) {
      this.config.stabilityRatio = Math.min(2, Math.max(0, partial.stabilityRatio));
    }
  }

  getConfig(): Readonly<DedupConfig> {
    return { ...this.config };
  }

  reset(): void {
    this.lastCommitted = null;
    this.pendingCandidate = null;
    this.pendingSinceMs = null;
    this.changeStartedAtMs = null;
  }

  evaluate(input: DedupFrameInput): DedupDecision {
    const { grayscale, nowMs, forceSnap } = input;

    // First frame ever: commit immediately so the session starts with context.
    if (this.lastCommitted === null) {
      this.lastCommitted = grayscale.slice();
      this.pendingCandidate = null;
      this.pendingSinceMs = null;
      this.changeStartedAtMs = null;
      return {
        status: 'locked',
        diffScore: 1,
        pixelDelta: 1,
        histogramDelta: 1,
        settledForMs: 0,
      };
    }

    const diffVsCommitted = computeFrameDiff(this.lastCommitted, grayscale);

    // Manual snap bypasses both diff threshold and settle window.
    if (forceSnap) {
      this.lastCommitted = grayscale.slice();
      this.pendingCandidate = null;
      this.pendingSinceMs = null;
      this.changeStartedAtMs = null;
      return {
        status: 'locked',
        diffScore: diffVsCommitted.combinedDelta,
        pixelDelta: diffVsCommitted.pixelDelta,
        histogramDelta: diffVsCommitted.histogramDelta,
        settledForMs: 0,
      };
    }

    // No meaningful change from last committed keyframe.
    if (diffVsCommitted.combinedDelta < this.config.diffThreshold) {
      this.pendingCandidate = null;
      this.pendingSinceMs = null;
      this.changeStartedAtMs = null;
      return {
        status: 'unchanged',
        diffScore: diffVsCommitted.combinedDelta,
        pixelDelta: diffVsCommitted.pixelDelta,
        histogramDelta: diffVsCommitted.histogramDelta,
        settledForMs: 0,
      };
    }

    if (this.changeStartedAtMs === null) {
      this.changeStartedAtMs = nowMs;
    }

    // Commit if continuous live-typing exceeds maxPendingDurationMs so code updates keep arriving.
    const totalPendingMs = Math.max(0, nowMs - this.changeStartedAtMs);
    if (
      this.config.maxPendingDurationMs > 0 &&
      totalPendingMs >= this.config.maxPendingDurationMs
    ) {
      this.lastCommitted = grayscale.slice();
      this.pendingCandidate = null;
      this.pendingSinceMs = null;
      this.changeStartedAtMs = null;
      return {
        status: 'locked',
        diffScore: diffVsCommitted.combinedDelta,
        pixelDelta: diffVsCommitted.pixelDelta,
        histogramDelta: diffVsCommitted.histogramDelta,
        settledForMs: totalPendingMs,
      };
    }

    // Changed from committed: verify visual stability before committing.
    const stabilityThreshold = this.config.diffThreshold * this.config.stabilityRatio;
    const shouldStartNewCandidate =
      this.pendingCandidate === null ||
      this.pendingSinceMs === null ||
      computeFrameDiff(this.pendingCandidate, grayscale).combinedDelta >= stabilityThreshold;

    if (shouldStartNewCandidate) {
      this.pendingCandidate = grayscale.slice();
      this.pendingSinceMs = nowMs;
      return {
        status: 'settling',
        diffScore: diffVsCommitted.combinedDelta,
        pixelDelta: diffVsCommitted.pixelDelta,
        histogramDelta: diffVsCommitted.histogramDelta,
        settledForMs: 0,
      };
    }

    const settledForMs = Math.max(0, nowMs - (this.pendingSinceMs as number));
    if (settledForMs >= this.config.settleDurationMs) {
      this.lastCommitted = grayscale.slice();
      this.pendingCandidate = null;
      this.pendingSinceMs = null;
      this.changeStartedAtMs = null;
      return {
        status: 'locked',
        diffScore: diffVsCommitted.combinedDelta,
        pixelDelta: diffVsCommitted.pixelDelta,
        histogramDelta: diffVsCommitted.histogramDelta,
        settledForMs,
      };
    }

    return {
      status: 'settling',
      diffScore: diffVsCommitted.combinedDelta,
      pixelDelta: diffVsCommitted.pixelDelta,
      histogramDelta: diffVsCommitted.histogramDelta,
      settledForMs,
    };
  }
}

export const SLIDE_ANCHOR_WIDTH = 96;
export const SLIDE_ANCHOR_HEIGHT = 24;
export const SLIDE_ANCHOR_TOP_FRACTION = 0.38;
const ANCHOR_STRIPS = 6;
const ANCHOR_BEST_STRIPS = 4;

export interface SlideAnchorComparison {
  stripDelta: number;
  edgeDelta: number;
  combined: number;
}

function bytesToBase64Pure(bytes: Uint8Array): string {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    const triplet = (b0 << 16) | (b1 << 8) | b2;
    out += alphabet[(triplet >> 18) & 0x3f];
    out += alphabet[(triplet >> 12) & 0x3f];
    out += i + 1 < bytes.length ? alphabet[(triplet >> 6) & 0x3f] : '=';
    out += i + 2 < bytes.length ? alphabet[triplet & 0x3f] : '=';
  }
  return out;
}

function base64ToBytesPure(b64: string): Uint8Array | null {
  const cleaned = b64.replace(/\s+/g, '');
  if (!cleaned) return null;
  if (typeof atob === 'function') {
    try {
      const bin = atob(cleaned);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    } catch {
      return null;
    }
  }
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const lookup = new Int8Array(128).fill(-1);
  for (let i = 0; i < alphabet.length; i++) lookup[alphabet.charCodeAt(i)] = i;
  const len = cleaned.length;
  if (len % 4 !== 0) return null;
  const pad = cleaned.endsWith('==') ? 2 : cleaned.endsWith('=') ? 1 : 0;
  const out = new Uint8Array((len / 4) * 3 - pad);
  let outIdx = 0;
  for (let i = 0; i < len; i += 4) {
    const c0 = lookup[cleaned.charCodeAt(i)] ?? -1;
    const c1 = lookup[cleaned.charCodeAt(i + 1)] ?? -1;
    const c2 = cleaned[i + 2] === '=' ? 0 : (lookup[cleaned.charCodeAt(i + 2)] ?? -1);
    const c3 = cleaned[i + 3] === '=' ? 0 : (lookup[cleaned.charCodeAt(i + 3)] ?? -1);
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) return null;
    const triplet = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (outIdx < out.length) out[outIdx++] = (triplet >> 16) & 0xff;
    if (outIdx < out.length) out[outIdx++] = (triplet >> 8) & 0xff;
    if (outIdx < out.length) out[outIdx++] = triplet & 0xff;
  }
  return out;
}

/**
 * Extracts a compact base64 visual anchor from the top 38% (question banner / header)
 * of a grayscale frame so repeated updates to the same slide stay tied to one card.
 */
export function extractSlideAnchor(
  grayscale: Uint8Array,
  srcWidth: number,
  srcHeight: number,
): string {
  const out = new Uint8Array(SLIDE_ANCHOR_WIDTH * SLIDE_ANCHOR_HEIGHT);
  if (srcWidth <= 0 || srcHeight <= 0 || grayscale.length === 0) {
    return bytesToBase64Pure(out);
  }

  const cropH = Math.max(1, Math.round(srcHeight * SLIDE_ANCHOR_TOP_FRACTION));
  const scaleX = srcWidth / SLIDE_ANCHOR_WIDTH;
  const scaleY = cropH / SLIDE_ANCHOR_HEIGHT;

  for (let dy = 0; dy < SLIDE_ANCHOR_HEIGHT; dy++) {
    let sy0 = Math.floor(dy * scaleY);
    let sy1 = Math.floor((dy + 1) * scaleY);
    if (sy1 <= sy0) sy1 = Math.min(cropH, sy0 + 1);
    for (let dx = 0; dx < SLIDE_ANCHOR_WIDTH; dx++) {
      let sx0 = Math.floor(dx * scaleX);
      let sx1 = Math.floor((dx + 1) * scaleX);
      if (sx1 <= sx0) sx1 = Math.min(srcWidth, sx0 + 1);
      let sum = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOff = sy * srcWidth;
        for (let sx = sx0; sx < sx1; sx++) {
          const idx = rowOff + sx;
          if (idx < grayscale.length) {
            sum += grayscale[idx];
            count++;
          }
        }
      }
      out[dy * SLIDE_ANCHOR_WIDTH + dx] = count > 0 ? Math.round(sum / count) : 0;
    }
  }

  return bytesToBase64Pure(out);
}

/**
 * Compares two slide anchors across 6 vertical strips, keeping the best 4 strips
 * so an instructor's head/hand blocking part of the banner doesn't break same-slide matching,
 * while horizontal edge gradients still detect different question text inside the same template.
 */
export function compareSlideAnchors(
  anchorA: string | undefined,
  anchorB: string | undefined,
): SlideAnchorComparison | null {
  if (!anchorA || !anchorB) return null;
  const a = base64ToBytesPure(anchorA);
  const b = base64ToBytesPure(anchorB);
  const expected = SLIDE_ANCHOR_WIDTH * SLIDE_ANCHOR_HEIGHT;
  if (!a || !b || a.length !== expected || b.length !== expected) {
    return null;
  }

  const stripW = SLIDE_ANCHOR_WIDTH / ANCHOR_STRIPS;
  const strips: Array<{ lum: number; edge: number; score: number }> = [];

  for (let s = 0; s < ANCHOR_STRIPS; s++) {
    const xStart = s * stripW;
    const xEnd = xStart + stripW;
    let lumSum = 0;
    let lumCount = 0;
    let edgeSum = 0;
    let edgeActiveCount = 0;

    for (let y = 0; y < SLIDE_ANCHOR_HEIGHT; y++) {
      const rowOff = y * SLIDE_ANCHOR_WIDTH;
      for (let x = xStart; x < xEnd; x++) {
        const idx = rowOff + x;
        lumSum += Math.abs(a[idx] - b[idx]);
        lumCount++;
        const hasDx = x + 1 < xEnd;
        const hasDy = y + 1 < SLIDE_ANCHOR_HEIGHT;
        if (hasDx || hasDy) {
          const dxA = hasDx ? a[idx + 1] - a[idx] : 0;
          const dxB = hasDx ? b[idx + 1] - b[idx] : 0;
          const dyA = hasDy ? a[idx + SLIDE_ANCHOR_WIDTH] - a[idx] : 0;
          const dyB = hasDy ? b[idx + SLIDE_ANCHOR_WIDTH] - b[idx] : 0;
          if (
            Math.abs(dxA) >= 6 ||
            Math.abs(dxB) >= 6 ||
            Math.abs(dyA) >= 6 ||
            Math.abs(dyB) >= 6
          ) {
            edgeSum += (Math.abs(dxA - dxB) + Math.abs(dyA - dyB)) * 0.5;
            edgeActiveCount++;
          }
        }
      }
    }

    const lum = lumSum / (lumCount * 255);
    const edge = edgeActiveCount >= 8 ? Math.min(1, edgeSum / (edgeActiveCount * 255)) : 0;
    const score = 0.35 * lum + 0.65 * edge;
    strips.push({ lum, edge, score });
  }

  strips.sort((x, y) => x.score - y.score);
  const best = strips.slice(0, ANCHOR_BEST_STRIPS);
  const stripDelta = best.reduce((acc, s) => acc + s.lum, 0) / best.length;
  const edgeDelta = best.reduce((acc, s) => acc + s.edge, 0) / best.length;
  const combined = best.reduce((acc, s) => acc + s.score, 0) / best.length;

  return { stripDelta, edgeDelta, combined };
}
