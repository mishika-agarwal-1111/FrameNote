import { compareSlideAnchors } from '../entrypoints/offscreen/dedup';
import type {
  AudioNoteSegment,
  CodeSnippet,
  FrameContentCategory,
  StudyCard,
} from './types';

export interface CardMergeCandidate {
  frameHash: string;
  category: FrameContentCategory;
  title: string;
  markdown: string;
  codeBlocks: CodeSnippet[];
  latexBlocks: string[];
  rawOcrText: string;
  timestampSec: number;
  slideAnchor?: string;
  problemStatement?: string;
}

const ANCHOR_PRE_MATCH_MAX = 0.11;
const ANCHOR_STRICT_MATCH_MAX = 0.085;

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'your', 'will',
  'are', 'was', 'were', 'have', 'has', 'had', 'not', 'but', 'can', 'then',
  'than', 'find', 'given', 'value', 'code', 'java', 'python', 'cpp', 'math',
  'algorithm', 'implementation', 'solution', 'step', 'problem', 'frame',
]);

function extractContentTokens(
  card: Pick<CardMergeCandidate, 'title' | 'markdown' | 'codeBlocks' | 'latexBlocks' | 'rawOcrText'>,
): Set<string> {
  const combined = [
    card.title,
    card.markdown,
    ...card.codeBlocks.map((b) => b.code),
    ...card.latexBlocks,
    card.rawOcrText,
  ]
    .join(' ')
    .toLowerCase();

  const matches = combined.match(/[a-z_][a-z0-9_]{1,}|\d+/g) ?? [];
  const tokens = new Set<string>();
  for (const raw of matches) {
    if (raw.length < 2) continue;
    if (STOP_WORDS.has(raw)) continue;
    tokens.add(raw);
  }
  return tokens;
}

function extractStatementTokens(statement: string): Set<string> {
  const cleaned = statement
    .toLowerCase()
    .replace(/\\(?:vec|hat|text|mathbf|mathrm|left|right)\b/g, ' ')
    .replace(/[{}$^_\\]/g, ' ');
  const matches = cleaned.match(/[a-z0-9]+/g) ?? [];
  const tokens = new Set<string>();
  for (const t of matches) {
    if (t.length === 1 && !/^\d$/.test(t)) continue;
    if (STOP_WORDS.has(t)) continue;
    tokens.add(t);
  }
  return tokens;
}

function extractTitleTokens(title: string): Set<string> {
  const matches = title.toLowerCase().match(/[a-z0-9_]{2,}/g) ?? [];
  const tokens = new Set<string>();
  for (const t of matches) {
    if (!STOP_WORDS.has(t)) tokens.add(t);
  }
  return tokens;
}

function setOverlap(a: Set<string>, b: Set<string>): {
  intersection: number;
  containment: number;
  jaccard: number;
} {
  if (a.size === 0 || b.size === 0) {
    return { intersection: 0, containment: 0, jaccard: 0 };
  }
  let intersection = 0;
  for (const item of a) {
    if (b.has(item)) intersection++;
  }
  const containment = intersection / a.size;
  const union = a.size + b.size - intersection;
  const jaccard = union > 0 ? intersection / union : 0;
  return { intersection, containment, jaccard };
}

function compareProblemStatements(
  prevStatement: string | undefined,
  nextStatement: string | undefined,
): 'same' | 'different' | 'unknown' {
  const a = prevStatement?.trim();
  const b = nextStatement?.trim();
  if (!a || !b) return 'unknown';

  const normA = a.toLowerCase().replace(/\s+/g, ' ');
  const normB = b.toLowerCase().replace(/\s+/g, ' ');
  if (normA === normB) return 'same';

  const tokensA = extractStatementTokens(a);
  const tokensB = extractStatementTokens(b);
  if (tokensA.size === 0 || tokensB.size === 0) return 'unknown';

  const overlap = setOverlap(tokensA, tokensB);
  if (overlap.jaccard >= 0.45 || (overlap.containment >= 0.6 && overlap.intersection >= 3)) {
    return 'same';
  }
  if (overlap.jaccard < 0.25 && overlap.containment < 0.35) {
    return 'different';
  }
  return 'unknown';
}

function areCategoryFamiliesCompatible(
  prevCat: FrameContentCategory,
  nextCat: FrameContentCategory,
): boolean {
  if (prevCat === nextCat) return true;
  if (prevCat === 'mixed' && (nextCat === 'code' || nextCat === 'math')) return true;
  if (nextCat === 'mixed' && (prevCat === 'code' || prevCat === 'math')) return true;
  return false;
}

function getPrimaryCodeLanguage(codeBlocks: CodeSnippet[]): string | null {
  const lang = codeBlocks[0]?.language?.trim().toLowerCase();
  if (!lang || lang === 'text') return null;
  return lang;
}

function dedupeAudioNotes(
  prevNotes: AudioNoteSegment[],
  nextNotes: AudioNoteSegment[],
): AudioNoteSegment[] {
  const seen = new Set<string>();
  const merged: AudioNoteSegment[] = [];
  for (const note of [...prevNotes, ...nextNotes]) {
    const key = `${Math.round(note.startSec)}:${Math.round(note.endSec)}:${note.text.trim()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(note);
  }
  return merged;
}

function sortCardsMostRecentFirst(cards: StudyCard[]): StudyCard[] {
  return [...cards].sort((a, b) => {
    if (b.capturedAt !== a.capturedAt) return b.capturedAt - a.capturedAt;
    return b.timestampSec - a.timestampSec;
  });
}

/**
 * Returns the most recently captured card (tie-breaking by highest video timestamp).
 */
export function getLatestCard(cards: StudyCard[]): StudyCard | null {
  if (cards.length === 0) return null;
  return sortCardsMostRecentFirst(cards)[0] ?? null;
}

/**
 * Pre-Vision lookup: finds the existing non-edited card whose top-banner slide anchor
 * best matches the incoming frame (tolerating partial instructor occlusion).
 */
export function findMatchingSlideCardByAnchor(
  cards: StudyCard[],
  slideAnchor: string | undefined,
): StudyCard | null {
  if (!slideAnchor) return null;
  let bestCard: StudyCard | null = null;
  let bestScore = Infinity;

  for (const card of sortCardsMostRecentFirst(cards)) {
    if (card.provenance === 'edited' || !card.slideAnchor) continue;
    const cmp = compareSlideAnchors(card.slideAnchor, slideAnchor);
    if (cmp && cmp.combined <= ANCHOR_PRE_MATCH_MAX && cmp.combined < bestScore) {
      bestScore = cmp.combined;
      bestCard = card;
    }
  }

  return bestCard;
}

/**
 * Determines whether a newly captured frame continues the given card.
 */
export function shouldMergeIntoCard(
  prev: StudyCard,
  next: CardMergeCandidate,
  diffScore?: number,
): boolean {
  // Never overwrite cards manually edited by the user.
  if (prev.provenance === 'edited') {
    return false;
  }

  // Exact duplicate frame always merges in-place.
  if (prev.frameHash && prev.frameHash === next.frameHash) {
    return true;
  }

  // Semantic problemStatement comparison takes priority over raw pixel diff.
  const statementMatch = compareProblemStatements(prev.problemStatement, next.problemStatement);
  if (statementMatch === 'same') {
    return true;
  }
  if (statementMatch === 'different') {
    return false;
  }

  // Visual top-banner slide anchor catches same slide even when instructor walks/writes across full frame.
  const anchorCmp = compareSlideAnchors(prev.slideAnchor, next.slideAnchor);
  if (anchorCmp && anchorCmp.combined <= ANCHOR_STRICT_MATCH_MAX) {
    return true;
  }

  const prevTokens = extractContentTokens(prev);
  const nextTokens = extractContentTokens(next);
  const tokenStats = setOverlap(prevTokens, nextTokens);

  const compatibleFamily = areCategoryFamiliesCompatible(prev.category, next.category);
  if (!compatibleFamily) {
    // Only merge across incompatible categories if the body text is strongly identical.
    return tokenStats.containment >= 0.5 && tokenStats.intersection >= 4;
  }

  const titleStats = setOverlap(
    extractTitleTokens(prev.title),
    extractTitleTokens(next.title),
  );

  // Previous code/derivation is still on screen with new lines/steps added.
  if (tokenStats.containment >= 0.38 && tokenStats.intersection >= 3) {
    return true;
  }

  if (tokenStats.jaccard >= 0.25 && tokenStats.intersection >= 3) {
    return true;
  }

  if (
    titleStats.jaccard >= 0.5 &&
    titleStats.intersection >= 2 &&
    (diffScore === undefined || diffScore < 0.45)
  ) {
    return true;
  }

  const prevLang = getPrimaryCodeLanguage(prev.codeBlocks);
  const nextLang = getPrimaryCodeLanguage(next.codeBlocks);
  if (
    prevLang &&
    nextLang &&
    prevLang === nextLang &&
    typeof diffScore === 'number' &&
    diffScore < 0.35
  ) {
    return true;
  }

  const bothMathFamily =
    (prev.category === 'math' || prev.category === 'mixed') &&
    (next.category === 'math' || next.category === 'mixed');
  if (bothMathFamily && typeof diffScore === 'number' && diffScore < 0.3) {
    return true;
  }

  return false;
}

/**
 * Scans ALL non-edited cards in the session (most recent first) to enforce
 * 1 slide = 1 card, even if the instructor walks across the frame or revisits an earlier slide.
 */
export function findMatchingSlideCard(
  cards: StudyCard[],
  next: CardMergeCandidate,
  diffScore?: number,
): StudyCard | null {
  const ordered = sortCardsMostRecentFirst(cards).filter(
    (card) => card.provenance !== 'edited',
  );
  if (ordered.length === 0) return null;

  // 1. Exact frameHash match
  if (next.frameHash) {
    const exact = ordered.find((card) => card.frameHash === next.frameHash);
    if (exact) return exact;
  }

  // 2. Semantic problemStatement match across entire session (ignores raw diffScore)
  if (next.problemStatement?.trim()) {
    const semanticMatch = ordered.find(
      (card) => compareProblemStatements(card.problemStatement, next.problemStatement) === 'same',
    );
    if (semanticMatch) return semanticMatch;
  }

  // 3. Visual slide anchor match across entire session (unless problemStatement explicitly contradicts)
  if (next.slideAnchor) {
    let bestAnchorCard: StudyCard | null = null;
    let bestAnchorScore = Infinity;
    for (const card of ordered) {
      if (!card.slideAnchor) continue;
      if (compareProblemStatements(card.problemStatement, next.problemStatement) === 'different') {
        continue;
      }
      const cmp = compareSlideAnchors(card.slideAnchor, next.slideAnchor);
      if (cmp && cmp.combined <= ANCHOR_STRICT_MATCH_MAX && cmp.combined < bestAnchorScore) {
        bestAnchorScore = cmp.combined;
        bestAnchorCard = card;
      }
    }
    if (bestAnchorCard) return bestAnchorCard;
  }

  // 4. Fallback token/category/title continuation check across cards
  for (const card of ordered) {
    if (shouldMergeIntoCard(card, next, diffScore)) {
      return card;
    }
  }

  return null;
}

/**
 * Determines whether a captured frame should be converted via Vision AI in the background
 * before updating the UI, keeping the last finished readable card visible instead of
 * flashing or overwriting it with raw local OCR.
 */
export function shouldConvertFrameInBackground(params: {
  autoEscalateVision: boolean;
  ocrNeedsVisionReview: boolean;
  ocrCategory: FrameContentCategory;
  existingCard: StudyCard | null;
}): boolean {
  if (!params.autoEscalateVision) {
    return false;
  }
  if (params.ocrNeedsVisionReview) {
    return true;
  }
  if (params.existingCard && params.existingCard.provenance === 'vision-ai') {
    return true;
  }
  return (
    params.ocrCategory === 'code' ||
    params.ocrCategory === 'math' ||
    params.ocrCategory === 'diagram' ||
    params.ocrCategory === 'mixed'
  );
}

/**
 * Merges a newer snapshot into an existing card while preserving its identity,
 * slide anchor, problem statement, and any attached Hinglish audio notes.
 */
export function mergeCardInPlace(prev: StudyCard, next: StudyCard): StudyCard {
  return {
    ...prev,
    timestampSec: next.timestampSec,
    capturedAt: next.capturedAt,
    frameHash: next.frameHash,
    imageKey: next.imageKey,
    thumbnailDataUrl: next.thumbnailDataUrl,
    provenance: next.provenance,
    category: next.category,
    ocrConfidence: next.ocrConfidence,
    needsVisionReview: next.needsVisionReview,
    visionStatus: next.visionStatus,
    visionError: next.visionError,
    title: next.title || prev.title,
    markdown: next.markdown || prev.markdown,
    codeBlocks: next.codeBlocks,
    latexBlocks: next.latexBlocks,
    audioNotes: dedupeAudioNotes(prev.audioNotes, next.audioNotes),
    rawOcrText: next.rawOcrText,
    darkModeInverted: next.darkModeInverted,
    slideAnchor: next.slideAnchor || prev.slideAnchor,
    problemStatement: next.problemStatement || prev.problemStatement,
  };
}
