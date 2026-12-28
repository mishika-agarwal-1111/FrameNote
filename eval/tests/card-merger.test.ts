import { describe, expect, it } from 'vitest';
import {
  findMatchingSlideCard,
  getLatestCard,
  mergeCardInPlace,
  shouldConvertFrameInBackground,
  shouldMergeIntoCard,
} from '../../apps/extension/lib/card-merger';
import {
  compareSlideAnchors,
  extractSlideAnchor,
} from '../../apps/extension/entrypoints/offscreen/dedup';
import type { StudyCard } from '../../apps/extension/lib/types';

function makeCard(overrides: Partial<StudyCard> = {}): StudyCard {
  return {
    id: 'card-1',
    sessionId: 'sess-1',
    timestampSec: 410,
    capturedAt: 1_000,
    frameHash: 'hash-a',
    imageKey: 'frame:hash-a',
    thumbnailDataUrl: 'data:image/jpeg;base64,AAA=',
    provenance: 'vision-ai',
    category: 'code',
    ocrConfidence: 95,
    needsVisionReview: false,
    visionStatus: 'done',
    title: 'Java Implementation of Merge Sort',
    markdown: [
      '```java',
      'private static void mergeSort(int[] array) {',
      '    int length = array.length;',
      '    if (length <= 1) return; //base case',
      '    int middle = length / 2;',
      '}',
      '```',
    ].join('\n'),
    codeBlocks: [
      {
        language: 'java',
        code: [
          'private static void mergeSort(int[] array) {',
          '    int length = array.length;',
          '    if (length <= 1) return; //base case',
          '    int middle = length / 2;',
          '}',
        ].join('\n'),
      },
    ],
    latexBlocks: [],
    audioNotes: [
      {
        startSec: 408,
        endSec: 422,
        text: 'Yahan base case check kar rahe hain ki array length <= 1 ho toh return kar do.',
        provider: 'demo-fixture',
      },
    ],
    rawOcrText: 'mergeSort array length middle',
    darkModeInverted: true,
    ...overrides,
  };
}

describe('card-merger', () => {
  it('merges incremental Java Merge Sort code updates in-place while preserving id and audioNotes', () => {
    const prev = makeCard();
    const next = makeCard({
      id: 'card-2',
      timestampSec: 469,
      capturedAt: 2_000,
      frameHash: 'hash-b',
      imageKey: 'frame:hash-b',
      title: 'Merge Sort Array Splitting',
      markdown: [
        '```java',
        'private static void mergeSort(int[] array) {',
        '    int length = array.length;',
        '    if (length <= 1) return; //base case',
        '    int middle = length / 2;',
        '    int[] leftArray = new int[middle];',
        '    int[] rightArray = new int[length - middle];',
        '    int i = 0; //left array',
        '    int j = 0; //right array',
        '    for (; i < length; i++) {',
        '    }',
        '}',
        '```',
      ].join('\n'),
      codeBlocks: [
        {
          language: 'java',
          code: [
            'private static void mergeSort(int[] array) {',
            '    int length = array.length;',
            '    if (length <= 1) return; //base case',
            '    int middle = length / 2;',
            '    int[] leftArray = new int[middle];',
            '    int[] rightArray = new int[length - middle];',
            '    int i = 0; //left array',
            '    int j = 0; //right array',
            '    for (; i < length; i++) {',
            '    }',
            '}',
          ].join('\n'),
        },
      ],
      audioNotes: [],
      rawOcrText: 'mergeSort array length middle leftArray rightArray',
    });

    expect(shouldMergeIntoCard(prev, next, 0.07)).toBe(true);

    const merged = mergeCardInPlace(prev, next);
    expect(merged.id).toBe('card-1');
    expect(merged.timestampSec).toBe(469);
    expect(merged.frameHash).toBe('hash-b');
    expect(merged.imageKey).toBe('frame:hash-b');
    expect(merged.markdown).toContain('leftArray');
    expect(merged.markdown).toContain('rightArray');
    expect(merged.audioNotes).toHaveLength(1);
    expect(merged.audioNotes[0].text).toContain('base case');
  });

  it('merges incremental chalkboard math derivation steps in-place', () => {
    const prev = makeCard({
      category: 'math',
      title: 'Direction Cosines of Unit Vector',
      markdown: '$$l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}$$\n$$m = \\cos\\frac{\\pi}{4} = \\frac{1}{\\sqrt{2}}$$',
      codeBlocks: [],
      latexBlocks: ['l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}', 'm = \\cos\\frac{\\pi}{4} = \\frac{1}{\\sqrt{2}}'],
      rawOcrText: 'l cos pi 3 m cos pi 4',
    });
    const next = makeCard({
      id: 'card-2',
      frameHash: 'hash-math-2',
      timestampSec: 1740,
      capturedAt: 2_500,
      category: 'math',
      title: 'Vector Algebra Direction Cosines',
      markdown:
        '$$l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}$$\n$$m = \\cos\\frac{\\pi}{4} = \\frac{1}{\\sqrt{2}}$$\n$$l^2 + m^2 + n^2 = 1$$\n$$\\cos\\theta = \\frac{1}{2} \\implies \\theta = \\frac{\\pi}{3}$$',
      codeBlocks: [],
      latexBlocks: [
        'l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}',
        'm = \\cos\\frac{\\pi}{4} = \\frac{1}{\\sqrt{2}}',
        'l^2 + m^2 + n^2 = 1',
        '\\cos\\theta = \\frac{1}{2} \\implies \\theta = \\frac{\\pi}{3}',
      ],
      rawOcrText: 'l cos pi 3 m cos pi 4 theta acute',
    });

    expect(shouldMergeIntoCard(prev, next, 0.12)).toBe(true);
    const merged = mergeCardInPlace(prev, next);
    expect(merged.id).toBe('card-1');
    expect(merged.markdown).toContain('\\theta = \\frac{\\pi}{3}');
  });

  it('does not merge when switching to a different topic or incompatible category', () => {
    const codeCard = makeCard();
    const bfsDiagram = makeCard({
      id: 'card-2',
      frameHash: 'hash-bfs',
      category: 'diagram',
      title: 'BFS vs DFS Queue Diagram',
      markdown: 'client -> queue -> graph node visited order',
      codeBlocks: [],
      latexBlocks: [],
      rawOcrText: 'BFS DFS queue stack graph node edge',
    });
    expect(shouldMergeIntoCard(codeCard, bfsDiagram, 0.65)).toBe(false);

    const mathA = makeCard({
      category: 'math',
      title: 'Vector Algebra Unit Vector',
      markdown: '$$l^2 + m^2 + n^2 = 1$$',
      codeBlocks: [],
      latexBlocks: ['l^2 + m^2 + n^2 = 1'],
      rawOcrText: 'vector algebra cosines theta',
    });
    const integralB = makeCard({
      id: 'card-3',
      frameHash: 'hash-int',
      category: 'math',
      title: 'Integration by Parts Definite Integral',
      markdown: '$$\\int_0^\\infty x e^{-x^2} dx = \\frac{1}{2}$$',
      codeBlocks: [],
      latexBlocks: ['\\int_0^\\infty x e^{-x^2} dx = \\frac{1}{2}'],
      rawOcrText: 'integral exponential infinity dx',
    });
    expect(shouldMergeIntoCard(mathA, integralB, 0.55)).toBe(false);
  });

  it('never overwrites manually edited cards', () => {
    const edited = makeCard({ provenance: 'edited' });
    const sameHash = makeCard({ id: 'card-2', frameHash: edited.frameHash });
    expect(shouldMergeIntoCard(edited, sameHash, 0.02)).toBe(false);
  });

  it('getLatestCard returns card with highest capturedAt (tie-breaking on timestampSec)', () => {
    const c1 = makeCard({ id: 'a', capturedAt: 1000, timestampSec: 100 });
    const c2 = makeCard({ id: 'b', capturedAt: 2000, timestampSec: 200 });
    const c3 = makeCard({ id: 'c', capturedAt: 2000, timestampSec: 300 });
    expect(getLatestCard([])).toBeNull();
    expect(getLatestCard([c1, c2, c3])?.id).toBe('c');
  });

  it('extractSlideAnchor and compareSlideAnchors tolerate partial occlusion while catching new text', () => {
    const w = 160;
    const h = 90;
    const buildSlide = (questionVariant: 'q1' | 'q2', occludeRight: boolean) => {
      const gray = new Uint8Array(w * h).fill(24);
      // Orange-ish top banner box (uniform brightness 160)
      for (let y = 12; y < 30; y++) {
        for (let x = 10; x < 140; x++) {
          gray[y * w + x] = 160;
        }
      }
      // Question text stripes inside the banner
      if (questionVariant === 'q1') {
        for (let x = 18; x < 110; x += 6) {
          for (let y = 16; y < 24; y++) gray[y * w + x] = 30;
        }
      } else {
        for (let x = 16; x < 130; x += 3) {
          for (let y = 15; y < 27; y++) gray[y * w + x] = 15;
        }
      }
      if (occludeRight) {
        // Teacher walks onto right third of frame
        for (let y = 0; y < h; y++) {
          for (let x = 112; x < w; x++) gray[y * w + x] = 70;
        }
      }
      return extractSlideAnchor(gray, w, h);
    };

    const q1 = buildSlide('q1', false);
    const q1Occluded = buildSlide('q1', true);
    const q2 = buildSlide('q2', false);

    const sameCmp = compareSlideAnchors(q1, q1Occluded);
    const diffCmp = compareSlideAnchors(q1, q2);
    expect(sameCmp).not.toBeNull();
    expect(diffCmp).not.toBeNull();
    expect(sameCmp!.combined).toBeLessThan(0.05);
    expect(diffCmp!.combined).toBeGreaterThan(sameCmp!.combined);
    expect(diffCmp!.edgeDelta).toBeGreaterThan(0.08);
  });

  it('findMatchingSlideCard enforces 1 slide = 1 card across high diffScore, new questions, and revisited slides', () => {
    const q1Card = makeCard({
      id: 'slide-1',
      capturedAt: 1000,
      timestampSec: 100,
      frameHash: 'h-q1-a',
      category: 'math',
      title: 'Vector Algebra Unit Vector',
      problemStatement: 'If a unit vector a makes angle pi/3 with i, pi/4 with j and acute angle theta with k, find theta.',
      markdown: '$$l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}$$',
      codeBlocks: [],
      latexBlocks: ['l = \\cos\\frac{\\pi}{3} = \\frac{1}{2}'],
    });

    // Same Q1 slide even with high diffScore=0.60 (teacher walked + wrote 3 columns)
    const q1Updated = makeCard({
      id: 'tmp-2',
      capturedAt: 2000,
      timestampSec: 185,
      frameHash: 'h-q1-b',
      category: 'math',
      title: 'Unit Vector Direction Cosines Solution',
      problemStatement: 'If a unit vector a makes angle pi/3 with i, pi/4 with j and an acute angle theta with k, find the value of theta.',
      markdown: '$$\\cos\\theta = \\frac{1}{2} \\implies \\theta = \\frac{\\pi}{3}$$',
      codeBlocks: [],
      latexBlocks: ['\\cos\\theta = \\frac{1}{2} \\implies \\theta = \\frac{\\pi}{3}'],
    });
    expect(findMatchingSlideCard([q1Card], q1Updated, 0.6)?.id).toBe('slide-1');

    // Different Q2 slide (even sharing identical slideAnchor template!) -> MUST NOT merge into Q1
    const q2Card = makeCard({
      id: 'slide-2',
      capturedAt: 3000,
      timestampSec: 320,
      frameHash: 'h-q2',
      category: 'math',
      title: 'Perpendicular Vectors Dot Product',
      problemStatement: 'If a = 2i + lambda j + k and b = i - 2j + 3k are perpendicular, find lambda.',
      markdown: '$$\\vec{a}\\cdot\\vec{b} = 0 \\implies \\lambda = \\frac{5}{2}$$',
      codeBlocks: [],
      latexBlocks: ['\\vec{a}\\cdot\\vec{b} = 0'],
      slideAnchor: q1Card.slideAnchor,
    });
    expect(findMatchingSlideCard([q1Card], q2Card, 0.12)).toBeNull();

    // Returning back to Q1 after Q2 was created -> finds & updates slide-1!
    const q1Revisited = makeCard({
      id: 'tmp-3',
      capturedAt: 4000,
      timestampSec: 400,
      frameHash: 'h-q1-c',
      category: 'math',
      title: 'Vector Algebra Recap',
      problemStatement: 'If a unit vector a makes angle pi/3 with i, pi/4 with j and acute angle theta with k, find theta.',
      markdown: '**Final Answer:** $$\\theta = \\frac{\\pi}{3}$$',
      codeBlocks: [],
      latexBlocks: ['\\theta = \\frac{\\pi}{3}'],
    });
    expect(findMatchingSlideCard([q1Card, q2Card], q1Revisited, 0.55)?.id).toBe('slide-1');
  });

  it('shouldConvertFrameInBackground prevents downgrading Vision AI cards or flashing raw OCR', () => {
    const existingVision = makeCard({ provenance: 'vision-ai' });

    // Existing Vision AI card MUST always update via Vision in the background even if OCR says 72% OK.
    expect(
      shouldConvertFrameInBackground({
        autoEscalateVision: true,
        ocrNeedsVisionReview: false,
        ocrCategory: 'slide',
        existingCard: existingVision,
      }),
    ).toBe(true);

    // Code, math, diagram, and mixed frames convert in the background before display.
    for (const cat of ['code', 'math', 'diagram', 'mixed'] as const) {
      expect(
        shouldConvertFrameInBackground({
          autoEscalateVision: true,
          ocrNeedsVisionReview: false,
          ocrCategory: cat,
          existingCard: null,
        }),
      ).toBe(true);
    }

    // High-confidence plain slide with no prior Vision card can render immediately.
    expect(
      shouldConvertFrameInBackground({
        autoEscalateVision: true,
        ocrNeedsVisionReview: false,
        ocrCategory: 'slide',
        existingCard: null,
      }),
    ).toBe(false);

    // Respects user disabling autoEscalateVision.
    expect(
      shouldConvertFrameInBackground({
        autoEscalateVision: false,
        ocrNeedsVisionReview: true,
        ocrCategory: 'code',
        existingCard: existingVision,
      }),
    ).toBe(false);
  });
});
