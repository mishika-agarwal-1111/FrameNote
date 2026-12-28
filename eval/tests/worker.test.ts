import { afterEach, describe, expect, it, vi } from 'vitest';
import { handleWorkerRequest, type Env } from '../../apps/worker/src/index';
import {
  DEMO_VISION_FIXTURES,
  WorkerCache,
} from '../../apps/worker/src/cache';
import {
  analyzeFrameVision,
  stripEditorLineNumbers,
  VISION_FALLBACK_MODELS,
  VISION_MODEL,
} from '../../apps/worker/src/vision';
import {
  chunkBase64Audio,
  CloudflareWhisperProvider,
  SarvamSttProvider,
  selectSttProvider,
  WHISPER_MODEL,
} from '../../apps/worker/src/audio';
import type { HealthResponse, TranscribeResponse, VisionResponse } from '../../apps/extension/lib/types';

function createAiStub() {
  const calls: Array<{ model: string; input: unknown }> = [];
  const ai = {
    run: vi.fn(async (model: string, input: unknown) => {
      calls.push({ model, input });
      if (model === VISION_MODEL || (VISION_FALLBACK_MODELS as readonly string[]).includes(model)) {
        const jsonPayload = JSON.stringify({
          title: 'Stubbed Vision Formula',
          category: 'math',
          markdown: '$$T(n) = 2T(n/2) + n$$',
          codeBlocks: [],
          latexBlocks: ['T(n) = 2T(n/2) + n'],
          confidence: 93,
        });
        if (model === '@cf/meta/llama-3.2-11b-vision-instruct') {
          return { response: jsonPayload };
        }
        return {
          choices: [{ message: { content: jsonPayload } }],
        };
      }
      if (model === WHISPER_MODEL) {
        return {
          text: 'Yeh DP table hum bottom-up fill karenge',
          segments: [
            { start: 0, end: 2.5, text: 'Yeh DP table hum bottom-up fill karenge' },
          ],
          language: 'hi',
        };
      }
      throw new Error(`Unexpected AI model: ${model}`);
    }),
  } as unknown as Env['AI'];
  return { ai, calls };
}

describe('Cloudflare Worker API', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles CORS OPTIONS preflight and GET /api/health', async () => {
    const { ai } = createAiStub();
    const env: Env = { AI: ai, DEFAULT_STT_PROVIDER: 'cloudflare-whisper' };
    const cache = new WorkerCache();

    const optRes = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', { method: 'OPTIONS' }),
      env,
      undefined,
      cache,
    );
    expect(optRes.status).toBe(204);
    expect(optRes.headers.get('Access-Control-Allow-Origin')).toBe('*');

    const healthRes = await handleWorkerRequest(
      new Request('https://worker.test/api/health', { method: 'GET' }),
      env,
      undefined,
      cache,
    );
    expect(healthRes.status).toBe(200);
    const body = (await healthRes.json()) as HealthResponse;
    expect(body.ok).toBe(true);
    expect(body.visionModel).toBe('@cf/google/gemma-4-26b-a4b-it');
    expect(body.sttProvider).toBe('cloudflare-whisper');
    expect(body.sttModel).toBe('@cf/openai/whisper-large-v3-turbo');
    expect(body.fixtureCacheEntries).toBeGreaterThanOrEqual(4);
  });

  it('POST /api/vision uses Gemma 4 multimodal messages, excludes garbled OCR, and caches repeat requests', async () => {
    const { ai, calls } = createAiStub();
    const env: Env = { AI: ai };
    const cache = new WorkerCache();
    const payload = {
      imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
      mimeType: 'image/png',
      frameHash: '1111111111111111111111111111111111111111111111111111111111111111',
      rawOcrText: 'GARBLED_OCR_POISON @. angle with 7 find value of 0',
    };

    const res1 = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
      env,
      undefined,
      cache,
    );
    expect(res1.status).toBe(200);
    const body1 = (await res1.json()) as VisionResponse;
    expect(body1.model).toBe('@cf/google/gemma-4-26b-a4b-it');
    expect(body1.cached).toBe(false);
    expect(body1.title).toBe('Stubbed Vision Formula');
    expect(calls.length).toBe(1);
    expect(calls[0].model).toBe('@cf/google/gemma-4-26b-a4b-it');

    // Verify native multimodal messages + image_url data URI + zero OCR poisoning
    const sentInput = calls[0].input as {
      messages: Array<{ role: string; content: unknown }>;
      chat_template_kwargs?: { enable_thinking?: boolean };
    };
    expect(sentInput.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(JSON.stringify(sentInput.messages)).toContain('data:image/png;base64,');
    expect(JSON.stringify(sentInput.messages)).not.toContain('GARBLED_OCR_POISON');

    // Second request hits cache — zero extra AI calls
    const res2 = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
      env,
      undefined,
      cache,
    );
    expect(res2.status).toBe(200);
    const body2 = (await res2.json()) as VisionResponse;
    expect(body2.cached).toBe(true);
    expect(calls.length).toBe(1);

    // Third request with bypassCache: true forces a fresh AI call
    const res3 = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, bypassCache: true }),
      }),
      env,
      undefined,
      cache,
    );
    expect(res3.status).toBe(200);
    const body3 = (await res3.json()) as VisionResponse;
    expect(body3.cached).toBe(false);
    expect(calls.length).toBe(2);
  });

  it('cascades to fallback model when primary returns a prose-only code summary', async () => {
    const modelsCalled: string[] = [];
    const ai = {
      run: vi.fn(async (model: string) => {
        modelsCalled.push(model);
        if (model === '@cf/google/gemma-4-26b-a4b-it') {
          return {
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    title: 'Merging Sort Algorithm',
                    category: 'code',
                    markdown: 'The provided code implements merge sort.',
                    codeBlocks: [],
                    latexBlocks: [],
                    confidence: 86,
                  }),
                },
              },
            ],
          };
        }
        return {
          choices: [
            {
              message: {
                content: JSON.stringify({
                  title: 'Java Merge Sort',
                  category: 'code',
                  markdown: '```java\nprivate static void mergeSort(int[] array) {}\n```',
                  codeBlocks: [
                    {
                      language: 'java',
                      code: 'private static void mergeSort(int[] array) {}',
                    },
                  ],
                  latexBlocks: [],
                  confidence: 92,
                }),
              },
            },
          ],
        };
      }),
    } as unknown as Env['AI'];

    const res = await analyzeFrameVision(
      {
        imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        mimeType: 'image/jpeg',
        frameHash: '6666666666666666666666666666666666666666666666666666666666666666',
      },
      { AI: ai },
    );

    expect(modelsCalled).toEqual([
      '@cf/google/gemma-4-26b-a4b-it',
      '@cf/meta/llama-4-scout-17b-16e-instruct',
    ]);
    expect(res.model).toBe('@cf/meta/llama-4-scout-17b-16e-instruct');
    expect(res.codeBlocks[0].language).toBe('java');
    expect(res.markdown).toContain('private static void mergeSort');
  });

  it('POST /api/vision serves pre-seeded demo fixture hash with zero AI calls', async () => {
    const { ai, calls } = createAiStub();
    const env: Env = { AI: ai };
    const cache = new WorkerCache();
    const demoHash = Object.keys(DEMO_VISION_FIXTURES)[0];

    const res = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frameHash: demoHash,
          imageBase64: '',
          mimeType: 'image/svg+xml',
        }),
      }),
      env,
      undefined,
      cache,
    );
    expect(res.status).toBe(200);
    const body = (await res.json()) as VisionResponse;
    expect(body.cached).toBe(true);
    expect(body.source).toBe('demo-fixture');
    expect(calls.length).toBe(0);
  });

  it('POST /api/transcribe uses Whisper Turbo by default and caches repeat requests', async () => {
    const { ai, calls } = createAiStub();
    const env: Env = { AI: ai };
    const cache = new WorkerCache();
    const payload = {
      audioBase64: btoa('fake-audio-bytes-123456'),
      mimeType: 'audio/webm',
      audioHash: '2222222222222222222222222222222222222222222222222222222222222222',
      startSec: 120,
      languageHint: 'hi' as const,
    };

    const res1 = await handleWorkerRequest(
      new Request('https://worker.test/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
      env,
      undefined,
      cache,
    );
    expect(res1.status).toBe(200);
    const body1 = (await res1.json()) as TranscribeResponse;
    expect(body1.provider).toBe('cloudflare-whisper');
    expect(body1.cached).toBe(false);
    expect(body1.chunksProcessed).toBeGreaterThanOrEqual(1);
    expect(calls.length).toBe(1);
    expect(calls[0].model).toBe('@cf/openai/whisper-large-v3-turbo');

    const res2 = await handleWorkerRequest(
      new Request('https://worker.test/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
      env,
      undefined,
      cache,
    );
    const body2 = (await res2.json()) as TranscribeResponse;
    expect(body2.cached).toBe(true);
    expect(calls.length).toBe(1);
  });

  it('chunks large base64 audio cleanly on 3-byte boundaries', () => {
    const bytes = new Uint8Array(100);
    for (let i = 0; i < bytes.length; i++) bytes[i] = i;
    const b64 = btoa(String.fromCharCode(...bytes));
    const chunks = chunkBase64Audio(b64, 30);
    expect(chunks.length).toBeGreaterThan(1);
    const recombined = chunks.flatMap((c) => [...atob(c)].map((ch) => ch.charCodeAt(0)));
    expect(recombined).toEqual([...bytes]);
  });

  it('selects SarvamSttProvider conditionally when SARVAM_API_KEY is present', async () => {
    const { ai } = createAiStub();
    const defaultProvider = selectSttProvider({});
    expect(defaultProvider).toBe(CloudflareWhisperProvider);

    const sarvamProvider = selectSttProvider({ SARVAM_API_KEY: 'test-key-only' });
    expect(sarvamProvider).toBe(SarvamSttProvider);

    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          transcript: 'Aaj hum BFS aur DFS compare karenge',
          language_code: 'hi-IN',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    const out = await sarvamProvider.transcribe(
      {
        audioBase64: btoa('abc123'),
        mimeType: 'audio/wav',
        audioHash: '3333333333333333333333333333333333333333333333333333333333333333',
        startSec: 45,
        languageHint: 'hi',
      },
      { AI: ai, SARVAM_API_KEY: 'test-key-only' },
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(out.provider).toBe('sarvam-ai');
    expect(out.fullText).toContain('BFS aur DFS');
  });

  it('returns 400 on invalid payloads and 404 on unknown routes', async () => {
    const { ai } = createAiStub();
    const env: Env = { AI: ai };
    const cache = new WorkerCache();

    const badVision = await handleWorkerRequest(
      new Request('https://worker.test/api/vision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      }),
      env,
      undefined,
      cache,
    );
    expect(badVision.status).toBe(400);

    const badAudio = await handleWorkerRequest(
      new Request('https://worker.test/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      }),
      env,
      undefined,
      cache,
    );
    expect(badAudio.status).toBe(400);

    const notFound = await handleWorkerRequest(
      new Request('https://worker.test/api/unknown', { method: 'GET' }),
      env,
      undefined,
      cache,
    );
    expect(notFound.status).toBe(404);
  });

  it('repairs single-backslash LaTeX JSON from Llama 3.2 Vision without leaking raw JSON', async () => {
    const rawLlmResponse =
      '{\n' +
      '  "title": "Vector Algebra",\n' +
      '  "category": "math",\n' +
      '  "markdown": "Find the acute angle $\\theta$ for unit vector $\\vec{a}$ with $\\frac{\\pi}{3}$ and $\\beta$ using $\\left(l^2+m^2+n^2=1\\right)$.",\n' +
      '  "codeBlocks": [],\n' +
      '  "latexBlocks": ["\\vec{a} = 2\\hat{i} + \\lambda\\hat{j} + k", "\\vec{b} = \\hat{i} - 2\\hat{j} + 3k"],\n' +
      '  "confidence": 88\n' +
      '}';

    const mockAi = {
      run: vi.fn(async () => ({ response: rawLlmResponse })),
    } as unknown as Env['AI'];

    const res = await analyzeFrameVision(
      {
        imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        mimeType: 'image/png',
        frameHash: '4444444444444444444444444444444444444444444444444444444444444444',
      },
      { AI: mockAi },
    );

    expect(res.title).toBe('Vector Algebra');
    expect(res.category).toBe('math');
    expect(res.confidence).toBe(88);
    expect(res.codeBlocks).toEqual([]);
    expect(res.markdown).not.toContain('"title":');
    expect(res.markdown).toContain('\\theta');
    expect(res.markdown).toContain('\\vec{a}');
    expect(res.markdown).toContain('\\frac{\\pi}{3}');
    expect(res.markdown).toContain('\\beta');
    expect(res.markdown).toContain('\\right)');
    expect(res.latexBlocks).toEqual([
      '\\vec{a} = 2\\hat{i} + \\lambda\\hat{j} + k',
      '\\vec{b} = \\hat{i} - 2\\hat{j} + 3k',
    ]);
  });

  it('extracts fields safely from truncated JSON without dumping raw JSON', async () => {
    const truncated =
      '{\n' +
      '  "title": "Direction Cosines",\n' +
      '  "category": "math",\n' +
      '  "markdown": "$$\\cos^2\\theta = 1 - \\frac{3}{4} = \\frac{1}{4}$$",\n' +
      '  "latexBlocks": ["\\cos\\theta = \\pm \\frac{1}{2}"';

    const mockAi = {
      run: vi.fn(async () => ({ response: truncated })),
    } as unknown as Env['AI'];

    const res = await analyzeFrameVision(
      {
        imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        mimeType: 'image/png',
        frameHash: '5555555555555555555555555555555555555555555555555555555555555555',
      },
      { AI: mockAi },
    );

    expect(res.title).toBe('Direction Cosines');
    expect(res.category).toBe('math');
    expect(res.markdown).not.toContain('"title":');
    expect(res.markdown).toContain('\\cos^2\\theta');
    expect(res.latexBlocks).toContain('\\cos\\theta = \\pm \\frac{1}{2}');
  });

  it('enables Gemma 4 thinking mode for math frames, strips <thought> blocks, and returns problemStatement', async () => {
    let capturedInput: Record<string, unknown> | undefined;
    const mockAi = {
      run: vi.fn(async (_model: string, input: Record<string, unknown>) => {
        capturedInput = input;
        return {
          choices: [
            {
              message: {
                content:
                  '<thought>Check: (1/2)^2 + (1/sqrt(2))^2 + cos^2(theta) = 1 => cos^2(theta) = 1/4 => theta = pi/3.</thought>\n' +
                  JSON.stringify({
                    title: 'Vector Algebra Acute Angle',
                    category: 'math',
                    problemStatement:
                      'If a unit vector a makes angle pi/3 with i, pi/4 with j and acute angle theta with k, find theta.',
                    markdown: '**Final Answer:** $$\\theta = \\frac{\\pi}{3}$$',
                    codeBlocks: [],
                    latexBlocks: ['\\theta = \\frac{\\pi}{3}'],
                    confidence: 94,
                  }),
              },
            },
          ],
        };
      }),
    } as unknown as Env['AI'];

    const res = await analyzeFrameVision(
      {
        imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        mimeType: 'image/jpeg',
        frameHash: '7777777777777777777777777777777777777777777777777777777777777777',
        categoryHint: 'math',
      },
      { AI: mockAi },
    );

    expect(capturedInput?.chat_template_kwargs).toEqual({ enable_thinking: true });
    expect(capturedInput?.max_tokens).toBe(3200);
    expect(res.problemStatement).toContain('unit vector');
    expect(res.markdown).not.toContain('<thought>');
    expect(res.markdown).toContain('\\theta = \\frac{\\pi}{3}');
  });

  it('strips IDE gutter line numbers from Vision AI markdown and codeBlocks while preserving indentation', async () => {
    const gutterJava = [
      '17    System.out.println("\\nAfter:");',
      '18    printArray(numbers);',
      '19 }',
      '20}',
      '21',
      '22',
      '23 private static void mergeSort(int[] inputArray) {',
      '24   int inputLength = inputArray.length;',
      '25',
      '26   if (inputLength < 2) {',
      '27     return;',
      '28   }',
      '29 }',
      '30',
      '31   int midIndex = inputLength / 2;',
      '32   int[] leftHalf = new int[midIndex];',
      '33   int[] rightHalf = new int[inputLength - midIndex];',
    ].join('\n');

    const mockAi = {
      run: vi.fn(async () => ({
        choices: [
          {
            message: {
              content: JSON.stringify({
                title: 'Java MergeSort Implementation',
                category: 'code',
                markdown: `\`\`\`java\n${gutterJava}\n\`\`\``,
                codeBlocks: [{ language: 'java', code: gutterJava }],
                latexBlocks: [],
                confidence: 100,
              }),
            },
          },
        ],
      })),
    } as unknown as Env['AI'];

    const res = await analyzeFrameVision(
      {
        imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        mimeType: 'image/jpeg',
        frameHash: '8888888888888888888888888888888888888888888888888888888888888888',
        categoryHint: 'code',
      },
      { AI: mockAi },
    );

    const cleaned = res.codeBlocks[0].code;
    expect(cleaned).not.toMatch(/^\s*(?:17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33)\b/m);
    expect(cleaned).toContain('\n}\n');
    expect(cleaned).toContain('private static void mergeSort(int[] inputArray) {');
    expect(cleaned).toContain('  int inputLength = inputArray.length;');
    expect(cleaned).toContain('    return;');
    expect(res.markdown).toContain('private static void mergeSort(int[] inputArray) {');
    expect(res.markdown).not.toContain('20}');
    expect(res.markdown).not.toContain('23 private static');
  });

  it('leaves ordinary source code without gutter line numbers untouched', () => {
    const cleanCode = [
      'const nums = [1, 2, 3, 4];',
      'const target = 10;',
      'for (let i = 0; i < nums.length; i++) {',
      '  if (nums[i] === target) return i;',
      '}',
    ].join('\n');

    expect(stripEditorLineNumbers(cleanCode)).toBe(cleanCode);
  });
});
