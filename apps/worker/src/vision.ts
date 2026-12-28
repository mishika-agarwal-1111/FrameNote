import { base64ToBytes } from './audio';
import type {
  CodeSnippet,
  FrameContentCategory,
  VisionRequest,
  VisionResponse,
} from './cache';

export const VISION_MODEL = '@cf/google/gemma-4-26b-a4b-it' as const;
export const VISION_FALLBACK_MODELS = [
  '@cf/meta/llama-4-scout-17b-16e-instruct',
  '@cf/meta/llama-3.2-11b-vision-instruct',
] as const;

const VALID_CATEGORIES = new Set<FrameContentCategory>([
  'code',
  'math',
  'slide',
  'diagram',
  'mixed',
]);

interface ParsedVisionPayload {
  title?: unknown;
  category?: unknown;
  problemStatement?: unknown;
  markdown?: unknown;
  codeBlocks?: unknown;
  latexBlocks?: unknown;
  confidence?: unknown;
}

function stripDataUrl(input: string): string {
  const commaIdx = input.indexOf(',');
  if (input.startsWith('data:') && commaIdx !== -1) {
    return input.slice(commaIdx + 1).trim();
  }
  return input.trim();
}

function buildSystemPrompt(): string {
  return [
    'You are FrameNote, a strict VERBATIM visual OCR & transcription engine for CS, DSA, Math, and Physics lecture frames.',
    'Trust ONLY the pixels in the attached image. Never invent, guess, or substitute formulas, answers, or code from memory.',
    'Respond ONLY with a single valid JSON object (no markdown fences around the JSON, no commentary before or after).',
  ].join(' ');
}

function buildUserPrompt(): string {
  return [
    'Transcribe the lecture content visible in this image VERBATIM into this exact JSON schema:',
    '{',
    '  "title": "concise descriptive title (3-8 words)",',
    '  "category": "code" | "math" | "slide" | "diagram" | "mixed",',
    '  "problemStatement": "exact verbatim question/problem statement printed or written on the slide (empty string if pure code with no question)",',
    '  "markdown": "verbatim Markdown transcription using fenced ```lang blocks for code and $$...$$ / $...$ KaTeX LaTeX for math",',
    '  "codeBlocks": [{ "language": "java", "code": "..." }],',
    '  "latexBlocks": ["raw latex expression without $$ delimiters"],',
    '  "confidence": 0-100 integer',
    '}',
    'STRICT VERBATIM RULES:',
    '1. IGNORE non-content UI chrome: IDE menu bars (File Edit Source Refactor...), Package Explorer / file trees / sidebars, editor line numbers, console/status bars, OS title bars, instructor body/hands, YouTube watermarks/SUBSCRIBE badges, timestamps, and Next buttons.',
    '2. IF CODE / IDE FRAME: Transcribe EVERY visible line of source code from the active editor pane VERBATIM with exact spelling, types, operators, comments, and indentation inside BOTH a fenced ```<lang> block in "markdown" AND "codeBlocks". Identify the exact language (java, python, cpp, typescript, javascript, etc.). NEVER include IDE gutter line numbers (e.g. 17, 18, 23) at the start of any line — output ONLY clean, runnable source code with preserved indentation. ONLY transcribe lines physically visible in the pixels of the image — NEVER invent, prepend, or autocomplete lines scrolled off-screen from memory. Preserve the exact opening/closing brace `{` `}` structure visible on screen — never add an extra closing `}` that is not printed in the editor. NEVER write a prose-only summary like "The provided code implements..." without transcribing the actual visible code lines!',
    '3. IF MATH / CHALKBOARD / IPAD FRAME: Scan top-to-bottom, column-by-column (left -> middle -> right). Use algebraic consistency to carefully disambiguate messy handwritten strokes (e.g. \\\\vec{a}, \\\\hat{i}, \\\\hat{j}, \\\\hat{k}, \\\\theta vs 0, l vs 1, \\\\pm, \\\\sqrt{}, \\\\frac{\\\\pi}{3}, \\\\cos^2\\\\theta, \\\\implies). Format "markdown" cleanly with:',
    '   - **Question:** exact problem statement (using inline $...$ LaTeX)',
    '   - **Solution:** numbered step-by-step derivation matching EVERY column on screen verbatim using $$...$$ display LaTeX',
    '   - **Final Answer:** the exact final answer shown on the board',
    '   Keep "problemStatement" verbatim from the slide question banner so updates to the same slide stay identical.',
    '4. JSON ESCAPING: Double-escape EVERY LaTeX backslash inside JSON strings (write "\\\\vec{a}", "\\\\frac{1}{2}", "\\\\theta", "\\\\right)", NOT "\\vec{a}", "\\frac{1}{2}", "\\theta", "\\right)").',
    '5. If no code is visible, set "codeBlocks": []. If no math is visible, set "latexBlocks": [].',
  ]
    .join('\n')
    .trim();
}

function stripThinkingBlocks(text: string): string {
  return text.replace(/<thought>[\s\S]*?<\/thought>/gi, '').trim();
}

function extractTextFromAiResult(result: unknown): string {
  if (typeof result === 'string') return result;
  if (result && typeof result === 'object') {
    const record = result as Record<string, unknown>;
    // OpenAI ChatCompletionsOutput format (used by Gemma 4 & Llama 4 Scout)
    if (Array.isArray(record.choices) && record.choices.length > 0) {
      const firstChoice = record.choices[0] as Record<string, unknown> | undefined;
      const message = firstChoice?.message as Record<string, unknown> | undefined;
      const content = message?.content;
      if (typeof content === 'string') return content;
      if (Array.isArray(content)) {
        const joined = content
          .map((part) => {
            if (typeof part === 'string') return part;
            if (part && typeof part === 'object') {
              const p = part as Record<string, unknown>;
              if (typeof p.text === 'string') return p.text;
            }
            return '';
          })
          .join('');
        if (joined.trim()) return joined;
      }
    }
    // Legacy Workers AI format (Llama 3.2 11B Vision, etc.)
    if (typeof record.response === 'string') return record.response;
    if (typeof record.text === 'string') return record.text;
    if (typeof record.output === 'string') return record.output;
  }
  return '';
}

const LATEX_AMBIGUOUS_ESCAPE_RE =
  /^(?:frac|forall|fbox|frown|flat|beta|bar|begin|binom|big|Big|Bigg|bigg|bmod|bot|boxed|bowtie|bullet|theta|times|text|tau|tan|tilde|therefore|triangle|top|tfrac|to(?![a-zA-Z])|neq|ne(?![a-zA-Z])|nabla|nu(?![a-zA-Z])|not(?![a-zA-Z])|notin|ni(?![a-zA-Z])|nmid|right|rightarrow|Rightarrow|rho|rangle|rbrace|rbrack|rceil|rfloor|rm(?![a-zA-Z]))/;

/**
 * Repairs single-backslash LaTeX commands (e.g. \vec, \frac, \theta, \beta, \right)
 * and unescaped raw control characters inside JSON string literals.
 */
export function repairLatexJsonEscapes(rawJson: string): string {
  let out = '';
  let inString = false;

  for (let i = 0; i < rawJson.length; i++) {
    const ch = rawJson[i];

    if (!inString) {
      out += ch;
      if (ch === '"') {
        inString = true;
      }
      continue;
    }

    if (ch === '"') {
      out += ch;
      inString = false;
      continue;
    }

    if (ch === '\n') {
      out += '\\n';
      continue;
    }
    if (ch === '\r') {
      out += '\\r';
      continue;
    }
    if (ch === '\t') {
      out += '\\t';
      continue;
    }

    if (ch === '\\') {
      const next = rawJson[i + 1];
      if (next === undefined) {
        out += '\\\\';
        continue;
      }

      if (next === '\\' || next === '"' || next === '/') {
        out += '\\' + next;
        i += 1;
        continue;
      }

      if (next === 'u' && /^[0-9a-fA-F]{4}/.test(rawJson.slice(i + 2, i + 6))) {
        out += rawJson.slice(i, i + 6);
        i += 5;
        continue;
      }

      if (next === 'f' || next === 'b' || next === 't' || next === 'n' || next === 'r') {
        const rest = rawJson.slice(i + 1);
        if (LATEX_AMBIGUOUS_ESCAPE_RE.test(rest)) {
          out += '\\\\' + next;
          i += 1;
          continue;
        }
        out += '\\' + next;
        i += 1;
        continue;
      }

      // Any other single backslash escape (e.g. \vec, \hat, \lambda, \pi, \sqrt, \cos, \{)
      out += '\\\\' + next;
      i += 1;
      continue;
    }

    out += ch;
  }

  return out;
}

function tryParseJsonCandidate(candidate: string): ParsedVisionPayload | null {
  const trimmed = candidate.trim();
  if (!trimmed) return null;

  const attempts = [trimmed, repairLatexJsonEscapes(trimmed)];
  for (const text of attempts) {
    try {
      const parsed = JSON.parse(text) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as ParsedVisionPayload;
      }
    } catch {
      // Try next repair attempt.
    }
  }
  return null;
}

function unescapeLooseJsonString(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const ch = value[i];
    if (ch !== '\\') {
      out += ch;
      continue;
    }
    const next = value[i + 1];
    if (next === undefined) {
      out += '\\';
      continue;
    }
    if (next === '\\' || next === '"' || next === '/') {
      out += next;
      i += 1;
      continue;
    }
    if (next === 'n' || next === 'r' || next === 't') {
      const rest = value.slice(i + 1);
      if (LATEX_AMBIGUOUS_ESCAPE_RE.test(rest)) {
        out += '\\' + next;
      } else if (next === 'n') {
        out += '\n';
      } else if (next === 't') {
        out += '\t';
      }
      i += 1;
      continue;
    }
    out += '\\' + next;
    i += 1;
  }
  return out.trim();
}

/**
 * Tolerant regex field extraction used only when a response looks like JSON
 * (e.g. truncated output) so raw JSON scaffolding never leaks into card markdown.
 */
function extractPartialJsonFields(raw: string): ParsedVisionPayload | null {
  if (!/"(?:title|markdown|category|problemStatement|latexBlocks|codeBlocks)"\s*:/.test(raw)) {
    return null;
  }

  const titleMatch = raw.match(/"title"\s*:\s*"((?:\\.|[^"\\])*)"/);
  const categoryMatch = raw.match(/"category"\s*:\s*"((?:\\.|[^"\\])*)"/);
  const problemMatch = raw.match(/"problemStatement"\s*:\s*"((?:\\.|[^"\\])*)"/);
  const confidenceMatch = raw.match(/"confidence"\s*:\s*(\d{1,3})/);

  // Capture markdown even if truncated before its closing quote.
  const markdownMatch =
    raw.match(/"markdown"\s*:\s*"((?:\\.|[^"\\])*)"/) ??
    raw.match(/"markdown"\s*:\s*"([\s\S]*)$/);

  const latexBlocks: string[] = [];
  const latexArrayMatch = raw.match(/"latexBlocks"\s*:\s*\[([\s\S]*?)(?:\]|$)/);
  if (latexArrayMatch?.[1]) {
    for (const itemMatch of latexArrayMatch[1].matchAll(/"((?:\\.|[^"\\])*)"/g)) {
      const cleaned = unescapeLooseJsonString(itemMatch[1]);
      if (cleaned) latexBlocks.push(cleaned);
    }
  }

  const codeBlocks: CodeSnippet[] = [];
  const codeArrayMatch = raw.match(/"codeBlocks"\s*:\s*\[([\s\S]*?)(?:\]|$)/);
  if (codeArrayMatch?.[1]) {
    for (const objMatch of codeArrayMatch[1].matchAll(
      /"language"\s*:\s*"((?:\\.|[^"\\])*)"\s*,\s*"code"\s*:\s*"((?:\\.|[^"\\])*)"/g,
    )) {
      const language = unescapeLooseJsonString(objMatch[1]) || 'text';
      const code = unescapeLooseJsonString(objMatch[2]);
      if (code) codeBlocks.push({ language, code });
    }
  }

  if (!titleMatch && !markdownMatch && latexBlocks.length === 0 && codeBlocks.length === 0) {
    return null;
  }

  const title = titleMatch ? unescapeLooseJsonString(titleMatch[1]) : undefined;
  const category = categoryMatch ? unescapeLooseJsonString(categoryMatch[1]) : undefined;
  const problemStatement = problemMatch ? unescapeLooseJsonString(problemMatch[1]) : undefined;
  const markdown = markdownMatch
    ? unescapeLooseJsonString(markdownMatch[1].replace(/[",}\s]+$/, ''))
    : undefined;
  const confidence = confidenceMatch ? Number(confidenceMatch[1]) : undefined;

  return { title, category, problemStatement, markdown, codeBlocks, latexBlocks, confidence };
}

function extractJsonObject(raw: string): ParsedVisionPayload | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // 1. Prefer fenced ```json ... ``` blocks.
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    const parsed = tryParseJsonCandidate(fenced[1]);
    if (parsed) return parsed;
  }

  // 2. Direct JSON parse (raw or LaTeX-escape repaired).
  const direct = tryParseJsonCandidate(trimmed);
  if (direct) return direct;

  // 3. First '{' to last '}' substring.
  const firstBrace = trimmed.indexOf('{');
  const lastBrace = trimmed.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    const parsed = tryParseJsonCandidate(trimmed.slice(firstBrace, lastBrace + 1));
    if (parsed) return parsed;
  }

  // 4. Last-resort tolerant field extractor for truncated/malformed JSON.
  return extractPartialJsonFields(trimmed);
}

function extractCodeBlocksFromMarkdown(markdown: string): CodeSnippet[] {
  const blocks: CodeSnippet[] = [];
  const regex = /```([a-zA-Z0-9_+#.-]*)\r?\n([\s\S]*?)```/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(markdown)) !== null) {
    const language = (match[1] || 'text').toLowerCase();
    const code = match[2].replace(/\s+$/, '');
    if (code.trim().length > 0 && language !== 'json') {
      blocks.push({ language, code });
    }
  }
  return blocks;
}

function extractLatexBlocksFromMarkdown(markdown: string): string[] {
  const blocks: string[] = [];
  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  let match: RegExpExecArray | null;
  while ((match = displayRegex.exec(markdown)) !== null) {
    const expr = match[1].trim();
    if (expr) blocks.push(expr);
  }
  return blocks;
}

function normalizeCategory(value: unknown, codeBlocks: CodeSnippet[], latexBlocks: string[]): FrameContentCategory {
  if (typeof value === 'string') {
    const lower = value.trim().toLowerCase() as FrameContentCategory;
    if (VALID_CATEGORIES.has(lower)) return lower;
  }
  if (codeBlocks.length > 0 && latexBlocks.length > 0) return 'mixed';
  if (codeBlocks.length > 0) return 'code';
  if (latexBlocks.length > 0) return 'math';
  return 'slide';
}

const GUTTER_LINE_RE = /^(\s*)(\d{1,5})([ \t]*[|:])?(.*)$/;

interface ParsedGutterLine {
  raw: string;
  matched: boolean;
  lineNum: number | null;
  rest: string;
}

/**
 * Strips sequential IDE gutter line numbers (e.g. "17   System.out.println(...)",
 * "20}", or blank numbered lines like "21") from transcribed source code while
 * preserving relative indentation and leaving ordinary code untouched.
 */
export function stripEditorLineNumbers(code: string): string {
  const normalized = code.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const rawLines = normalized.split('\n');
  if (rawLines.length < 3) {
    return code;
  }

  let nonEmptyCount = 0;
  const matchedNums: number[] = [];
  const parsed: ParsedGutterLine[] = rawLines.map((raw) => {
    if (raw.trim().length > 0) {
      nonEmptyCount += 1;
    }

    const match = GUTTER_LINE_RE.exec(raw);
    if (!match) {
      return { raw, matched: false, lineNum: null, rest: raw };
    }

    const numStr = match[2];
    const delim = match[3];
    const rest = match[4];

    const isCandidate =
      rest.trim() === '' ||
      Boolean(delim) ||
      /^[ \t]/.test(rest) ||
      /^[{}()[\];/#*]/.test(rest);

    if (!isCandidate) {
      return { raw, matched: false, lineNum: null, rest: raw };
    }

    const lineNum = Number.parseInt(numStr, 10);
    if (!Number.isFinite(lineNum)) {
      return { raw, matched: false, lineNum: null, rest: raw };
    }

    matchedNums.push(lineNum);
    return { raw, matched: true, lineNum, rest };
  });

  if (nonEmptyCount === 0 || matchedNums.length < 3) {
    return code;
  }

  if (matchedNums.length / nonEmptyCount < 0.6) {
    return code;
  }

  let sequentialPairs = 0;
  const totalPairs = matchedNums.length - 1;
  for (let i = 0; i < totalPairs; i += 1) {
    const step = matchedNums[i + 1] - matchedNums[i];
    if (step >= 1 && step <= 5) {
      sequentialPairs += 1;
    }
  }

  if (totalPairs === 0 || sequentialPairs / totalPairs < 0.7) {
    return code;
  }

  const strippedLines = parsed.map((entry) => {
    if (!entry.matched) {
      return entry.raw;
    }
    if (entry.rest.trim() === '') {
      return '';
    }
    return entry.rest.replace(/^[ \t]/, '');
  });

  let minIndent = Infinity;
  for (const line of strippedLines) {
    if (line.trim().length === 0) continue;
    const indentMatch = /^([ ]*)/.exec(line);
    const indent = indentMatch ? indentMatch[1].length : 0;
    if (indent < minIndent) {
      minIndent = indent;
    }
  }

  const normalizedLines =
    Number.isFinite(minIndent) && minIndent > 0
      ? strippedLines.map((line) => (line.trim().length === 0 ? '' : line.slice(minIndent)))
      : strippedLines;

  return normalizedLines
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/^\n+|\n+$/g, '');
}

/**
 * Cleans IDE gutter line numbers inside fenced Markdown code blocks (skipping JSON blocks).
 */
export function sanitizeMarkdownCodeBlocks(markdown: string): string {
  return markdown.replace(/```([a-zA-Z0-9_+#.-]*)\r?\n([\s\S]*?)```/g, (full, lang: string, body: string) => {
    const lowerLang = (lang || '').trim().toLowerCase();
    if (!body.trim() || lowerLang === 'json') {
      return full;
    }
    const cleaned = stripEditorLineNumbers(body);
    return `\`\`\`${lang}\n${cleaned}\n\`\`\``;
  });
}

function normalizeCodeBlocks(value: unknown, markdown: string): CodeSnippet[] {
  if (Array.isArray(value)) {
    const cleaned = value
      .map((item) => {
        if (!item || typeof item !== 'object') return null;
        const rec = item as Record<string, unknown>;
        const rawCode = typeof rec.code === 'string' ? rec.code.replace(/\s+$/, '') : '';
        const code = stripEditorLineNumbers(rawCode);
        if (!code.trim()) return null;
        const language =
          typeof rec.language === 'string' && rec.language.trim()
            ? rec.language.trim().toLowerCase()
            : 'text';
        return { language, code };
      })
      .filter((x): x is CodeSnippet => x !== null);
    if (cleaned.length > 0) return cleaned;
  }
  return extractCodeBlocksFromMarkdown(markdown);
}

function normalizeLatexBlocks(value: unknown, markdown: string): string[] {
  if (Array.isArray(value)) {
    const cleaned = value
      .map((item) => (typeof item === 'string' ? item.trim().replace(/^\$+|\$+$/g, '') : ''))
      .filter((s) => s.length > 0);
    if (cleaned.length > 0) return cleaned;
  }
  return extractLatexBlocksFromMarkdown(markdown);
}

function inferTitle(markdown: string): string {
  const heading = markdown.match(/^#{1,3}\s+(.+)$/m);
  if (heading?.[1]) return heading[1].trim().slice(0, 80);
  const firstLine = markdown
    .split(/\r?\n/)
    .map((line) => line.replace(/[`*_#$>]/g, '').trim())
    .find((line) => line.length >= 4);
  return firstLine ? firstLine.slice(0, 72) : 'Analyzed Lecture Frame';
}

function buildModelCascade(preferredModel?: string): string[] {
  const candidates = [
    preferredModel?.trim(),
    VISION_MODEL,
    ...VISION_FALLBACK_MODELS,
  ].filter((m): m is string => Boolean(m));
  return Array.from(new Set(candidates));
}

function parseVisionModelText(
  rawText: string,
  frameHash: string,
  model: string,
): VisionResponse {
  const text = stripThinkingBlocks(rawText);
  const parsed = extractJsonObject(text);

  if (parsed) {
    let markdown =
      typeof parsed.markdown === 'string' && parsed.markdown.trim()
        ? sanitizeMarkdownCodeBlocks(parsed.markdown.trim())
        : sanitizeMarkdownCodeBlocks(text);
    const codeBlocks = normalizeCodeBlocks(parsed.codeBlocks, markdown);
    const latexBlocks = normalizeLatexBlocks(parsed.latexBlocks, markdown);
    const category = normalizeCategory(parsed.category, codeBlocks, latexBlocks);
    const problemStatement =
      typeof parsed.problemStatement === 'string' && parsed.problemStatement.trim()
        ? parsed.problemStatement.trim().slice(0, 500)
        : undefined;

    // Ensure code blocks are visibly rendered inside markdown if the model omitted fences.
    if (codeBlocks.length > 0 && !markdown.includes('```')) {
      const fenced = codeBlocks
        .map((b) => `\`\`\`${b.language || 'text'}\n${b.code}\n\`\`\``)
        .join('\n\n');
      markdown = `${markdown}\n\n${fenced}`.trim();
    }

    const rawConf = typeof parsed.confidence === 'number' ? parsed.confidence : Number(parsed.confidence);
    const confidence = Number.isFinite(rawConf)
      ? Math.max(0, Math.min(100, Math.round(rawConf)))
      : 86;
    const title =
      typeof parsed.title === 'string' && parsed.title.trim()
        ? parsed.title.trim().slice(0, 100)
        : inferTitle(markdown);

    return {
      frameHash,
      title,
      category,
      markdown,
      codeBlocks,
      latexBlocks,
      confidence,
      cached: false,
      model,
      source: 'cloudflare-ai',
      problemStatement,
    };
  }

  // Graceful plain-text fallback when the model skips JSON formatting.
  const fallbackMarkdown = sanitizeMarkdownCodeBlocks(text || 'No text detected in this frame.');
  const codeBlocks = extractCodeBlocksFromMarkdown(fallbackMarkdown);
  const latexBlocks = extractLatexBlocksFromMarkdown(fallbackMarkdown);
  const category = normalizeCategory(undefined, codeBlocks, latexBlocks);

  return {
    frameHash,
    title: inferTitle(fallbackMarkdown),
    category,
    markdown: fallbackMarkdown,
    codeBlocks,
    latexBlocks,
    confidence: 72,
    cached: false,
    model,
    source: 'cloudflare-ai',
  };
}

function isProseOnlyCodeSummary(res: VisionResponse): boolean {
  return (
    res.category === 'code' &&
    res.codeBlocks.length === 0 &&
    !res.markdown.includes('```')
  );
}

async function runSingleVisionModel(
  model: string,
  cleanedBase64: string,
  mimeType: string,
  categoryHint: FrameContentCategory | undefined,
  ai: Ai,
): Promise<unknown> {
  const systemPrompt = buildSystemPrompt();
  const userPrompt = buildUserPrompt();
  const isMathHint = categoryHint === 'math';

  if (model === '@cf/meta/llama-3.2-11b-vision-instruct') {
    const bytes = base64ToBytes(cleanedBase64);
    return ai.run(model, {
      prompt: `${systemPrompt}\n\n${userPrompt}`,
      image: Array.from(bytes),
      max_tokens: 1800,
      temperature: 0.1,
    });
  }

  const dataUrl = `data:${mimeType};base64,${cleanedBase64}`;
  const payload: Record<string, unknown> = {
    messages: [
      { role: 'system', content: systemPrompt },
      {
        role: 'user',
        content: [
          { type: 'text', text: userPrompt },
          { type: 'image_url', image_url: { url: dataUrl } },
        ],
      },
    ],
    max_tokens: isMathHint ? 3200 : 2048,
    temperature: 0.1,
  };

  if (model === '@cf/google/gemma-4-26b-a4b-it') {
    payload.chat_template_kwargs = { enable_thinking: isMathHint };
  }

  return ai.run(model as keyof AiModels, payload as never);
}

/**
 * Analyzes a captured lecture frame using a multimodal Workers AI model cascade
 * (default: Gemma 4 26B A4B -> Llama 4 Scout 17B -> Llama 3.2 11B Vision).
 * Never injects garbled local OCR text into the prompt.
 */
export async function analyzeFrameVision(
  req: VisionRequest,
  env: { AI: Ai; VISION_MODEL?: string },
): Promise<VisionResponse> {
  const cleanedBase64 = stripDataUrl(req.imageBase64);
  if (!cleanedBase64) {
    throw new Error('imageBase64 is required for vision analysis.');
  }

  const mimeType = req.mimeType?.trim() || 'image/jpeg';
  const cascade = buildModelCascade(env.VISION_MODEL);
  let bestFallback: VisionResponse | null = null;
  let lastError: unknown = null;

  for (const model of cascade) {
    try {
      const rawResult = await runSingleVisionModel(
        model,
        cleanedBase64,
        mimeType,
        req.categoryHint,
        env.AI,
      );
      const text = extractTextFromAiResult(rawResult).trim();
      if (!text) {
        continue;
      }

      const parsed = parseVisionModelText(text, req.frameHash, model);
      if (isProseOnlyCodeSummary(parsed)) {
        bestFallback = bestFallback ?? parsed;
        continue;
      }

      return parsed;
    } catch (err) {
      lastError = err;
    }
  }

  if (bestFallback) {
    return bestFallback;
  }

  if (lastError instanceof Error) {
    throw lastError;
  }
  throw new Error('All configured Vision AI models returned empty responses.');
}
