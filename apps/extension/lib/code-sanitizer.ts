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

  // Normalize common leading indentation left over after stripping the gutter width.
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
