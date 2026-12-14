import * as XLSX from 'xlsx';
import Papa from 'papaparse';
import mammoth from 'mammoth';
import prisma from '@/lib/db';

export type SupportedDocFormat =
  | 'pdf'
  | 'docx'
  | 'doc'
  | 'txt'
  | 'md'
  | 'csv'
  | 'xlsx'
  | 'xls'
  | 'json';

export interface ExtractedChunkInput {
  chunkIndex: number;
  pageNumber?: number;
  sheetName?: string;
  sectionTitle?: string;
  rowRange?: string;
  tableIndex?: number;
  content: string;
  keywords: string;
  vectorJson: string;
}

export interface RetrievedDocumentPassage {
  id: string;
  documentId: string;
  filename: string;
  fileType: string;
  pageNumber: number | null;
  sheetName: string | null;
  sectionTitle: string | null;
  rowRange: string | null;
  tableIndex: number | null;
  score: number;
  content: string;
  citationLabel: string;
}

const STOPWORDS = new Set([
  'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'for', 'with',
  'by', 'as', 'from', 'that', 'this', 'it', 'are', 'was', 'were', 'be', 'been', 'have', 'has',
  'had', 'do', 'does', 'did', 'can', 'could', 'would', 'should', 'will', 'what', 'when',
  'where', 'who', 'why', 'how', 'my', 'our', 'your', 'about', 'into', 'than', 'then', 'so',
]);

const VECTOR_DIM = 128;

export function tokenizeText(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_.\-\s]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t));
}

export function extractKeywords(text: string, limit = 24): string {
  const counts: Record<string, number> = {};
  for (const tok of tokenizeText(text)) {
    counts[tok] = (counts[tok] || 0) + 1;
  }
  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([word]) => word)
    .join(', ');
}

/**
 * Deterministic 128-dimensional L2-normalized semantic vector combining word tokens
 * and character 3-grams so semantic similarity retrieval works reliably offline and online.
 */
export function computeSemanticVector(text: string): number[] {
  const vec = new Array<number>(VECTOR_DIM).fill(0);
  const tokens = tokenizeText(text);

  const hashAdd = (token: string, weight: number) => {
    let h1 = 2166136261;
    for (let i = 0; i < token.length; i++) {
      h1 ^= token.charCodeAt(i);
      h1 = Math.imul(h1, 16777619);
    }
    const idx = Math.abs(h1) % VECTOR_DIM;
    const sign = (h1 & 1) === 0 ? 1 : -1;
    vec[idx] += sign * weight;
  };

  for (const tok of tokens) {
    hashAdd(tok, 1.5);
    if (tok.length >= 4) {
      for (let i = 0; i <= tok.length - 3; i++) {
        hashAdd(tok.slice(i, i + 3), 0.45);
      }
    }
  }

  let norm = 0;
  for (let i = 0; i < VECTOR_DIM; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm);
  if (norm > 0) {
    for (let i = 0; i < VECTOR_DIM; i++) {
      vec[i] = Math.round((vec[i] / norm) * 10000) / 10000;
    }
  }
  return vec;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

function splitTextIntoChunks(text: string, maxChars = 950, overlap = 150): string[] {
  const cleaned = text.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (!cleaned) return [];
  if (cleaned.length <= maxChars) return [cleaned];

  const chunks: string[] = [];
  let start = 0;
  while (start < cleaned.length) {
    let end = Math.min(cleaned.length, start + maxChars);
    if (end < cleaned.length) {
      const breakPos = Math.max(
        cleaned.lastIndexOf('\n\n', end),
        cleaned.lastIndexOf('. ', end),
        cleaned.lastIndexOf('\n', end)
      );
      if (breakPos > start + maxChars * 0.45) {
        end = breakPos + 1;
      }
    }
    const slice = cleaned.slice(start, end).trim();
    if (slice) chunks.push(slice);
    if (end >= cleaned.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks;
}

function detectSectionTitle(text: string): string | undefined {
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
  for (const line of lines.slice(0, 5)) {
    const clean = line.replace(/^#+\s*/, '');
    if (
      /^(abstract|introduction|literature review|methodology|materials and methods|methods|results|discussion|conclusion|limitations|future scope|references|appendix)/i.test(
        clean
      )
    ) {
      return clean.slice(0, 80);
    }
    if (line.startsWith('#')) {
      return clean.slice(0, 80);
    }
  }
  return undefined;
}

function detectTableIndex(text: string): number | undefined {
  const m = text.match(/\btable\s+(\d+)\b/i);
  if (m) return parseInt(m[1], 10);
  return undefined;
}

function htmlTablesToMarkdown(html: string): { markdownText: string; tableCount: number } {
  let tableCount = 0;
  const markdownText = html
    .replace(/<table[^>]*>([\s\S]*?)<\/table>/gi, (_, tableInner: string) => {
      tableCount++;
      const rows: string[][] = [];
      const rowMatches = tableInner.match(/<tr[^>]*>([\s\S]*?)<\/tr>/gi) || [];
      for (const rowHtml of rowMatches) {
        const cellMatches = rowHtml.match(/<(th|td)[^>]*>([\s\S]*?)<\/(th|td)>/gi) || [];
        const cells = cellMatches.map((c) =>
          c.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()
        );
        if (cells.length > 0) rows.push(cells);
      }
      if (rows.length === 0) return '';
      const header = rows[0];
      const sep = header.map(() => '---');
      const lines = [
        `\n[Table ${tableCount}]\n| ${header.join(' | ')} |`,
        `| ${sep.join(' | ')} |`,
        ...rows.slice(1).map((r) => `| ${r.join(' | ')} |`),
      ];
      return lines.join('\n') + '\n\n';
    })
    .replace(/<h([1-6])[^>]*>([\s\S]*?)<\/h\1>/gi, (_, lvl, inner) => {
      const clean = inner.replace(/<[^>]+>/g, '').trim();
      return `\n${'#'.repeat(Number(lvl))} ${clean}\n`;
    })
    .replace(/<\/(p|div|li|tr)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  return { markdownText, tableCount };
}

function extractLegacyDocText(buffer: Buffer): string {
  // Extract readable ASCII & UTF-16LE runs cleanly from legacy binary .doc files
  const asciiRuns = buffer.toString('latin1').match(/[\x20-\x7E\r\n\t]{6,}/g) || [];
  const utf16Runs = buffer.toString('utf16le').match(/[A-Za-z0-9.,;:!?'"()\-/\s]{8,}/g) || [];
  const combined = [...utf16Runs, ...asciiRuns]
    .map((s) => s.replace(/\s+/g, ' ').trim())
    .filter((s) => /[a-zA-Z]{3,}/.test(s) && !/^Microsoft|Word\.Document|Root Entry|SummaryInformation/i.test(s));
  const unique = Array.from(new Set(combined));
  return unique.join('\n');
}

export async function extractAndChunkDocument(
  buffer: Buffer,
  filename: string
): Promise<{
  fileType: SupportedDocFormat;
  pageCount: number;
  summary: string;
  metadata: Record<string, any>;
  chunks: ExtractedChunkInput[];
}> {
  const ext = (filename.split('.').pop()?.toLowerCase() || 'txt') as SupportedDocFormat;
  const chunks: ExtractedChunkInput[] = [];
  let pageCount = 1;
  const metadata: Record<string, any> = { filename, format: ext };

  const pushChunk = (
    content: string,
    opts: {
      pageNumber?: number;
      sheetName?: string;
      sectionTitle?: string;
      rowRange?: string;
      tableIndex?: number;
    } = {}
  ) => {
    const trimmed = content.trim();
    if (!trimmed) return;
    const vector = computeSemanticVector(trimmed);
    chunks.push({
      chunkIndex: chunks.length,
      pageNumber: opts.pageNumber,
      sheetName: opts.sheetName,
      sectionTitle: opts.sectionTitle ?? detectSectionTitle(trimmed),
      rowRange: opts.rowRange,
      tableIndex: opts.tableIndex ?? detectTableIndex(trimmed),
      content: trimmed,
      keywords: extractKeywords(trimmed),
      vectorJson: JSON.stringify(vector),
    });
  };

  if (ext === 'pdf') {
    const { extractText } = await import('unpdf');
    const result = await extractText(new Uint8Array(buffer), { mergePages: false });
    const pages = Array.isArray(result.text) ? result.text : [String(result.text || '')];
    pageCount = result.totalPages || pages.length || 1;
    metadata.totalPages = pageCount;

    let runningTableIdx = 0;
    pages.forEach((pageText, idx) => {
      const pageNum = idx + 1;
      const parts = splitTextIntoChunks(pageText, 950, 150);
      if (parts.length === 0 && pageText.trim()) parts.push(pageText.trim());
      for (const part of parts) {
        const detectedTable = detectTableIndex(part);
        if (detectedTable) runningTableIdx = detectedTable;
        pushChunk(part, {
          pageNumber: pageNum,
          tableIndex: detectedTable,
        });
      }
    });
  } else if (ext === 'docx') {
    const htmlRes = await mammoth.convertToHtml({ buffer });
    const { markdownText, tableCount } = htmlTablesToMarkdown(htmlRes.value || '');
    const fallbackText =
      markdownText.length > 30
        ? markdownText
        : (await mammoth.extractRawText({ buffer })).value || '';
    metadata.tableCount = tableCount;
    const parts = splitTextIntoChunks(fallbackText, 950, 150);
    pageCount = Math.max(1, Math.ceil(parts.length / 3));
    parts.forEach((part, idx) => {
      pushChunk(part, {
        pageNumber: Math.floor(idx / 3) + 1,
      });
    });
  } else if (ext === 'doc') {
    const text = extractLegacyDocText(buffer);
    const parts = splitTextIntoChunks(text, 950, 150);
    pageCount = Math.max(1, Math.ceil(parts.length / 3));
    parts.forEach((part, idx) => {
      pushChunk(part, { pageNumber: Math.floor(idx / 3) + 1 });
    });
  } else if (ext === 'xlsx' || ext === 'xls') {
    const workbook = XLSX.read(buffer, { type: 'buffer' });
    metadata.sheetNames = workbook.SheetNames;
    pageCount = workbook.SheetNames.length || 1;
    let tableIdx = 0;

    for (const sheetName of workbook.SheetNames) {
      tableIdx++;
      const sheet = workbook.Sheets[sheetName];
      const rows = XLSX.utils.sheet_to_json<Record<string, any>>(sheet, { defval: null });
      const columns = rows.length > 0 ? Object.keys(rows[0]) : [];
      metadata[`columns_${sheetName}`] = columns;

      const batchSize = 25;
      for (let i = 0; i < Math.min(rows.length, 1000); i += batchSize) {
        const batch = rows.slice(i, i + batchSize);
        const rowRange = `Rows ${i + 1}-${i + batch.length}`;
        const lines = batch.map((r, rIdx) => `Row ${i + rIdx + 1}: ${JSON.stringify(r)}`);
        pushChunk(
          `Sheet: "${sheetName}" | ${rowRange} | Columns: [${columns.join(', ')}]\n${lines.join('\n')}`,
          {
            sheetName,
            rowRange,
            tableIndex: tableIdx,
            sectionTitle: `Sheet: ${sheetName}`,
          }
        );
      }
    }
  } else if (ext === 'csv') {
    const text = buffer.toString('utf-8');
    const parsed = Papa.parse<Record<string, any>>(text, {
      header: true,
      skipEmptyLines: 'greedy',
      dynamicTyping: true,
    });
    const rows = parsed.data || [];
    const columns = rows.length > 0 ? Object.keys(rows[0]) : [];
    metadata.columns = columns;
    metadata.rowCount = rows.length;
    pageCount = Math.max(1, Math.ceil(Math.min(rows.length, 1000) / 25));

    const batchSize = 25;
    for (let i = 0; i < Math.min(rows.length, 1000); i += batchSize) {
      const batch = rows.slice(i, i + batchSize);
      const rowRange = `Rows ${i + 1}-${i + batch.length}`;
      const lines = batch.map((r, rIdx) => `Row ${i + rIdx + 1}: ${JSON.stringify(r)}`);
      pushChunk(
        `CSV Document: "${filename}" | ${rowRange} | Columns: [${columns.join(', ')}]\n${lines.join('\n')}`,
        {
          rowRange,
          tableIndex: 1,
          sectionTitle: `Columns (${columns.length})`,
        }
      );
    }
  } else if (ext === 'json') {
    const raw = buffer.toString('utf-8');
    let formatted = raw;
    try {
      const parsed = JSON.parse(raw);
      formatted = JSON.stringify(parsed, null, 2);
      if (Array.isArray(parsed)) {
        metadata.rowCount = parsed.length;
      }
    } catch {}
    const parts = splitTextIntoChunks(formatted.slice(0, 200000), 950, 120);
    pageCount = Math.max(1, Math.ceil(parts.length / 4));
    parts.forEach((part, idx) => {
      pushChunk(part, {
        sectionTitle: `JSON Segment ${idx + 1}`,
        rowRange: `Segment ${idx + 1}`,
      });
    });
  } else {
    // txt, md
    const text = buffer.toString('utf-8');
    const parts = splitTextIntoChunks(text, 950, 150);
    pageCount = Math.max(1, Math.ceil(parts.length / 3));
    parts.forEach((part, idx) => {
      pushChunk(part, {
        pageNumber: Math.floor(idx / 3) + 1,
      });
    });
  }

  const firstContent = chunks[0]?.content || '';
  const summary = firstContent.slice(0, 280).replace(/\s+/g, ' ').trim();

  return {
    fileType: ext,
    pageCount,
    summary,
    metadata,
    chunks,
  };
}

export async function indexDocumentBuffer(params: {
  buffer: Buffer;
  filename: string;
  projectId?: string | null;
  conversationId?: string | null;
}) {
  const { buffer, filename, projectId, conversationId } = params;
  const extracted = await extractAndChunkDocument(buffer, filename);

  if (extracted.chunks.length === 0) {
    throw new Error(`No extractable text found in "${filename}".`);
  }

  const doc = await prisma.document.create({
    data: {
      projectId: projectId || null,
      conversationId: conversationId || null,
      filename,
      fileType: extracted.fileType,
      fileSizeBytes: buffer.byteLength,
      pageCount: extracted.pageCount,
      summary: extracted.summary,
      metadataJson: JSON.stringify(extracted.metadata),
    },
  });

  // Insert chunks in batches cleanly
  const batchSize = 50;
  for (let i = 0; i < extracted.chunks.length; i += batchSize) {
    const slice = extracted.chunks.slice(i, i + batchSize);
    await prisma.documentChunk.createMany({
      data: slice.map((c) => ({
        documentId: doc.id,
        projectId: projectId || null,
        chunkIndex: c.chunkIndex,
        pageNumber: c.pageNumber ?? null,
        sheetName: c.sheetName ?? null,
        sectionTitle: c.sectionTitle ?? null,
        rowRange: c.rowRange ?? null,
        tableIndex: c.tableIndex ?? null,
        content: c.content,
        keywords: c.keywords,
        vectorJson: c.vectorJson,
      })),
    });
  }

  return {
    document: doc,
    chunkCount: extracted.chunks.length,
    pageCount: extracted.pageCount,
    metadata: extracted.metadata,
  };
}

function parseQueryMetadataHints(query: string): {
  targetPage?: number;
  targetTable?: number;
  sectionHint?: string;
} {
  const q = query.toLowerCase();
  let targetPage: number | undefined;
  const pageMatch = q.match(/\b(?:page|p\.?)\s*(\d+)\b/i);
  if (pageMatch) targetPage = parseInt(pageMatch[1], 10);

  let targetTable: number | undefined;
  const tableNumMatch = q.match(/\btable\s*(\d+)\b/i);
  if (tableNumMatch) {
    targetTable = parseInt(tableNumMatch[1], 10);
  } else if (/\bfirst\s+table\b/i.test(q)) {
    targetTable = 1;
  } else if (/\bsecond\s+table\b/i.test(q)) {
    targetTable = 2;
  } else if (/\bthird\s+table\b/i.test(q)) {
    targetTable = 3;
  }

  let sectionHint: string | undefined;
  const sections = ['abstract', 'introduction', 'method', 'limitation', 'result', 'discussion', 'conclusion', 'confusion matrix'];
  for (const s of sections) {
    if (q.includes(s)) {
      sectionHint = s;
      break;
    }
  }

  return { targetPage, targetTable, sectionHint };
}

/**
 * Hybrid document retrieval combining:
 * 1. Metadata filtering (projectId, documentId, pageNumber, tableIndex)
 * 2. Full-text keyword / BM25 scoring
 * 3. Semantic vector cosine similarity
 * 4. Combined relevance ranking with exact source citations
 */
export async function searchDocumentsHybrid(params: {
  query: string;
  projectId?: string | null;
  documentIds?: string[];
  topK?: number;
}): Promise<{
  passages: RetrievedDocumentPassage[];
  totalChunksSearched: number;
  searchedDocuments: { id: string; filename: string; fileType: string; pageCount: number }[];
}> {
  const { query, projectId, documentIds, topK = 6 } = params;
  const hints = parseQueryMetadataHints(query);

  const docs = await prisma.document.findMany({
    where: {
      ...(projectId ? { projectId } : {}),
      ...(documentIds && documentIds.length > 0 ? { id: { in: documentIds } } : {}),
    },
    select: {
      id: true,
      filename: true,
      fileType: true,
      pageCount: true,
    },
    orderBy: { createdAt: 'desc' },
  });

  if (docs.length === 0) {
    return { passages: [], totalChunksSearched: 0, searchedDocuments: [] };
  }

  const docMap = new Map(docs.map((d) => [d.id, d]));

  const chunks = await prisma.documentChunk.findMany({
    where: {
      documentId: { in: docs.map((d) => d.id) },
    },
    orderBy: [{ documentId: 'asc' }, { chunkIndex: 'asc' }],
  });

  const queryTokens = tokenizeText(query);
  const queryVec = computeSemanticVector(query);

  const scored = chunks.map((chunk) => {
    const doc = docMap.get(chunk.documentId)!;
    const contentLower = chunk.content.toLowerCase();

    // 1. Keyword / BM25-style score
    let keywordScore = 0;
    for (const tok of queryTokens) {
      if (contentLower.includes(tok)) {
        const matches = contentLower.split(tok).length - 1;
        keywordScore += Math.min(3, matches) * 1.0;
      }
      if (chunk.keywords.toLowerCase().includes(tok)) {
        keywordScore += 0.5;
      }
    }
    const normalizedKeywordScore =
      queryTokens.length > 0 ? Math.min(1, keywordScore / (queryTokens.length * 1.8)) : 0;

    // 2. Semantic vector cosine similarity
    let semanticScore = 0;
    if (chunk.vectorJson) {
      try {
        const vec = JSON.parse(chunk.vectorJson) as number[];
        semanticScore = Math.max(0, cosineSimilarity(queryVec, vec));
      } catch {}
    }

    // 3. Metadata match boost (exact page, table, section, or filename match)
    let metadataBoost = 0;
    if (hints.targetPage !== undefined && chunk.pageNumber === hints.targetPage) {
      metadataBoost += 1.5;
    }
    if (hints.targetTable !== undefined) {
      if (chunk.tableIndex === hints.targetTable) {
        metadataBoost += 1.25;
      } else if (contentLower.includes(`table ${hints.targetTable}`) || contentLower.includes('| --- |')) {
        metadataBoost += 0.6;
      }
    }
    if (hints.sectionHint && (chunk.sectionTitle?.toLowerCase().includes(hints.sectionHint) || contentLower.includes(hints.sectionHint))) {
      metadataBoost += 0.45;
    }
    if (query.toLowerCase().includes(doc.filename.toLowerCase())) {
      metadataBoost += 0.4;
    }

    // Broad query like "summarize my report": favor early chunks (abstract/intro) + high information density
    const broadSummaryBoost =
      /\b(summari[sz]e|overview|about)\b/i.test(query) && chunk.chunkIndex < 3 ? 0.4 : 0;

    const totalScore =
      normalizedKeywordScore * 0.45 + semanticScore * 0.35 + metadataBoost + broadSummaryBoost;

    const locParts: string[] = [];
    if (chunk.pageNumber) locParts.push(`Page ${chunk.pageNumber}`);
    if (chunk.sheetName) locParts.push(`Sheet "${chunk.sheetName}"`);
    if (chunk.rowRange && !chunk.pageNumber) locParts.push(chunk.rowRange);
    if (chunk.tableIndex) locParts.push(`Table ${chunk.tableIndex}`);
    if (chunk.sectionTitle) locParts.push(chunk.sectionTitle);

    const citationLabel = `[Uploaded ${doc.fileType.toUpperCase()} - ${doc.filename}${
      locParts.length > 0 ? `, ${locParts.join(', ')}` : ''
    }]`;

    return {
      id: chunk.id,
      documentId: doc.id,
      filename: doc.filename,
      fileType: doc.fileType,
      pageNumber: chunk.pageNumber,
      sheetName: chunk.sheetName,
      sectionTitle: chunk.sectionTitle,
      rowRange: chunk.rowRange,
      tableIndex: chunk.tableIndex,
      score: Math.round(totalScore * 1000) / 1000,
      content: chunk.content,
      citationLabel,
    };
  });

  scored.sort((a, b) => b.score - a.score);

  // Filter strictly irrelevant hits unless user asked for explicit page/table or broad summary
  const hasExplicitHint = hints.targetPage !== undefined || hints.targetTable !== undefined;
  const topPassages = scored.slice(0, topK).filter((p, idx) => idx === 0 || p.score > 0.08 || hasExplicitHint);

  return {
    passages: topPassages,
    totalChunksSearched: chunks.length,
    searchedDocuments: docs,
  };
}
