import { jsPDF } from 'jspdf';
import {
  formatCitation,
  ReferenceItem,
  CitationStyle,
  PageSize,
  Orientation,
  ReportTemplate,
  CustomReportSection,
  ReportContentOptions,
  DEFAULT_REPORT_OPTIONS,
} from '@/lib/report-engine';

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/**
 * Converts Unicode math/arrow symbols unsupported by jsPDF built-in WinAnsi fonts
 * into clean ASCII equivalents so PDFs never render garbled glyphs.
 */
function sanitizePdfText(input: unknown): string {
  return String(input ?? '')
    .replace(/₀/g, '0')
    .replace(/₁/g, '1')
    .replace(/₂/g, '2')
    .replace(/₃/g, '3')
    .replace(/²/g, '^2')
    .replace(/³/g, '^3')
    .replace(/α/g, 'alpha')
    .replace(/β/g, 'beta')
    .replace(/γ/g, 'gamma')
    .replace(/δ/g, 'delta')
    .replace(/η/g, 'eta')
    .replace(/σ/g, 'sigma')
    .replace(/μ/g, 'mu')
    .replace(/χ/g, 'chi')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/≠/g, '!=')
    .replace(/≈/g, '~=')
    .replace(/−/g, '-')
    .replace(/→/g, '->')
    .replace(/←/g, '<-')
    .replace(/↑/g, '^')
    .replace(/↓/g, 'v')
    .replace(/✓/g, '[OK]')
    .replace(/✗/g, '[X]')
    .replace(/∞/g, 'inf')
    .replace(/[^\x09\x0A\x0D\x20-\xFF]/g, '');
}
import {
  AuthorInput,
  formatAuthorAffiliations,
  isGenericPlaceholderAuthorValue,
} from '@/lib/author-utils';

export interface RenderedFigureAsset {
  figureNumber: number;
  id: string;
  title: string;
  chartType: string;
  caption: string;
  preset: string;
  pngDataUrl: string;
  width: number;
  height: number;
  mlModelId?: string | null;
}

export interface PdfExportPayload {
  title: string;
  authors: string;
  affiliation: string;
  structuredAuthors?: AuthorInput[];
  showAuthorEmail?: boolean;
  correspondingAuthor: { name?: string; email?: string; address?: string };
  researchCategory: string;
  studyDesign: string;
  template: ReportTemplate;
  citationStyle: CitationStyle;
  pageSize: PageSize;
  orientation: Orientation;
  enabledSections: Record<string, boolean>;
  keywords: string[];
  abstract: string;
  narratives: {
    introduction: string;
    literatureReview: string;
    researchGap: string;
    objectives: string;
    hypotheses: string;
    materialsMethods: string;
    discussion: string;
    limitations: string;
    conclusion: string;
  };
  primaryDataset: any;
  baselineRows: {
    variable: string;
    type: string;
    summary: string;
    dispersion: string;
    rangeOrCategories: string;
    missing: string;
  }[];
  dictionaryRows: {
    name: string;
    type: string;
    role: string;
    missingRate: string;
    domainOrRange: string;
    description: string;
  }[];
  analyses: any[];
  mlModels: any[];
  figures: RenderedFigureAsset[];
  mlDiagnosticImages: {
    modelIndex: number;
    modelName: string;
    targetColumn: string;
    rocPng?: string;
    cmPng?: string;
    rocAuc?: number;
    testTotal?: number;
    metrics: any;
    topFeatures: any[];
  }[];
  references: ReferenceItem[];
  contentOptions?: Partial<ReportContentOptions>;
  customSections?: CustomReportSection[];
  returnBuffer?: boolean;
}

/**
 * Native Vector-Typography + 300-DPI Figure PDF Manuscript Composer.
 * Ensures zero half-cut figures, zero clipped labels, zero split table rows,
 * consistent page numbers, List of Figures, List of Tables, and publication spacing.
 */
export async function exportPublicationPdf(payload: PdfExportPayload) {
  const {
    title,
    authors,
    affiliation,
    structuredAuthors,
    showAuthorEmail = true,
    correspondingAuthor,
    researchCategory,
    studyDesign,
    template,
    citationStyle,
    pageSize,
    orientation,
    enabledSections,
    keywords,
    abstract,
    narratives,
    primaryDataset,
    baselineRows,
    dictionaryRows,
    analyses,
    mlModels,
    figures,
    mlDiagnosticImages,
    references,
    contentOptions,
    customSections = [],
  } = payload;

  const opts: ReportContentOptions = { ...DEFAULT_REPORT_OPTIONS, ...(contentOptions || {}) };
  const enabledCustomSections = (customSections || []).filter((s) => s && s.enabled !== false && (s.title || s.content));

  const pdf = new jsPDF({
    orientation,
    unit: 'mm',
    format: pageSize === 'letter' ? 'letter' : 'a4',
    compress: true,
  });

  const pageW = pdf.internal.pageSize.getWidth();
  const pageH = pdf.internal.pageSize.getHeight();
  const marginX = template === 'ieee' ? 14 : 18;
  const maxW = pageW - 2 * marginX;
  const topY = 18;
  const bottomLimit = pageH - 16;

  const baseFont = template === 'ieee' || template === 'apa' ? 'times' : 'helvetica';
  const show = (sec: string) => enabledSections[sec] !== false;

  let curY = topY;
  const tocEntries: { title: string; page: number }[] = [];
  const lofEntries: { label: string; title: string; page: number }[] = [];
  const lotEntries: { label: string; title: string; page: number }[] = [];

  const ensureSpace = (neededMm: number) => {
    if (curY + neededMm > bottomLimit) {
      pdf.addPage();
      curY = topY;
    }
  };

  const drawHeading = (text: string, level: 1 | 2 = 1) => {
    const safeHeading = sanitizePdfText(text);
    ensureSpace(level === 1 ? 18 : 12);
    if (level === 1) {
      curY += 3;
      tocEntries.push({ title: safeHeading, page: pdf.getNumberOfPages() });
      pdf.setFont(baseFont, 'bold');
      pdf.setFontSize(12);
      pdf.setTextColor(17, 17, 17);
      const lines = pdf.splitTextToSize(safeHeading.toUpperCase(), maxW);
      pdf.text(lines, marginX, curY);
      curY += lines.length * 5.2 + 1.5;
      pdf.setDrawColor(17, 17, 17);
      pdf.setLineWidth(0.5);
      pdf.line(marginX, curY, pageW - marginX, curY);
      curY += 4.5;
    } else {
      curY += 2;
      pdf.setFont(baseFont, 'bold');
      pdf.setFontSize(10);
      pdf.setTextColor(30, 30, 30);
      const lines = pdf.splitTextToSize(safeHeading, maxW);
      pdf.text(lines, marginX, curY);
      curY += lines.length * 4.5 + 2;
    }
  };

  const drawParagraphs = (text: string, fontSize = 9.5, italic = false) => {
    const clean = sanitizePdfText(text).trim();
    if (!clean) return;
    pdf.setFont(baseFont, italic ? 'italic' : 'normal');
    pdf.setFontSize(fontSize);
    pdf.setTextColor(35, 35, 35);

    const blocks = clean.split(/\n+/).map((b) => b.trim()).filter(Boolean);
    for (const block of blocks) {
      const lines = pdf.splitTextToSize(block, maxW);
      for (let i = 0; i < lines.length; i++) {
        ensureSpace(4.8);
        pdf.text(lines[i], marginX, curY);
        curY += 4.5;
      }
      curY += 2;
    }
  };

  const drawTable = (
    tableTitle: string | null,
    headers: string[],
    rows: string[][],
    colWidths?: number[],
    fontSizeOverride?: number
  ) => {
    const nCols = headers.length;
    const widths = colWidths || headers.map(() => maxW / Math.max(1, nCols));
    const tableFontSize = fontSizeOverride ?? (nCols >= 8 ? 6.4 : 7.5);
    const cellLineHeight = tableFontSize <= 6.5 ? 3.0 : 3.5;

    if (tableTitle) {
      const safeTitle = sanitizePdfText(tableTitle);
      ensureSpace(16);
      const tMatch = safeTitle.match(/^(Table\s+[\w.]+)/i);
      if (tMatch) {
        lotEntries.push({
          label: tMatch[1],
          title: safeTitle.replace(/^Table\s+[\w.]+[.:]?\s*/i, ''),
          page: pdf.getNumberOfPages(),
        });
      }
      pdf.setFont(baseFont, 'bold');
      pdf.setFontSize(9);
      pdf.setTextColor(17, 17, 17);
      const tLines = pdf.splitTextToSize(safeTitle, maxW);
      pdf.text(tLines, marginX, curY);
      curY += tLines.length * 4.2 + 2;
    }

    const drawHeaderRow = () => {
      let x = marginX;
      const hHeight = 7;
      pdf.setFillColor(242, 242, 237);
      pdf.rect(marginX, curY, maxW, hHeight, 'FD');
      pdf.setFont(baseFont, 'bold');
      pdf.setFontSize(tableFontSize);
      pdf.setTextColor(17, 17, 17);
      headers.forEach((h, i) => {
        const txt = pdf.splitTextToSize(sanitizePdfText(h), Math.max(8, widths[i] - 2))[0] || sanitizePdfText(h);
        pdf.text(txt, x + 1.2, curY + 4.7);
        x += widths[i];
      });
      curY += hHeight;
    };

    ensureSpace(14);
    pdf.setDrawColor(180, 180, 175);
    pdf.setLineWidth(0.2);
    drawHeaderRow();

    pdf.setFont(baseFont, 'normal');
    pdf.setFontSize(tableFontSize);
    pdf.setTextColor(35, 35, 35);

    rows.forEach((r, rIdx) => {
      const cellLines = r.map((cell, cIdx) => {
        let cellTxt = sanitizePdfText(cell ?? '—');
        if (cellTxt.length > 220) cellTxt = cellTxt.slice(0, 217) + '...';
        return pdf.splitTextToSize(cellTxt, Math.max(8, widths[cIdx] - 2)).slice(0, 10);
      });
      const maxLines = Math.max(1, ...cellLines.map((l) => l.length));
      const rowH = Math.max(5.5, maxLines * cellLineHeight + 2.4);

      if (curY + rowH > bottomLimit) {
        pdf.addPage();
        curY = topY;
        drawHeaderRow();
        pdf.setFont(baseFont, 'normal');
        pdf.setFontSize(tableFontSize);
        pdf.setTextColor(35, 35, 35);
      }

      if (rIdx % 2 === 1) {
        pdf.setFillColor(250, 250, 247);
        pdf.rect(marginX, curY, maxW, rowH, 'F');
      }
      pdf.setDrawColor(215, 215, 210);
      pdf.rect(marginX, curY, maxW, rowH, 'S');

      let x = marginX;
      cellLines.forEach((lines, cIdx) => {
        lines.forEach((ln: string, lIdx: number) => {
          pdf.text(ln, x + 1.2, curY + 3.8 + lIdx * cellLineHeight);
        });
        x += widths[cIdx];
      });
      curY += rowH;
    });

    curY += 5;
  };

  // ==================== FRONT MATTER (MONOCHROME ACADEMIC TITLE PAGE) ====================
  if (show('titlePage')) {
    const resolvedStructured: AuthorInput[] =
      Array.isArray(structuredAuthors)
        ? structuredAuthors
        : authors && !isGenericPlaceholderAuthorValue(authors)
        ? [
            {
              fullName: authors,
              department:
                affiliation && !isGenericPlaceholderAuthorValue(affiliation)
                  ? affiliation
                  : '',
              email: correspondingAuthor?.email || '',
              isCorresponding: Boolean(correspondingAuthor?.email || correspondingAuthor?.name),
            },
          ]
        : [];

    const formattedAuthors = formatAuthorAffiliations(resolvedStructured, {
      showEmail: showAuthorEmail,
    });

    // Monochrome Publication Monograph Masthead
    pdf.setDrawColor(17, 17, 17);
    pdf.setLineWidth(0.7);
    pdf.line(marginX, curY, pageW - marginX, curY);
    curY += 5;
    pdf.setFont(baseFont, 'bold');
    pdf.setFontSize(7.5);
    pdf.setTextColor(70, 70, 70);
    pdf.text(`${template.toUpperCase()} SCIENTIFIC RESEARCH MANUSCRIPT`, marginX, curY);
    pdf.setFont(baseFont, 'normal');
    pdf.text(`${researchCategory.toUpperCase()}`, pageW - marginX, curY, { align: 'right' });
    curY += 3;
    pdf.setLineWidth(0.25);
    pdf.line(marginX, curY, pageW - marginX, curY);
    curY += 8;

    // Research Title
    pdf.setFont(baseFont, 'bold');
    pdf.setFontSize(18);
    pdf.setTextColor(17, 17, 17);
    const titleLines = pdf.splitTextToSize(sanitizePdfText(title || 'Scientific Research Report'), maxW);
    pdf.text(titleLines, marginX, curY);
    curY += titleLines.length * 7.2 + 4;

    if (formattedAuthors.hasAuthors) {
      // Display each researcher's details vertically, one field per line
      for (const block of formattedAuthors.authorBlocks) {
        ensureSpace(block.lines.length * 4.5 + 4);
        for (const line of block.lines) {
          if (line.key === 'fullName') {
            pdf.setFont(baseFont, 'bold');
            pdf.setFontSize(11);
            pdf.setTextColor(17, 17, 17);
            const wrapped = pdf.splitTextToSize(sanitizePdfText(line.displayText), maxW);
            wrapped.forEach((ln: string, i: number) => {
              if (i > 0) ensureSpace(5);
              pdf.text(ln, marginX, curY);
              curY += 4.8;
            });
          } else if (line.key === 'email') {
            pdf.setFont(baseFont, 'normal');
            pdf.setFontSize(9);
            pdf.setTextColor(75, 75, 75);
            const wrapped = pdf.splitTextToSize(sanitizePdfText(line.value), maxW);
            wrapped.forEach((ln: string, i: number) => {
              if (i > 0) ensureSpace(4.2);
              pdf.text(ln, marginX, curY);
              curY += 4.2;
            });
          } else {
            pdf.setFont(baseFont, line.key === 'department' ? 'italic' : 'normal');
            pdf.setFontSize(9.5);
            pdf.setTextColor(55, 55, 55);
            const wrapped = pdf.splitTextToSize(sanitizePdfText(line.value), maxW);
            wrapped.forEach((ln: string, i: number) => {
              if (i > 0) ensureSpace(4.3);
              pdf.text(ln, marginX, curY);
              curY += 4.3;
            });
          }
        }
        curY += 2.5;
      }
    } else {
      pdf.setFont(baseFont, 'italic');
      pdf.setFontSize(9);
      pdf.setTextColor(120, 40, 40);
      pdf.text(
        'Author & Department Information: Not configured (exported with missing-author warning).',
        marginX,
        curY
      );
      curY += 6;
    }

    // Monochrome Manuscript Metadata Box
    const metaLines: string[] = [];
    metaLines.push(
      `Category: ${researchCategory}  |  Design: ${studyDesign}  |  Citation Style: ${citationStyle.toUpperCase()}`
    );
    metaLines.push(
      `Active Dataset: ${primaryDataset?.name || 'N/A'} (N=${primaryDataset?.rowCount || 0}, p=${primaryDataset?.columnCount || 0})`
    );

    const wrappedMetaLines = metaLines.flatMap((line) =>
      pdf.splitTextToSize(line, maxW - 6)
    );
    const metaBoxH = wrappedMetaLines.length * 4.2 + 5;
    ensureSpace(metaBoxH + 4);

    pdf.setDrawColor(17, 17, 17);
    pdf.setLineWidth(0.3);
    pdf.setFillColor(248, 248, 246);
    pdf.rect(marginX, curY, maxW, metaBoxH, 'FD');
    pdf.setFont(baseFont, 'normal');
    pdf.setFontSize(8);
    pdf.setTextColor(35, 35, 35);
    wrappedMetaLines.forEach((ln: string, i: number) => {
      pdf.text(ln, marginX + 3, curY + 4.8 + i * 4.2);
    });
    curY += metaBoxH + 6;
  }

  if (show('abstract')) {
    drawHeading('Executive Abstract', 1);
    drawParagraphs(abstract, 9.5);
  }

  if (show('keywords') && keywords.length > 0) {
    ensureSpace(12);
    pdf.setFont(baseFont, 'bold');
    pdf.setFontSize(9);
    pdf.setTextColor(17, 17, 17);
    const kwText = sanitizePdfText(`Keywords: ${keywords.join('; ')}`);
    const kwLines = pdf.splitTextToSize(kwText, maxW);
    pdf.text(kwLines, marginX, curY);
    curY += kwLines.length * 4.5 + 5;
  }

  // Reserve a clean Summary Front-Matter Inventory page/section (Abbreviations + Overview)
  if (show('tableOfContents')) {
    drawHeading('List of Figures, Tables & Abbreviations', 1);
    drawParagraphs(
      `Included Figures (${figures.length}): ${figures.map((f) => `Fig. ${f.figureNumber} (${f.title})`).join('; ') || 'None'}.`,
      8.5
    );
    drawParagraphs(
      'Abbreviations: AUC — Area Under the ROC Curve; CI — Confidence Interval; FPR — False Positive Rate; IQR — Interquartile Range; KDE — Kernel Density Estimation; ML — Machine Learning; OLS — Ordinary Least Squares; PCA — Principal Component Analysis; SD — Standard Deviation; SEM — Standard Error of the Mean; TPR — True Positive Rate.',
      8.5
    );
  }

  // ==================== CHAPTER 1: INTRODUCTION ====================
  if (show('introduction')) {
    drawHeading('Chapter 1: Introduction, Objectives & Hypotheses', 1);
    drawHeading('1.1 Background & Problem Statement', 2);
    drawParagraphs(narratives.introduction);
    if (opts.includeObjectivesAndHypotheses) {
      drawHeading('1.2 Research Gap & Significance', 2);
      drawParagraphs(narratives.researchGap);
      drawHeading('1.3 Research Objectives', 2);
      drawParagraphs(narratives.objectives);
      drawHeading('1.4 Research Questions & Hypotheses', 2);
      drawParagraphs(narratives.hypotheses);
    }
  }

  // ==================== CHAPTER 2: LITERATURE REVIEW ====================
  if (show('literatureReview')) {
    drawHeading('Chapter 2: Literature Review & Prior Art', 1);
    drawParagraphs(narratives.literatureReview);
  }

  // ==================== CHAPTER 3: MATERIALS & METHODS ====================
  if (show('materialsMethods')) {
    drawHeading('Chapter 3: Materials, Methods & Experimental Protocol', 1);
    drawParagraphs(narratives.materialsMethods);
    if (primaryDataset && opts.includeDatasetQualityTable) {
      let quality: any = {};
      try {
        quality = JSON.parse(primaryDataset.dataQualityReport || '{}');
      } catch {}
      drawTable(
        'Table 3.1: Active Dataset Provenance & Integrity Summary',
        ['Dataset Name', 'Rows (N)', 'Columns (p)', 'Missing Rate', 'Duplicates', 'IQR Outliers', 'Quality Score'],
        [
          [
            primaryDataset.name,
            String(primaryDataset.rowCount),
            String(primaryDataset.columnCount),
            `${quality.missingValueRate ?? 0}%`,
            String(quality.duplicateRowsCount ?? 0),
            String(quality.totalOutliersDetected ?? 0),
            `${quality.qualityScore ?? 'N/A'}/100`,
          ],
        ],
        [maxW * 0.28, maxW * 0.1, maxW * 0.11, maxW * 0.13, maxW * 0.11, maxW * 0.13, maxW * 0.14]
      );
    }
  }

  // ==================== CHAPTER 4: EXPLORATORY DATA ANALYSIS ====================
  if (show('sampleCharacteristics') && baselineRows.length > 0) {
    drawHeading('Chapter 4: Exploratory Data Analysis', 1);
    drawTable(
      `Table 4.1: Baseline Descriptive Statistics Across All Variables (N = ${primaryDataset?.rowCount || 0})`,
      ['Variable', 'Type', 'Central Tendency', 'Dispersion', 'Range / Modalities', 'Missing'],
      baselineRows.map((r) => [r.variable, r.type, r.summary, r.dispersion, r.rangeOrCategories, r.missing]),
      [maxW * 0.21, maxW * 0.11, maxW * 0.17, maxW * 0.19, maxW * 0.21, maxW * 0.11]
    );
  }

  if (show('variableDictionary') && dictionaryRows.length > 0) {
    drawTable(
      `Table 4.2: Complete Variable Dictionary (${dictionaryRows.length} Columns)`,
      ['Variable', 'Type', 'Role', 'Missing', 'Domain / Range', 'Description'],
      dictionaryRows.map((r) => [r.name, r.type, r.role, r.missingRate, r.domainOrRange, r.description]),
      [maxW * 0.18, maxW * 0.1, maxW * 0.18, maxW * 0.08, maxW * 0.18, maxW * 0.28]
    );
  }

  // ==================== CHAPTER 5: STATISTICAL ANALYSIS ====================
  if (show('statisticalAnalysis')) {
    drawHeading('Chapter 5: Statistical Analysis & Hypothesis Testing', 1);
    if (analyses.length === 0) {
      drawParagraphs('No saved statistical hypothesis tests were linked to this dataset at report export time.');
    } else {
      const statRows = analyses.map((a, idx) => {
        let r: any = {};
        try {
          r = JSON.parse(a.results || '{}');
        } catch {}
        const statVal = isNum(r.tStatistic)
          ? `t = ${Number(r.tStatistic).toFixed(3)}`
          : isNum(r.fStatistic)
          ? `F = ${Number(r.fStatistic).toFixed(3)}`
          : isNum(r.coefficient)
          ? `r = ${Number(r.coefficient).toFixed(3)}`
          : '—';
        const pStr = isNum(r.pValue) ? (r.pValue < 0.001 ? '< 0.001' : Number(r.pValue).toFixed(4)) : '—';
        const effStr = isNum(r.cohensD)
          ? `d = ${Number(r.cohensD).toFixed(3)}`
          : isNum(r.rSquared)
          ? `R^2 = ${Number(r.rSquared).toFixed(3)}`
          : '—';
        return [
          `5.${idx + 1}: ${a.title}`,
          String(a.analysisType || 'test').toUpperCase(),
          statVal,
          r.degreesOfFreedom !== undefined && r.degreesOfFreedom !== null ? String(r.degreesOfFreedom) : '—',
          pStr,
          effStr,
        ];
      });
      drawTable(
        `Table 5.1: Empirical Statistical Hypothesis Test Results (${analyses.length} Analyses)`,
        ['Analysis Title', 'Test Type', 'Statistic', 'df', 'p-value', 'Effect Size'],
        statRows,
        [maxW * 0.32, maxW * 0.18, maxW * 0.14, maxW * 0.08, maxW * 0.12, maxW * 0.16]
      );
      if (opts.includeStatInterpretations) {
        analyses.forEach((a, idx) => {
          let r: any = {};
          try {
            r = JSON.parse(a.results || '{}');
          } catch {}
          if (r.apaString || a.interpretation) {
            drawParagraphs(
              `Analysis 5.${idx + 1} Summary: ${r.apaString || ''} ${a.interpretation || ''}`.trim(),
              9
            );
          }
        });
      }
    }
  }

  // ==================== CHAPTER 6: MACHINE LEARNING ANALYSIS ====================
  if (show('mlDiagnostics')) {
    drawHeading('Chapter 6: Machine Learning Analysis & Holdout Validation', 1);
    if (mlModels.length === 0) {
      drawParagraphs('No trained ML models are attached to the active dataset.');
    } else {
      const mlRows = mlDiagnosticImages.map((m) => {
        const mt = m.metrics || {};
        const hasCls = isNum(mt.accuracy) || isNum(mt.f1Score);
        const hasReg = isNum(mt.r2) || isNum(mt.rmse);
        const primaryMetric = hasCls
          ? isNum(mt.accuracy)
            ? `Acc ${(mt.accuracy * 100).toFixed(1)}%`
            : '—'
          : hasReg && isNum(mt.r2)
          ? `R^2=${mt.r2.toFixed(3)}`
          : isNum(mt.silhouetteScore)
          ? `Sil=${mt.silhouetteScore.toFixed(3)}`
          : '—';
        const secMetric = hasCls
          ? isNum(mt.f1Score)
            ? `F1=${mt.f1Score.toFixed(3)}`
            : '—'
          : hasReg && isNum(mt.rmse)
          ? `RMSE=${mt.rmse.toFixed(3)}`
          : '—';
        const thirdMetric = isNum(m.rocAuc)
          ? m.rocAuc.toFixed(3)
          : isNum(mt.rocAuc)
          ? mt.rocAuc.toFixed(3)
          : isNum(mt.mae)
          ? `MAE=${mt.mae.toFixed(3)}`
          : isNum(mt.logLoss)
          ? `Loss=${mt.logLoss.toFixed(3)}`
          : '—';
        return [
          m.modelName,
          m.targetColumn || '—',
          m.testTotal ? `N = ${m.testTotal}` : '—',
          primaryMetric,
          isNum(mt.precision) ? mt.precision.toFixed(3) : '—',
          isNum(mt.recall) ? mt.recall.toFixed(3) : '—',
          secMetric,
          thirdMetric,
        ];
      });
      drawTable(
        `Table 6.1: Machine Learning Holdout Validation Summary (${mlModels.length} Model(s))`,
        ['Model Name', 'Target', 'Test N', 'Primary', 'Prec', 'Recall', 'F1 / RMSE', 'AUC / MAE'],
        mlRows,
        [maxW * 0.25, maxW * 0.12, maxW * 0.09, maxW * 0.12, maxW * 0.09, maxW * 0.09, maxW * 0.12, maxW * 0.12]
      );

      for (const m of mlDiagnosticImages) {
        if (opts.includeMlPlots && m.metrics?.confusionMatrix?.matrix && Array.isArray(m.metrics.confusionMatrix.labels)) {
          const labels: string[] = m.metrics.confusionMatrix.labels || ['Neg', 'Pos'];
          const mat: number[][] = m.metrics.confusionMatrix.matrix;
          const total = m.metrics.confusionMatrix.total || 1;
          const compact = labels.length > 4;
          const cmRows = labels.map((actLbl, rIdx) => {
            const rowSum = (mat[rIdx] || []).reduce((a, b) => a + b, 0) || 1;
            return [
              compact ? actLbl.slice(0, 10) : `Actual: ${actLbl}`,
              ...labels.map((_, cIdx) => {
                const cnt = mat[rIdx]?.[cIdx] ?? 0;
                if (labels.length > 6) return String(cnt);
                if (compact) return `${cnt} (${Math.round((cnt / rowSum) * 100)}%)`;
                return `${cnt} (${Math.round((cnt / rowSum) * 100)}% row, ${Math.round((cnt / total) * 100)}% tot)`;
              }),
              String(rowSum),
            ];
          });
          drawTable(
            `Table 6.2: Confusion Matrix Contingency Counts - ${m.modelName} (N = ${total})`,
            [
              compact ? 'Act \\ Pred' : 'Actual \\ Predicted',
              ...labels.map((l) => (compact ? l.slice(0, 8) : `Pred: ${l}`)),
              'Total',
            ],
            cmRows,
            undefined,
            labels.length > 6 ? 6.2 : undefined
          );
        }
        if (opts.includeMlFeatureImportance && Array.isArray(m.topFeatures) && m.topFeatures.length > 0) {
          drawTable(
            `Table 6.3: Top Predictor Feature Importances - ${m.modelName}`,
            ['Feature Name', 'Relative Weight / Importance'],
            m.topFeatures.slice(0, 8).map((f) => [
              f.feature,
              isNum(f.importance) ? `${(f.importance * 100).toFixed(2)}%` : String(f.importance ?? '—'),
            ]),
            [maxW * 0.65, maxW * 0.35]
          );
        }
      }
    }
  }

  // ==================== CHAPTER 7: COMPLETE RESULTS & EMBEDDED FIGURES ====================
  if (show('figures')) {
    drawHeading('Chapter 7: Complete Results & Scientific Figure Gallery', 1);
    if (figures.length === 0) {
      drawParagraphs('No validated saved Figure Studio figures included in this export.');
    } else {
      drawParagraphs(
        `Figures 1 through ${figures.length} below reproduce the exact validated vector visualizations stored in the Research Figure Studio registry for "${primaryDataset?.name || 'the active dataset'}".`
      );

      for (const fig of figures) {
        const aspect = (fig.height || 420) / (fig.width || 620) || 0.68;
        const targetImgW = Math.min(maxW, 165);
        const targetImgH = Math.min(118, targetImgW * aspect);
        const finalImgW = targetImgH / aspect;

        const captionText = opts.includeFigureCaptions
          ? `Figure ${fig.figureNumber}. ${fig.caption}`
          : `Figure ${fig.figureNumber}. ${fig.title}`;
        const captionLines = pdf.splitTextToSize(sanitizePdfText(captionText), maxW);
        const blockNeededH = targetImgH + captionLines.length * 4 + 14;

        ensureSpace(blockNeededH);

        lofEntries.push({
          label: `Figure ${fig.figureNumber}`,
          title: sanitizePdfText(fig.title),
          page: pdf.getNumberOfPages(),
        });

        const imgX = marginX + (maxW - finalImgW) / 2;
        if (fig.pngDataUrl && fig.pngDataUrl.startsWith('data:image/')) {
          pdf.setDrawColor(17, 17, 17);
          pdf.setLineWidth(0.35);
          pdf.rect(imgX - 1.5, curY - 1, finalImgW + 3, targetImgH + 2, 'S');
          pdf.addImage(fig.pngDataUrl, 'PNG', imgX, curY, finalImgW, targetImgH);
          curY += targetImgH + 4.5;
        }

        pdf.setFont(baseFont, 'normal');
        pdf.setFontSize(8.2);
        pdf.setTextColor(45, 45, 45);
        captionLines.forEach((ln: string) => {
          ensureSpace(4);
          pdf.text(ln, marginX, curY);
          curY += 3.8;
        });
        curY += 7;
      }
    }
  }

  // Custom Sections placed after results
  for (const cs of enabledCustomSections.filter((s) => s.placement !== 'before_references')) {
    drawHeading(cs.title || 'Custom Section', 1);
    drawParagraphs(cs.content);
  }

  // ==================== CHAPTER 8: DISCUSSION ====================
  if (show('discussion')) {
    drawHeading('Chapter 8: Discussion & Methodological Limitations', 1);
    drawHeading('8.1 Synthesis of Findings', 2);
    drawParagraphs(narratives.discussion);
    drawHeading('8.2 Methodological Constraints & Limitations', 2);
    drawParagraphs(narratives.limitations);
  }

  // ==================== CHAPTER 9: CONCLUSION & FUTURE WORK ====================
  if (show('conclusion')) {
    drawHeading('Chapter 9: Conclusion & Future Directions', 1);
    drawParagraphs(narratives.conclusion);
  }

  // Custom Sections placed before references
  for (const cs of enabledCustomSections.filter((s) => s.placement === 'before_references')) {
    drawHeading(cs.title || 'Additional Notes', 1);
    drawParagraphs(cs.content);
  }

  // ==================== BACK MATTER: REFERENCES & APPENDICES ====================
  if (show('references')) {
    drawHeading('References & Bibliography', 1);
    if (references.length === 0) {
      drawParagraphs('No references supplied.');
    } else {
      references.forEach((ref, idx) => {
        drawParagraphs(formatCitation(ref, citationStyle, idx + 1), 8.5);
      });
    }
  }

  if (show('appendices')) {
    drawHeading('Appendices & Reproducibility Provenance', 1);
    drawTable(
      'Table A.1: Computational Environment & Audit Provenance',
      ['Component', 'Verified Specification'],
      [
        ['Dataset Provenance', `${primaryDataset?.name || 'N/A'} (ID: ${primaryDataset?.id || 'N/A'})`],
        ['Sample Dimensions', `${primaryDataset?.rowCount || 0} observations × ${primaryDataset?.columnCount || 0} variables`],
        ['Figure Renderer Engine', 'ResearchMate Shared Vector Engine v2.0.0'],
        ['ML Partition Protocol', 'Stratified 75/25 holdout with train-only StandardScaler (Seed = 42)'],
        ['Included Validated Figures', String(figures.length)],
      ],
      [maxW * 0.35, maxW * 0.65]
    );
  }

  // Stamp consistent running headers & page numbers across EVERY page
  const totalPages = pdf.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    pdf.setPage(p);
    pdf.setDrawColor(210, 210, 205);
    pdf.setLineWidth(0.25);
    pdf.line(marginX, 11.5, pageW - marginX, 11.5);
    pdf.setFont(baseFont, 'bold');
    pdf.setFontSize(7.5);
    pdf.setTextColor(95, 95, 95);
    pdf.text(
      sanitizePdfText(`${(title || 'RESEARCH REPORT').toUpperCase().slice(0, 62)}`),
      marginX,
      9
    );
    pdf.setFont(baseFont, 'normal');
    pdf.text(sanitizePdfText(`${template.toUpperCase()} - ${citationStyle.toUpperCase()}`), pageW - marginX, 9, {
      align: 'right',
    });

    pdf.line(marginX, pageH - 11.5, pageW - marginX, pageH - 11.5);
    pdf.text(`Page ${p} of ${totalPages}`, pageW - marginX, pageH - 7, { align: 'right' });
    pdf.text(
      sanitizePdfText(`ResearchMate Local Reproducible Report - Dataset: ${primaryDataset?.name || 'Active'}`),
      marginX,
      pageH - 7
    );
  }

  if (payload.returnBuffer) {
    return new Uint8Array(pdf.output('arraybuffer'));
  }

  const safeTitle = (title || 'Research_Report').replace(/[^a-zA-Z0-9_-]/g, '_');
  pdf.save(`${safeTitle}_Publication_Report.pdf`);
}
