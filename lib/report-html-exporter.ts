import {
  BaselineCharacteristicRow,
  CitationStyle,
  CustomReportSection,
  DEFAULT_REPORT_OPTIONS,
  formatCitation,
  ReferenceItem,
  ReportContentOptions,
  ReportTemplate,
  VariableDictionaryRow,
} from '@/lib/report-engine';
import { formatAuthorAffiliations } from '@/lib/author-utils';

export interface HtmlFigureBlock {
  figureNumber: number;
  title: string;
  caption: string;
  svgString: string;
}

export interface HtmlExportPayload {
  title: string;
  template: ReportTemplate;
  researchCategory: string;
  studyDesign: string;
  citationStyle: CitationStyle;
  formattedAuthors: ReturnType<typeof formatAuthorAffiliations>;
  enabledSections: Record<string, boolean>;
  contentOptions?: Partial<ReportContentOptions>;
  keywords: string[];
  abstractText: string;
  narratives: {
    introText: string;
    problemStatementText?: string;
    researchAimText?: string;
    litReviewText: string;
    researchGapText: string;
    objectivesText: string;
    researchQuestionsText?: string;
    hypothesesText: string;
    materialsMethodsText: string;
    edaNarrativeText?: string;
    mlNarrativeText?: string;
    discussionText: string;
    limitationsText: string;
    conclusionText: string;
  };
  primaryDataset: any;
  baselineRows: BaselineCharacteristicRow[];
  dictionaryRows: VariableDictionaryRow[];
  analyses: any[];
  mlModels: any[];
  figures: HtmlFigureBlock[];
  customSections?: CustomReportSection[];
  referencesList: ReferenceItem[];
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

export function escapeHtml(unsafe: unknown): string {
  return String(unsafe ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function buildArchivalReportHtml(payload: HtmlExportPayload): string {
  const {
    title,
    template,
    researchCategory,
    studyDesign,
    citationStyle,
    formattedAuthors,
    enabledSections,
    contentOptions,
    keywords,
    abstractText,
    narratives,
    primaryDataset,
    baselineRows,
    dictionaryRows,
    analyses,
    mlModels,
    figures,
    customSections = [],
    referencesList,
  } = payload;

  const opts: ReportContentOptions = { ...DEFAULT_REPORT_OPTIONS, ...(contentOptions || {}) };
  const show = (id: string) => enabledSections[id] !== false;
  const enabledCustom = customSections.filter((s) => s && s.enabled !== false && (s.title || s.content));
  const nl2br = (txt: string) => escapeHtml(txt).replace(/\n/g, '<br/>');

  const parts: string[] = [];

  if (show('titlePage')) {
    const authorBlocksHtml = formattedAuthors.hasAuthors
      ? formattedAuthors.authorBlocks
          .map((block) => {
            const lineHtml = block.lines
              .map((line) => {
                if (line.key === 'fullName') {
                  const corrSuffix = block.isCorresponding
                    ? ` <span style="font-weight:normal;color:#525252;">* (Corresponding Author)</span>`
                    : '';
                  return `<div style="font-weight:bold;font-size:15px;color:#0A0A0A;">${escapeHtml(
                    block.fullName
                  )}${corrSuffix}</div>`;
                }
                if (line.key === 'email') {
                  if (!opts.includeAuthorEmail) return '';
                  return `<div style="font-family:monospace;font-size:12px;color:#525252;">${escapeHtml(
                    line.value
                  )}</div>`;
                }
                return `<div style="font-size:13px;color:#333;">${escapeHtml(line.value)}</div>`;
              })
              .join('');
            return `<div style="margin-bottom:10px;line-height:1.45;">${lineHtml}</div>`;
          })
          .join('')
      : `<div style="border:1px solid #d4d4d4;padding:8px;font-size:12px;color:#444;background:#fafafa;">Author &amp; Department Information: Not configured (exported with missing-author warning).</div>`;

    parts.push(
      `<div style="font-family:Helvetica,Arial,sans-serif;font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:#555;border-top:2px solid #111;padding-top:8px;">${escapeHtml(
        template.toUpperCase()
      )} SCIENTIFIC MANUSCRIPT • ${escapeHtml(researchCategory)} • ${escapeHtml(studyDesign)}</div>` +
        `<h1>${escapeHtml(title)}</h1>` +
        `<div style="margin:12px 0 20px;padding-bottom:14px;border-bottom:2px solid #0A0A0A;">${authorBlocksHtml}</div>`
    );
  }

  if (show('abstract')) {
    parts.push(`<h2>Executive Abstract</h2><p style="background:#fafafa;padding:12px;border-left:4px solid #0a0a0a;">${nl2br(abstractText)}</p>`);
  }

  if (show('keywords') && keywords.length > 0) {
    parts.push(`<p style="font-family:monospace;font-size:12px;"><strong>Keywords:</strong> ${escapeHtml(keywords.join(' • '))}</p>`);
  }

  if (show('tableOfContents')) {
    const lof = figures.map((f) => `<li><strong>Figure ${f.figureNumber}.</strong> ${escapeHtml(f.title)}</li>`).join('');
    parts.push(
      `<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;background:#fafafa;border:1px solid #e5e5e5;padding:14px;border-radius:8px;margin:16px 0;">` +
        `<div><strong style="font-size:11px;text-transform:uppercase;">List of Figures (${figures.length})</strong><ul style="font-size:11px;">${lof || '<li>None selected</li>'}</ul></div>` +
        `<div><strong style="font-size:11px;text-transform:uppercase;">Abbreviations</strong><p style="font-size:11px;margin:6px 0 0;">AUC, CI, IQR, KDE, ML, OLS, PCA, SD, SEM.</p></div>` +
        `</div>`
    );
  }

  if (show('introduction')) {
    let subHtml = `<p>${nl2br(narratives.introText)}</p>`;
    if (narratives.problemStatementText) subHtml += `<h3>1.2 Problem Statement</h3><p>${nl2br(narratives.problemStatementText)}</p>`;
    if (opts.includeObjectivesAndHypotheses) {
      if (narratives.researchAimText) subHtml += `<h3>1.3 Research Aim</h3><p>${nl2br(narratives.researchAimText)}</p>`;
      if (narratives.researchGapText) subHtml += `<h3>Research Gap</h3><p>${nl2br(narratives.researchGapText)}</p>`;
      if (narratives.objectivesText) subHtml += `<h3>1.4 Research Objectives</h3><p>${nl2br(narratives.objectivesText)}</p>`;
      if (narratives.researchQuestionsText) subHtml += `<h3>1.5 Research Questions</h3><p>${nl2br(narratives.researchQuestionsText)}</p>`;
      if (narratives.hypothesesText) subHtml += `<h3>Hypotheses</h3><p>${nl2br(narratives.hypothesesText)}</p>`;
    }
    parts.push(`<h2>Chapter 1: Introduction, Problem Statement &amp; Hypotheses</h2>${subHtml}`);
  }

  if (show('literatureReview')) {
    parts.push(`<h2>Chapter 2: Literature Review</h2><p>${nl2br(narratives.litReviewText)}</p>`);
  }

  if (show('materialsMethods')) {
    let dsTableHtml = '';
    if (primaryDataset && opts.includeDatasetQualityTable) {
      let q: any = {};
      try {
        q = JSON.parse(primaryDataset.dataQualityReport || '{}');
      } catch {}
      dsTableHtml =
        `<table><thead><tr><th>Dataset</th><th>Rows (N)</th><th>Cols (p)</th><th>Missing</th><th>Duplicates</th><th>Outliers</th><th>Score</th></tr></thead>` +
        `<tbody><tr><td>${escapeHtml(primaryDataset.name)}</td><td>${primaryDataset.rowCount}</td><td>${primaryDataset.columnCount}</td><td>${escapeHtml(
          `${q.missingValueRate ?? 0}%`
        )}</td><td>${q.duplicateRowsCount ?? 0}</td><td>${q.totalOutliersDetected ?? 0}</td><td>${escapeHtml(
          `${q.qualityScore ?? 'N/A'}/100`
        )}</td></tr></tbody></table>`;
    }
    parts.push(`<h2>Chapter 3: Materials &amp; Methods</h2><p>${nl2br(narratives.materialsMethodsText)}</p>${dsTableHtml}`);
  }

  if (show('sampleCharacteristics') || show('variableDictionary') || show('statisticalAnalysis')) {
    let ch4Parts = '';
    if (narratives.edaNarrativeText) {
      ch4Parts += `<p>${nl2br(narratives.edaNarrativeText)}</p>`;
    }
    if (show('sampleCharacteristics') && baselineRows.length > 0) {
      const rowsHtml = baselineRows
        .map(
          (r) =>
            `<tr><td>${escapeHtml(r.variable)}</td><td>${escapeHtml(r.type)}</td><td>${escapeHtml(r.summary)}</td><td>${escapeHtml(
              r.dispersion
            )}</td><td>${escapeHtml(r.rangeOrCategories)}</td><td>${escapeHtml(r.missing)}</td></tr>`
        )
        .join('');
      ch4Parts += `<h3>Table 4.1: Descriptive Characteristics</h3><table><thead><tr><th>Variable</th><th>Type</th><th>Summary</th><th>Dispersion</th><th>Range / Classes</th><th>Missing</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
    }
    if (show('variableDictionary') && dictionaryRows.length > 0) {
      const dictHtml = dictionaryRows
        .map(
          (r) =>
            `<tr><td>${escapeHtml(r.name)}</td><td>${escapeHtml(r.role)}</td><td>${escapeHtml(r.domainOrRange)}</td><td>${escapeHtml(
              r.description
            )}</td></tr>`
        )
        .join('');
      ch4Parts += `<h3>Table 4.2: Variable Dictionary</h3><table><thead><tr><th>Variable</th><th>Role</th><th>Domain / Range</th><th>Operational Description</th></tr></thead><tbody>${dictHtml}</tbody></table>`;
    }
    if (show('statisticalAnalysis')) {
      const statItems = analyses
        .map((a, idx) => {
          let r: any = {};
          try {
            r = JSON.parse(a.results || '{}');
          } catch {}
          return (
            `<div style="margin:10px 0;padding:10px;border:1px solid #e5e5e5;background:#fafafa;">` +
            `<strong>Analysis 4.${idx + 1}: ${escapeHtml(a.title)} (${escapeHtml(a.analysisType)})</strong>` +
            (r.apaString ? `<div style="margin-top:6px;font-style:italic;background:#fff;padding:8px;border-left:2px solid #0a0a0a;">${escapeHtml(r.apaString)}</div>` : '') +
            (opts.includeStatInterpretations && a.interpretation ? `<p style="margin:6px 0 0;">${escapeHtml(a.interpretation)}</p>` : '') +
            `</div>`
          );
        })
        .join('');
      ch4Parts += `<h3>4.3 Inferential Statistical Analysis (${analyses.length})</h3>${statItems || '<p>No saved statistical analyses selected.</p>'}`;
    }
    parts.push(`<h2>Chapter 4: Exploratory Data Analysis &amp; Statistical Findings</h2>${ch4Parts}`);
  }

  if (show('mlDiagnostics')) {
    const mlHtml = mlModels
      .map((m, idx) => {
        let mt: any = {};
        let fi: any[] = [];
        try {
          mt = JSON.parse(m.metrics || '{}');
          fi = JSON.parse(m.featureImportance || '[]');
        } catch {}
        const metricBadges: string[] = [];
        if (isNum(mt.accuracy)) metricBadges.push(`Accuracy: ${(mt.accuracy * 100).toFixed(1)}%`);
        if (isNum(mt.rocAuc)) metricBadges.push(`ROC-AUC: ${mt.rocAuc.toFixed(3)}`);
        if (isNum(mt.precision)) metricBadges.push(`Precision: ${mt.precision.toFixed(3)}`);
        if (isNum(mt.recall)) metricBadges.push(`Recall: ${mt.recall.toFixed(3)}`);
        if (isNum(mt.f1Score)) metricBadges.push(`F1-Score: ${mt.f1Score.toFixed(3)}`);
        if (isNum(mt.r2)) metricBadges.push(`R²: ${mt.r2.toFixed(3)}`);
        if (isNum(mt.rmse)) metricBadges.push(`RMSE: ${mt.rmse.toFixed(3)}`);
        if (isNum(mt.mae)) metricBadges.push(`MAE: ${mt.mae.toFixed(3)}`);
        if (isNum(mt.silhouetteScore)) metricBadges.push(`Silhouette: ${mt.silhouetteScore.toFixed(3)}`);

        let cmHtml = '';
        if (opts.includeMlPlots && mt.confusionMatrix?.matrix && Array.isArray(mt.confusionMatrix.labels)) {
          const labels: string[] = mt.confusionMatrix.labels;
          const mat: number[][] = mt.confusionMatrix.matrix;
          const hdrs = `<th>Actual \\ Pred</th>${labels.map((l) => `<th>${escapeHtml(l)}</th>`).join('')}`;
          const rows = labels
            .map((lbl, rIdx) => `<tr><td><strong>${escapeHtml(lbl)}</strong></td>${labels.map((_, cIdx) => `<td>${mat[rIdx]?.[cIdx] ?? 0}</td>`).join('')}</tr>`)
            .join('');
          cmHtml = `<table><thead><tr>${hdrs}</tr></thead><tbody>${rows}</tbody></table>`;
        }

        let fiHtml = '';
        if (opts.includeMlFeatureImportance && fi.length > 0) {
          fiHtml = `<p style="font-size:12px;"><strong>Top Predictors:</strong> ${fi
            .slice(0, 6)
            .map((f: any) => `${escapeHtml(f.feature)} (${isNum(f.importance) ? `${(f.importance * 100).toFixed(1)}%` : escapeHtml(f.importance)})`)
            .join(', ')}</p>`;
        }

        return (
          `<div style="margin:12px 0;padding:12px;border:1px solid #d4d4d4;background:#fafafa;">` +
          `<strong>Model 5.${idx + 1}: ${escapeHtml(m.name)}</strong> (${escapeHtml(String(m.algorithm || '').toUpperCase())} • Target: ${escapeHtml(m.targetColumn || '—')})` +
          `<div style="margin:8px 0;font-family:monospace;font-size:12px;">${escapeHtml(metricBadges.join(' | ') || 'Metrics recorded')}</div>` +
          cmHtml +
          fiHtml +
          `</div>`
        );
      })
      .join('');
    parts.push(
      `<h2>Chapter 5: Machine Learning Results (${mlModels.length})</h2>` +
        (narratives.mlNarrativeText ? `<p>${nl2br(narratives.mlNarrativeText)}</p>` : '') +
        (mlHtml || '<p>No trained ML models linked to this dataset yet.</p>')
    );
  }

  if (show('figures')) {
    const svgBlocks = figures
      .map(
        (f) =>
          `<figure style="margin:24px 0;padding:16px;border:1px solid #111;background:#fff;text-align:center;">${f.svgString}<figcaption style="margin-top:8px;font-size:12px;color:#333;text-align:left;"><strong>Figure ${f.figureNumber}.</strong> ${escapeHtml(
            opts.includeFigureCaptions ? f.caption : f.title
          )}</figcaption></figure>`
      )
      .join('\n');
    parts.push(`<h3>5.3 Scientific Figure Gallery (${figures.length})</h3>${svgBlocks || '<p>No validated figures included.</p>'}`);
  }

  enabledCustom
    .filter((s) => s.placement !== 'before_references')
    .forEach((s) => {
      parts.push(`<h2>${escapeHtml(s.title)}</h2><p>${nl2br(s.content)}</p>`);
    });

  if (show('discussion')) {
    parts.push(
      `<h2>Chapter 6: Discussion &amp; Limitations</h2><p>${nl2br(narratives.discussionText)}</p>` +
        (narratives.limitationsText ? `<div style="background:#fafafa;padding:10px;border:1px solid #e5e5e5;margin-top:8px;">${nl2br(narratives.limitationsText)}</div>` : '')
    );
  }

  if (show('conclusion')) {
    parts.push(`<h2>Chapter 7: Conclusion &amp; Future Scope</h2><p>${nl2br(narratives.conclusionText)}</p>`);
  }

  enabledCustom
    .filter((s) => s.placement === 'before_references')
    .forEach((s) => {
      parts.push(`<h2>${escapeHtml(s.title)}</h2><p>${nl2br(s.content)}</p>`);
    });

  if (show('references')) {
    const refsHtml = referencesList.map((r, i) => `<li>${escapeHtml(formatCitation(r, citationStyle, i + 1))}</li>`).join('');
    parts.push(`<h2>References (${escapeHtml(citationStyle.toUpperCase())})</h2><ol>${refsHtml || '<li>No references supplied.</li>'}</ol>`);
  }

  if (show('appendices')) {
    parts.push(
      `<div style="margin-top:24px;padding:10px 14px;background:#fafafa;border:1px solid #d4d4d4;font-family:monospace;font-size:11px;">` +
        `<strong>REPRODUCIBILITY PROVENANCE:</strong> Dataset ${escapeHtml(primaryDataset?.name || 'N/A')} (ID: ${escapeHtml(
          primaryDataset?.id || 'N/A'
        )}) • Renderer v2.0.0 • Deterministic Seed 42</div>`
    );
  }

  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>${escapeHtml(
    title
  )}</title><style>body{font-family:Georgia,serif;max-width:920px;margin:40px auto;padding:0 24px;color:#111;line-height:1.6;background:#fff}h1,h2,h3{font-family:Helvetica,Arial,sans-serif}h2{margin-top:28px;border-bottom:1.5px solid #111;padding-bottom:4px;font-size:16px;text-transform:uppercase}table{width:100%;border-collapse:collapse;margin:14px 0;font-size:12px}th,td{border:1px solid #ccc;padding:6px 8px;text-align:left}th{background:#f2f2ed}svg{max-width:100%;height:auto}</style></head><body>${parts.join(
    '\n'
  )}</body></html>`;
}
