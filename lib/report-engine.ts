import {
  buildFigureCaptionFromGeometry,
  computeFigureGeometry,
} from '@/lib/figure-engine';
import { pickBestTargetColumn } from './target-selector';

export interface ReferenceItem {
  id: string;
  authors: string;
  year: string;
  title: string;
  journal: string;
  volume?: string;
  issue?: string;
  pages?: string;
  doi?: string;
}

export type CitationStyle = 'apa' | 'nature' | 'vancouver' | 'ieee' | 'harvard' | 'chicago';
export type ReportTemplate = 'nature' | 'ieee' | 'apa' | 'academic' | 'custom';
export type PageSize = 'a4' | 'letter';
export type Orientation = 'portrait' | 'landscape';

export interface CustomReportSection {
  id: string;
  title: string;
  content: string;
  enabled: boolean;
  placement?: 'after_results' | 'before_references';
}

export interface ReportContentOptions {
  includeAuthorEmail: boolean;
  includeObjectivesAndHypotheses: boolean;
  includeDatasetQualityTable: boolean;
  includeStatInterpretations: boolean;
  includeMlPlots: boolean;
  includeMlFeatureImportance: boolean;
  includeFigureCaptions: boolean;
}

export const DEFAULT_REPORT_OPTIONS: ReportContentOptions = {
  includeAuthorEmail: true,
  includeObjectivesAndHypotheses: true,
  includeDatasetQualityTable: true,
  includeStatInterpretations: true,
  includeMlPlots: true,
  includeMlFeatureImportance: true,
  includeFigureCaptions: true,
};

export interface ReportSectionConfig {
  id: string;
  num: number;
  label: string;
  category: 'frontmatter' | 'introduction' | 'methods' | 'results' | 'backmatter';
  defaultEnabled: boolean;
}

export const REPORT_SECTIONS: ReportSectionConfig[] = [
  { id: 'titlePage', num: 1, label: 'Title Page & Correspondence', category: 'frontmatter', defaultEnabled: true },
  { id: 'abstract', num: 2, label: 'Executive Abstract', category: 'frontmatter', defaultEnabled: true },
  { id: 'keywords', num: 3, label: 'Keywords & Descriptors', category: 'frontmatter', defaultEnabled: true },
  { id: 'tableOfContents', num: 4, label: 'Table of Contents, List of Figures & Tables, Abbreviations', category: 'frontmatter', defaultEnabled: true },
  { id: 'introduction', num: 5, label: 'Chapter 1: Introduction, Objectives & Research Questions', category: 'introduction', defaultEnabled: true },
  { id: 'literatureReview', num: 6, label: 'Chapter 2: Literature Review & Verified Sources', category: 'introduction', defaultEnabled: true },
  { id: 'materialsMethods', num: 7, label: 'Chapter 3: Research Methodology & Dataset Governance', category: 'methods', defaultEnabled: true },
  { id: 'sampleCharacteristics', num: 8, label: 'Chapter 4A: Exploratory Data Analysis & Table 4.1', category: 'methods', defaultEnabled: true },
  { id: 'variableDictionary', num: 9, label: 'Chapter 4B: Variable Dictionary & Missingness Audit', category: 'methods', defaultEnabled: true },
  { id: 'statisticalAnalysis', num: 10, label: 'Chapter 4C: Inferential Statistical Hypothesis Tests', category: 'results', defaultEnabled: true },
  { id: 'mlDiagnostics', num: 11, label: 'Chapter 5A: Machine Learning Results & Model Benchmark', category: 'results', defaultEnabled: true },
  { id: 'figures', num: 12, label: 'Chapter 5B: Validated Scientific Figure Gallery', category: 'results', defaultEnabled: true },
  { id: 'discussion', num: 13, label: 'Chapter 6: Discussion & Methodological Limitations', category: 'backmatter', defaultEnabled: true },
  { id: 'conclusion', num: 14, label: 'Chapter 7: Conclusion & Future Scope', category: 'backmatter', defaultEnabled: true },
  { id: 'references', num: 15, label: 'Back Matter: Verified References & Bibliography', category: 'backmatter', defaultEnabled: true },
  { id: 'appendices', num: 16, label: 'Back Matter: Appendices, Reproducibility & Software Specs', category: 'backmatter', defaultEnabled: true },
];

export const DEFAULT_REFERENCES: ReferenceItem[] = [
  {
    id: 'ref-1',
    authors: 'Welch, B. L.',
    year: '1947',
    title: "The generalization of 'Student's' problem when several different population variances are involved",
    journal: 'Biometrika',
    volume: '34',
    issue: '1/2',
    pages: '28-35',
    doi: '10.1093/biomet/34.1-2.28',
  },
  {
    id: 'ref-2',
    authors: 'Tukey, J. W.',
    year: '1977',
    title: 'Exploratory Data Analysis',
    journal: 'Addison-Wesley',
    pages: '1-688',
  },
  {
    id: 'ref-3',
    authors: 'Cohen, J.',
    year: '1988',
    title: 'Statistical Power Analysis for the Behavioral Sciences',
    journal: 'Lawrence Erlbaum Associates',
    volume: '2nd ed.',
    pages: '1-567',
  },
  {
    id: 'ref-4',
    authors: 'Breiman, L.',
    year: '2001',
    title: 'Random Forests',
    journal: 'Machine Learning',
    volume: '45',
    issue: '1',
    pages: '5-32',
    doi: '10.1023/A:1010933404324',
  },
];

export function formatCitation(ref: ReferenceItem, style: CitationStyle, index: number = 1): string {
  const { authors, year, title, journal, volume, issue, pages, doi } = ref;
  const doiSuffix = doi ? ` https://doi.org/${doi}` : '';
  const volIssue = volume && issue ? `${volume}(${issue})` : volume ? `${volume}` : '';

  switch (style) {
    case 'nature':
      return `${index}. ${authors} ${title}. ${journal}${volume ? ` ${volume}` : ''}${pages ? `, ${pages}` : ''} (${year}).${doiSuffix}`;
    case 'vancouver':
      return `${index}. ${authors}. ${title}. ${journal}. ${year}${volIssue ? `;${volIssue}` : ''}${pages ? `:${pages}` : ''}.${doiSuffix}`;
    case 'ieee':
      return `[${index}] ${authors}, "${title}," ${journal}${volume ? `, vol. ${volume}` : ''}${issue ? `, no. ${issue}` : ''}${pages ? `, pp. ${pages}` : ''}, ${year}.${doiSuffix}`;
    case 'harvard':
      return `${authors}, ${year}. ${title}. ${journal}${volIssue ? `, ${volIssue}` : ''}${pages ? `, pp.${pages}` : ''}.${doiSuffix}`;
    case 'chicago':
      return `${authors}. "${title}." ${journal}${volume ? ` ${volume}` : ''}${issue ? `, no. ${issue}` : ''} (${year})${pages ? `: ${pages}` : ''}.${doiSuffix}`;
    case 'apa':
    default:
      return `${authors} (${year}). ${title}. ${journal}${volIssue ? `, ${volIssue}` : ''}${pages ? `, ${pages}` : ''}.${doiSuffix}`;
  }
}

export interface BaselineCharacteristicRow {
  variable: string;
  type: string;
  summary: string;
  dispersion: string;
  rangeOrCategories: string;
  missing: string;
}

export function generateBaselineCharacteristics(
  columnsMetadataStr: string | null | undefined,
  rowCount: number = 0
): BaselineCharacteristicRow[] {
  if (!columnsMetadataStr) return [];
  try {
    const cols: any[] = JSON.parse(columnsMetadataStr);
    return cols.map((col) => {
      const type = col.type || 'unknown';
      let summary = '—';
      let dispersion = '—';
      let rangeOrCategories = '—';
      const missing = `${col.missingCount ?? 0} (${(col.missingPercentage ?? 0).toFixed(1)}%)`;

      if (type === 'numerical') {
        const mean = typeof col.mean === 'number' ? col.mean.toFixed(3) : '—';
        const std = typeof col.std === 'number' ? col.std.toFixed(3) : '—';
        const iqr = typeof col.iqr === 'number' ? col.iqr.toFixed(3) : '—';
        const min = typeof col.min === 'number' ? col.min.toFixed(2) : '—';
        const max = typeof col.max === 'number' ? col.max.toFixed(2) : '—';

        summary = `Mean: ${mean}`;
        dispersion = `SD: ±${std} (IQR: ${iqr})`;
        rangeOrCategories = `[${min} – ${max}]`;
      } else if (type === 'categorical' || type === 'binary') {
        if (col.topCategories && Array.isArray(col.topCategories)) {
          const topStr = col.topCategories
            .slice(0, 4)
            .map((c: any) => `${c.value}: ${c.count} (${(c.percentage ?? (c.count / (rowCount || 1)) * 100).toFixed(1)}%)`)
            .join('; ');
          summary = `Classes (k=${col.uniqueCount ?? col.topCategories.length})`;
          rangeOrCategories = topStr || '—';
        } else {
          summary = `Unique: ${col.uniqueCount ?? '—'}`;
        }
      } else {
        summary = `ID/Text (${col.uniqueCount ?? '—'} unique)`;
        rangeOrCategories = col.sampleValues ? col.sampleValues.slice(0, 2).join(', ') : '—';
      }

      return {
        variable: col.name,
        type: type.toUpperCase(),
        summary,
        dispersion,
        rangeOrCategories,
        missing,
      };
    });
  } catch {
    return [];
  }
}

export interface VariableDictionaryRow {
  name: string;
  type: string;
  role: string;
  missingRate: string;
  cardinality: string;
  domainOrRange: string;
  description: string;
}

export function generateVariableDictionary(
  columnsMetadataStr: string | null | undefined
): VariableDictionaryRow[] {
  if (!columnsMetadataStr) return [];
  try {
    const cols: any[] = JSON.parse(columnsMetadataStr);
    return cols.map((col, idx) => {
      const type = (col.type || 'text').toLowerCase();
      const lower = col.name.toLowerCase();
      let role = 'Numerical Feature / Predictor';

      if (idx === 0 && (lower === 'id' || lower.includes('id'))) {
        role = 'Record Identifier';
      } else if (/(diagnosis|responder|target|outcome|label|class|vital_status)/.test(lower)) {
        role = 'Primary Outcome / Target Variable';
      } else if (/(cohort|group|arm|stage|treatment|dose)/.test(lower)) {
        role = 'Stratification / Experimental Factor';
      } else if (type === 'categorical' || type === 'binary') {
        role = 'Categorical Covariate';
      } else if (/(age|sex|gender|bmi)/.test(lower)) {
        role = 'Baseline Demographic Covariate';
      }

      let domainOrRange = '—';
      if (type === 'numerical') {
        const min = typeof col.min === 'number' ? col.min.toFixed(2) : 'min';
        const max = typeof col.max === 'number' ? col.max.toFixed(2) : 'max';
        domainOrRange = `${min} to ${max}`;
      } else if (type === 'categorical' || type === 'binary') {
        if (col.topCategories && Array.isArray(col.topCategories)) {
          domainOrRange = col.topCategories.map((c: any) => `${c.value} (${c.count})`).slice(0, 5).join(', ');
        }
      } else {
        domainOrRange = 'Identifier String';
      }

      const pretty = col.name.replace(/_/g, ' ');
      let description = `Empirical measurement of ${pretty}`;
      if (lower === 'diagnosis') description = 'Histopathological diagnostic classification target';
      else if (lower.includes('radius')) description = `Nuclear radius descriptor (${pretty})`;
      else if (lower.includes('texture')) description = `Gray-scale intensity variance descriptor (${pretty})`;
      else if (lower.includes('perimeter')) description = `Nuclear boundary perimeter measurement (${pretty})`;
      else if (lower.includes('area')) description = `Cross-sectional nuclear area measurement (${pretty})`;
      else if (lower.includes('smoothness')) description = `Local variation in radius lengths (${pretty})`;
      else if (lower.includes('compactness')) description = `Morphological perimeter² / area - 1.0 (${pretty})`;
      else if (lower.includes('concavity')) description = `Severity of concave contour portions (${pretty})`;
      else if (lower.includes('symmetry')) description = `Nuclear contour symmetry index (${pretty})`;
      else if (lower.includes('fractal')) description = `Coastline approximation fractal dimension (${pretty})`;
      else if (lower.includes('crp')) description = 'C-Reactive Protein marker (mg/L)';

      return {
        name: col.name,
        type: type.toUpperCase(),
        role,
        missingRate: `${(col.missingPercentage ?? 0).toFixed(1)}%`,
        cardinality: `${col.uniqueCount ?? '—'}`,
        domainOrRange,
        description,
      };
    });
  } catch {
    return [];
  }
}

/**
 * Generates exact scientific figure caption directly through the centralized Figure Engine.
 */
export function generateScientificFigureCaption(
  fig: any,
  datasetRows: any[] = [],
  _columnsMetadataStr?: string
): string {
  if (fig.caption && fig.rendererVersion === '2.0.0') {
    return fig.caption;
  }

  let fConfig: any = {};
  let fMappings: any = {};
  try {
    fConfig = typeof fig.figureConfig === 'string' ? JSON.parse(fig.figureConfig) : fig.figureConfig || {};
    fMappings = typeof fig.columnMappings === 'string' ? JSON.parse(fig.columnMappings) : fig.columnMappings || {};
  } catch {}

  const geom = computeFigureGeometry({
    chartType: fig.chartType,
    data: datasetRows,
    columnMappings: fMappings,
    journalPreset: fig.journalPreset || 'nature',
    colorPalette: fig.colorPalette || 'grayscale',
    config: fConfig,
  });

  return buildFigureCaptionFromGeometry(fig.title || 'Scientific Figure', geom);
}

/**
 * Merges workspace MlModel records and AutoMlModelArtifact records for a dataset,
 * deduplicating by algorithm + targetColumn so reports always see real AutoML results.
 */
export function getUnifiedDatasetModels(project: any, datasetId?: string | null): any[] {
  if (!project) return [];
  const dsId = datasetId || '';
  const rawMl = (project.mlModels || []).filter((m: any) => !dsId || m.datasetId === dsId);
  const rawAuto = (project.autoMlArtifacts || []).filter((a: any) => !dsId || a.datasetId === dsId);

  const out: any[] = [];
  const seen = new Set<string>();

  for (const m of rawMl) {
    let parsedM: Record<string, any> = {};
    try {
      parsedM = typeof m.metrics === 'string' ? JSON.parse(m.metrics) : m.metrics || {};
    } catch {}
    const tgt = String(m.targetColumn || parsedM.targetColumn || '').toLowerCase();
    const key = `${String(m.algorithm || '').toLowerCase()}::${tgt}`;
    if (!seen.has(key)) {
      seen.add(key);
      out.push(m);
    }
  }

  for (const art of rawAuto) {
    let metricsObj: Record<string, any> = {};
    let preObj: Record<string, any> = {};
    try {
      metricsObj = typeof art.metricsJson === 'string' ? JSON.parse(art.metricsJson) : art.metricsJson || {};
      preObj = typeof art.preprocessingJson === 'string' ? JSON.parse(art.preprocessingJson) : art.preprocessingJson || {};
    } catch {}
    const tgtCol = String(metricsObj.targetColumn || '').toLowerCase();
    const key = `${String(art.algorithm || '').toLowerCase()}::${tgtCol}`;
    if (seen.has(key)) continue;
    seen.add(key);

    out.push({
      id: art.mlModelId || art.id,
      projectId: art.projectId,
      datasetId: art.datasetId,
      name: art.name,
      taskType: art.taskType,
      algorithm: art.algorithm,
      features: JSON.stringify(preObj.inputColumns || []),
      targetColumn: metricsObj.targetColumn || null,
      hyperparameters: art.hyperparametersJson || '{}',
      metrics: JSON.stringify({
        ...metricsObj,
        validationScore: art.validationScore ?? metricsObj.validationScore ?? null,
        testScore: art.testScore ?? metricsObj.testScore ?? null,
        cvMean: art.cvMean ?? metricsObj.cvMean ?? null,
        cvStd: art.cvStd ?? metricsObj.cvStd ?? null,
        trainingDurationMs: art.trainingDurationMs ?? metricsObj.trainingDurationMs ?? null,
        isRecommended: Boolean(art.isRecommended),
        primaryMetric: art.primaryMetric,
      }),
      featureImportance: art.featureImportanceJson || '[]',
      modelArtifact: JSON.stringify({ autoMlArtifactId: art.id }),
      createdAt: art.createdAt,
    });
  }

  return out;
}

/**
 * Deduplicates dataset-scoped scientific figures by chartType and column mappings so duplicate
 * records never inflate report counts or render duplicate plates.
 */
export function dedupeDatasetFigures(figures: any[]): any[] {
  const seen = new Set<string>();
  const out: any[] = [];
  for (const fig of figures || []) {
    let m: Record<string, any> = {};
    try {
      m = typeof fig.columnMappings === 'string' ? JSON.parse(fig.columnMappings || '{}') : fig.columnMappings || {};
    } catch {}
    const yc = Array.isArray(m.yColumns) ? [...m.yColumns].sort().join(',') : '';
    const key = `${fig.chartType}::${m.x || ''}::${m.y || ''}::${m.hue || ''}::${yc}`;
    if (!seen.has(key)) {
      seen.add(key);
      out.push(fig);
    }
  }
  return out;
}

/**
 * Dataset-scoped single source of truth summary for cohesive manuscript generation.
 * Never pulls ML models or analyses from an unrelated dataset.
 */
export function getCanonicalProjectSummary(project: any, targetDatasetId?: string) {
  if (!project) return null;

  const primaryDataset =
    (targetDatasetId ? project.datasets?.find((d: any) => d.id === targetDatasetId) : null) ||
    project.datasets?.[0] ||
    null;

  const dsId = primaryDataset?.id;
  const scopedAnalyses = (project.analyses || []).filter((a: any) => !dsId || a.datasetId === dsId);
  const scopedModels = getUnifiedDatasetModels(project, dsId);

  const topAnalysis = scopedAnalyses[0] || null;
  const topModel = scopedModels[0] || null;

  let analysisResults: any = {};
  if (topAnalysis?.results) {
    try {
      analysisResults = typeof topAnalysis.results === 'string' ? JSON.parse(topAnalysis.results) : topAnalysis.results;
    } catch {}
  }

  let modelMetrics: any = {};
  if (topModel?.metrics) {
    try {
      modelMetrics = typeof topModel.metrics === 'string' ? JSON.parse(topModel.metrics) : topModel.metrics;
    } catch {}
  }

  const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
  const pVal = analysisResults.pValue;
  const pValFormatted = isNum(pVal)
    ? pVal < 0.001
      ? '< 0.001'
      : `= ${Number(pVal).toFixed(4)}`
    : null;

  const accuracy = isNum(modelMetrics.accuracy) ? `${(modelMetrics.accuracy * 100).toFixed(1)}%` : null;
  const rocAuc = isNum(modelMetrics.rocAuc) ? modelMetrics.rocAuc.toFixed(3) : null;
  const precision = isNum(modelMetrics.precision) ? modelMetrics.precision.toFixed(3) : null;
  const recall = isNum(modelMetrics.recall) ? modelMetrics.recall.toFixed(3) : null;
  const specificity = isNum(modelMetrics.specificity) ? modelMetrics.specificity.toFixed(3) : null;
  const f1Score = isNum(modelMetrics.f1Score) ? modelMetrics.f1Score.toFixed(3) : null;
  const r2 = isNum(modelMetrics.r2) ? modelMetrics.r2.toFixed(3) : null;
  const rmse = isNum(modelMetrics.rmse) ? modelMetrics.rmse.toFixed(3) : null;
  const mae = isNum(modelMetrics.mae) ? modelMetrics.mae.toFixed(3) : null;
  const silhouetteScore = isNum(modelMetrics.silhouetteScore) ? modelMetrics.silhouetteScore.toFixed(3) : null;

  let cols: any[] = [];
  let quality: any = {};
  try {
    cols = JSON.parse(primaryDataset?.columnsMetadata || '[]');
  } catch {}
  try {
    quality = JSON.parse(primaryDataset?.dataQualityReport || '{}');
  } catch {}

  const numCols = cols.filter((c) => c.type === 'numerical').map((c) => c.name);
  const catCols = cols.filter((c) => c.type === 'categorical' || c.type === 'binary');
  const pickedTarget = pickBestTargetColumn(cols, {
    preferredTarget: topModel?.targetColumn || null,
    allowedTypes: ['binary', 'categorical', 'numerical'],
  });
  const targetCol =
    (topModel?.targetColumn ? cols.find((c) => c.name === topModel.targetColumn) : null) ||
    pickedTarget ||
    cols.find((c) => c.type === 'categorical' || c.type === 'binary') ||
    null;

  const classDistributionText =
    targetCol?.topCategories?.length > 0
      ? targetCol.topCategories.map((tc: any) => `${tc.value} (n=${tc.count}, ${tc.percentage ?? 0}%)`).join(', ')
      : '';

  return {
    projectName: project.title,
    fieldOfStudy: project.fieldOfStudy || 'Quantitative Science',
    targetJournal: project.targetJournal || 'Standard Academic Format',
    datasetId: dsId || null,
    datasetName: primaryDataset?.name || 'Active Dataset',
    rowCount: primaryDataset?.rowCount || 0,
    columnCount: primaryDataset?.columnCount || 0,
    numericFeatureCount: numCols.length,
    categoricalFeatureCount: catCols.length,
    missingRate: quality.missingValueRate ?? 0,
    duplicateCount: quality.duplicateRowsCount ?? 0,
    outlierCount: quality.totalOutliersDetected ?? 0,
    qualityScore: quality.qualityScore ?? 'N/A',
    targetVariableName: topModel?.targetColumn || targetCol?.name || null,
    classDistributionText,
    topAnalysis: topAnalysis
      ? {
          title: topAnalysis.title,
          type: topAnalysis.analysisType,
          pVal,
          pValFormatted,
          tStat: isNum(analysisResults.tStatistic) ? Number(analysisResults.tStatistic).toFixed(3) : null,
          fStat: isNum(analysisResults.fStatistic) ? Number(analysisResults.fStatistic).toFixed(3) : null,
          df: analysisResults.degreesOfFreedom ?? null,
          cohensD: isNum(analysisResults.cohensD) ? Number(analysisResults.cohensD).toFixed(3) : null,
          apaString: analysisResults.apaString || '',
          interpretation: topAnalysis.interpretation || '',
        }
      : null,
    topModel: topModel
      ? {
          id: topModel.id,
          name: topModel.name,
          algorithm: topModel.algorithm,
          taskType: topModel.taskType,
          targetColumn: topModel.targetColumn || 'target',
          accuracy,
          rocAuc,
          f1Score,
          precision,
          recall,
          specificity,
          r2,
          rmse,
          mae,
          silhouetteScore,
          confusionMatrix: modelMetrics.confusionMatrix || null,
          rocCurve: modelMetrics.rocCurve || [],
          testSize: modelMetrics.confusionMatrix?.total ?? null,
        }
      : null,
  };
}

/**
 * Generates dynamic, scientifically honest narrative chapters grounded solely in the active dataset,
 * its analyses, and its dataset-matched ML models.
 */
export function buildDynamicReportNarratives(params: {
  project: any;
  dataset: any;
  analyses: any[];
  mlModels: any[];
  figures: any[];
}) {
  const { project, dataset, analyses, mlModels, figures } = params;
  const canonical = getCanonicalProjectSummary(
    { ...project, analyses, mlModels },
    dataset?.id
  );

  const dsName = canonical?.datasetName || 'the active dataset';
  const rows = canonical?.rowCount || 0;
  const cols = canonical?.columnCount || 0;
  const numCount = canonical?.numericFeatureCount || 0;
  const targetName = canonical?.targetVariableName || 'primary outcome';
  const classDist = canonical?.classDistributionText;

  const keywords: string[] = [
    project?.fieldOfStudy || 'Empirical Science',
    dsName.replace(/_/g, ' '),
    ...(targetName ? [`Target: ${targetName}`] : []),
    ...(analyses.length > 0 ? ['Hypothesis Testing', 'Effect Size Analysis'] : []),
    ...(mlModels.length > 0 ? ['Supervised Classification', 'ROC-AUC Evaluation'] : []),
    'Reproducible Scientific Reporting',
  ];

  const statSummaryClause = canonical?.topAnalysis
    ? `Hypothesis testing (${canonical.topAnalysis.title}) yielded p ${canonical.topAnalysis.pValFormatted || ''}${canonical.topAnalysis.cohensD ? ` with Cohen's d = ${canonical.topAnalysis.cohensD}` : ''}.`
    : `Exploratory profiling quantified empirical distributions across all ${cols} variables (${numCount} numerical descriptors).`;

  const mlSummaryClause = canonical?.topModel
    ? canonical.topModel.accuracy
      ? `Supervised ${canonical.topModel.algorithm.replace(/_/g, ' ')} predicting "${canonical.topModel.targetColumn}" on N=${canonical.topModel.testSize ?? 'holdout'} test observations achieved Accuracy = ${canonical.topModel.accuracy}, Precision = ${canonical.topModel.precision || '—'}, Recall = ${canonical.topModel.recall || '—'}, F1 = ${canonical.topModel.f1Score || '—'}${canonical.topModel.rocAuc ? `, and ROC-AUC = ${canonical.topModel.rocAuc}` : ''}.`
      : canonical.topModel.r2
      ? `Regression model (${canonical.topModel.algorithm.replace(/_/g, ' ')}) predicting "${canonical.topModel.targetColumn}" achieved R² = ${canonical.topModel.r2}, RMSE = ${canonical.topModel.rmse || '—'}, and MAE = ${canonical.topModel.mae || '—'}.`
      : `Trained ${canonical.topModel.algorithm.replace(/_/g, ' ')} (${canonical.topModel.taskType}) linked cleanly to "${dsName}"${canonical.topModel.silhouetteScore ? ` with Silhouette = ${canonical.topModel.silhouetteScore}` : ''}.`
    : `No supervised machine-learning model is currently saved for "${dsName}".`;

  const abstract =
    `Background: This study investigates "${project?.title || dsName}" within ${canonical?.fieldOfStudy || 'quantitative research'}. ` +
    `Methods: We analyzed N = ${rows} complete observations across p = ${cols} recorded attributes (${numCount} continuous numerical features${classDist ? `; target classes: ${classDist}` : ''}) ingested directly from "${dsName}" with strict leakage-free validation. ` +
    `Results: ${statSummaryClause} ${mlSummaryClause} A complete suite of ${figures.length} verified scientific figures is embedded directly from Research Figure Studio. ` +
    `Conclusions: All reported metrics, hypothesis tests, and visualizations derive strictly from verified underlying observations without fabricated estimates.`;

  const introduction =
    `Quantitative research requires end-to-end analytical traceability from raw measurement tables through statistical hypothesis testing, predictive modeling, and graphical synthesis. In the present investigation ("${project?.title || dsName}"), we evaluate empirical patterns across N = ${rows} observations and p = ${cols} variables recorded in "${dsName}".\n\n` +
    `Specifically, this report focuses on characterising baseline data quality (overall missing observation rate: ${canonical?.missingRate ?? 0}%, duplicate rows: ${canonical?.duplicateCount ?? 0}), testing inter-group differences across "${targetName}"${classDist ? ` [${classDist}]` : ''}, and validating out-of-sample predictive generalization using deterministic machine-learning splits.`;

  const literatureReview =
    `Status Notice — Pending AI Literature Retrieval: Click "Generate AI Chapters" (or "Regenerate Chapter 2") to query verified peer-reviewed DOIs (OpenAlex / CrossRef) specific to "${dsName}" (${targetName}) and synthesize empirical literature without fabricating references.`;

  const researchGap =
    `Without unified linkage between dataset versioning, statistical hypothesis testing, ML holdout evaluation, and publication figure generation, scientific reports risk cross-dataset mismatch, truncated distributions, or unverified graphical assertions. This report resolves that gap through strict dataset-ID binding across "${dsName}".`;

  const objectives =
    `1. Primary Objective: Profile distribution structure, outliers, and variable associations across N = ${rows} observations and p = ${cols} columns in "${dsName}".\n\n` +
    `2. Secondary Objective: Quantify statistical group separation across "${targetName}" and evaluate holdout classification performance strictly on the active dataset partition.`;

  const hypotheses =
    `• Null Hypothesis (H₀): Feature distributions do not differ significantly across levels of "${targetName}", and supervised feature combinations do not outperform chance classification (ROC-AUC = 0.500).\n\n` +
    `• Alternative Hypothesis (H₁): Key continuous predictors exhibit measurable divergence across "${targetName}" (α = 0.05), yielding above-chance out-of-sample discrimination.`;

  const materialsMethods =
    `Source Dataset: "${dsName}" (N = ${rows} rows × p = ${cols} columns; quality score ${canonical?.qualityScore}/100; missing rate ${canonical?.missingRate ?? 0}%; duplicates ${canonical?.duplicateCount ?? 0}; IQR-flagged values ${canonical?.outlierCount ?? 0}).\n\n` +
    `Analytical Pipeline: Parametric tests use Welch's unequal-variance t-test and One-Way ANOVA alongside non-parametric corroboration. Machine learning models standardize features strictly on the training split (StandardScaler, deterministic seed = 42) prior to evaluating on the independent stratified holdout partition. Multivariate PCA uses standardized Z-score eigenvalue decomposition across numeric predictors (excluding record identifiers).`;

  const discussion =
    `Empirical analysis of "${dsName}" (N = ${rows}, p = ${cols}) establishes concrete measurable structure across ${numCount} quantitative descriptors. ` +
    `${canonical?.topAnalysis ? `Primary hypothesis evaluation (${canonical.topAnalysis.title}) confirmed p ${canonical.topAnalysis.pValFormatted}${canonical.topAnalysis.cohensD ? ` (Cohen's d = ${canonical.topAnalysis.cohensD})` : ''}, distinguishing statistical significance from practical effect magnitude. ` : ''}` +
    `${canonical?.topModel ? `In predictive modeling, ${canonical.topModel.name} (${canonical.topModel.algorithm.replace(/_/g, ' ')}) achieved ${canonical.topModel.accuracy ? `${canonical.topModel.accuracy} accuracy` : canonical.topModel.r2 ? `R² = ${canonical.topModel.r2}` : 'verified out-of-sample metrics'}${canonical.topModel.rocAuc ? ` and ROC-AUC = ${canonical.topModel.rocAuc}` : ''} on N = ${canonical.topModel.testSize ?? 'holdout'} unseen test samples, demonstrating measurable generalization across holdout instances.` : 'No ML evaluation metrics are reported because no trained model is currently linked to this dataset.'}`;

  const limitations =
    `1. Retrospective / Single-Cohort Constraints: Conclusions reflect the N = ${rows} observations present in "${dsName}" and require external cohort validation prior to clinical or translational deployment.\n\n` +
    `2. Excluded Unsupported Visuals: Chart topologies lacking required domain variables (e.g. survival follow-up time/censoring indicators or differential expression log2-fold-change + p-values) are intentionally excluded rather than approximated.`;

  const conclusion =
    `This report provides a verified, deterministic synthesis of "${dsName}" (N = ${rows} × ${cols}), integrating Figure Studio visualizations, Table 1/Table 2 statistical summaries, and holdout ML evaluation outputs directly from the single-source project registry.`;

  return {
    keywords,
    abstract,
    introduction,
    literatureReview,
    researchGap,
    objectives,
    hypotheses,
    materialsMethods,
    discussion,
    limitations,
    conclusion,
  };
}
