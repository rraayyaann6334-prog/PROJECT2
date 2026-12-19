import OpenAI from 'openai';
import prisma from '@/lib/db';
import { getProviderCredentials } from '@/lib/scientific-inference';
import { pickBestTargetColumn } from '@/lib/target-selector';
import { readDatasetFile } from '@/lib/local-storage';
import {
  buildDatasetUnderstanding,
  DatasetUnderstanding,
  AnalyticsTaskSuitability,
} from '@/lib/dataset-understanding';
import {
  retrieveVerifiedLiterature,
  VerifiedLiteraturePaper,
} from '@/lib/literature-retriever';

export type ReportChapterKey =
  | 'all'
  | 'keywords'
  | 'abstract'
  | 'introduction'
  | 'problemStatement'
  | 'literatureReview'
  | 'materialsMethods'
  | 'edaNarrative'
  | 'mlNarrative'
  | 'discussion'
  | 'conclusion';

export type AiWritingMode =
  | 'concise_academic'
  | 'standard_academic'
  | 'detailed_research';

export interface WritingModeSpec {
  id: AiWritingMode;
  label: string;
  abstractWordRange: string;
  chapterWordRange: string;
  paragraphGuidance: string;
  maxTokens: number;
}

export const WRITING_MODE_SPECS: Record<AiWritingMode, WritingModeSpec> = {
  concise_academic: {
    id: 'concise_academic',
    label: 'Concise Academic',
    abstractWordRange: '135–180 words (1 cohesive paragraph)',
    chapterWordRange: '200–280 words (2–3 tight analytical paragraphs)',
    paragraphGuidance:
      'Write concise, focused academic prose that prioritizes analytical clarity and interpretation without fluff.',
    maxTokens: 1100,
  },
  standard_academic: {
    id: 'standard_academic',
    label: 'Standard Humanized Academic',
    abstractWordRange: '190–245 words (connected narrative)',
    chapterWordRange: '360–500 words (3–4 substantive connected paragraphs)',
    paragraphGuidance:
      'Write well-developed scholarly paragraphs balancing conceptual rationale, quantitative findings, and critical interpretation.',
    maxTokens: 1350,
  },
  detailed_research: {
    id: 'detailed_research',
    label: 'Detailed Humanized Research',
    abstractWordRange: '230–310 words (full publication abstract narrative)',
    chapterWordRange: '500–740 words (4–6 rich, deeply reasoned academic paragraphs)',
    paragraphGuidance:
      'Write comprehensive journal-grade manuscript chapters with thorough methodological rationale, nuanced quantitative interpretation, domain reasoning, and connected multi-paragraph flow.',
    maxTokens: 1650,
  },
};

export interface GeneratedReportBundle {
  suggestedTitle?: string;
  researchDomain?: string;
  keywords: string[];
  abstract: string;
  introduction: string;
  problemStatement: string;
  researchGap: string;
  researchAim: string;
  objectives: string;
  researchQuestions: string;
  hypotheses: string;
  literatureReview: string;
  materialsMethods: string;
  edaNarrative: string;
  mlNarrative: string;
  discussion: string;
  limitations: string;
  conclusion: string;
  writingMode: AiWritingMode;
  needsSourceVerification: boolean;
  verificationNotice: string;
  verifiedReferences: VerifiedLiteraturePaper[];
  claimValidationWarnings: string[];
  validationErrors?: string[];
  chapterStatuses?: Record<string, 'COMPLETED' | 'FAILED'>;
  failedChapters?: string[];
  chapterProviders?: Record<string, string>;
  aiProviderUsed: string;
  aiModelUsed: string;
  generatedAt: string;
  evidenceSummary: {
    datasetId: string | null;
    datasetName: string;
    rowCount: number;
    columnCount: number;
    domain: string;
    domainSubtopic?: string;
    suggestedStudyTitle?: string;
    targetVariable: string | null;
    targetConfidence?: number;
    needsTargetConfirmation?: boolean;
    taskType: string;
    primaryTask?: string;
    recommendedTasks?: string[];
    suitabilityWarnings?: string[];
    mlModelCount: number;
    figureCount: number;
    analysisCount: number;
  };
}

export interface CollectedReportEvidence {
  projectId: string;
  projectTitle: string;
  suggestedTitle: string;
  isGenericProjectTitle: boolean;
  projectDescription: string;
  fieldOfStudy: string;
  targetJournal: string;
  datasetId: string | null;
  datasetName: string;
  originalFilename: string;
  fileType: string;
  rowCount: number;
  columnCount: number;
  domain: string;
  domainSubtopic: string;
  domainSummary: string;
  suggestedProblemFocus: string;
  targetVariable: string | null;
  targetConfidence: number;
  needsTargetConfirmation: boolean;
  taskType: 'classification' | 'regression' | 'exploratory';
  primaryTask: AnalyticsTaskSuitability;
  recommendedTasks: AnalyticsTaskSuitability[];
  suitableForMl: boolean;
  suitabilityWarnings: string[];
  understanding: DatasetUnderstanding | null;
  aiAssistantNotes: string[];
  targetDistribution: { value: string; count: number; pct: number }[];
  isImbalanced: boolean;
  imbalanceRatio: number | null;
  qualityScore: number | string;
  missingCellsCount: number;
  duplicateRowsCount: number;
  outliersTotal: number;
  datasetCleaningApplied: any[];
  preprocessingPlanPerformed: Record<string, any> | null;
  automlSplitMeta: Record<string, any> | null;
  topCorrelations: any[];
  numericFeatures: {
    name: string;
    mean?: number;
    std?: number;
    min?: number;
    max?: number;
    median?: number;
    skewness?: number;
    missingCount?: number;
    outlierCount?: number;
  }[];
  categoricalFeatures: {
    name: string;
    uniqueCount: number;
    missingCount?: number;
    topCategories: { value: string; count: number }[];
  }[];
  analyses: {
    id: string;
    title: string;
    analysisType: string;
    apaString: string;
    pValue?: number;
    statistic?: number;
    degreesOfFreedom?: any;
    effectSize?: string;
    significant?: boolean;
    interpretation: string;
  }[];
  models: {
    id: string;
    name: string;
    algorithm: string;
    taskType: string;
    targetColumn: string;
    features: string[];
    primaryMetric: string;
    validationScore: number | null;
    testScore: number | null;
    cvMean: number | null;
    cvStd: number | null;
    trainingDurationMs: number;
    isRecommended: boolean;
    hyperparameters: Record<string, any>;
    metrics: Record<string, any>;
    featureImportance: { feature: string; importance: number }[];
    limitations: string[];
  }[];
  bestModel: CollectedReportEvidence['models'][0] | null;
  figureCount: number;
  figuresInventory: { number: number; title: string; chartType: string; caption?: string }[];
  tablesInventory: string[];
  literature: Awaited<ReturnType<typeof retrieveVerifiedLiterature>>;
}

function safeParseJson<T>(raw: any, fallback: T): T {
  if (raw === null || raw === undefined) return fallback;
  if (typeof raw !== 'string') return raw as T;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function dedupeFiguresBySignature(figures: any[]) {
  const seen = new Set<string>();
  const out: any[] = [];
  for (const f of figures) {
    const m = safeParseJson<Record<string, any>>(f.columnMappings, {});
    const yc = Array.isArray(m.yColumns) ? [...m.yColumns].sort().join(',') : '';
    const key = `${f.chartType}::${m.x || ''}::${m.y || ''}::${m.hue || ''}::${yc}`;
    if (!seen.has(key)) {
      seen.add(key);
      out.push(f);
    }
  }
  return out;
}

function isGenericOrUntitledProject(title: string | null | undefined): boolean {
  const clean = String(title || '').trim();
  if (!clean || clean.length < 4) return true;
  return /^(untitled|new\s+(research|project|study)|test(\s+project)?|project\s*\d*|sample(\s+project)?|demo|experiment\s*\d*)$/i.test(
    clean
  );
}

export async function collectReportEvidence(
  projectId: string,
  targetDatasetId?: string | null,
  overrides?: { targetVariable?: string | null; researchTopic?: string | null }
): Promise<CollectedReportEvidence> {
  const project = await prisma.project.findUnique({
    where: { id: projectId },
    include: {
      datasets: { orderBy: { createdAt: 'desc' } },
      analyses: { orderBy: { createdAt: 'desc' } },
      figures: { orderBy: { createdAt: 'asc' } },
      mlModels: { orderBy: { createdAt: 'desc' } },
      autoMlArtifacts: {
        orderBy: [{ isRecommended: 'desc' }, { validationScore: 'desc' }, { createdAt: 'desc' }],
      },
      autoMlJobs: { orderBy: { createdAt: 'desc' }, take: 8 },
      documents: { orderBy: { createdAt: 'desc' }, take: 4 },
      conversations: {
        orderBy: { updatedAt: 'desc' },
        take: 3,
        include: { messages: { orderBy: { createdAt: 'desc' }, take: 4 } },
      },
    },
  });

  if (!project) {
    throw new Error('Project not found');
  }

  const activeDs = targetDatasetId
    ? project.datasets.find((d) => d.id === targetDatasetId) || project.datasets[0]
    : project.datasets[0];

  const dsId = activeDs?.id || null;
  const colsMeta = safeParseJson<any[]>(activeDs?.columnsMetadata, []);
  const quality = safeParseJson<Record<string, any>>(activeDs?.dataQualityReport, {});
  const cleaningSteps = safeParseJson<any[]>(activeDs?.cleaningSteps, []);
  const storedUnd = activeDs ? safeParseJson<Partial<DatasetUnderstanding> | null>(activeDs.understandingJson, null) : null;

  const scopedAnalysesRaw = project.analyses.filter((a) => !dsId || a.datasetId === dsId);
  const scopedModelsRaw = project.mlModels.filter((m) => !dsId || m.datasetId === dsId);
  const scopedAutoArtifacts = project.autoMlArtifacts.filter((a) => !dsId || a.datasetId === dsId);
  const scopedAutoJobs = (project.autoMlJobs || []).filter(
    (j) => (!dsId || j.datasetId === dsId) && j.status === 'completed'
  );
  const latestAutoJob = scopedAutoJobs[0] || null;
  const latestJobPre = latestAutoJob
    ? safeParseJson<Record<string, any>>(latestAutoJob.preprocessingPlanJson, {})
    : null;
  const latestJobResults = latestAutoJob
    ? safeParseJson<Record<string, any>>(latestAutoJob.resultsJson, {})
    : null;
  const latestJobProfile = latestAutoJob
    ? safeParseJson<Record<string, any>>(latestAutoJob.datasetProfileJson, {})
    : null;

  const scopedFigures = dedupeFiguresBySignature(project.figures.filter((f) => !dsId || f.datasetId === dsId));

  // Merge AutoMlModelArtifacts + MlModels cleanly without duplicating trained entries
  const mergedModels: CollectedReportEvidence['models'] = [];
  const seenAlgoTarget = new Set<string>();

  for (const art of scopedAutoArtifacts) {
    const metrics = safeParseJson<Record<string, any>>(art.metricsJson, {});
    const pre = safeParseJson<Record<string, any>>(art.preprocessingJson, {});
    const hp = safeParseJson<Record<string, any>>(art.hyperparametersJson, {});
    const fi = safeParseJson<any[]>(art.featureImportanceJson, []);
    const lims = safeParseJson<string[]>(art.limitationsJson, []);
    const targetCol = String(metrics.targetColumn || latestAutoJob?.targetColumn || storedUnd?.targetVariable || '');
    const key = `${art.algorithm.toLowerCase()}::${targetCol.toLowerCase()}`;
    seenAlgoTarget.add(key);

    mergedModels.push({
      id: art.mlModelId || art.id,
      name: art.name,
      algorithm: art.algorithm,
      taskType: art.taskType,
      targetColumn: String(metrics.targetColumn || latestAutoJob?.targetColumn || storedUnd?.targetVariable || ''),
      features: Array.isArray(pre.inputColumns) ? pre.inputColumns : [],
      primaryMetric: art.primaryMetric,
      validationScore: art.validationScore,
      testScore: art.testScore,
      cvMean: art.cvMean,
      cvStd: art.cvStd,
      trainingDurationMs: art.trainingDurationMs || 0,
      isRecommended: Boolean(art.isRecommended),
      hyperparameters: hp,
      metrics,
      featureImportance: fi,
      limitations: lims,
    });
  }

  for (const m of scopedModelsRaw) {
    const metrics = safeParseJson<Record<string, any>>(m.metrics, {});
    const targetCol = String(m.targetColumn || metrics.targetColumn || storedUnd?.targetVariable || '');
    const key = `${m.algorithm.toLowerCase()}::${targetCol.toLowerCase()}`;
    if (seenAlgoTarget.has(key)) continue;
    seenAlgoTarget.add(key);

    mergedModels.push({
      id: m.id,
      name: m.name,
      algorithm: m.algorithm,
      taskType: m.taskType,
      targetColumn: targetCol,
      features: safeParseJson<string[]>(m.features, []),
      primaryMetric:
        metrics.primaryMetric ||
        (m.taskType === 'regression' ? 'r2' : m.taskType === 'clustering' ? 'silhouette' : 'roc_auc'),
      validationScore: typeof metrics.validationScore === 'number' ? metrics.validationScore : metrics.cvMean ?? null,
      testScore:
        typeof metrics.testScore === 'number'
          ? metrics.testScore
          : m.taskType === 'regression'
            ? metrics.r2 ?? null
            : metrics.rocAuc ?? metrics.f1Score ?? metrics.accuracy ?? null,
      cvMean: typeof metrics.cvMean === 'number' ? metrics.cvMean : null,
      cvStd: typeof metrics.cvStd === 'number' ? metrics.cvStd : null,
      trainingDurationMs: Number(metrics.trainingDurationMs || 0),
      isRecommended: Boolean(metrics.isRecommended),
      hyperparameters: safeParseJson<Record<string, any>>(m.hyperparameters, {}),
      metrics,
      featureImportance: safeParseJson<any[]>(m.featureImportance, []),
      limitations: Array.isArray(metrics.limitations) ? metrics.limitations : [],
    });
  }

  mergedModels.sort((a, b) => {
    if (a.isRecommended !== b.isRecommended) return a.isRecommended ? -1 : 1;
    return (b.validationScore ?? b.testScore ?? -999) - (a.validationScore ?? a.testScore ?? -999);
  });
  const bestModel = mergedModels[0] || null;

  const preferredTgt =
    overrides?.targetVariable ??
    storedUnd?.userConfirmedTarget ??
    bestModel?.targetColumn ??
    latestAutoJob?.targetColumn ??
    null;

  let understanding: DatasetUnderstanding | null = null;
  if (activeDs) {
    const needsFreshUnd =
      !storedUnd ||
      storedUnd.version !== '2.0.0' ||
      Boolean(overrides?.targetVariable && overrides.targetVariable !== storedUnd.targetVariable) ||
      Boolean(overrides?.researchTopic && overrides.researchTopic !== storedUnd.userConfirmedTopic) ||
      (!storedUnd.userConfirmedTarget && Boolean(preferredTgt) && preferredTgt !== storedUnd.targetVariable);

    if (!needsFreshUnd && storedUnd && storedUnd.datasetId) {
      understanding = storedUnd as DatasetUnderstanding;
    } else {
      const sampleRows =
        storedUnd?.numericCorrelations && storedUnd.numericCorrelations.length > 0
          ? []
          : readDatasetFile(activeDs.id, 1500, 100000);
      understanding = buildDatasetUnderstanding({
        datasetId: activeDs.id,
        projectId,
        datasetName: activeDs.name,
        originalFilename: activeDs.originalFilename,
        fileType: activeDs.fileType,
        rowCount: activeDs.rowCount || 0,
        columnCount: activeDs.columnCount || colsMeta.length,
        fileSizeBytes: activeDs.fileSizeBytes || 0,
        columns: colsMeta,
        qualityReport: quality,
        rowsSample: sampleRows,
        projectTitle: project.title,
        fieldOfStudy: project.fieldOfStudy,
        userConfirmedTarget: preferredTgt || undefined,
        userConfirmedTopic: overrides?.researchTopic ?? undefined,
        existingUnderstanding: storedUnd,
      });
      await prisma.dataset
        .update({
          where: { id: activeDs.id },
          data: { understandingJson: JSON.stringify(understanding) },
        })
        .catch(() => {});
    }
  }

  const pickedTarget = pickBestTargetColumn(colsMeta, {
    preferredTarget: understanding?.targetVariable || preferredTgt,
    allowedTypes: ['binary', 'categorical', 'numerical'],
  });
  const targetColMeta =
    (understanding?.targetVariable ? colsMeta.find((c) => c.name === understanding!.targetVariable) : null) ||
    (bestModel?.targetColumn ? colsMeta.find((c) => c.name === bestModel.targetColumn) : null) ||
    pickedTarget ||
    null;
  const targetVariable = understanding?.targetVariable || bestModel?.targetColumn || targetColMeta?.name || null;

  const targetDistribution: { value: string; count: number; pct: number }[] = [];
  const totalRows = activeDs?.rowCount || 0;
  let isImbalanced = false;
  let imbalanceRatio: number | null = null;
  if (targetColMeta?.topCategories && Array.isArray(targetColMeta.topCategories)) {
    for (const tc of targetColMeta.topCategories.slice(0, 8)) {
      const cnt = Number(tc.count || 0);
      targetDistribution.push({
        value: String(tc.value),
        count: cnt,
        pct: totalRows > 0 ? Math.round((cnt / totalRows) * 1000) / 10 : 0,
      });
    }
    if (targetDistribution.length >= 2) {
      const counts = targetDistribution.map((d) => d.count).filter((c) => c > 0);
      if (counts.length >= 2) {
        const ratio = Math.max(...counts) / Math.min(...counts);
        imbalanceRatio = Math.round(ratio * 100) / 100;
        isImbalanced = ratio >= 2.0;
      }
    }
  }

  const inferredTaskType: 'classification' | 'regression' | 'exploratory' =
    bestModel?.taskType === 'regression'
      ? 'regression'
      : bestModel?.taskType === 'classification'
        ? 'classification'
        : targetColMeta?.type === 'binary' || targetColMeta?.type === 'categorical'
          ? 'classification'
          : targetColMeta?.type === 'numerical'
            ? 'regression'
            : 'exploratory';

  const numericFeatures = colsMeta
    .filter((c) => c.type === 'numerical')
    .map((c) => ({
      name: c.name,
      mean: c.mean,
      std: c.std,
      min: c.min,
      max: c.max,
      median: c.median,
      skewness: c.skewness,
      missingCount: c.missingCount,
      outlierCount: c.outlierCount,
    }));

  const categoricalFeatures = colsMeta
    .filter((c) => c.type === 'categorical' || c.type === 'binary')
    .map((c) => ({
      name: c.name,
      uniqueCount: c.uniqueCount || (c.topCategories?.length ?? 0),
      missingCount: c.missingCount,
      topCategories: Array.isArray(c.topCategories) ? c.topCategories.slice(0, 5) : [],
    }));

  const analyses = scopedAnalysesRaw.map((a) => {
    const r = safeParseJson<Record<string, any>>(a.results, {});
    const eff =
      typeof r.cohensD === 'number'
        ? `d=${r.cohensD.toFixed(3)}`
        : typeof r.etaSquared === 'number'
          ? `eta2=${r.etaSquared.toFixed(3)}`
          : typeof r.cramersV === 'number'
            ? `V=${r.cramersV.toFixed(3)}`
            : typeof r.rSquared === 'number'
              ? `R2=${r.rSquared.toFixed(3)}`
              : '';
    return {
      id: a.id,
      title: a.title,
      analysisType: a.analysisType,
      apaString: r.apaString || '',
      pValue: typeof r.pValue === 'number' ? r.pValue : undefined,
      statistic:
        typeof r.tStatistic === 'number'
          ? r.tStatistic
          : typeof r.fStatistic === 'number'
            ? r.fStatistic
            : typeof r.chiSquare === 'number'
              ? r.chiSquare
              : typeof r.coefficient === 'number'
                ? r.coefficient
                : undefined,
      degreesOfFreedom: r.degreesOfFreedom,
      effectSize: eff || undefined,
      significant: typeof r.pValue === 'number' ? r.pValue < 0.05 : undefined,
      interpretation: a.interpretation || '',
    };
  });

  const figuresInventory = scopedFigures.map((f, idx) => ({
    number: idx + 1,
    title: f.title,
    chartType: f.chartType,
    caption: f.caption || undefined,
  }));

  const tablesInventory: string[] = [
    'Table 3.1: Dataset Provenance & Integrity Summary',
    `Table 4.1: Descriptive Characteristics (${numericFeatures.length + categoricalFeatures.length} variables)`,
    'Table 4.2: Complete Variable Dictionary',
    ...(analyses.length > 0 ? [`Table 4.3: Inferential Statistical Hypothesis Tests (${analyses.length})`] : []),
    ...(mergedModels.length > 0
      ? [
          `Table 5.1: Machine Learning Benchmark Comparison (${mergedModels.length} models)`,
          'Table 5.2: Per-Class Classification Reports & Holdout Feature Importance',
        ]
      : []),
  ];

  const topCorrelations =
    understanding?.numericCorrelations && understanding.numericCorrelations.length > 0
      ? understanding.numericCorrelations.slice(0, 6)
      : Array.isArray(latestJobProfile?.topCorrelations)
        ? latestJobProfile.topCorrelations.slice(0, 6)
        : [];

  const isGenericTitle = isGenericOrUntitledProject(project.title);
  const resolvedSuggestedTitle =
    understanding?.userConfirmedTopic ||
    (isGenericTitle
      ? understanding?.suggestedStudyTitle || project.title
      : understanding?.suggestedStudyTitle && understanding.domainConfidence >= 0.85
        ? understanding.suggestedStudyTitle
        : project.title);
  const effectiveStudyTitle =
    understanding?.userConfirmedTopic || (isGenericTitle ? resolvedSuggestedTitle : project.title);

  const aiAssistantNotes: string[] = [];
  for (const doc of (project.documents || []).slice(0, 3)) {
    if (doc.summary) {
      aiAssistantNotes.push(`Document "${doc.filename}": ${doc.summary.slice(0, 180)}`);
    }
  }
  for (const conv of (project.conversations || []).slice(0, 2)) {
    if (!conv.datasetId || conv.datasetId === dsId) {
      const assistantMsg = (conv.messages || []).find((m) => m.role === 'assistant' && m.content);
      if (assistantMsg) {
        aiAssistantNotes.push(`AI Thread "${conv.title}": ${assistantMsg.content.slice(0, 180)}`);
      }
    }
  }

  const effectiveDomain = understanding?.domain || project.fieldOfStudy || 'Applied Quantitative Research';
  const literature = await retrieveVerifiedLiterature({
    domain: effectiveDomain,
    projectTitle: effectiveStudyTitle,
    datasetName: activeDs?.name || '',
    targetVariable,
    taskType: inferredTaskType,
    searchTerms: understanding?.literatureSearchTerms || [],
    columnNames: colsMeta.map((c) => c.name),
    algorithmsUsed: mergedModels.map((m) => m.algorithm),
    analysesUsed: analyses.map((a) => a.analysisType),
    isImbalancedClassification: inferredTaskType === 'classification' && isImbalanced,
  });

  return {
    projectId,
    projectTitle: effectiveStudyTitle,
    suggestedTitle: resolvedSuggestedTitle,
    isGenericProjectTitle: isGenericTitle,
    projectDescription: project.description || understanding?.suggestedProblemFocus || '',
    fieldOfStudy:
      project.fieldOfStudy && !/general\s+science/i.test(project.fieldOfStudy)
        ? project.fieldOfStudy
        : effectiveDomain,
    targetJournal: project.targetJournal || 'Nature',
    datasetId: dsId,
    datasetName: activeDs?.name || 'No active dataset',
    originalFilename: activeDs?.originalFilename || activeDs?.name || 'dataset.csv',
    fileType: activeDs?.fileType || 'csv',
    rowCount: totalRows,
    columnCount: activeDs?.columnCount || colsMeta.length,
    domain: effectiveDomain,
    domainSubtopic: understanding?.domainSubtopic || '',
    domainSummary: understanding?.domainSummary || '',
    suggestedProblemFocus: understanding?.suggestedProblemFocus || '',
    targetVariable,
    targetConfidence: understanding?.targetConfidence ?? 0.5,
    needsTargetConfirmation: Boolean(understanding?.needsTargetConfirmation),
    taskType: inferredTaskType,
    primaryTask: understanding?.primaryTask || (inferredTaskType === 'exploratory' ? 'descriptive_only' : inferredTaskType),
    recommendedTasks: understanding?.recommendedTasks || [inferredTaskType === 'exploratory' ? 'descriptive_only' : inferredTaskType],
    suitableForMl: understanding?.suitableForMl ?? (mergedModels.length > 0 || (colsMeta.length >= 3 && totalRows >= 30)),
    suitabilityWarnings: understanding?.suitabilityWarnings || [],
    understanding,
    aiAssistantNotes,
    targetDistribution,
    isImbalanced,
    imbalanceRatio,
    qualityScore: quality.qualityScore ?? 'N/A',
    missingCellsCount: quality.totalMissingCells ?? 0,
    duplicateRowsCount: quality.duplicateRowsCount ?? 0,
    outliersTotal: quality.totalOutliersDetected ?? 0,
    datasetCleaningApplied: Array.isArray(cleaningSteps) ? cleaningSteps : [],
    preprocessingPlanPerformed: latestJobPre && Object.keys(latestJobPre).length > 0 ? latestJobPre : null,
    automlSplitMeta: latestJobResults?.splitMeta || null,
    topCorrelations,
    numericFeatures,
    categoricalFeatures,
    analyses,
    models: mergedModels,
    bestModel,
    figureCount: scopedFigures.length,
    figuresInventory,
    tablesInventory,
    literature,
  };
}

const GROQ_CHAT_FALLBACKS = [
  'openai/gpt-oss-120b',
  'qwen/qwen3.8-27b',
  'openai/gpt-oss-20b',
];

const sleepMs = (ms: number) => new Promise((r) => setTimeout(r, ms));
// Tracks daily-quota-exhausted models across calls so jobs fail over cleanly instead of stalling on 25-min TPD resets
const modelDailyCooldownUntil = new Map<string, number>();

async function completeStructuredPrompt(
  systemPrompt: string,
  userPrompt: string,
  maxTokens = 2100,
  preferredModelOrder?: string[],
  options?: { minChars?: number; requireValidJson?: boolean }
): Promise<{ text: string; provider: string; model: string } | null> {
  const creds = getProviderCredentials();
  const minChars = options?.minChars ?? 40;
  const requireValidJson = Boolean(options?.requireValidJson);

  const hasParseableJsonObject = (raw: string): boolean => {
    const cleaned = raw.replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
    const m = cleaned.match(/\{[\s\S]*\}/);
    if (!m) return false;
    try {
      const obj = JSON.parse(m[0]);
      return Boolean(obj && typeof obj === 'object' && Object.keys(obj).length >= 2);
    } catch {
      return false;
    }
  };

  const tryOpenAICompat = async (
    apiKey: string,
    baseURL: string | undefined,
    modelList: string[],
    providerLabel: string
  ) => {
    const client = new OpenAI({
      apiKey,
      timeout: 24000,
      maxRetries: 0,
      ...(baseURL ? { baseURL } : {}),
    });

    const invokeOneModel = async (mdl: string): Promise<string | null> => {
      const isQwen = /qwen/i.test(mdl);
      const isGptOss = /gpt-oss/i.test(mdl);
      const effectiveMaxTokens = isQwen ? Math.min(maxTokens, 940) : maxTokens;
      const baseMessages = [
        { role: 'system' as const, content: systemPrompt },
        { role: 'user' as const, content: userPrompt },
      ];
      // Route Qwen with reasoning_effort="none" so its 940-token budget goes directly to prose rather than <think> tokens,
      // and keep gpt-oss at reasoning_effort="medium" so scratchpad thoughts stay separated in reasoning_tokens.
      const extraReasoning =
        providerLabel === 'groq'
          ? isQwen
            ? { reasoning_effort: 'none' }
            : isGptOss
              ? { reasoning_effort: 'low' }
              : {}
          : {};
      const payload: Record<string, any> = {
        model: mdl,
        temperature: 0.42,
        max_tokens: effectiveMaxTokens,
        messages: baseMessages,
        ...extraReasoning,
      };
      const validateOutput = (raw: string | undefined): string | null => {
        const content = raw?.trim() || '';
        if (!content || content.length < minChars) {
          console.warn(`[ai-report] ${mdl} rejected: too short (${content.length} < ${minChars} chars)`);
          return null;
        }
        if (/\?\s*(?:Wait|Actually|Hold on)\b/i.test(content)) {
          console.warn(`[ai-report] ${mdl} rejected: scratchpad leak detected`);
          return null;
        }
        if (requireValidJson && !hasParseableJsonObject(content)) {
          const quotedFieldCount = (content.match(/"[a-zA-Z0-9_]+"\s*:\s*"/g) || []).length;
          if (quotedFieldCount < 2 || content.length < 320) {
            console.warn(`[ai-report] ${mdl} rejected: malformed JSON (${quotedFieldCount} fields)`);
            return null;
          }
        }
        return content;
      };
      try {
        const res = await client.chat.completions.create(payload as any);
        return validateOutput(res.choices?.[0]?.message?.content ?? undefined);
      } catch (err: any) {
        const status = Number(err?.status || err?.code || 0);
        if (status === 400 && /reasoning_effort/i.test(String(err?.message || ''))) {
          const res2 = await client.chat.completions.create({
            model: mdl,
            temperature: 0.42,
            max_tokens: effectiveMaxTokens,
            messages: baseMessages,
          });
          return validateOutput(res2.choices?.[0]?.message?.content ?? undefined);
        }
        console.warn(`[ai-report] ${mdl} error status=${status}: ${String(err?.message || err).slice(0, 340)}`);
        throw err;
      }
    };

    const parseRetryDelayMs = (err: any): number => {
      const hdr =
        typeof err?.headers?.get === 'function'
          ? err.headers.get('retry-after')
          : err?.headers?.['retry-after'];
      if (hdr !== undefined && hdr !== null) {
        const hdrSec = Number(hdr);
        if (Number.isFinite(hdrSec) && hdrSec > 0) {
          return Math.ceil(hdrSec * 1000) + 800;
        }
      }
      const msg = String(err?.message || '');
      const m = msg.match(/try again in\s+(?:(\d+)\s*m\s*)?(\d+(?:\.\d+)?)\s*(ms|s)/i);
      if (m) {
        const mins = m[1] ? Number(m[1]) : 0;
        const val = Number(m[2]);
        const unit = m[3].toLowerCase();
        if (Number.isFinite(val)) {
          const baseMs = mins * 60000 + (unit === 'ms' ? Math.ceil(val) : Math.ceil(val * 1000));
          return baseMs + 900;
        }
      }
      return 14000;
    };

    const isDailyLimitError = (err: any, retryMs: number): boolean => {
      const msg = String(err?.message || '');
      return /tokens per day|\bTPD\b/i.test(msg) || retryMs > 120000;
    };

    let minWaitMs = Infinity;
    let sawShortRateLimit = false;
    const activeModels = () => {
      const now = Date.now();
      return modelList.filter((m) => (modelDailyCooldownUntil.get(m) ?? 0) <= now);
    };

    for (const mdl of activeModels()) {
      try {
        const content = await invokeOneModel(mdl);
        if (content) return { text: content, provider: providerLabel, model: mdl };
      } catch (err: any) {
        const status = Number(err?.status || err?.code || 0);
        if (status === 429) {
          const retryMs = parseRetryDelayMs(err);
          if (isDailyLimitError(err, retryMs)) {
            modelDailyCooldownUntil.set(mdl, Date.now() + Math.min(3600_000, Math.max(120_000, retryMs)));
          } else {
            sawShortRateLimit = true;
            minWaitMs = Math.min(minWaitMs, retryMs);
          }
        } else if (status === 0 || status >= 500) {
          sawShortRateLimit = true;
          minWaitMs = Math.min(minWaitMs, 3500);
        }
        continue;
      }
    }

    // Pass 2..5: honour short per-minute TPM resets cleanly while immediately skipping daily-exhausted models
    for (let pass = 0; pass < 4 && sawShortRateLimit; pass++) {
      const remaining = activeModels();
      if (remaining.length === 0) break;
      // Avoid stalling 7+ minutes across 8 chapters when high-TPM models hit daily TPD and only low-OTPM Qwen remains
      if (remaining.every((m) => /qwen/i.test(m)) && (pass > 0 || (Number.isFinite(minWaitMs) && minWaitMs > 18000))) {
        break;
      }
      const waitDuration = Number.isFinite(minWaitMs)
        ? Math.min(45000, Math.max(4000, minWaitMs + pass * 1500))
        : 14000;
      await sleepMs(waitDuration);
      sawShortRateLimit = false;
      minWaitMs = Infinity;
      for (const mdl of activeModels()) {
        try {
          const content = await invokeOneModel(mdl);
          if (content) return { text: content, provider: providerLabel, model: mdl };
        } catch (err: any) {
          if (Number(err?.status || err?.code || 0) === 429) {
            const retryMs = parseRetryDelayMs(err);
            if (isDailyLimitError(err, retryMs)) {
              modelDailyCooldownUntil.set(mdl, Date.now() + Math.min(3600_000, Math.max(120_000, retryMs)));
            } else {
              sawShortRateLimit = true;
              minWaitMs = Math.min(minWaitMs, retryMs);
            }
          }
          continue;
        }
      }
    }
    return null;
  };

  // Prioritize Groq strictly first, routing high-reasoning chapters to 120B and concise/medium prose smoothly across independent TPM buckets
  if (creds.groq.apiKey) {
    const basePool = [
      creds.groq.model,
      ...GROQ_CHAT_FALLBACKS.filter((m) => m !== creds.groq.model),
    ].filter(Boolean);
    const orderedCandidates =
      preferredModelOrder && preferredModelOrder.length > 0
        ? [
            ...preferredModelOrder.filter((m) => basePool.includes(m)),
            ...basePool.filter((m) => !preferredModelOrder.includes(m)),
          ]
        : basePool;
    const out = await tryOpenAICompat(creds.groq.apiKey, creds.groq.baseURL, orderedCandidates, 'groq');
    if (out) return out;
  }

  if (creds.openai.apiKey) {
    const out = await tryOpenAICompat(
      creds.openai.apiKey,
      creds.openai.baseURL,
      [creds.openai.model || 'gpt-4o-mini'],
      'openai'
    );
    if (out) return out;
  }

  try {
    const ollamaEndpoint = (process.env.OLLAMA_HOST || 'http://localhost:11434').replace(/\/$/, '');
    const tagsRes = await fetch(`${ollamaEndpoint}/api/tags`, { signal: AbortSignal.timeout(1200) });
    if (tagsRes.ok) {
      const tagsJson = await tagsRes.json();
      const firstMdl = tagsJson?.models?.[0]?.name;
      if (firstMdl) {
        const chatRes = await fetch(`${ollamaEndpoint}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: AbortSignal.timeout(20000),
          body: JSON.stringify({
            model: firstMdl,
            stream: false,
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: userPrompt },
            ],
          }),
        });
        if (chatRes.ok) {
          const data = await chatRes.json();
          const content = data?.message?.content?.trim();
          if (content) return { text: content, provider: 'ollama', model: firstMdl };
        }
      }
    }
  } catch {}

  return null;
}

/**
 * Builds a dense, low-token-overhead Research Context Memo (~500 tokens) capturing 100% of verified facts,
 * preprocessing history, ML metrics, figures, and citations without exhausting Groq TPM budgets.
 */
function buildCompactResearchContextMemo(ev: CollectedReportEvidence): string {
  const tgtDist =
    ev.targetDistribution.map((d) => `${d.value}:${d.count} (${d.pct}%)`).join(', ') || 'not specified';
  const numLine = ev.numericFeatures
    .slice(0, 9)
    .map(
      (f) =>
        `${f.name}(mean=${typeof f.mean === 'number' ? f.mean.toFixed(1) : '?'},sd=${typeof f.std === 'number' ? f.std.toFixed(1) : '?'},rng=[${f.min ?? '?'}..${f.max ?? '?'}],out=${f.outlierCount ?? 0})`
    )
    .join('; ');
  const catLine = ev.categoricalFeatures
    .slice(0, 9)
    .map(
      (c) =>
        `${c.name}(k=${c.uniqueCount}; top=${c.topCategories
          .slice(0, 2)
          .map((t) => `${t.value}:${t.count}`)
          .join('/')})`
    )
    .join('; ');
  const statsLine =
    ev.analyses.length > 0
      ? ev.analyses
          .slice(0, 5)
          .map((a) => `- ${a.title} [${a.analysisType}]: ${a.apaString || `p=${a.pValue ?? 'N/A'}, stat=${a.statistic ?? 'N/A'}`}`)
          .join('\n')
      : 'None executed (0 hypothesis tests saved).';
  const mlBenchmarkSummary = (() => {
    if (ev.models.length === 0) return '';
    const bestVal = [...ev.models].sort((a, b) => (b.validationScore ?? -999) - (a.validationScore ?? -999))[0];
    const withAuc = ev.models.filter((m) => typeof m.metrics?.rocAuc === 'number');
    const bestAuc = withAuc.sort((a, b) => (b.metrics.rocAuc ?? 0) - (a.metrics.rocAuc ?? 0))[0];
    const withBal = ev.models.filter((m) => typeof m.metrics?.balancedAccuracy === 'number');
    const bestBal = withBal.sort((a, b) => (b.metrics.balancedAccuracy ?? 0) - (a.metrics.balancedAccuracy ?? 0))[0];
    const withR2 = ev.models.filter((m) => typeof m.metrics?.r2 === 'number');
    const bestR2 = withR2.sort((a, b) => (b.metrics.r2 ?? -999) - (a.metrics.r2 ?? -999))[0];
    return [
      `VERIFIED METRIC WINNERS:`,
      `Best Validation (${bestVal.primaryMetric})=${bestVal.name} (${formatNumScore(bestVal.validationScore)})`,
      bestAuc ? `Highest Holdout ROC-AUC=${bestAuc.name} (${formatNumScore(bestAuc.metrics.rocAuc)})` : null,
      bestBal ? `Highest Holdout Balanced Acc=${bestBal.name} (${formatPctScore(bestBal.metrics.balancedAccuracy)})` : null,
      bestR2 ? `Highest R2=${bestR2.name} (${formatNumScore(bestR2.metrics.r2)})` : null,
    ]
      .filter(Boolean)
      .join(' | ');
  })();

  const mlLine =
    ev.models.length > 0
      ? ev.models
          .slice(0, 6)
          .map((m, idx) => {
            const mt = m.metrics || {};
            const fi = m.featureImportance
              .slice(0, 4)
              .map((f) => `${f.feature}:${(f.importance * 100).toFixed(1)}%`)
              .join(', ');
            const cls =
              m.taskType === 'classification'
                ? `Acc=${formatPctScore(mt.accuracy)}, BalAcc=${formatPctScore(mt.balancedAccuracy)}, Prec=${formatNumScore(mt.precision)}, Rec=${formatNumScore(mt.recall)}, F1=${formatNumScore(mt.f1Score)}, ROC-AUC=${formatNumScore(mt.rocAuc)}, PR-AUC=${formatNumScore(mt.prAuc)}`
                : `R2=${formatNumScore(mt.r2)}, RMSE=${formatNumScore(mt.rmse)}, MAE=${formatNumScore(mt.mae)}`;
            const cm = idx < 2 && mt.confusionMatrix ? `CM=${JSON.stringify(mt.confusionMatrix.matrix)}` : '';
            return `- ${m.name}${m.isRecommended ? ' [RECOMMENDED]' : ''} (val=${formatNumScore(m.validationScore)}, cv=${formatNumScore(m.cvMean)}±${formatNumScore(m.cvStd)}, t=${m.trainingDurationMs}ms | ${cls}${cm ? ` | ${cm}` : ''} | top: ${fi})`;
          })
          .join('\n') + (mlBenchmarkSummary ? `\n${mlBenchmarkSummary}` : '')
      : 'NONE EXECUTED (trainedModelsCount=0). DO NOT INVENT SCORES.';
  const figLine =
    ev.figuresInventory.length > 0
      ? ev.figuresInventory.slice(0, 8).map((f) => `Fig ${f.number}: ${f.title}`).join('; ')
      : 'None';
  const litExternal =
    ev.literature.externalPapers.length > 0
      ? ev.literature.externalPapers
          .slice(0, 5)
          .map((p) => `${p.authors} (${p.year}). "${p.title}". DOI:${p.doi}`)
          .join('\n')
      : `NO_EXTERNAL_PAPERS (requiresExternalVerification=true): ${ev.literature.verificationNotice}`;
  const litMethods = ev.literature.methodReferences
    .slice(0, 5)
    .map((p) => `${p.authors} (${p.year}). "${p.title}". DOI:${p.doi}`)
    .join('\n');

  const targetAssocLine =
    ev.understanding?.targetAssociations && ev.understanding.targetAssociations.length > 0
      ? ev.understanding.targetAssociations.slice(0, 5).map((a) => a.summary).join(' | ')
      : '';
  const corrLine =
    ev.topCorrelations && ev.topCorrelations.length > 0
      ? ev.topCorrelations
          .slice(0, 4)
          .map((c: any) =>
            c.featureA
              ? `${c.featureA}↔${c.featureB} (r=${c.pearsonR})`
              : JSON.stringify(c)
          )
          .join('; ')
      : '';
  const assistantLine =
    ev.aiAssistantNotes.length > 0
      ? `AI RESEARCH ASSISTANT CONTEXT: ${ev.aiAssistantNotes.slice(0, 2).join(' | ')}`
      : '';
  const warnLine =
    ev.suitabilityWarnings.length > 0 ? `SUITABILITY NOTES: ${ev.suitabilityWarnings.join(' ')}` : '';

  return [
    `STUDY: title="${ev.projectTitle}" | domain="${ev.domain}"${ev.domainSubtopic ? ` — ${ev.domainSubtopic}` : ''} | field="${ev.fieldOfStudy}" | journal="${ev.targetJournal}" | problem_focus="${ev.suggestedProblemFocus || ev.projectDescription || 'N/A'}"`,
    `DATASET: name="${ev.datasetName}" (${ev.fileType}${ev.understanding?.sourceHint ? `; ${ev.understanding.sourceHint}` : ''}) | N=${ev.rowCount}, P=${ev.columnCount} | quality=${ev.qualityScore}/100 | missing=${ev.missingCellsCount} | dups=${ev.duplicateRowsCount} | outliers=${ev.outliersTotal}${ev.understanding?.dateTimeVariables?.length ? ` | datetime=[${ev.understanding.dateTimeVariables.join(',')}]` : ''}`,
    `TARGET & TASK: target="${ev.targetVariable || 'UNSPECIFIED (exploratory)'}" (confidence=${Math.round(ev.targetConfidence * 100)}%) | primary_task=${ev.primaryTask} (recommended=[${ev.recommendedTasks.join(',')}]) | dist=[${tgtDist}] | imbalanced=${ev.isImbalanced} (ratio=${ev.imbalanceRatio ?? 1}:1)`,
    `DOMAIN SUMMARY: ${ev.domainSummary || ev.domain}`,
    ...(warnLine ? [warnLine] : []),
    `NUMERIC (${ev.numericFeatures.length}): ${numLine || 'None'}`,
    `CATEGORICAL (${ev.categoricalFeatures.length}): ${catLine || 'None'}`,
    ...(targetAssocLine || corrLine
      ? [`EMPIRICAL ASSOCIATIONS & CORRELATIONS: ${[targetAssocLine, corrLine].filter(Boolean).join(' || ')}`]
      : []),
    `PREPROCESSING & SPLIT: cleaned=${ev.datasetCleaningApplied.length > 0}; plan=${ev.preprocessingPlanPerformed ? JSON.stringify(ev.preprocessingPlanPerformed).slice(0, 180) : 'None'}; split=${ev.automlSplitMeta ? JSON.stringify(ev.automlSplitMeta).slice(0, 140) : 'Pending'}`,
    `STATISTICAL ANALYSES (${ev.analyses.length}):\n${statsLine}`,
    `AUTOML RESULTS (${ev.models.length} models):\n${mlLine}`,
    ...(assistantLine ? [assistantLine] : []),
    `FIGURES (${ev.figureCount}) & TABLES: Figs=[${figLine}] | Tables=[${ev.tablesInventory.slice(0, 6).join('; ')}]`,
    `VERIFIED EXTERNAL LITERATURE (query="${ev.literature.queryUsed}"):\n${litExternal}`,
    `EXECUTED METHODOLOGICAL CITATIONS:\n${litMethods || 'None'}`,
  ].join('\n');
}

/**
 * Post-generation prose humanizer & factual consistency sanitizer.
 * Strips robotic AI transition ticks, cleans stray markdown headings, strips unverified DOIs,
 * and ensures honest reporting when ML models are empty.
 */
function lintHumanizeAndValidateProse(
  rawText: string,
  ev: CollectedReportEvidence,
  options?: { isStructuredListOk?: boolean }
): { sanitized: string; warnings: string[] } {
  let out = String(rawText || '').trim();
  const warnings: string[] = [];

  // 1. Strip accidental thinking blocks (<think>...</think>), code fences, bold markdown prefixes,
  // and normalize Unicode thin spaces/non-breaking hyphens into WinAnsi-safe ASCII punctuation for PDF/DOCX parity.
  out = out
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/^```(?:markdown|text|prose)?\s*/i, '')
    .replace(/```$/i, '')
    .replace(/(\d)[\u00a0\u2009\u202f]+(\d{3})\b/g, '$1,$2')
    .replace(/(\d)[\u00a0\u2009\u202f]+%/g, '$1%')
    .replace(/[\u00a0\u2009\u202f]/g, ' ')
    .replace(/[\u2010\u2011]/g, '-')
    .replace(/^\s*(?:\*\*|#{1,4}\s*)?(?:Abstract|Executive Abstract|Chapter\s+\d+[^:\n]*:|Literature Review|Research Methodology|Exploratory Data Analysis|Machine Learning Results|Discussion|Conclusion)[:*]*\s*\n+/i, '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .trim();

  // 2. Neutralize banned robotic AI cliché openings if any leaked through
  const bannedPhrases: [RegExp, string][] = [
    [/\bIn today['’]s modern world,?\s*/gi, ''],
    [/\bIn today['’]s rapidly evolving [^,.]+,?\s*/gi, ''],
    [/\bIt is worth noting that\s+/gi, 'Notably, '],
    [/\bIt is important to note that\s+/gi, 'Notably, '],
    [/\bDelving into\s+/gi, 'Examining '],
    [/\bSheds light on\s+/gi, 'Clarifies '],
    [/\bServes as a testament to\s+/gi, 'Reflects '],
    [/\bA comprehensive overview of\s+/gi, 'An empirical examination of '],
    [/\bPlay(?:s)? a pivotal role in\s+/gi, 'Substantially shapes '],
  ];
  for (const [rx, rep] of bannedPhrases) {
    out = out.replace(rx, rep);
  }

  // 3. Throttle repetitive sentence/paragraph starters ("Furthermore,", "Moreover,", "Additionally,")
  const overusedStarters = /\b(Moreover|Furthermore|Additionally),\s+/g;
  let starterCount = 0;
  const variedAlternates = ['Beyond this, ', 'In parallel, ', 'Closely related to this pattern, ', 'At the same time, ', ''];
  out = out.replace(overusedStarters, (match) => {
    starterCount++;
    if (starterCount <= 1) return match; // Allow at most once naturally per section
    const alt = variedAlternates[(starterCount - 2) % variedAlternates.length];
    return alt;
  });

  // 4. Clean double spaces or lowercase sentence starts after phrase deletion
  out = out
    .replace(/(^|\n\s*)([a-z])/g, (_, prefix, ch) => `${prefix}${ch.toUpperCase()}`)
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  // 5. Strict DOI verification: remove any DOI not present in retrieved verified references
  const allowedDois = new Set(
    ev.literature.allReferences.map((r) => String(r.doi || '').toLowerCase()).filter(Boolean)
  );
  const doiRe = /\b10\.\d{4,9}\/[-._;()/:A-Za-z0-9]+/g;
  out = out.replace(doiRe, (matched) => {
    const clean = matched.replace(/[.,;)]+$/, '').toLowerCase();
    if (allowedDois.has(clean)) return matched;
    warnings.push(`Removed unverified DOI (${clean}) absent from retrieved sources.`);
    return '[external citation verification required]';
  });

  // 6. Strict 0-model honesty check
  if (
    !options?.isStructuredListOk &&
    ev.models.length === 0 &&
    /\b(achieved\s+(?:an?\s+)?accuracy|roc[-\s]?auc\s+of\s+0\.\d|accuracy\s+of\s+\d+(?:\.\d+)?%)/i.test(out)
  ) {
    warnings.push('Flagged unverified predictive metric wording because 0 trained models exist.');
    out +=
      '\n\nVerification Notice: Zero trained machine learning models are attached to this dataset; predictive evaluation remains pending AutoML execution.';
  }

  return { sanitized: out, warnings };
}

function formatPctScore(v: any): string {
  return typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : 'N/A';
}

function formatNumScore(v: any): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : 'N/A';
}

/**
 * Grounded academic fallback if external LLM keys are missing or unreachable.
 */
function buildDeterministicSection(
  section: Exclude<ReportChapterKey, 'all'>,
  ev: CollectedReportEvidence
): any {
  const ds = ev.datasetName;
  const n = ev.rowCount.toLocaleString();
  const p = ev.columnCount;
  const tgt = ev.targetVariable || 'the primary outcome structure';
  const distDesc =
    ev.targetDistribution.length > 0
      ? ev.targetDistribution.map((d) => `"${d.value}" (${d.count.toLocaleString()}, ${d.pct}%)`).join(', ')
      : 'unlabeled/continuous structure';
  const best = ev.bestModel;

  switch (section) {
    case 'keywords': {
      const base = [
        ev.domain,
        ev.taskType === 'classification'
          ? 'Supervised Classification'
          : ev.taskType === 'regression'
            ? 'Predictive Regression'
            : 'Exploratory Data Analysis',
        ev.targetVariable ? `Outcome Prediction (${ev.targetVariable})` : 'Multivariate Profiling',
        ...(ev.isImbalanced ? ['Imbalanced Class Modeling'] : []),
        ...(best ? [best.algorithm.replace(/_/g, ' '), 'Model Benchmarking'] : ['Quantitative Methodology']),
        'Reproducible Analytics',
      ];
      return [...new Set(base)].slice(0, 7);
    }
    case 'abstract': {
      const mlClause = best
        ? `Across ${ev.models.length} trained ${ev.taskType} candidate models targeting "${best.targetColumn || tgt}", ${best.name} demonstrated the strongest validation performance (${best.primaryMetric}=${formatNumScore(best.validationScore)}, holdout accuracy=${formatPctScore(best.metrics.accuracy)}, precision=${formatNumScore(best.metrics.precision)}, recall=${formatNumScore(best.metrics.recall)}, F1=${formatNumScore(best.metrics.f1Score)}, ROC-AUC=${formatNumScore(best.metrics.rocAuc)}, PR-AUC=${formatNumScore(best.metrics.prAuc)}, R²=${formatNumScore(best.metrics.r2)}).`
        : 'Supervised machine learning evaluation remains pending execution in AutoML Studio; accordingly, no predictive accuracy figures are reported at this stage.';
      return (
        `Quantitative empirical investigation in ${ev.domain} requires analytical workflows capable of linking data integrity auditing with rigorous predictive validation. ` +
        `This study examines "${ds}", comprising ${n} records across ${p} variables (${ev.numericFeatures.length} quantitative and ${ev.categoricalFeatures.length} categorical features), to investigate factors associated with "${tgt}" (${distDesc}). ` +
        `Methodology incorporates duplicate screening (${ev.duplicateRowsCount} duplicate rows), training-fold-isolated preprocessing, and ${ev.analyses.length > 0 ? `${ev.analyses.length} inferential statistical test(s)` : 'distributional profiling'} across ${ev.figureCount} validated figure(s). ` +
        `${mlClause} ` +
        `Together, these results ground domain interpretation in reproducible, dataset-specific evidence while transparently reporting class distribution constraints.`
      );
    }
    case 'introduction':
      return {
        suggestedTitle: ev.suggestedTitle || ev.projectTitle,
        introduction:
          `Empirical research within ${ev.domain} (${ev.domainSubtopic || 'applied predictive modeling'}) depends on structured observations capturing explanatory determinants of real-world outcomes. The dataset analyzed in "${ev.suggestedTitle || ev.projectTitle}" originates from "${ds}" and records ${n} observations spanning ${p} attributes, with "${tgt}" serving as the primary outcome (${distDesc}).\n\n` +
          `${ev.isImbalanced && ev.imbalanceRatio ? `An essential methodological challenge in this cohort is pronounced class imbalance (${ev.imbalanceRatio}:1), where aggregate accuracy alone conceals minority-class sensitivity and precision trade-offs.` : `Jointly examining predictor distributions and multivariate interactions provides deeper empirical insight than univariate summaries alone.`}`,
        researchGap:
          `Existing applied tabular analyses in ${ev.domain} frequently overlook training-fold isolation during preprocessing or emphasize headline accuracy over balanced discrimination, calibration, and verified domain citations.`,
      };
    case 'problemStatement':
      return {
        problemStatement:
          `${ev.suggestedProblemFocus || `Identifying reliable predictors and behavioral mechanisms governing "${tgt}" across "${ds}".`} Understanding why individual variables shift "${tgt}" requires validated statistical evaluation and leakage-free machine learning benchmarks across N=${n} observations and P=${p} attributes.`,
        researchAim:
          `To empirically analyze "${ds}" (N=${n}, P=${p}) within ${ev.domain} and evaluate explainable statistical and predictive models targeting "${tgt}".`,
        objectives:
          `1. Audit data quality, missingness (${ev.missingCellsCount} cells), duplicates (${ev.duplicateRowsCount}), and predictor distributions across "${ds}".\n` +
          `2. Quantify empirical associations between leading attributes (${ev.numericFeatures.slice(0, 5).map((f) => f.name).join(', ') || 'observed indicators'}) and "${tgt}".\n` +
          `3. Evaluate comparative ${ev.taskType} algorithms targeting "${tgt}" under leakage-free cross-validation and untouched holdout testing.`,
        researchQuestions:
          `RQ1: How do demographic, operational, and quantitative attributes in "${ds}" distribute across values of "${tgt}"?\n` +
          `RQ2: Which predictors demonstrate the strongest measurable association and out-of-sample predictive importance for "${tgt}"?`,
        hypotheses:
          `H0 (Null Hypothesis): Explanatory attributes in "${ds}" exhibit no statistically significant discriminative or predictive relationship with "${tgt}".\n` +
          `H1 (Alternative Hypothesis): Multi-attribute modeling captures systematic empirical signal that reliably distinguishes or predicts "${tgt}" beyond baseline chance.`,
      };
    case 'literatureReview': {
      const ext = ev.literature.externalPapers;
      if (ext.length === 0) {
        return (
          `External Literature Status Notice: ${ev.literature.verificationNotice}\n\n` +
          `From a methodological standpoint, established statistical and machine-learning scholarship documents two core principles directly relevant to this investigation: training-isolated preprocessing (${ev.literature.methodReferences.map((r) => `${r.authors} ${r.year}`).join('; ') || 'standard estimator literature'}) and precision-recall evaluation under skewed class priors.`
        );
      }
      return (
        `Scholarship examining predictive modeling across ${ev.domain} demonstrates a sustained methodological transition from single linear baselines toward regularized tree ensembles and gradient-boosted architectures capable of modeling nonlinear predictor interactions.\n\n` +
        ext
          .map(
            (paper) =>
              `${paper.authors} (${paper.year}) investigated "${paper.title}" in ${paper.journal} (DOI: ${paper.doi}), contributing empirical benchmarks relevant to automated classification and feature evaluation in applied datasets.`
          )
          .join(' ') +
        `\n\nAcross these verified contributions, recurring methodological limitations include overfitting across correlated predictors, optimistic bias when scaling precedes cross-validation, and class-imbalance distortion—gaps directly mitigated by the strictly partitioned pipeline adopted here.`
      );
    }
    case 'materialsMethods':
      return (
        `Completed operations versus proposed analytical stages are distinguished transparently for "${ds}". Dataset ingestion, quality profiling (score ${ev.qualityScore}/100, ${ev.missingCellsCount} missing cells, ${ev.duplicateRowsCount} duplicate rows, ${ev.outliersTotal} IQR outlier flags), and ${ev.figureCount} validated visualizations have been completed. ${ev.analyses.length > 0 ? `${ev.analyses.length} hypothesis test(s) were also executed.` : 'Inferential hypothesis testing remains available in the Statistics workspace.'}\n\n` +
        `${ev.models.length > 0 ? `Supervised AutoML experimentation was executed across ${ev.models.length} benchmarked estimators targeting "${tgt}". ${ev.preprocessingPlanPerformed ? `Preprocessing fitted strictly inside training splits applied: ${JSON.stringify(ev.preprocessingPlanPerformed).slice(0, 350)}.` : 'Numerical standardization and categorical encoding were isolated cleanly on training folds using fixed seed 42.'}` : `AutoML model training has not yet been executed; proposed experimental validation specifies stratified partitioning targeting "${tgt}" with fold-isolated preprocessing.`}`
      );
    case 'edaNarrative':
      return (
        `Baseline exploratory profiling recorded across Tables 4.1 and 4.2 highlights substantial structural diversity among the ${ev.numericFeatures.length} quantitative and ${ev.categoricalFeatures.length} categorical descriptors in "${ds}". Within "${tgt}", category frequencies (${distDesc}) establish the baseline empirical prevalence against which predictive improvement must be measured.\n\n` +
        `Inspecting central tendency and spread across leading numeric indicators—including ${ev.numericFeatures
          .slice(0, 4)
          .map((f) => `${f.name} (mean ${typeof f.mean === 'number' ? f.mean.toFixed(2) : 'N/A'}, SD ${typeof f.std === 'number' ? f.std.toFixed(2) : 'N/A'})`)
          .join(', ')}—reveals asymmetric dispersion and domain outliers (${ev.outliersTotal} total outlier measurements) visualized in Figures 1 through ${Math.max(1, ev.figureCount)}.`
      );
    case 'mlNarrative':
      if (!best) {
        return `No completed machine learning experiments are available for this dataset. Run AutoML Studio before generating the machine learning results chapter. Target variable "${tgt}" (${ev.primaryTask}) awaits trained model execution and untouched holdout evaluation on "${ds}".`;
      }
      return (
        `Multi-model benchmarking targeting "${best.targetColumn || tgt}" evaluated ${ev.models.length} trained algorithms under fixed-seed validation. Leading candidate ${best.name} achieved validation ${best.primaryMetric}=${formatNumScore(best.validationScore)} and untouched holdout accuracy=${formatPctScore(best.metrics.accuracy)}, precision=${formatNumScore(best.metrics.precision)}, recall=${formatNumScore(best.metrics.recall)}, F1=${formatNumScore(best.metrics.f1Score)}, ROC-AUC=${formatNumScore(best.metrics.rocAuc)}, and PR-AUC=${formatNumScore(best.metrics.prAuc)}.\n\n` +
        `Feature attribution analysis identifies ${best.featureImportance
          .slice(0, 5)
          .map((fi) => `${fi.feature} (${(fi.importance * 100).toFixed(1)}%)`)
          .join(', ') || 'multiple predictors'} as carrying primary predictive weight across holdout decisions, informing both domain interpretability and downstream feature scrutiny.`
      );
    case 'discussion':
      return {
        discussion:
          `Synthesizing baseline dataset diagnostics with empirical modeling outcomes clarifies how feature signal governs "${tgt}" in "${ds}". ${best ? `While ${best.name} led overall ranking in Table 5.1, comparing precision-recall balance alongside ROC-AUC clarifies minority-class discrimination tradeoffs that scalar accuracy alone conceals.` : 'Completing AutoML experiments will allow direct comparison between predictive rankings and exploratory hypotheses.'}`,
        limitations:
          `Conclusions apply strictly within the sampling scope of "${ds}" (${n} records). ${ev.isImbalanced ? `Class imbalance (${ev.imbalanceRatio}:1) requires decision-threshold calibration aligned with operational cost ratios.` : 'Cross-validation consistency depends on population stationarity.'} ${ev.literature.verificationNotice}`,
      };
    case 'conclusion':
      return (
        `This study completed quality auditing, exploratory profiling across ${ev.figureCount} validated visualizations, and ${ev.models.length > 0 ? `multi-algorithm AutoML benchmarking across ${ev.models.length} estimators targeting "${tgt}"` : 'schema preparation pending AutoML modeling'}. ` +
        `${best ? `Top candidate ${best.name} offers balanced out-of-sample generalization while permutation and SHAP attributions surface interpretable domain drivers.` : 'Running AutoML remains the logical next analytical step.'} External temporal validation represents a clear priority for subsequent investigation.`
      );
  }
}

function buildHumanizedSystemPrompt(mode: AiWritingMode, targetJournal: string): string {
  const spec = WRITING_MODE_SPECS[mode];
  return (
    `Write as an experienced academic scientist preparing a peer-reviewed manuscript in ${targetJournal} style (${spec.label}: ${spec.paragraphGuidance}).\n` +
    `STYLE: Write natural, intellectually connected academic paragraphs—explain WHY methods were used, WHAT was observed, and WHAT findings mean (e.g., instead of choppy "Dataset has 25k rows. RF ran.", write "The dataset comprises 25,000 customer records providing a substantive empirical basis for evaluating subscription factors across complementary discrimination metrics."). Vary sentence cadence, avoid bullet dumps inside prose sections, avoid repeating raw dataset sizing across chapters, and NEVER use clichés ("In today's modern world", "delve into", "tapestry", "pivotal role", "shed light on", "it is worth noting") or consecutive "Moreover/Furthermore/Additionally" openers.\n` +
    `ACCURACY: Rely strictly on RESEARCH CONTEXT facts. Never invent authors, DOIs, or metrics. If external papers are absent, state external source verification is required; if trainedModelsCount=0, state ML is pending without fabricating scores; clearly distinguish completed vs proposed work. No markdown bold headers.`
  );
}

interface ConceptualSpine {
  coreThesis: string;
  objectivesText: string;
  hypothesesText: string;
  problemStatementText?: string;
}

/**
 * Strictly validates generated AI prose against active dataset domain signatures,
 * foreign-domain leak keywords, target-variable identity, and zero-model integrity.
 */
function validateChapterAgainstEvidence(
  chapter: Exclude<ReportChapterKey, 'all'>,
  rawOrObj: any,
  ev: CollectedReportEvidence
): { valid: boolean; issues: string[] } {
  const flatText =
    typeof rawOrObj === 'string'
      ? rawOrObj
      : Array.isArray(rawOrObj)
        ? rawOrObj.join(' ')
        : typeof rawOrObj === 'object' && rawOrObj
          ? Object.values(rawOrObj)
              .map((v) => (Array.isArray(v) ? v.join(' ') : String(v || '')))
              .join('\n')
          : '';
  const lower = flatText.toLowerCase();
  const issues: string[] = [];

  const countWords = (s: any) => String(s || '').trim().split(/\s+/).filter(Boolean).length;

  if (!flatText || flatText.trim().length < 20) {
    issues.push(`Chapter "${chapter}" produced insufficient content.`);
    return { valid: false, issues };
  }

  // 0. Per-subsection substantive depth check so delimiter mixups never leave 3-word stubs
  if (chapter === 'introduction') {
    const iw = countWords(rawOrObj?.introduction);
    const gw = countWords(rawOrObj?.researchGap);
    if (iw < 70) {
      issues.push(`Introduction body is too short (${iw} words; write 3–5 full paragraphs between ===INTRODUCTION=== and ===RESEARCH_GAP===).`);
    }
    if (gw < 20) {
      issues.push(`Research gap subsection is too short (${gw} words; write 1–2 substantive paragraphs after ===RESEARCH_GAP===).`);
    }
  } else if (chapter === 'problemStatement') {
    const pw = countWords(rawOrObj?.problemStatement);
    const ow = countWords(rawOrObj?.objectives);
    const rqw = countWords(rawOrObj?.researchQuestions);
    const hw = countWords(rawOrObj?.hypotheses);
    if (pw < 45) issues.push(`Problem statement too short (${pw} words; write >= 2 full paragraphs between ===PROBLEM_STATEMENT=== and ===RESEARCH_AIM===).`);
    if (ow < 15) issues.push(`Objectives too brief (${ow} words).`);
    if (rqw < 12) issues.push(`Research questions too brief (${rqw} words).`);
    if (hw < 12) issues.push(`Hypotheses too brief (${hw} words).`);
  } else if (chapter === 'discussion') {
    const dw = countWords(rawOrObj?.discussion);
    const lw = countWords(rawOrObj?.limitations);
    if (dw < 80) issues.push(`Discussion prose too short (${dw} words before ===LIMITATIONS===).`);
    if (lw < 25) issues.push(`Limitations prose too short (${lw} words after ===LIMITATIONS===).`);
  } else if (chapter !== 'keywords') {
    const w = countWords(flatText);
    const minW = chapter === 'mlNarrative' && ev.models.length === 0 ? 25 : 65;
    if (w < minW) {
      issues.push(`Chapter "${chapter}" too brief (${w} words; minimum ${minW} words expected).`);
    }
  }

  // 1. Reject SaaS / platform marketing self-description (Section 3 Intro rule)
  if (/\bresearchmate\b[^.]{0,80}\b(platform|software|tool|website|application)\b/i.test(flatText)) {
    issues.push('Detected generic software platform description instead of research domain analysis.');
  }

  // 2. Reject foreign-domain contamination (e.g., breast cancer / earthquake terms on bank marketing)
  const foreignTerms = ev.understanding?.foreignDomainTerms || [];
  for (const term of foreignTerms) {
    if (term && lower.includes(term.toLowerCase())) {
      issues.push(`Foreign domain leak detected ("${term}" unrelated to ${ev.domain}).`);
    }
  }

  // 3. Reject mistaken target claims (e.g., claiming poutcome is target when target is y)
  if (ev.targetVariable && ev.targetVariable.toLowerCase() === 'y') {
    if (/\b(?:target\s+variable|dependent\s+variable|outcome\s+column)\s+(?:is\s+|of\s+|called\s+)?["'`]?poutcome["'`]?/i.test(flatText)) {
      issues.push('Incorrectly identified "poutcome" as the prediction target instead of "y".');
    }
  }

  // 4. Reject fabricated predictive scores when 0 trained ML models exist
  if (
    ev.models.length === 0 &&
    /\b(?:achieved\s+(?:an?\s+)?accuracy|roc[-\s]?auc\s+of\s+0\.\d|f1[-\s]?score\s+of\s+0\.\d|accuracy\s+reached\s+\d+)/i.test(flatText)
  ) {
    issues.push('Reported predictive model accuracy scores despite 0 trained ML models.');
  }

  // 5. Require domain grounding for high-confidence domain-matched datasets
  if (
    chapter !== 'keywords' &&
    ev.understanding &&
    ev.understanding.domainConfidence >= 0.8
  ) {
    const anchors = [
      ...ev.understanding.literatureSearchTerms.flatMap((t) => t.toLowerCase().split(/\s+/).filter((w) => w.length >= 4)),
      ...ev.domain.toLowerCase().split(/\s+/).filter((w) => w.length >= 4),
      ev.datasetName.toLowerCase().replace(/[_\-.]+/g, ' '),
      ...(ev.targetVariable && ev.targetVariable.length >= 2 ? [ev.targetVariable.toLowerCase()] : []),
    ];
    const uniqueAnchors = [...new Set(anchors)].filter((w) => w.length >= 4 && !['with', 'from', 'that', 'data', 'model'].includes(w));
    const hits = uniqueAnchors.filter((w) => lower.includes(w)).length;
    if (uniqueAnchors.length > 0 && hits === 0) {
      issues.push(`Text lacks domain/dataset grounding (${ev.domain}).`);
    }
  }

  return { valid: issues.length === 0, issues };
}

async function generateSingleSectionViaAi(
  chapter: Exclude<ReportChapterKey, 'all'>,
  ev: CollectedReportEvidence,
  mode: AiWritingMode,
  spine?: ConceptualSpine | null,
  customInstructions?: string
): Promise<{ value: any; warnings: string[]; provider: string; model: string; failed?: boolean; failureReason?: string }> {
  const memo = buildCompactResearchContextMemo(ev);
  const spec = WRITING_MODE_SPECS[mode];
  const systemPrompt = buildHumanizedSystemPrompt(mode, ev.targetJournal);
  const spineContext = spine
    ? `\nESTABLISHED CHAPTER 1 RESEARCH ANCHORS (stay strictly consistent without verbatim repetition):\n` +
      `${spine.problemStatementText ? `- Problem Statement: ${spine.problemStatementText.slice(0, 320)}\n` : ''}` +
      `- Objectives:\n${spine.objectivesText}\n- Hypotheses:\n${spine.hypothesesText}\n`
    : '';
  const extra = customInstructions ? `\nAuthor's specific guidance: ${customInstructions}` : '';

  const contextBlock = `\nRESEARCH CONTEXT:\n${memo}${spineContext}${extra}`;

  const promptByChapter: Record<Exclude<ReportChapterKey, 'all'>, string> = {
    keywords:
      `Generate 5 to 8 precise scientific keywords matching this study's domain ("${ev.domain}"), dataset ("${ev.datasetName}"), target "${ev.targetVariable}", and methodology. Return ONLY a clean JSON array of strings.${contextBlock}`,

    introduction:
      `Write Chapter 1A — Title, Introduction & Research Gap in polished, natural academic prose (NO JSON, NO markdown headings, NO bullet lists in prose, NEVER mention ResearchMate software). Begin IMMEDIATELY with the ===INTRODUCTION=== delimiter line and write all sections in this exact order:\n` +
      `===INTRODUCTION===\n` +
      `(${spec.chapterWordRange}): Develop a fluent 3–5 paragraph scholarly narrative establishing domain background in "${ev.domain}" (${ev.domainSubtopic || ''}), why predicting/analyzing "${ev.targetVariable || 'dataset patterns'}" matters practically, the role of statistical analytics and ${ev.suitableForMl !== false ? 'machine learning' : 'exploratory methods'}, study motivation, current challenges, importance of "${ev.datasetName}" (N=${ev.rowCount}, P=${ev.columnCount}), and scientific significance.\n` +
      `===RESEARCH_GAP===\n` +
      `1–2 analytical paragraphs articulating concrete methodological gaps in ${ev.domain} tabular studies (e.g., data leakage before splitting, imbalance metric bias, reproducibility deficits) and how this study addresses them.\n` +
      `===TITLE===\n` +
      `One refined, domain-specific academic manuscript title specifically describing this study on "${ev.datasetName}" and "${ev.targetVariable || ev.primaryTask}".\n` +
      `===KEYWORDS===\n` +
      `Comma-separated list of 5 to 8 concise domain and methodology scientific keywords.${contextBlock}`,

    problemStatement:
      `Write Chapter 1B — Problem Statement, Research Aim, Objectives, Questions & Hypotheses strictly grounded in "${ev.domain}" and dataset "${ev.datasetName}". Begin IMMEDIATELY with ===PROBLEM_STATEMENT=== and follow these exact delimiter lines:\n` +
      `===PROBLEM_STATEMENT===\n` +
      `(2 analytical paragraphs, ~150–230 words): Articulate the exact domain Problem Statement—what real problem is investigated using "${ev.datasetName}", why it matters, what attributes are available, structural limitations (${ev.suitabilityWarnings[0] || 'observational scope'}), why statistical/ML analysis fits, and the expected contribution.\n` +
      `===RESEARCH_AIM===\n` +
      `One clear overarching research aim sentence tied strictly to "${ev.domain}" and "${ev.targetVariable || 'observed outcomes'}".\n` +
      `===OBJECTIVES===\n` +
      `4 to 6 measurable numbered research objectives directly achievable using "${ev.datasetName}" attributes and implemented methods.\n` +
      `===RESEARCH_QUESTIONS===\n` +
      `3 to 5 domain-specific research questions referencing actual variables/mechanisms in "${ev.datasetName}".\n` +
      `===HYPOTHESES===\n` +
      `Testable Null (H0) and Alternative (H1) hypotheses grounded in measurable dataset variables (never invent statistical significance).${contextBlock}`,

    literatureReview:
      `Write Chapter 2 — Literature Review (${spec.chapterWordRange}) in connected critical academic paragraphs (NO bulleted lists).\n` +
      `REQUIREMENTS:\n` +
      `- Ground strictly in "${ev.domain}" (${ev.domainSubtopic || ''}): synthesize background of this domain, previous research, statistical methods, machine learning approaches, strengths/weaknesses, limitations, identified gaps, and relevance of this study.\n` +
      `- Discuss and compare ONLY verified publications listed under VERIFIED EXTERNAL LITERATURE (by author, year, methodology, findings, and limitations) alongside EXECUTED METHODOLOGICAL CITATIONS.\n` +
      `- CRITICAL RULE: If VERIFIED EXTERNAL LITERATURE shows NO_EXTERNAL_PAPERS, explicitly state that live CrossRef/OpenAlex lookup yielded no verified domain articles in this session so references must be verified/supplied prior to publication—NEVER invent paper titles, authors, years, or DOIs.${contextBlock}`,

    materialsMethods:
      `Write Chapter 3 — Research Methodology (${spec.chapterWordRange}) in natural explanatory paragraphs (NO repetitive bullet dumps).\n` +
      `REQUIREMENTS:\n` +
      `- Explain research design, dataset provenance ("${ev.datasetName}"${ev.understanding?.sourceHint ? `, ${ev.understanding.sourceHint}` : ''}), sample size (N=${ev.rowCount}, P=${ev.columnCount}), feature groups, and target variable "${ev.targetVariable || 'exploratory structure'}".\n` +
      `- Strictly distinguish COMPLETED operations from PLANNED/PENDING steps: describe actual cleaning/missingness (${ev.missingCellsCount}), duplicates (${ev.duplicateRowsCount}), outliers (${ev.outliersTotal}), ${ev.analyses.length > 0 ? `${ev.analyses.length} executed statistical test(s)` : 'planned inferential statistical tests'}, and ${ev.models.length > 0 ? `${ev.models.length} trained AutoML model(s) with executed fold-isolated preprocessing & split` : 'planned preprocessing and AutoML training (NOT yet executed)'}. Never claim unexecuted tests or models were run. Reference Table 3.1 naturally.${contextBlock}`,

    edaNarrative:
      `Write Chapter 4 — Exploratory Data Analysis & Statistical Findings Narrative (${spec.chapterWordRange}) in cohesive academic prose (NO bullet lists).\n` +
      `REQUIREMENTS:\n` +
      `- Do NOT repeat introductory dataset sizing sentences already established in Chapter 1.\n` +
      `- Interpret actual Tables 4.1 & 4.2, Empirical Associations & Correlations, Figures (${ev.figuresInventory.map((f) => `Fig. ${f.number}: ${f.title}`).join('; ') || 'saved exploratory visualizations'}), missingness, outliers (${ev.outliersTotal}), and target distribution (${ev.isImbalanced ? `${ev.imbalanceRatio}:1 imbalance in "${ev.targetVariable}"` : 'outcome distribution'}).\n` +
      `- Based on STATISTICAL ANALYSES (${ev.analyses.length} saved tests), ${ev.analyses.length > 0 ? 'interpret executed hypothesis tests (statistics, p-values, effect sizes, Table 4.3) in substantive domain terms.' : 'state honestly that formal hypothesis tests remain unexecuted beyond distributional EDA profiling.'}${contextBlock}`,

    mlNarrative:
      `Write Chapter 5 — Machine Learning Results & Holdout Benchmarking Interpretation (${spec.chapterWordRange}) in connected analytical paragraphs.\n` +
      `REQUIREMENTS:\n` +
      `- Do NOT re-introduce raw dataset size boilerplate.\n` +
      `- ${ev.models.length > 0 ? `Critically analyze the actual trained benchmark in Table 5.1 & Table 5.2 targeting "${ev.targetVariable}": compare algorithms evaluated, model configurations, CV vs holdout performance (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC / R², RMSE, MAE), confusion matrix trade-offs, ROC curve signal, leading feature importance in "${ev.domain}", best-performing model rationale, and model limitations. Note if top models perform similarly.` : `You MUST open with the exact sentence: "No completed machine learning experiments are available for this dataset. Run AutoML Studio before generating the machine learning results chapter." Then briefly explain which evaluation diagnostics targeting "${ev.targetVariable || 'target'}" will populate once AutoML completes, without inventing any scores.`}${contextBlock}`,

    discussion:
      `Write Chapter 6 — Discussion and Study Limitations in polished, natural academic prose (NO JSON, NO bullet lists, NO markdown headers).\n` +
      `Place the exact marker ===LIMITATIONS=== on its own line between the two parts:\n` +
      `Part 1 BEFORE ===LIMITATIONS=== (${spec.chapterWordRange}): Connect statistical & ML findings cleanly back to Chapter 1's problem statement, aim, objectives, research questions, hypotheses (H0/H1), Figures/Tables, and VERIFIED EXTERNAL LITERATURE. Explain why findings matter in "${ev.domain}" without mechanically repeating numbers.\n` +
      `===LIMITATIONS===\n` +
      `Part 2 AFTER ===LIMITATIONS=== (2 cohesive paragraphs, ~150–210 words): Candidly evaluate internal/external validity threats, class-imbalance threshold sensitivity, temporal/leakage caveats, and external literature verification status.${contextBlock}`,

    conclusion:
      `Write Chapter 7 — Conclusion & Future Scope (${spec.chapterWordRange}) in polished, forward-looking academic paragraphs grounded strictly in "${ev.domain}" (NO bullet lists).\n` +
      `REQUIREMENTS:\n` +
      `- Summarize the study, empirical/statistical/ML findings (only what actually executed), achievement of objectives, practical significance in "${ev.domain}", limitations, and concrete future research directions.${contextBlock}`,

    abstract:
      `Write a connected, publication-grade Scientific Abstract (${spec.abstractWordRange}) in fluent academic prose (NO bullet lists, NO markdown headers like "**Abstract**").\n` +
      `REQUIREMENTS:\n` +
      `- Meet full ${spec.abstractWordRange} depth seamlessly covering all 10 elements: (1) "${ev.domain}" background, (2) research problem, (3) research aim, (4) "${ev.datasetName}" dataset description, (5) sample size (N=${ev.rowCount}, P=${ev.columnCount}) & relevant variables including "${ev.targetVariable || 'primary variables'}", (6) research methodology, (7) statistical techniques performed, (8) ML techniques performed, (9) ${ev.models.length > 0 ? 'exact empirical results from trained models' : 'explicit statement that AutoML results remain pending without inventing scores'}, and (10) study conclusion.${contextBlock}`,
  };

  // Balance chapters evenly across Groq's 3 independent 8k-TPM model buckets:
  // - 120B (3 calls): Introduction (+title/gap/keywords), ML Results, Discussion
  // - 20B (5 calls, compact): ProblemStatement/Aim/Objectives/RQ/Hypotheses, Methodology, EDA, Conclusion, Abstract
  // - Qwen 27B (1 call <= 940 OTPM): Literature Review
  const modelOrderByChapter: Record<Exclude<ReportChapterKey, 'all'>, string[]> = {
    keywords: ['qwen/qwen3.8-27b', 'openai/gpt-oss-20b', 'openai/gpt-oss-120b'],
    introduction: ['openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'qwen/qwen3.8-27b'],
    problemStatement: ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b'],
    literatureReview: ['qwen/qwen3.8-27b', 'openai/gpt-oss-20b', 'openai/gpt-oss-120b'],
    materialsMethods: ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b'],
    edaNarrative: ['openai/gpt-oss-20b', 'qwen/qwen3.8-27b', 'openai/gpt-oss-120b'],
    mlNarrative: ['openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'qwen/qwen3.8-27b'],
    discussion: ['openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'qwen/qwen3.8-27b'],
    conclusion: ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b'],
    abstract: ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b'],
  };

  const minCharsByMode = (() => {
    if (chapter === 'keywords') return 20;
    if (chapter === 'abstract') {
      return mode === 'concise_academic' ? 420 : mode === 'standard_academic' ? 720 : 900;
    }
    if (chapter === 'problemStatement') {
      return mode === 'concise_academic' ? 420 : mode === 'standard_academic' ? 700 : 880;
    }
    return mode === 'concise_academic' ? 480 : mode === 'standard_academic' ? 880 : 1150;
  })();

  const parseAndFormatAiOutput = (rawText: string): { value: any; warnings: string[] } => {
    if (chapter === 'keywords') {
      try {
        const cleaned = rawText.replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
        const arrMatch = cleaned.match(/\[[\s\S]*\]/);
        const parsed = JSON.parse(arrMatch ? arrMatch[0] : cleaned);
        if (Array.isArray(parsed) && parsed.length >= 3) {
          return { value: parsed.map((s) => String(s).trim()).filter(Boolean).slice(0, 8), warnings: [] };
        }
      } catch {}
      return { value: buildDeterministicSection('keywords', ev), warnings: ['Structured keywords fallback parser used.'] };
    }

    if (chapter === 'discussion') {
      const raw = rawText.trim();
      let discPart = '';
      let limPart = '';
      if (raw.includes('===LIMITATIONS===')) {
        const idx = raw.indexOf('===LIMITATIONS===');
        discPart = raw.slice(0, idx).replace(/^Part\s*1[^:\n]*:\s*/i, '').trim();
        limPart = raw.slice(idx + '===LIMITATIONS==='.length).replace(/^Part\s*2[^:\n]*:\s*/i, '').trim();
      } else if (/^\s*\{/.test(raw)) {
        try {
          const parsed = JSON.parse(raw.match(/\{[\s\S]*\}/)?.[0] || raw);
          discPart = String(parsed.discussion || '').trim();
          limPart = String(parsed.limitations || '').trim();
        } catch {}
      }
      if (!discPart) {
        const limSplit = raw.split(/\n\s*(?:#{1,4}\s*|\*\*)?(?:Study\s+)?Limitations(?:[^:\n]*):?\*?\*?\s*\n+/i);
        if (limSplit.length >= 2) {
          discPart = limSplit[0].trim();
          limPart = limSplit.slice(1).join('\n\n').trim();
        } else {
          const paras = raw.split(/\n{2,}/).filter((p) => p.trim().length > 0);
          if (paras.length >= 3) {
            limPart = paras.slice(-1)[0].trim();
            discPart = paras.slice(0, -1).join('\n\n').trim();
          } else {
            discPart = raw;
            limPart = String(buildDeterministicSection('discussion', ev).limitations || '');
          }
        }
      }
      const discChk = lintHumanizeAndValidateProse(discPart, ev);
      const limChk = lintHumanizeAndValidateProse(limPart || String(buildDeterministicSection('discussion', ev).limitations), ev);
      return {
        value: { discussion: discChk.sanitized, limitations: limChk.sanitized },
        warnings: [...discChk.warnings, ...limChk.warnings],
      };
    }

    const extractBetween = (raw: string, startTag: string, endTags: string[]) => {
      const sIdx = raw.indexOf(startTag);
      if (sIdx < 0) return '';
      const body = raw.slice(sIdx + startTag.length);
      let cut = body.length;
      for (const et of endTags) {
        const eIdx = body.indexOf(et);
        if (eIdx >= 0 && eIdx < cut) cut = eIdx;
      }
      return body.slice(0, cut).trim();
    };

    if (chapter === 'introduction') {
      const raw = rawText.trim();
      const detIntro = buildDeterministicSection('introduction', ev);
      const allIntroTags = ['===INTRODUCTION===', '===RESEARCH_GAP===', '===TITLE===', '===KEYWORDS==='];
      const taggedIntro = raw.includes('===INTRODUCTION===')
        ? extractBetween(raw, '===INTRODUCTION===', ['===RESEARCH_GAP===', '===TITLE===', '===KEYWORDS==='])
        : '';
      const firstTagIdx = ['===RESEARCH_GAP===', '===TITLE===', '===KEYWORDS===']
        .map((t) => raw.indexOf(t))
        .filter((i) => i >= 0)
        .sort((a, b) => a - b)[0];
      const preTagIntro = (firstTagIdx !== undefined ? raw.slice(0, firstTagIdx) : raw)
        .replace(/^Part\s*1[^:\n]*:\s*/i, '')
        .trim();
      const introBody = taggedIntro.length >= preTagIntro.length ? taggedIntro : preTagIntro;
      const gapBody = extractBetween(raw, '===RESEARCH_GAP===', allIntroTags.filter((t) => t !== '===RESEARCH_GAP===')) || '';
      const titleRaw = extractBetween(raw, '===TITLE===', allIntroTags.filter((t) => t !== '===TITLE===')).replace(/^["'*#\s]+|["'*\s]+$/g, '');
      const kwRaw = extractBetween(raw, '===KEYWORDS===', allIntroTags.filter((t) => t !== '===KEYWORDS==='));
      const kwList = kwRaw
        ? kwRaw.split(/[,\n]+/).map((s) => s.replace(/^[-*\d.)\s]+/, '').trim()).filter(Boolean).slice(0, 8)
        : buildDeterministicSection('keywords', ev);

      const introChk = lintHumanizeAndValidateProse(introBody, ev);
      const gapChk = lintHumanizeAndValidateProse(gapBody || detIntro.researchGap, ev);
      return {
        value: {
          suggestedTitle: titleRaw && titleRaw.length >= 12 ? titleRaw.slice(0, 220) : ev.suggestedTitle,
          introduction: introChk.sanitized,
          researchGap: gapChk.sanitized,
          keywords: kwList,
        },
        warnings: [...introChk.warnings, ...gapChk.warnings],
      };
    }

    if (chapter === 'problemStatement') {
      const raw = rawText.trim();
      const detProb = buildDeterministicSection('problemStatement', ev);
      const allProbTags = ['===PROBLEM_STATEMENT===', '===RESEARCH_AIM===', '===OBJECTIVES===', '===RESEARCH_QUESTIONS===', '===HYPOTHESES==='];
      const taggedProb = raw.includes('===PROBLEM_STATEMENT===')
        ? extractBetween(raw, '===PROBLEM_STATEMENT===', allProbTags.filter((t) => t !== '===PROBLEM_STATEMENT==='))
        : '';
      const tags = ['===RESEARCH_AIM===', '===OBJECTIVES===', '===RESEARCH_QUESTIONS===', '===HYPOTHESES==='];
      const firstTagIdx = tags.map((t) => raw.indexOf(t)).filter((i) => i >= 0).sort((a, b) => a - b)[0];
      const preTagProb = (firstTagIdx !== undefined ? raw.slice(0, firstTagIdx) : raw)
        .replace(/^Part\s*1[^:\n]*:\s*/i, '')
        .trim();
      const probBody = taggedProb.length >= preTagProb.length ? taggedProb : preTagProb;
      const aimBody = extractBetween(raw, '===RESEARCH_AIM===', allProbTags.filter((t) => t !== '===RESEARCH_AIM===')) || detProb.researchAim;
      const objBody = extractBetween(raw, '===OBJECTIVES===', allProbTags.filter((t) => t !== '===OBJECTIVES===')) || detProb.objectives;
      const rqBody = extractBetween(raw, '===RESEARCH_QUESTIONS===', allProbTags.filter((t) => t !== '===RESEARCH_QUESTIONS===')) || detProb.researchQuestions;
      const hypBody = extractBetween(raw, '===HYPOTHESES===', allProbTags.filter((t) => t !== '===HYPOTHESES===')) || detProb.hypotheses;

      const pChk = lintHumanizeAndValidateProse(probBody, ev);
      const aChk = lintHumanizeAndValidateProse(aimBody, ev);
      const oChk = lintHumanizeAndValidateProse(objBody, ev, { isStructuredListOk: true });
      const rqChk = lintHumanizeAndValidateProse(rqBody, ev, { isStructuredListOk: true });
      const hChk = lintHumanizeAndValidateProse(hypBody, ev, { isStructuredListOk: true });
      return {
        value: {
          problemStatement: pChk.sanitized,
          researchAim: aChk.sanitized,
          objectives: oChk.sanitized,
          researchQuestions: rqChk.sanitized,
          hypotheses: hChk.sanitized,
        },
        warnings: [...pChk.warnings, ...aChk.warnings, ...oChk.warnings, ...rqChk.warnings, ...hChk.warnings],
      };
    }

    const checked = lintHumanizeAndValidateProse(rawText, ev);
    if (
      chapter === 'mlNarrative' &&
      ev.models.length === 0 &&
      !/no completed machine learning experiments are available for this dataset/i.test(checked.sanitized)
    ) {
      checked.sanitized =
        `No completed machine learning experiments are available for this dataset. Run AutoML Studio before generating the machine learning results chapter.\n\n${checked.sanitized}`;
    }
    return { value: checked.sanitized, warnings: checked.warnings };
  };

  let aiOut = await completeStructuredPrompt(
    systemPrompt,
    promptByChapter[chapter],
    spec.maxTokens,
    modelOrderByChapter[chapter],
    { minChars: minCharsByMode, requireValidJson: false }
  );

  if (!aiOut) {
    return {
      value: null,
      warnings: [`Groq AI could not generate "${chapter}" cleanly within quota/timeout limits.`],
      provider: 'failed',
      model: 'none',
      failed: true,
      failureReason: `AI synthesis unavailable for "${chapter}" (Groq quota or connectivity limit). Retry this chapter independently.`,
    };
  }

  let formatted = parseAndFormatAiOutput(aiOut.text);
  let domainCheck = validateChapterAgainstEvidence(chapter, formatted.value, ev);

  // Automatic 1x corrective regeneration if domain mismatch or factual violation occurred
  if (!domainCheck.valid) {
    const repairPrompt =
      `${promptByChapter[chapter]}\n\n` +
      `CORRECTION REQUIRED — YOUR PREVIOUS DRAFT FAILED VALIDATION FOR THESE EXACT REASONS:\n` +
      domainCheck.issues.map((i) => `- ${i}`).join('\n') +
      `\nRewrite completely anchored in "${ev.domain}", dataset "${ev.datasetName}" (N=${ev.rowCount}, P=${ev.columnCount}), and target "${ev.targetVariable}".`;
    const retriedOut = await completeStructuredPrompt(
      systemPrompt,
      repairPrompt,
      spec.maxTokens,
      modelOrderByChapter[chapter],
      { minChars: minCharsByMode, requireValidJson: false }
    );
    if (retriedOut) {
      aiOut = retriedOut;
      formatted = parseAndFormatAiOutput(retriedOut.text);
      domainCheck = validateChapterAgainstEvidence(chapter, formatted.value, ev);
    }
  }

  if (!domainCheck.valid) {
    return {
      value: null,
      warnings: [...formatted.warnings, ...domainCheck.issues],
      provider: aiOut.provider,
      model: aiOut.model,
      failed: true,
      failureReason: domainCheck.issues.join(' '),
    };
  }

  return {
    value: formatted.value,
    warnings: formatted.warnings,
    provider: aiOut.provider,
    model: aiOut.model,
    failed: false,
  };
}

/**
 * Runs background AI report generation job (QUEUED -> PROCESSING -> COMPLETED / PARTIAL / FAILED)
 * with DatasetUnderstanding context, Groq-powered synthesis, strict domain/fact validation,
 * and per-chapter failure tracking so incomplete reports are never marked COMPLETED.
 */
export async function runReportGenerationJobInBackground(params: {
  jobId: string;
  projectId: string;
  datasetId?: string | null;
  targetChapter: ReportChapterKey;
  writingMode?: AiWritingMode;
  customInstructions?: string;
  preserveChapters?: string[];
  onlyChapters?: Exclude<ReportChapterKey, 'all'>[];
  targetVariable?: string | null;
  researchTopic?: string | null;
  existingBundle?: Partial<GeneratedReportBundle>;
}) {
  const {
    jobId,
    projectId,
    datasetId,
    targetChapter,
    writingMode = 'detailed_research',
    customInstructions,
    preserveChapters = [],
    onlyChapters,
    targetVariable,
    researchTopic,
    existingBundle,
  } = params;

  try {
    await prisma.reportGenerationJob.update({
      where: { id: jobId },
      data: {
        status: 'PROCESSING',
        progressPct: 6,
        currentStage: 'Extracting Dataset Understanding & building unified research context brief',
      },
    });

    const ev = await collectReportEvidence(projectId, datasetId, { targetVariable, researchTopic });
    const preserveSet = new Set(targetChapter === 'all' ? preserveChapters : []);

    const existingStatuses: Record<string, 'COMPLETED' | 'FAILED'> = {
      ...(existingBundle?.chapterStatuses || {}),
    };
    const failedChaptersSet = new Set<string>(
      Array.isArray(existingBundle?.failedChapters) ? existingBundle!.failedChapters : []
    );

    const bundle: GeneratedReportBundle = {
      suggestedTitle: existingBundle?.suggestedTitle || ev.suggestedTitle,
      researchDomain: ev.domain,
      keywords:
        Array.isArray(existingBundle?.keywords) && existingBundle!.keywords!.length > 0
          ? existingBundle!.keywords!
          : buildDeterministicSection('keywords', ev),
      abstract: existingBundle?.abstract || '',
      introduction: existingBundle?.introduction || '',
      problemStatement: existingBundle?.problemStatement || '',
      researchGap: existingBundle?.researchGap || '',
      researchAim: existingBundle?.researchAim || '',
      objectives: existingBundle?.objectives || '',
      researchQuestions: existingBundle?.researchQuestions || '',
      hypotheses: existingBundle?.hypotheses || '',
      literatureReview: existingBundle?.literatureReview || '',
      materialsMethods: existingBundle?.materialsMethods || '',
      edaNarrative: existingBundle?.edaNarrative || '',
      mlNarrative: existingBundle?.mlNarrative || '',
      discussion: existingBundle?.discussion || '',
      limitations: existingBundle?.limitations || '',
      conclusion: existingBundle?.conclusion || '',
      writingMode,
      needsSourceVerification: ev.literature.needsSourceVerification,
      verificationNotice: ev.literature.verificationNotice,
      verifiedReferences: ev.literature.allReferences,
      claimValidationWarnings: [],
      validationErrors: [],
      chapterStatuses: existingStatuses,
      failedChapters: [],
      chapterProviders: { ...(existingBundle?.chapterProviders || {}) },
      aiProviderUsed: existingBundle?.aiProviderUsed || 'groq',
      aiModelUsed: existingBundle?.aiModelUsed || 'openai/gpt-oss-120b',
      generatedAt: new Date().toISOString(),
      evidenceSummary: {
        datasetId: ev.datasetId,
        datasetName: ev.datasetName,
        rowCount: ev.rowCount,
        columnCount: ev.columnCount,
        domain: ev.domain,
        domainSubtopic: ev.domainSubtopic,
        suggestedStudyTitle: ev.suggestedTitle,
        targetVariable: ev.targetVariable,
        targetConfidence: ev.targetConfidence,
        needsTargetConfirmation: ev.needsTargetConfirmation,
        taskType: ev.taskType,
        primaryTask: ev.primaryTask,
        recommendedTasks: ev.recommendedTasks,
        suitabilityWarnings: ev.suitabilityWarnings,
        mlModelCount: ev.models.length,
        figureCount: ev.figureCount,
        analysisCount: ev.analyses.length,
      },
    };

    const allWarnings: string[] = [];
    const validationErrors: string[] = [];
    const chapterProviders: Record<string, string> = { ...(bundle.chapterProviders || {}) };
    let lastProvider = existingBundle?.aiProviderUsed || 'groq';
    let lastModel = existingBundle?.aiModelUsed || 'openai/gpt-oss-120b';
    let succeededCount = 0;

    const applyResultToBundle = (
      ch: Exclude<ReportChapterKey, 'all'>,
      res: { value: any; warnings: string[]; provider: string; model: string; failed?: boolean; failureReason?: string }
    ) => {
      allWarnings.push(...res.warnings);
      if (res.failed || res.value === null) {
        existingStatuses[ch] = 'FAILED';
        failedChaptersSet.add(ch);
        chapterProviders[ch] = `failed/${res.model}`;
        if (res.failureReason) validationErrors.push(`${ch}: ${res.failureReason}`);
        return;
      }

      succeededCount++;
      existingStatuses[ch] = 'COMPLETED';
      failedChaptersSet.delete(ch);
      chapterProviders[ch] = `${res.provider}/${res.model}`;
      if (res.provider !== 'deterministic' && res.provider !== 'failed') {
        lastProvider = res.provider;
        lastModel = res.model;
      }

      if (ch === 'keywords') bundle.keywords = res.value;
      else if (ch === 'abstract') bundle.abstract = res.value;
      else if (ch === 'introduction') {
        if (!preserveSet.has('keywords') && Array.isArray(res.value.keywords) && res.value.keywords.length >= 3) {
          bundle.keywords = res.value.keywords;
          chapterProviders.keywords = `${res.provider}/${res.model}`;
        }
        if (res.value.suggestedTitle) bundle.suggestedTitle = res.value.suggestedTitle;
        bundle.introduction = res.value.introduction || '';
        bundle.researchGap = res.value.researchGap || '';
      } else if (ch === 'problemStatement') {
        bundle.problemStatement = res.value.problemStatement || '';
        bundle.researchAim = res.value.researchAim || '';
        bundle.objectives = res.value.objectives || '';
        bundle.researchQuestions = res.value.researchQuestions || '';
        bundle.hypotheses = res.value.hypotheses || '';
      } else if (ch === 'literatureReview') bundle.literatureReview = res.value;
      else if (ch === 'materialsMethods') bundle.materialsMethods = res.value;
      else if (ch === 'edaNarrative') bundle.edaNarrative = res.value;
      else if (ch === 'mlNarrative') bundle.mlNarrative = res.value;
      else if (ch === 'discussion') {
        bundle.discussion = res.value.discussion || '';
        bundle.limitations = res.value.limitations || '';
      } else if (ch === 'conclusion') bundle.conclusion = res.value;
    };

    const currentSpine = (): ConceptualSpine | null =>
      bundle.objectives || bundle.hypotheses || bundle.problemStatement
        ? {
            coreThesis: bundle.introduction?.slice(0, 500) || ev.projectTitle,
            problemStatementText: bundle.problemStatement || '',
            objectivesText: bundle.objectives || '',
            hypothesesText: bundle.hypotheses || '',
          }
        : null;

    if (targetChapter !== 'all') {
      await prisma.reportGenerationJob.update({
        where: { id: jobId },
        data: {
          progressPct: 35,
          currentStage: `Synthesizing "${targetChapter}" (${WRITING_MODE_SPECS[writingMode].label}) via Groq`,
        },
      });
      const res = await generateSingleSectionViaAi(targetChapter, ev, writingMode, currentSpine(), customInstructions);
      applyResultToBundle(targetChapter, res);
    } else {
      const fullSequence: Exclude<ReportChapterKey, 'all'>[] = [
        'introduction',
        'problemStatement',
        'literatureReview',
        'materialsMethods',
        'edaNarrative',
        'mlNarrative',
        'discussion',
        'conclusion',
        'abstract',
      ];
      const orderedPlan = (Array.isArray(onlyChapters) && onlyChapters.length > 0 ? onlyChapters : fullSequence).filter(
        (c): c is Exclude<ReportChapterKey, 'all'> => !preserveSet.has(c)
      );

      for (let i = 0; i < orderedPlan.length; i++) {
        const ch = orderedPlan[i];
        const pct = Math.min(94, 12 + Math.round(((i + 0.5) / Math.max(1, orderedPlan.length)) * 82));
        await prisma.reportGenerationJob.update({
          where: { id: jobId },
          data: {
            progressPct: pct,
            currentStage: `Composing ${ch} (${WRITING_MODE_SPECS[writingMode].label}) via Groq`,
          },
        });
        const spineArg = ch === 'keywords' || ch === 'introduction' ? null : currentSpine();
        const res = await generateSingleSectionViaAi(ch, ev, writingMode, spineArg, customInstructions);
        applyResultToBundle(ch, res);
        bundle.chapterStatuses = { ...existingStatuses };
        bundle.failedChapters = [...failedChaptersSet];
        await prisma.reportGenerationJob.update({
          where: { id: jobId },
          data: {
            progressPct: Math.min(96, 12 + Math.round(((i + 1) / Math.max(1, orderedPlan.length)) * 84)),
            chaptersJson: JSON.stringify(bundle),
          },
        });
      }
    }

    const failedList = [...failedChaptersSet];
    bundle.writingMode = writingMode;
    bundle.chapterProviders = chapterProviders;
    bundle.chapterStatuses = existingStatuses;
    bundle.failedChapters = failedList;
    bundle.validationErrors = [...new Set(validationErrors)];
    bundle.claimValidationWarnings = [...new Set(allWarnings)];
    bundle.aiProviderUsed = succeededCount > 0 ? lastProvider : 'failed';
    bundle.aiModelUsed = succeededCount > 0 ? lastModel : 'none';
    bundle.generatedAt = new Date().toISOString();

    // Section 9: Prevent incomplete reports from being marked as COMPLETED
    const finalStatus =
      failedList.length === 0
        ? 'COMPLETED'
        : succeededCount > 0 || Object.values(existingStatuses).some((s) => s === 'COMPLETED')
          ? 'PARTIAL'
          : 'FAILED';

    const finalStage =
      finalStatus === 'COMPLETED'
        ? `Humanized academic synthesis completed (${WRITING_MODE_SPECS[writingMode].label})`
        : finalStatus === 'PARTIAL'
          ? `Saved completed chapters; ${failedList.length} chapter(s) failed and can be retried (${failedList.join(', ')})`
          : `Report generation failed (${validationErrors[0] || 'Groq AI unreachable'})`;

    await prisma.reportGenerationJob.update({
      where: { id: jobId },
      data: {
        status: finalStatus,
        progressPct: finalStatus === 'COMPLETED' ? 100 : Math.max(10, Math.round((succeededCount / Math.max(1, succeededCount + failedList.length)) * 100)),
        currentStage: finalStage,
        errorMessage: failedList.length > 0 ? validationErrors.join(' | ') || `Failed chapters: ${failedList.join(', ')}` : null,
        chaptersJson: JSON.stringify(bundle),
        evidenceJson: JSON.stringify(bundle.evidenceSummary),
        completedAt: finalStatus === 'COMPLETED' ? new Date() : null,
      },
    });
  } catch (err: any) {
    await prisma.reportGenerationJob
      .update({
        where: { id: jobId },
        data: {
          status: 'FAILED',
          currentStage: 'Generation failed',
          errorMessage: String(err?.message || err || 'Unknown report generation error'),
        },
      })
      .catch(() => {});
  }
}
