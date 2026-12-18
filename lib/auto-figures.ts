import prisma from '@/lib/db';
import { readDatasetFile } from '@/lib/local-storage';
import { ColumnMetadata, inspectDataset } from '@/lib/data-processor';
import { profileDataset } from '@/lib/dataset-profiler';
import {
  buildFigureCaptionFromGeometry,
  buildMlEvaluationSnapshot,
  ColumnMappings,
  computeFigureGeometry,
  getCategoricalColumns,
  getNumericColumns,
  RENDERER_VERSION,
  ScientificFigureConfig,
} from '@/lib/figure-engine';
import { runCorrelation, runIndependentTTest } from '@/lib/stats-engine';
import { trainModel } from '@/lib/ml-engine';

export interface AutoFigureGenerationSummary {
  datasetId: string;
  datasetName: string;
  generatedCount: number;
  alreadySavedCount: number;
  skippedCount: number;
  failedCount: number;
  skippedReasons: { chartType: string; reason: string }[];
  failedReasons: { chartType: string; reason: string }[];
  validationStatus: 'valid' | 'warnings' | 'failed';
  mlModelUsed: { id: string; name: string; targetColumn: string; autoTrained: boolean } | null;
  figures: any[];
}

function cleanLabel(name: string): string {
  return name.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase());
}

const gForLock = globalThis as unknown as {
  __autoFiguresInFlight?: Map<string, Promise<AutoFigureGenerationSummary>>;
};
if (!gForLock.__autoFiguresInFlight) {
  gForLock.__autoFiguresInFlight = new Map();
}

function figureDedupeKey(chartType: string, mappingsJsonOrObj: any): string {
  try {
    const m = typeof mappingsJsonOrObj === 'string' ? JSON.parse(mappingsJsonOrObj || '{}') : mappingsJsonOrObj || {};
    const yc = Array.isArray(m.yColumns) ? [...m.yColumns].sort().join(',') : '';
    return `${chartType}::${m.x || ''}::${m.y || ''}::${m.hue || ''}::${yc}`;
  } catch {
    return `${chartType}::`;
  }
}

/**
 * Inspects dataset, analyses, and dataset-scoped ML models, determines every scientifically valid
 * figure across the 15-chart catalogue, validates each geometry, and registers them in SQLite.
 */
export async function generateAllApplicableFigures(params: {
  projectId: string;
  datasetId?: string;
  journalPreset?: string;
  colorPalette?: string;
}): Promise<AutoFigureGenerationSummary> {
  const lockKey = `${params.projectId}:${params.datasetId || 'default'}`;
  const activePromise = gForLock.__autoFiguresInFlight!.get(lockKey);
  if (activePromise) {
    return activePromise;
  }

  const execPromise = generateAllApplicableFiguresImpl(params).finally(() => {
    gForLock.__autoFiguresInFlight!.delete(lockKey);
  });
  gForLock.__autoFiguresInFlight!.set(lockKey, execPromise);
  return execPromise;
}

async function generateAllApplicableFiguresImpl(params: {
  projectId: string;
  datasetId?: string;
  journalPreset?: string;
  colorPalette?: string;
}): Promise<AutoFigureGenerationSummary> {
  const { projectId, datasetId, journalPreset = 'nature', colorPalette = 'grayscale' } = params;

  const project = await prisma.project.findUnique({
    where: { id: projectId },
    include: {
      datasets: { orderBy: { createdAt: 'desc' } },
      mlModels: { orderBy: { createdAt: 'desc' } },
      figures: { orderBy: { createdAt: 'asc' } },
    },
  });

  if (!project) {
    throw new Error('Project not found');
  }

  const activeDs =
    (datasetId ? project.datasets.find((d) => d.id === datasetId) : null) || project.datasets[0];

  if (!activeDs) {
    throw new Error('No dataset available in this project for figure generation.');
  }

  const rows = readDatasetFile(activeDs.id, 10000, 300000);
  if (!rows || rows.length === 0) {
    throw new Error(`Dataset "${activeDs.name}" has zero readable observations.`);
  }

  let columnsMeta: ColumnMetadata[] = [];
  try {
    columnsMeta = JSON.parse(activeDs.columnsMetadata || '[]');
  } catch {}
  if (columnsMeta.length === 0) {
    columnsMeta = inspectDataset(rows).columns;
  }

  const profile = profileDataset(columnsMeta, rows, activeDs.rowCount || rows.length);
  const numericCols = getNumericColumns(rows, true);
  const catCols = getCategoricalColumns(rows);

  const primaryGroup =
    profile.targetCol && catCols.includes(profile.targetCol)
      ? profile.targetCol
      : profile.groupingCols[0] || catCols[0];
  const secondaryGroup = catCols.find((c) => c !== primaryGroup);

  const topNum =
    numericCols.find((c) => /radius|crp|efficiency|temp|tumor/i.test(c)) || numericCols[0];
  const secondNum =
    numericCols.find((c) => c !== topNum && /area|perimeter|texture|post|voc|rain|gene/i.test(c)) ||
    numericCols.find((c) => c !== topNum);
  const thirdNum =
    numericCols.find((c) => c !== topNum && c !== secondNum && /concav|compact|texture|bmi|hum/i.test(c)) ||
    numericCols.find((c) => c !== topNum && c !== secondNum) ||
    secondNum;

  // Match comparable metric pair for single-grouping datasets (e.g. mean radius & worst radius)
  const comparablePair: [string, string] | null = (() => {
    const meanRadius = numericCols.find((c) => /^mean radius$/i.test(c) || c.toLowerCase().includes('mean_radius'));
    const worstRadius = numericCols.find((c) => /^worst radius$/i.test(c) || c.toLowerCase().includes('worst_radius'));
    if (meanRadius && worstRadius) return [meanRadius, worstRadius];
    const baseCol = numericCols.find((c) => /base|pre/i.test(c));
    const postCol = numericCols.find((c) => /post|follow/i.test(c));
    if (baseCol && postCol) return [baseCol, postCol];
    return topNum && secondNum ? [topNum, secondNum] : null;
  })();

  // Locate saved ML model strictly belonging to THIS datasetId
  let datasetMlModel = project.mlModels.find(
    (m) => m.datasetId === activeDs.id && m.taskType === 'classification'
  );
  let autoTrainedMl = false;

  // Check if AutoML Studio already trained a classification artifact on this dataset before auto-training
  if (!datasetMlModel) {
    const existingAutoArt = await prisma.autoMlModelArtifact.findFirst({
      where: { projectId, datasetId: activeDs.id, taskType: 'classification' },
      orderBy: [{ isRecommended: 'desc' }, { validationScore: 'desc' }],
    });
    if (existingAutoArt) {
      let artMetrics: Record<string, any> = {};
      let artPre: Record<string, any> = {};
      let artFi: any[] = [];
      let artHp: Record<string, any> = {};
      try { artMetrics = JSON.parse(existingAutoArt.metricsJson || '{}'); } catch {}
      try { artPre = JSON.parse(existingAutoArt.preprocessingJson || '{}'); } catch {}
      try { artFi = JSON.parse(existingAutoArt.featureImportanceJson || '[]'); } catch {}
      try { artHp = JSON.parse(existingAutoArt.hyperparametersJson || '{}'); } catch {}
      datasetMlModel = await prisma.mlModel.create({
        data: {
          projectId,
          datasetId: activeDs.id,
          name: existingAutoArt.name,
          taskType: existingAutoArt.taskType,
          algorithm: existingAutoArt.algorithm,
          features: JSON.stringify(artPre.inputColumns || []),
          targetColumn: artMetrics.targetColumn || primaryGroup || null,
          hyperparameters: JSON.stringify(artHp),
          metrics: JSON.stringify(artMetrics),
          featureImportance: JSON.stringify(artFi),
          modelArtifact: JSON.stringify(artPre.serializedArtifact || { autoMlArtifactId: existingAutoArt.id }),
        },
      });
    }
  }

  // Automatically train a leakage-free classification model on THIS dataset if none saved yet
  if (!datasetMlModel && primaryGroup && numericCols.length >= 2 && rows.length >= 12) {
    const grpVals = new Set(rows.map((r) => String(r[primaryGroup] ?? '')).filter(Boolean));
    if (grpVals.size === 2) {
      const featureList = numericCols.filter((c) => c !== primaryGroup).slice(0, 10);
      const trained = trainModel(rows, 'classification', 'logistic_regression', featureList, primaryGroup, {
        seed: 42,
        testRatio: 0.25,
      });
      const compactMetrics = {
        ...trained.metrics,
        testPredictions: Array.isArray(trained.metrics?.testPredictions)
          ? trained.metrics.testPredictions.slice(0, 60)
          : undefined,
      };

      datasetMlModel = await prisma.mlModel.create({
        data: {
          projectId,
          datasetId: activeDs.id,
          name: `${cleanLabel(primaryGroup)} Classifier (Logistic Regression)`,
          taskType: 'classification',
          algorithm: 'logistic_regression',
          features: JSON.stringify(featureList),
          targetColumn: primaryGroup,
          hyperparameters: JSON.stringify({ seed: 42, testRatio: 0.25 }),
          metrics: JSON.stringify(compactMetrics),
          featureImportance: JSON.stringify(trained.featureImportance),
          modelArtifact: JSON.stringify(trained.artifact),
        },
      });
      autoTrainedMl = true;
    }
  }

  const mlSnap = datasetMlModel ? buildMlEvaluationSnapshot(datasetMlModel) : null;

  // Find best correlated scatter pair (non-identical columns, avoiding trivial exact duplicates r=1)
  let scatterX = topNum;
  let scatterY = secondNum;
  if (numericCols.length >= 2) {
    let bestScore = -1;
    const scanCols = numericCols.slice(0, 8);
    for (let i = 0; i < scanCols.length; i++) {
      for (let j = i + 1; j < scanCols.length; j++) {
        const a = scanCols[i];
        const b = scanCols[j];
        const xa = rows.map((r) => Number(r[a]));
        const yb = rows.map((r) => Number(r[b]));
        try {
          const cRes = runCorrelation(xa, yb, 'pearson');
          const rAbs = Math.abs(cRes.coefficient);
          if (rAbs < 0.999 && rAbs > bestScore) {
            bestScore = rAbs;
            scatterX = a;
            scatterY = b;
          }
        } catch {}
      }
    }
  }

  // Real t-test p-value for box plot annotation if binary group
  let boxPText = '';
  let boxShowBracket = false;
  if (primaryGroup && topNum) {
    const groups: Record<string, number[]> = {};
    rows.forEach((r) => {
      const g = String(r[primaryGroup] ?? '');
      const v = Number(r[topNum]);
      if (g && !isNaN(v)) {
        if (!groups[g]) groups[g] = [];
        groups[g].push(v);
      }
    });
    const keys = Object.keys(groups);
    if (keys.length === 2 && groups[keys[0]].length >= 2 && groups[keys[1]].length >= 2) {
      const tr = runIndependentTTest(groups[keys[0]], groups[keys[1]], false, 0.05);
      boxShowBracket = true;
      boxPText = tr.pValue < 0.001 ? '*** p < 0.001' : `p = ${tr.pValue.toFixed(4)}`;
    }
  }

  interface CandidateSpec {
    chartType: string;
    title: string;
    mappings: ColumnMappings;
    config: ScientificFigureConfig;
    mlModelId?: string;
    skipReason?: string;
  }

  const candidates: CandidateSpec[] = [];

  // 1. Box Plot
  if (primaryGroup && topNum) {
    candidates.push({
      chartType: 'box_jitter',
      title: `Cohort Distribution of ${cleanLabel(topNum)} by ${cleanLabel(primaryGroup)}`,
      mappings: { x: primaryGroup, y: topNum },
      config: {
        xLabel: cleanLabel(primaryGroup),
        yLabel: cleanLabel(topNum),
        showBracket: boxShowBracket,
        pText: boxPText,
      },
    });
  } else {
    candidates.push({
      chartType: 'box_jitter',
      title: 'Box Plot',
      mappings: {},
      config: {},
      skipReason: 'Requires at least 1 categorical grouping variable and 1 numerical column.',
    });
  }

  // 2. Grouped Bar Chart with Error Bars (SEM)
  if (primaryGroup && secondaryGroup && topNum) {
    candidates.push({
      chartType: 'grouped_bar_error',
      title: `Grouped Mean ± SEM: ${cleanLabel(topNum)} by ${cleanLabel(primaryGroup)} & ${cleanLabel(secondaryGroup)}`,
      mappings: { x: primaryGroup, y: topNum, hue: secondaryGroup },
      config: {
        xLabel: cleanLabel(primaryGroup),
        yLabel: cleanLabel(topNum),
      },
    });
  } else if (primaryGroup && comparablePair) {
    candidates.push({
      chartType: 'grouped_bar_error',
      title: `Grouped Morphometric Profile (${cleanLabel(comparablePair[0])} vs ${cleanLabel(comparablePair[1])}) by ${cleanLabel(primaryGroup)}`,
      mappings: { x: primaryGroup, yColumns: comparablePair },
      config: {
        xLabel: cleanLabel(primaryGroup),
        yLabel: `${cleanLabel(comparablePair[0])} / ${cleanLabel(comparablePair[1])}`,
      },
    });
  } else {
    candidates.push({
      chartType: 'grouped_bar_error',
      title: 'Grouped Bar Chart (SEM)',
      mappings: {},
      config: {},
      skipReason: 'Requires a grouping factor paired with either a second subgroup factor or >= 2 numerical metrics.',
    });
  }

  // 3. Bar Chart with Error Bars (SEM)
  if (primaryGroup && (secondNum || topNum)) {
    const barMetric = secondNum && secondNum !== topNum ? secondNum : topNum!;
    candidates.push({
      chartType: 'bar',
      title: `Cohort Mean ± SEM of ${cleanLabel(barMetric)} across ${cleanLabel(primaryGroup)}`,
      mappings: { x: primaryGroup, y: barMetric },
      config: {
        xLabel: cleanLabel(primaryGroup),
        yLabel: cleanLabel(barMetric),
      },
    });
  } else {
    candidates.push({
      chartType: 'bar',
      title: 'Bar Chart (SEM)',
      mappings: {},
      config: {},
      skipReason: 'Requires at least 1 categorical grouping column and 1 continuous metric.',
    });
  }

  // 4. Violin Plot
  if (primaryGroup && (thirdNum || topNum)) {
    const vMetric = thirdNum || topNum!;
    candidates.push({
      chartType: 'violin',
      title: `Kernel Density Envelope (Violin) of ${cleanLabel(vMetric)} by ${cleanLabel(primaryGroup)}`,
      mappings: { x: primaryGroup, y: vMetric },
      config: {
        xLabel: cleanLabel(primaryGroup),
        yLabel: cleanLabel(vMetric),
        showPoints: true,
      },
    });
  } else {
    candidates.push({
      chartType: 'violin',
      title: 'Violin Plot',
      mappings: {},
      config: {},
      skipReason: 'Requires a categorical factor and continuous numerical metric with >= 3 samples per group.',
    });
  }

  // 5. Histogram + Smooth KDE Curve
  if (topNum) {
    candidates.push({
      chartType: 'histogram_kde',
      title: `Empirical Distribution & Gaussian KDE: ${cleanLabel(topNum)}`,
      mappings: { x: topNum },
      config: { xLabel: cleanLabel(topNum), yLabel: 'Observation Count' },
    });
  }

  // 6. Scatter Plot + OLS Linear Fit
  if (scatterX && scatterY && scatterX !== scatterY) {
    candidates.push({
      chartType: 'scatter_regression',
      title: `OLS Linear Regression: ${cleanLabel(scatterY)} vs ${cleanLabel(scatterX)}`,
      mappings: { x: scatterX, y: scatterY, hue: primaryGroup },
      config: { xLabel: cleanLabel(scatterX), yLabel: cleanLabel(scatterY) },
    });
  } else {
    candidates.push({
      chartType: 'scatter_regression',
      title: 'Scatter Plot + OLS',
      mappings: {},
      config: {},
      skipReason: 'Requires at least 2 distinct numerical variables.',
    });
  }

  // 7. Line Trajectory (only if temporal/sequential/dose axis exists!)
  if ((profile.timeCol || profile.doseCol) && topNum && (profile.timeCol || profile.doseCol) !== topNum) {
    const seqCol = (profile.timeCol || profile.doseCol)!;
    if (numericCols.includes(seqCol)) {
      candidates.push({
        chartType: 'line_graph',
        title: `Sequential Trajectory: ${cleanLabel(topNum)} over ${cleanLabel(seqCol)}`,
        mappings: { x: seqCol, y: topNum, hue: primaryGroup },
        config: { xLabel: cleanLabel(seqCol), yLabel: cleanLabel(topNum) },
      });
    } else {
      candidates.push({
        chartType: 'line_graph',
        title: 'Line Trajectory Plot',
        mappings: {},
        config: {},
        skipReason: 'No numeric sequential, time, or dosage progression axis detected in dataset.',
      });
    }
  } else {
    candidates.push({
      chartType: 'line_graph',
      title: 'Line Trajectory Plot',
      mappings: {},
      config: {},
      skipReason: 'Cross-sectional dataset has no sequential time, epoch, or dosage column.',
    });
  }

  // 8. ROC Curve (from dataset-linked ML Model)
  if (mlSnap?.rocCurve && mlSnap.rocCurve.length >= 2) {
    candidates.push({
      chartType: 'roc_curve',
      title: `ROC Discrimination Curve: ${datasetMlModel!.name} (AUC = ${(mlSnap.rocAuc || 0).toFixed(3)})`,
      mappings: { x: mlSnap.targetColumn, y: mlSnap.targetColumn },
      config: {
        xLabel: 'False Positive Rate (1 - Specificity)',
        yLabel: 'True Positive Rate (Sensitivity)',
        mlEvaluation: mlSnap,
      },
      mlModelId: datasetMlModel!.id,
    });
  } else {
    candidates.push({
      chartType: 'roc_curve',
      title: 'ROC Curve',
      mappings: {},
      config: {},
      skipReason: 'Requires a binary classification dataset with trained/evaluated prediction probabilities.',
    });
  }

  // 9. Confusion Matrix Heatmap (from dataset-linked ML Model)
  if (mlSnap?.confusionMatrix?.matrix) {
    candidates.push({
      chartType: 'confusion_matrix',
      title: `Holdout Confusion Matrix: ${datasetMlModel!.name} (N=${mlSnap.confusionMatrix.total ?? mlSnap.testSize})`,
      mappings: { x: mlSnap.targetColumn, y: mlSnap.targetColumn },
      config: {
        xLabel: `Predicted Class (${mlSnap.targetColumn || 'Label'})`,
        yLabel: `Actual Class (${mlSnap.targetColumn || 'Label'})`,
        mlEvaluation: mlSnap,
      },
      mlModelId: datasetMlModel!.id,
    });
  } else {
    candidates.push({
      chartType: 'confusion_matrix',
      title: 'Confusion Matrix Heatmap',
      mappings: {},
      config: {},
      skipReason: 'Requires actual vs predicted holdout labels from a classification ML model on this dataset.',
    });
  }

  // 10. PCA 2D Projection
  if (numericCols.length >= 3) {
    candidates.push({
      chartType: 'pca_plot',
      title: `Standardized PCA 2D Projection (${Math.min(30, numericCols.length)} Features${primaryGroup ? ` by ${cleanLabel(primaryGroup)}` : ''})`,
      mappings: { hue: primaryGroup, yColumns: numericCols.slice(0, 30) },
      config: { xLabel: 'PC1', yLabel: 'PC2' },
    });
  } else {
    candidates.push({
      chartType: 'pca_plot',
      title: 'PCA 2D Projection',
      mappings: {},
      config: {},
      skipReason: 'PCA requires >= 3 numeric predictor variables.',
    });
  }

  // 11. Correlation Matrix Heatmap
  if (numericCols.length >= 2) {
    const corrCols = numericCols.slice(0, 8);
    candidates.push({
      chartType: 'heatmap_corr',
      title: `Pairwise Pearson Correlation Matrix (Top ${corrCols.length} Predictors)`,
      mappings: { yColumns: corrCols },
      config: { xLabel: 'Numeric Variables', yLabel: 'Numeric Variables' },
    });
  }

  // 12. 2D Numerical Matrix Heatmap
  if (numericCols.length >= 2) {
    const matCols = numericCols.slice(0, 8);
    candidates.push({
      chartType: 'heatmap',
      title: `2D Standardized Feature Matrix Heatmap (Z-Score Profile)`,
      mappings: { hue: primaryGroup, yColumns: matCols },
      config: { xLabel: 'Features (Standardized Z-Score)', yLabel: 'Stratified Samples' },
    });
  }

  // 13. Volcano Plot (only if Fold Change & valid p-value [0..1] exist)
  if (profile.volcanoFcCol && profile.volcanoPValCol) {
    candidates.push({
      chartType: 'volcano',
      title: `Differential Expression Volcano Plot (${cleanLabel(profile.volcanoFcCol)} vs -log10 p)`,
      mappings: { x: profile.volcanoFcCol, y: profile.volcanoPValCol },
      config: { xLabel: 'Log2 Fold Change', yLabel: '-log10(p-value)' },
    });
  } else {
    candidates.push({
      chartType: 'volcano',
      title: 'Volcano Plot',
      mappings: {},
      config: {},
      skipReason: 'Requires differential Log2 Fold Change and p-value [0, 1] columns (absent in dataset).',
    });
  }

  // 14. Kaplan–Meier Survival Curve (only if survival time + censoring status exist)
  if (profile.survivalTimeCol && profile.survivalEventCol) {
    candidates.push({
      chartType: 'kaplan_meier',
      title: `Kaplan–Meier Survival Curve (${cleanLabel(profile.survivalTimeCol)})`,
      mappings: { x: profile.survivalTimeCol, y: profile.survivalEventCol, hue: primaryGroup },
      config: { xLabel: cleanLabel(profile.survivalTimeCol), yLabel: 'Survival Probability S(t)' },
    });
  } else {
    candidates.push({
      chartType: 'kaplan_meier',
      title: 'Kaplan–Meier Survival Curve',
      mappings: {},
      config: {},
      skipReason: 'Requires time-to-event and binary censoring/event indicator columns (absent in dataset).',
    });
  }

  // 15. Meta-Analysis Forest Plot (requires >= 3 cohorts/studies)
  if (primaryGroup && topNum) {
    const distinctCount = new Set(rows.map((r) => String(r[primaryGroup] ?? '')).filter(Boolean)).size;
    if (distinctCount >= 3) {
      candidates.push({
        chartType: 'forest_plot',
        title: `Subgroup Effect Forest Plot: ${cleanLabel(topNum)} across ${cleanLabel(primaryGroup)} (95% CI)`,
        mappings: { x: primaryGroup, y: topNum },
        config: { xLabel: `${cleanLabel(topNum)} (95% CI)`, yLabel: cleanLabel(primaryGroup) },
      });
    } else {
      candidates.push({
        chartType: 'forest_plot',
        title: 'Meta-Analysis Forest Plot',
        mappings: {},
        config: {},
        skipReason: `Requires study-level effect intervals or >= 3 study cohorts (${distinctCount} found in "${primaryGroup}").`,
      });
    }
  } else {
    candidates.push({
      chartType: 'forest_plot',
      title: 'Meta-Analysis Forest Plot',
      mappings: {},
      config: {},
      skipReason: 'Requires >= 3 study cohorts and continuous effect sizes.',
    });
  }

  // Evaluate candidates, deduplicate existing & candidate figures on THIS dataset, persist valid new ones
  const rawExistingForDs = project.figures.filter((f) => f.datasetId === activeDs.id);
  const seenExistingKeys = new Set<string>();
  const existingForDs: any[] = [];
  const dupFigureIdsToPrune: string[] = [];

  for (const ef of rawExistingForDs) {
    const sig = figureDedupeKey(ef.chartType, ef.columnMappings);
    if (seenExistingKeys.has(sig)) {
      dupFigureIdsToPrune.push(ef.id);
    } else {
      seenExistingKeys.add(sig);
      existingForDs.push(ef);
    }
  }

  if (dupFigureIdsToPrune.length > 0) {
    await prisma.scientificFigure.deleteMany({
      where: { id: { in: dupFigureIdsToPrune } },
    });
  }

  let generatedCount = 0;
  let alreadySavedCount = 0;
  let skippedCount = 0;
  let failedCount = 0;
  const skippedReasons: { chartType: string; reason: string }[] = [];
  const failedReasons: { chartType: string; reason: string }[] = [];
  const resultFigures: any[] = [...existingForDs];

  for (const cand of candidates) {
    if (cand.skipReason) {
      skippedCount++;
      skippedReasons.push({ chartType: cand.chartType, reason: cand.skipReason });
      continue;
    }

    const candSig = figureDedupeKey(cand.chartType, cand.mappings);
    const existingMatchIdx = resultFigures.findIndex((ef) => {
      if (ef.chartType !== cand.chartType) return false;
      return figureDedupeKey(ef.chartType, ef.columnMappings) === candSig;
    });

    if (existingMatchIdx !== -1) {
      const existingFig = resultFigures[existingMatchIdx];
      if (existingFig.colorPalette !== colorPalette || existingFig.journalPreset !== journalPreset) {
        const synced = await prisma.scientificFigure.update({
          where: { id: existingFig.id },
          data: { colorPalette, journalPreset },
        });
        resultFigures[existingMatchIdx] = synced;
      }
      alreadySavedCount++;
      continue;
    }

    const geom = computeFigureGeometry({
      chartType: cand.chartType,
      data: rows,
      columnMappings: cand.mappings,
      journalPreset,
      colorPalette,
      config: { ...cand.config, title: cand.title, width: 620, height: 420 },
    });

    if (!geom.valid) {
      failedCount++;
      failedReasons.push({ chartType: cand.chartType, reason: geom.error || 'Geometry validation failed' });
      continue;
    }

    const caption = buildFigureCaptionFromGeometry(cand.title, geom);

    const saved = await prisma.scientificFigure.create({
      data: {
        projectId,
        datasetId: activeDs.id,
        mlModelId: cand.mlModelId || null,
        title: cand.title,
        caption,
        chartType: cand.chartType,
        journalPreset,
        colorPalette,
        columnMappings: JSON.stringify(cand.mappings),
        figureConfig: JSON.stringify({ ...cand.config, title: cand.title }),
        statisticsJson: JSON.stringify(geom.statistics),
        validationJson: JSON.stringify({ valid: true, warnings: geom.warnings }),
        rendererVersion: RENDERER_VERSION,
      },
    });

    resultFigures.push(saved);
    generatedCount++;
  }

  await prisma.auditLog.create({
    data: {
      projectId,
      action: 'FIGURES_AUTO_GENERATED',
      entityType: 'ScientificFigure',
      entityId: activeDs.id,
      details: JSON.stringify({
        datasetName: activeDs.name,
        generatedCount,
        alreadySavedCount,
        skippedCount,
        failedCount,
      }),
    },
  });

  return {
    datasetId: activeDs.id,
    datasetName: activeDs.name,
    generatedCount,
    alreadySavedCount,
    skippedCount,
    failedCount,
    skippedReasons,
    failedReasons,
    validationStatus: failedCount > 0 ? 'warnings' : 'valid',
    mlModelUsed: datasetMlModel
      ? {
          id: datasetMlModel.id,
          name: datasetMlModel.name,
          targetColumn: datasetMlModel.targetColumn || primaryGroup || 'target',
          autoTrained: autoTrainedMl,
        }
      : null,
    figures: resultFigures,
  };
}
