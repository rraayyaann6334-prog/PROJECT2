import prisma from '@/lib/db';
import { readDatasetFile } from '@/lib/local-storage';
import { inspectDataset } from '@/lib/data-processor';
import {
  calculateDescriptive,
  runIndependentTTest,
  runOneWayANOVA,
  runMannWhitneyUTest,
  runChiSquareTest,
  runCorrelation,
  runLinearRegression,
} from '@/lib/stats-engine';
import { trainModel, runModelComparison, MLAlgorithm, MLTaskType } from '@/lib/ml-engine';

export interface DatasetToolExecution {
  tool: string;
  datasetId?: string;
  datasetName?: string;
  summary: string;
  data: Record<string, any>;
}

export async function inspectActiveDatasetTool(
  projectId: string,
  datasetId?: string
): Promise<DatasetToolExecution> {
  const dataset = datasetId
    ? await prisma.dataset.findUnique({ where: { id: datasetId } })
    : await prisma.dataset.findFirst({
        where: { projectId },
        orderBy: { createdAt: 'desc' },
      });

  if (!dataset) {
    return {
      tool: 'inspect_active_dataset',
      summary: 'No dataset uploaded in the active project yet.',
      data: { available: false },
    };
  }

  const rows = readDatasetFile(dataset.id, 5000, 300000);
  let columnsMeta: any[] = [];
  let qualityReport: any = {};
  try {
    columnsMeta = JSON.parse(dataset.columnsMetadata || '[]');
  } catch {}
  try {
    qualityReport = JSON.parse(dataset.dataQualityReport || '{}');
  } catch {}

  if (rows.length > 0 && columnsMeta.length === 0) {
    const inspected = inspectDataset(rows);
    columnsMeta = inspected.columns;
    qualityReport = inspected.qualityReport;
  }

  // Exact missing breakdown per column
  const missingByColumn = columnsMeta
    .filter((c) => (c.missingCount ?? 0) > 0)
    .map((c) => ({
      column: c.name,
      missingCount: c.missingCount,
      missingPercentage: c.missingPercentage,
    }));

  // Exact categorical / binary class distributions (e.g. Benign vs Malignant counts)
  const categoricalDistributions = columnsMeta
    .filter((c) => c.type === 'categorical' || c.type === 'binary')
    .slice(0, 6)
    .map((c) => ({
      column: c.name,
      uniqueCount: c.uniqueCount,
      categories: c.topCategories || [],
    }));

  const numericalProfiles = columnsMeta
    .filter((c) => c.type === 'numerical')
    .slice(0, 20)
    .map((c) => ({
      name: c.name,
      min: c.min,
      max: c.max,
      mean: c.mean,
      median: c.median,
      std: c.std,
      iqr: c.iqr,
      skewness: c.skewness,
      outlierCount: c.outlierCount,
    }));

  return {
    tool: 'inspect_active_dataset',
    datasetId: dataset.id,
    datasetName: dataset.name,
    summary: `Dataset "${dataset.name}" (${dataset.rowCount} rows × ${dataset.columnCount} columns, quality score ${qualityReport.qualityScore ?? 'N/A'}/100, overall missing rate ${qualityReport.missingValueRate ?? 0}%, duplicates ${qualityReport.duplicateRowsCount ?? 0}).`,
    data: {
      available: true,
      datasetId: dataset.id,
      datasetName: dataset.name,
      filename: dataset.originalFilename,
      rowCount: dataset.rowCount,
      columnCount: dataset.columnCount,
      rowsAnalyzed: rows.length,
      qualityReport,
      missingByColumn,
      categoricalDistributions,
      numericalProfiles,
      allColumnNames: columnsMeta.map((c) => ({ name: c.name, type: c.type })),
    },
  };
}

export async function runDatasetCorrelationTool(
  projectId: string,
  datasetId?: string,
  colA?: string,
  colB?: string,
  method: 'pearson' | 'spearman' = 'pearson'
): Promise<DatasetToolExecution> {
  const dataset = datasetId
    ? await prisma.dataset.findUnique({ where: { id: datasetId } })
    : await prisma.dataset.findFirst({
        where: { projectId },
        orderBy: { createdAt: 'desc' },
      });

  if (!dataset) {
    return { tool: 'run_correlation', summary: 'No active dataset found.', data: { available: false } };
  }

  const rows = readDatasetFile(dataset.id, 5000, 300000);
  if (rows.length === 0) {
    return { tool: 'run_correlation', summary: 'Dataset file has zero readable rows.', data: { available: false } };
  }

  let columnsMeta: any[] = [];
  try {
    columnsMeta = JSON.parse(dataset.columnsMetadata || '[]');
  } catch {}
  const numericCols = columnsMeta.filter((c) => c.type === 'numerical').map((c) => c.name);

  if (colA && colB) {
    const x: number[] = [];
    const y: number[] = [];
    for (const r of rows) {
      const va = Number(r[colA]);
      const vb = Number(r[colB]);
      if (!isNaN(va) && !isNaN(vb) && r[colA] !== null && r[colB] !== null) {
        x.push(va);
        y.push(vb);
      }
    }
    const corr = runCorrelation(x, y, method);
    return {
      tool: 'run_correlation',
      datasetId: dataset.id,
      datasetName: dataset.name,
      summary: `${method.toUpperCase()} correlation between ${colA} and ${colB}: r = ${corr.coefficient}, p = ${corr.pValue}, n = ${x.length}`,
      data: { colA, colB, method, result: corr },
    };
  }

  // Compute top pairwise correlations across up to 8 numerical columns
  const topCols = numericCols.slice(0, 8);
  const pairs: { var1: string; var2: string; r: number; pValue: number; n: number }[] = [];
  for (let i = 0; i < topCols.length; i++) {
    for (let j = i + 1; j < topCols.length; j++) {
      const a = topCols[i];
      const b = topCols[j];
      const x: number[] = [];
      const y: number[] = [];
      for (const r of rows) {
        const va = Number(r[a]);
        const vb = Number(r[b]);
        if (!isNaN(va) && !isNaN(vb) && r[a] !== null && r[b] !== null) {
          x.push(va);
          y.push(vb);
        }
      }
      if (x.length >= 4) {
        try {
          const res = runCorrelation(x, y, method);
          pairs.push({ var1: a, var2: b, r: res.coefficient, pValue: res.pValue, n: x.length });
        } catch {}
      }
    }
  }
  pairs.sort((a, b) => Math.abs(b.r) - Math.abs(a.r));

  return {
    tool: 'run_correlation',
    datasetId: dataset.id,
    datasetName: dataset.name,
    summary: `Computed ${pairs.length} ${method} correlation pairs across ${topCols.length} numerical features.`,
    data: { method, columnsEvaluated: topCols, topPairs: pairs.slice(0, 12) },
  };
}

export async function runDatasetStatisticalTestTool(params: {
  projectId: string;
  datasetId?: string;
  testType: 'descriptive' | 'ttest_ind' | 'anova_oneway' | 'mann_whitney' | 'chi_square' | 'linear_regression';
  column: string;
  groupOrSecondColumn?: string;
}): Promise<DatasetToolExecution> {
  const { projectId, datasetId, testType, column, groupOrSecondColumn } = params;
  const dataset = datasetId
    ? await prisma.dataset.findUnique({ where: { id: datasetId } })
    : await prisma.dataset.findFirst({ where: { projectId }, orderBy: { createdAt: 'desc' } });

  if (!dataset) {
    return { tool: 'run_statistical_test', summary: 'No dataset found.', data: { available: false } };
  }

  const rows = readDatasetFile(dataset.id, 5000, 300000);
  if (rows.length === 0) {
    return { tool: 'run_statistical_test', summary: 'Dataset has zero rows.', data: { available: false } };
  }

  let result: any = null;
  if (testType === 'descriptive') {
    const vals = rows.map((r) => Number(r[column])).filter((v) => !isNaN(v));
    result = calculateDescriptive(vals);
  } else if (testType === 'ttest_ind' || testType === 'mann_whitney') {
    if (!groupOrSecondColumn) {
      throw new Error('groupOrSecondColumn is required for two-group tests.');
    }
    const groups: Record<string, number[]> = {};
    for (const r of rows) {
      const g = r[groupOrSecondColumn];
      const v = Number(r[column]);
      if (g !== null && g !== undefined && !isNaN(v)) {
        const key = String(g);
        if (!groups[key]) groups[key] = [];
        groups[key].push(v);
      }
    }
    const keys = Object.keys(groups);
    if (keys.length < 2) {
      throw new Error(`Expected >= 2 groups in ${groupOrSecondColumn}, found ${keys.length}`);
    }
    result =
      testType === 'ttest_ind'
        ? runIndependentTTest(groups[keys[0]], groups[keys[1]], false, 0.05)
        : runMannWhitneyUTest(groups[keys[0]], groups[keys[1]]);
    result.groupNames = [keys[0], keys[1]];
  } else if (testType === 'anova_oneway') {
    if (!groupOrSecondColumn) throw new Error('groupOrSecondColumn is required for ANOVA.');
    const groups: Record<string, number[]> = {};
    for (const r of rows) {
      const g = r[groupOrSecondColumn];
      const v = Number(r[column]);
      if (g !== null && g !== undefined && !isNaN(v)) {
        const key = String(g);
        if (!groups[key]) groups[key] = [];
        groups[key].push(v);
      }
    }
    result = runOneWayANOVA(groups, 0.05);
  } else if (testType === 'chi_square') {
    if (!groupOrSecondColumn) throw new Error('Second categorical column required for Chi-square.');
    const colAValues: string[] = [];
    const colBValues: string[] = [];
    for (const r of rows) {
      const a = r[column] !== null && r[column] !== undefined ? String(r[column]).trim() : '';
      const b = r[groupOrSecondColumn] !== null && r[groupOrSecondColumn] !== undefined ? String(r[groupOrSecondColumn]).trim() : '';
      if (a && b) {
        colAValues.push(a);
        colBValues.push(b);
      }
    }
    result = runChiSquareTest(colAValues, colBValues, 0.05);
  } else if (testType === 'linear_regression') {
    if (!groupOrSecondColumn) throw new Error('Predictor column required for linear regression.');
    const x: number[] = [];
    const y: number[] = [];
    for (const r of rows) {
      const vx = Number(r[column]);
      const vy = Number(r[groupOrSecondColumn]);
      if (!isNaN(vx) && !isNaN(vy)) {
        x.push(vx);
        y.push(vy);
      }
    }
    result = runLinearRegression(x, y);
  }

  return {
    tool: 'run_statistical_test',
    datasetId: dataset.id,
    datasetName: dataset.name,
    summary: result?.apaString || `Executed ${testType} on ${column}.`,
    data: { testType, column, groupOrSecondColumn, result },
  };
}

export async function evaluateOrTrainMlTool(params: {
  projectId: string;
  datasetId?: string;
  action: 'inspect_saved' | 'train_model' | 'benchmark_models';
  algorithm?: MLAlgorithm;
  targetColumn?: string;
  features?: string[];
}): Promise<DatasetToolExecution> {
  const { projectId, datasetId, action, algorithm = 'logistic_regression', targetColumn, features } = params;

  const savedModels = await prisma.mlModel.findMany({
    where: {
      projectId,
      ...(datasetId ? { datasetId } : {}),
    },
    orderBy: { createdAt: 'desc' },
  });

  if (action === 'inspect_saved' && savedModels.length > 0) {
    const parsedModels = savedModels.map((m) => {
      let metrics: any = {};
      let fi: any = [];
      try {
        metrics = JSON.parse(m.metrics || '{}');
      } catch {}
      try {
        fi = JSON.parse(m.featureImportance || '[]');
      } catch {}
      return {
        id: m.id,
        name: m.name,
        algorithm: m.algorithm,
        taskType: m.taskType,
        targetColumn: m.targetColumn,
        features: JSON.parse(m.features || '[]'),
        metrics,
        confusionMatrix: metrics.confusionMatrix,
        rocAuc: metrics.rocAuc ?? metrics.auc,
        topFeatures: fi.slice(0, 8),
      };
    });

    return {
      tool: 'evaluate_ml_models',
      summary: `Found ${parsedModels.length} trained ML model(s) in project database.`,
      data: { savedModels: parsedModels },
    };
  }

  // Otherwise run live training/comparison on actual dataset rows
  const dataset = datasetId
    ? await prisma.dataset.findUnique({ where: { id: datasetId } })
    : await prisma.dataset.findFirst({ where: { projectId }, orderBy: { createdAt: 'desc' } });

  if (!dataset) {
    return {
      tool: 'evaluate_ml_models',
      summary: 'No saved ML models and no active dataset available for training.',
      data: { savedModels: [], trained: null },
    };
  }

  const rows = readDatasetFile(dataset.id, 5000, 300000);
  let cols: any[] = [];
  try {
    cols = JSON.parse(dataset.columnsMetadata || '[]');
  } catch {}
  if (cols.length === 0 && rows.length > 0) {
    cols = inspectDataset(rows).columns;
  }

  const target =
    targetColumn ||
    cols.find((c) => ['diagnosis', 'target', 'class', 'responder', 'outcome', 'label'].includes(c.name.toLowerCase()))?.name ||
    cols.find((c) => c.type === 'binary' || c.type === 'categorical')?.name;

  const featureList =
    features && features.length > 0
      ? features
      : cols
          .filter((c) => c.type === 'numerical' && c.name !== target && !/^(id|sample_id|patient_id)$/i.test(c.name))
          .slice(0, 8)
          .map((c) => c.name);

  if (!target || featureList.length === 0 || rows.length < 10) {
    return {
      tool: 'evaluate_ml_models',
      datasetId: dataset.id,
      datasetName: dataset.name,
      summary: 'Insufficient numerical features or categorical target column to train classification model.',
      data: { savedModels: [], target, featureList },
    };
  }

  if (action === 'benchmark_models') {
    const leaderboard = runModelComparison(rows, 'classification' as MLTaskType, featureList, target, 42);
    return {
      tool: 'evaluate_ml_models',
      datasetId: dataset.id,
      datasetName: dataset.name,
      summary: `Executed live multi-algorithm benchmark on "${dataset.name}" predicting "${target}".`,
      data: { target, features: featureList, leaderboard },
    };
  }

  const trained = trainModel(rows, 'classification', algorithm, featureList, target, {});
  return {
    tool: 'evaluate_ml_models',
    datasetId: dataset.id,
    datasetName: dataset.name,
    summary: `Trained ${algorithm} on "${dataset.name}" (n=${rows.length}, target="${target}") achieving Accuracy=${((trained.metrics.accuracy || 0) * 100).toFixed(1)}%, ROC-AUC=${(trained.metrics.rocAuc || 0).toFixed(3)}.`,
    data: {
      algorithm,
      target,
      features: featureList,
      trainSize: trained.trainSize,
      testSize: trained.testSize,
      metrics: trained.metrics,
      confusionMatrix: trained.metrics.confusionMatrix,
      featureImportance: trained.featureImportance.slice(0, 8),
    },
  };
}
