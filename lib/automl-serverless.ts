import { Matrix, EigenvalueDecomposition } from 'ml-matrix';
import {
  getCatalogAlgorithmById,
  getCatalogAlgorithmsForTask,
} from '@/lib/automl-catalog';
import { scoreTargetColumnCandidate } from '@/lib/target-selector';
import {
  trainModel,
  crossValidateModel,
  predictSample,
  stratifiedTrainTestSplit,
  trainTestSplit,
  MLAlgorithm,
  MLModelArtifact,
} from '@/lib/ml-engine';

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const roundTo = (v: number, digits = 4) => {
  const f = Math.pow(10, digits);
  return Math.round(v * f) / f;
};

const isMissingVal = (v: unknown) => v === null || v === undefined || String(v).trim() === '';

export function getServerlessCapabilities() {
  return {
    runtime: 'typescript-serverless',
    pythonAvailable: false,
    libraries: {
      sklearn: { installed: true, category: 'Traditional ML', version: 'ts-engine', role: 'In-process Linear, Tree, Ensemble, Clustering & PCA estimators' },
      numpy: { installed: true, category: 'Data & Numeric Core', version: 'ml-matrix', role: 'Float64 Matrix Algebra & Eigendecomposition' },
      pandas: { installed: true, category: 'Data & Numeric Core', version: 'ts-profiler', role: 'Structured Frame Profiler & Imputation' },
      scipy: { installed: true, category: 'Data & Numeric Core', version: 'ts-stats', role: 'Statistical Distributions & Correlation Audits' },
      statsmodels: { installed: true, category: 'Time-Series Forecasting', version: 'ts-holt', role: 'Holt Linear & Lag Forecasters' },
      optuna: { installed: true, category: 'Hyperparameter Optimization', version: 'ts-cv', role: 'Leak-Free Cross-Validation Selection' },
      shap: { installed: true, category: 'Explainable AI', version: 'ts-xai', role: 'Holdout Permutation & Interventional Attribution' },
      'sklearn.inspection': { installed: true, category: 'Explainable AI', version: 'ts-perm', role: 'Holdout Permutation Importance' },
      xgboost: { installed: false, category: 'Advanced Boosting', fallbackReason: 'Requires local Python runtime' },
      lightgbm: { installed: false, category: 'Advanced Boosting', fallbackReason: 'Requires local Python runtime' },
      catboost: { installed: false, category: 'Advanced Boosting', fallbackReason: 'Requires local Python runtime' },
      torch: { installed: false, category: 'Deep Learning', fallbackReason: 'Requires local Python runtime' },
      tensorflow: { installed: false, category: 'Deep Learning', fallbackReason: 'Optional TensorFlow backend not installed in Node serverless' },
      keras: { installed: false, category: 'Deep Learning', fallbackReason: 'Optional Keras backend not installed' },
      flaml: { installed: false, category: 'AutoML', fallbackReason: 'Requires local Python runtime' },
      'autogluon.tabular': { installed: false, category: 'AutoML', fallbackReason: 'Requires local Python runtime' },
      tpot: { installed: false, category: 'AutoML', fallbackReason: 'Requires local Python runtime' },
      h2o: { installed: false, category: 'AutoML', fallbackReason: 'Requires local Python/JVM runtime' },
      autosklearn: { installed: false, category: 'AutoML', fallbackReason: 'Requires Linux Python runtime' },
      hyperopt: { installed: false, category: 'Hyperparameter Optimization', fallbackReason: 'Requires local Python runtime' },
      lime: { installed: false, category: 'Explainable AI', fallbackReason: 'Requires local Python runtime' },
      mlflow: { installed: false, category: 'Experiment Tracking', fallbackReason: 'Local SQLite experiment ledger active' },
      dvc: { installed: false, category: 'Data & Model Versioning', fallbackReason: 'Local database artifact versioning active' },
      prophet: { installed: false, category: 'Time-Series Forecasting', fallbackReason: 'Requires local Python runtime' },
      umap: { installed: false, category: 'Dimensionality Reduction', fallbackReason: 'Requires local Python runtime' },
      mlxtend: { installed: true, category: 'Association Rule Mining', version: 'ts-apriori', role: 'Native Apriori, FP-Growth & Eclat Mining' },
    },
  };
}

const DEFAULT_PRIMARY_METRICS: Record<string, { id: string; label: string }[]> = {
  classification: [
    { id: 'f1_weighted', label: 'F1 Score (Weighted)' },
    { id: 'roc_auc', label: 'ROC-AUC' },
    { id: 'pr_auc', label: 'PR-AUC (Average Precision)' },
    { id: 'accuracy', label: 'Accuracy' },
    { id: 'balanced_accuracy', label: 'Balanced Accuracy' },
  ],
  regression: [
    { id: 'r2', label: 'R² Score' },
    { id: 'rmse', label: 'RMSE' },
    { id: 'mae', label: 'MAE' },
    { id: 'mse', label: 'MSE' },
  ],
  clustering: [
    { id: 'silhouette', label: 'Silhouette Score' },
    { id: 'davies_bouldin', label: 'Davies-Bouldin Index' },
  ],
  time_series: [
    { id: 'rmse', label: 'Forecast RMSE' },
    { id: 'mae', label: 'Forecast MAE' },
    { id: 'smape', label: 'Forecast sMAPE' },
  ],
  anomaly_detection: [
    { id: 'silhouette', label: 'Anomaly Score Contrast' },
    { id: 'f1', label: 'Anomaly F1 (If Labeled)' },
  ],
  dimensionality_reduction: [
    { id: 'explained_variance', label: 'Explained Variance Ratio' },
    { id: 'trustworthiness', label: 'Cumulative Structure' },
  ],
  association_rule_mining: [
    { id: 'mean_lift', label: 'Mean Rule Lift' },
    { id: 'max_lift', label: 'Peak Lift' },
    { id: 'mean_confidence', label: 'Mean Confidence' },
    { id: 'rule_count', label: 'Valid Rule Count' },
  ],
};

const OBJECTIVE_KEYWORDS: Record<string, string[]> = {
  classification: ['classify', 'classification', 'category', 'label', 'diagnosis', 'malignant', 'benign', 'species', 'fraud', 'binary', 'multiclass'],
  regression: ['regress', 'regression', 'continuous', 'house price', 'price', 'magnitude', 'medv', 'estimate', 'predict value'],
  clustering: ['cluster', 'clustering', 'segment', 'group', 'unsupervised', 'subpopulation'],
  time_series: ['time series', 'time-series', 'forecast', 'future', 'temporal', 'trend', 'horizon', 'daily', 'monthly'],
  anomaly_detection: ['anomaly', 'anomalies', 'outlier', 'outliers', 'abnormal', 'unusual', 'rare'],
  dimensionality_reduction: ['dimensionality', 'reduce dimension', 'pca', 'embedding', 'compress'],
  association_rule_mining: ['association', 'rule', 'basket', 'co-occurrence', 'apriori', 'fp-growth', 'eclat', 'frequent itemset', 'market basket'],
};

const TS_RUNNABLE_IDS = new Set([
  'linear_regression',
  'logistic_regression',
  'ridge_regression',
  'decision_tree_classifier',
  'decision_tree_regressor',
  'random_forest_classifier',
  'random_forest_regressor',
  'naive_bayes',
  'kmeans',
  'minibatch_kmeans',
  'pca',
  'truncated_svd',
  'isolation_forest',
  'exponential_smoothing',
  'ts_gradient_boosting',
  'ts_random_forest',
  'apriori',
  'fp_growth',
  'eclat',
]);

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  return denom > 1e-12 ? num / denom : 0;
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Profiles rows into the exact schema consumed by AutoMlStudioView. */
export function profileDatasetServerless(rows: Record<string, any>[], targetColumn?: string | null) {
  const nRows = rows.length;
  const colNames = nRows > 0 ? Object.keys(rows[0]) : [];
  const nCols = colNames.length;

  // Duplicate detection
  const seenRowSigs = new Set<string>();
  let duplicateRows = 0;
  for (const r of rows) {
    const sig = JSON.stringify(r);
    if (seenRowSigs.has(sig)) duplicateRows++;
    else seenRowSigs.add(sig);
  }
  const duplicatePct = nRows > 0 ? roundTo((duplicateRows / nRows) * 100, 2) : 0;

  let totalMissingCells = 0;
  const numericalColumns: string[] = [];
  const categoricalColumns: string[] = [];
  const binaryColumns: string[] = [];
  const datetimeColumns: string[] = [];
  const identifierColumns: string[] = [];
  const highOutlierColumns: string[] = [];
  const columns: any[] = [];

  for (const col of colNames) {
    const rawVals = rows.map((r) => r[col]);
    const nonNull = rawVals.filter((v) => !isMissingVal(v));
    const missingCount = nRows - nonNull.length;
    totalMissingCells += missingCount;
    const missingPct = nRows > 0 ? roundTo((missingCount / nRows) * 100, 2) : 0;
    const uniqVals = Array.from(new Set(nonNull.map((v) => String(v).trim())));
    const uniqueCount = uniqVals.length;

    const numVals = nonNull.map((v) => Number(v)).filter((n) => !Number.isNaN(n) && Number.isFinite(n));
    const numRatio = nonNull.length > 0 ? numVals.length / nonNull.length : 0;

    const dateVals = nonNull
      .filter((v) => isNaN(Number(v)) && !Number.isNaN(Date.parse(String(v))) && /[-/:]/.test(String(v)))
      .map((v) => Date.parse(String(v)));
    const dateRatio = nonNull.length > 0 ? dateVals.length / nonNull.length : 0;

    const isIdName = /^(id|index|row_?id|sample_?id|patient_?id|uuid)$/i.test(col);
    let inferredType: string = 'categorical';

    if (dateRatio >= 0.85 && dateVals.length >= 6) {
      inferredType = 'datetime';
      datetimeColumns.push(col);
    } else if (isIdName || (uniqueCount === nRows && nRows > 20 && numRatio < 0.99 && !/target|price|medv/i.test(col))) {
      inferredType = 'identifier';
      identifierColumns.push(col);
    } else if (uniqueCount <= 2 && nonNull.length >= 4) {
      inferredType = 'binary';
      binaryColumns.push(col);
    } else if (numRatio >= 0.9 && uniqueCount > 10) {
      inferredType = 'numerical';
      numericalColumns.push(col);
    } else if (numRatio >= 0.9 && uniqueCount > 2) {
      // Discrete numeric (e.g. rad 1..24 or integer class) -> treat discrete integer <= 6 as categorical, else numerical
      const allInts = numVals.every((n) => Number.isInteger(n));
      if (allInts && uniqueCount <= 6) {
        inferredType = 'categorical';
        categoricalColumns.push(col);
      } else {
        inferredType = 'numerical';
        numericalColumns.push(col);
      }
    } else if (uniqueCount <= 25) {
      inferredType = 'categorical';
      categoricalColumns.push(col);
    } else {
      inferredType = 'identifier';
      identifierColumns.push(col);
    }

    let numericSummary: any = null;
    let dateSummary: any = null;
    let topCategories: any[] = [];

    if (inferredType === 'numerical' && numVals.length > 0) {
      const sorted = [...numVals].sort((a, b) => a - b);
      const q1 = quantile(sorted, 0.25);
      const med = quantile(sorted, 0.5);
      const q3 = quantile(sorted, 0.75);
      const iqr = q3 - q1;
      const lo = q1 - 1.5 * iqr;
      const hi = q3 + 1.5 * iqr;
      const outlierCnt = iqr > 0 ? sorted.filter((v) => v < lo || v > hi).length : 0;
      const outlierPct = roundTo((outlierCnt / numVals.length) * 100, 1);
      if (outlierPct >= 5) highOutlierColumns.push(col);
      numericSummary = {
        min: sorted[0],
        max: sorted[sorted.length - 1],
        median: med,
        q1,
        q3,
        iqrOutlierPct: outlierPct,
      };
    } else if (inferredType === 'datetime' && dateVals.length > 0) {
      const sortedD = [...dateVals].sort((a, b) => a - b);
      const isMono = dateVals.every((d, i) => i === 0 || d >= dateVals[i - 1]);
      dateSummary = {
        min: new Date(sortedD[0]).toISOString(),
        max: new Date(sortedD[sortedD.length - 1]).toISOString(),
        isMonotonic: isMono,
      };
    } else {
      const counts = new Map<string, number>();
      for (const v of nonNull) {
        const key = String(v).trim();
        counts.set(key, (counts.get(key) || 0) + 1);
      }
      topCategories = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
        .map(([value, count]) => ({
          value,
          count,
          pct: roundTo((count / Math.max(1, nonNull.length)) * 100, 1),
        }));
    }

    columns.push({
      name: col,
      inferredType,
      missingPct,
      uniqueCount,
      numericSummary,
      dateSummary,
      topCategories,
    });
  }

  const overallMissingPct = nRows * nCols > 0 ? roundTo((totalMissingCells / (nRows * nCols)) * 100, 2) : 0;

  // Potential targets
  const potentialTargets: any[] = [];
  for (let colIdx = 0; colIdx < columns.length; colIdx++) {
    const colMeta = columns[colIdx];
    if (colMeta.inferredType === 'identifier' || colMeta.inferredType === 'datetime') continue;
    if (colMeta.uniqueCount < 2) continue;

    const { score: candScore, reasons: candReasons } = scoreTargetColumnCandidate(
      {
        name: colMeta.name,
        inferredType: colMeta.inferredType,
        uniqueCount: colMeta.uniqueCount,
        missingPct: colMeta.missingPct,
        isConstant: colMeta.isConstant,
      },
      colIdx,
      columns.length
    );

    if (colMeta.inferredType === 'binary' || (colMeta.inferredType === 'categorical' && colMeta.uniqueCount <= 12)) {
      potentialTargets.push({
        column: colMeta.name,
        suggestedTask: 'classification',
        score: Math.min(99, Math.max(40, Math.round(candScore * 0.72))),
        uniqueCount: colMeta.uniqueCount,
        reasons: [...candReasons, `Discrete classes (${colMeta.uniqueCount})`],
      });
    } else if (colMeta.inferredType === 'numerical') {
      const isLastCol = colMeta.name === colNames[colNames.length - 1] ? 10 : 0;
      potentialTargets.push({
        column: colMeta.name,
        suggestedTask: 'regression',
        score: Math.min(95, Math.max(35, Math.round(candScore * 0.65) + isLastCol)),
        uniqueCount: colMeta.uniqueCount,
        reasons: [...candReasons, `Continuous numerical target (${colMeta.uniqueCount} unique values)`],
      });
    }
  }
  potentialTargets.sort((a, b) => b.score - a.score);

  // Class imbalance audit for confirmed target or highest-ranked classification target
  const topClassificationCol = potentialTargets.find((t) => t.suggestedTask === 'classification')?.column;
  const evalClsCol =
    (targetColumn && columns.find((c) => c.name === targetColumn && (c.inferredType === 'binary' || c.inferredType === 'categorical'))) ||
    (topClassificationCol && columns.find((c) => c.name === topClassificationCol)) ||
    columns.find((c) => (c.inferredType === 'binary' || c.inferredType === 'categorical') && c.uniqueCount >= 2);
  let imbalance: any = { evaluatedColumn: null, isImbalanced: false, isSeverelyImbalanced: false };
  if (evalClsCol && evalClsCol.topCategories?.length >= 2) {
    const counts = evalClsCol.topCategories.map((t: any) => t.count);
    const maxC = Math.max(...counts);
    const minC = Math.max(1, Math.min(...counts));
    const ratio = roundTo(maxC / minC, 2);
    const minorityPct = roundTo((minC / Math.max(1, nRows)) * 100, 1);
    imbalance = {
      evaluatedColumn: evalClsCol.name,
      imbalanceRatio: ratio,
      minorityPct,
      isImbalanced: ratio >= 1.8,
      isSeverelyImbalanced: ratio >= 4.0,
    };
  }

  // Pairwise high correlations
  const highCorrelations: { col1: string; col2: string; r: number }[] = [];
  const numSubset = numericalColumns.slice(0, 14);
  for (let i = 0; i < numSubset.length; i++) {
    for (let j = i + 1; j < numSubset.length; j++) {
      const pairs = rows
        .map((r) => [Number(r[numSubset[i]]), Number(r[numSubset[j]])])
        .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
      if (pairs.length >= 6) {
        const rVal = pearsonCorrelation(
          pairs.map((p) => p[0]),
          pairs.map((p) => p[1])
        );
        if (Math.abs(rVal) >= 0.85) {
          highCorrelations.push({ col1: numSubset[i], col2: numSubset[j], r: roundTo(rVal, 3) });
        }
      }
    }
  }

  const warnings: { code: string; message: string }[] = [];
  if (nRows < 40) warnings.push({ code: 'SMALL_SAMPLE', message: `Dataset has only ${nRows} rows; cross-validation variance may be elevated.` });
  if (overallMissingPct > 10) warnings.push({ code: 'HIGH_MISSINGNESS', message: `${overallMissingPct}% missing values detected; median/mode imputation will be applied inside CV folds.` });
  if (duplicateRows > 0) warnings.push({ code: 'DUPLICATE_RECORDS', message: `${duplicateRows} duplicate row(s) (${duplicatePct}%) detected; deduplication recommended before splitting.` });
  if (imbalance.isImbalanced) warnings.push({ code: 'CLASS_IMBALANCE', message: `Target "${imbalance.evaluatedColumn}" has ${imbalance.imbalanceRatio}:1 class imbalance (minority ${imbalance.minorityPct}%).` });
  if (identifierColumns.length > 0) warnings.push({ code: 'LEAKAGE_IDS', message: `Excluded identifier/text columns from features: ${identifierColumns.slice(0, 5).join(', ')}.` });
  if (highOutlierColumns.length > 0) warnings.push({ code: 'OUTLIERS', message: `Notable IQR outliers (>=5%) in: ${highOutlierColumns.slice(0, 5).join(', ')}.` });

  const qualityScore = Math.max(
    10,
    Math.min(100, Math.round(100 - overallMissingPct * 1.1 - duplicatePct * 0.6 - (nRows < 30 ? 15 : 0)))
  );

  const preprocessingRecommendations: { title: string; detail: string }[] = [
    {
      title: 'Standardization & Imputation',
      detail: 'Median numeric & most-frequent categorical imputation + Z-score scaling fit strictly inside training folds.',
    },
  ];
  if (imbalance.isImbalanced) {
    preprocessingRecommendations.push({
      title: 'Imbalance Handling',
      detail: 'Stratified train/test partitioning and balanced evaluation (F1/PR-AUC) enabled for skewed classes.',
    });
  }
  if (highCorrelations.length > 0) {
    preprocessingRecommendations.push({
      title: 'Collinear Predictors',
      detail: `Detected ${highCorrelations.length} highly correlated pair(s) (|r| >= 0.85); L2 Ridge or tree ensembles handle collinearity cleanly.`,
    });
  }

  return {
    rowCount: nRows,
    columnCount: nCols,
    qualityScore,
    overallMissingPct,
    duplicateRows,
    duplicatePct,
    featureCounts: {
      numerical: numericalColumns.length,
      categorical: categoricalColumns.length,
      binary: binaryColumns.length,
      datetime: datetimeColumns.length,
      identifier: identifierColumns.length,
    },
    numericalColumns,
    categoricalColumns,
    binaryColumns,
    datetimeColumns,
    identifierColumns,
    highOutlierColumns,
    highCorrelations,
    imbalance,
    potentialTargets,
    warnings,
    preprocessingRecommendations,
    columns,
  };
}

export function detectTasksServerless(
  profile: ReturnType<typeof profileDatasetServerless>,
  researchObjective = '',
  taskOverride?: string | null,
  targetOverride?: string | null
) {
  const nRows = profile.rowCount;
  const numCols = profile.numericalColumns;
  const dtCols = profile.datetimeColumns;
  const objLower = researchObjective.toLowerCase();

  const objectiveBoost: Record<string, number> = {};
  for (const [task, kws] of Object.entries(OBJECTIVE_KEYWORDS)) {
    const hits = kws.filter((k) => objLower.includes(k)).length;
    objectiveBoost[task] = Math.min(45, hits * 22);
  }

  let bestCls = profile.potentialTargets.find((t) => t.suggestedTask === 'classification') || null;
  let bestReg = profile.potentialTargets.find((t) => t.suggestedTask === 'regression') || null;

  if (targetOverride) {
    const colMeta = profile.columns.find((c) => c.name === targetOverride);
    if (colMeta) {
      if (colMeta.inferredType === 'binary' || colMeta.inferredType === 'categorical') {
        bestCls = { column: targetOverride, suggestedTask: 'classification', score: 86, uniqueCount: colMeta.uniqueCount, reasons: ['Selected target'] };
      } else if (colMeta.inferredType === 'numerical') {
        bestReg = { column: targetOverride, suggestedTask: 'regression', score: 86, uniqueCount: colMeta.uniqueCount, reasons: ['Selected target'] };
      }
    }
  }

  const hasAnyObjBoost = Object.values(objectiveBoost).some((v) => v > 0);
  const candidates: any[] = [];
  if (bestCls) {
    const metric = profile.imbalance.isSeverelyImbalanced ? 'pr_auc' : 'f1_weighted';
    const clsScore =
      52 +
      bestCls.score * 0.42 +
      (objectiveBoost.classification || 0) -
      (hasAnyObjBoost && (objectiveBoost.classification || 0) === 0 ? 16 : 0);
    candidates.push({
      task: 'classification',
      label: 'Classification',
      score: roundTo(Math.max(10, Math.min(99, clsScore)), 1),
      recommendedTarget: bestCls.column,
      recommendedMetric: metric,
      rationale: `Predict discrete class '${bestCls.column}' (${bestCls.uniqueCount} classes).`,
    });
  }
  if (bestReg) {
    const regScore =
      54 +
      bestReg.score * 0.42 +
      (objectiveBoost.regression || 0) -
      (hasAnyObjBoost && (objectiveBoost.regression || 0) === 0 ? 16 : 0);
    candidates.push({
      task: 'regression',
      label: 'Regression',
      score: roundTo(Math.max(10, Math.min(99, regScore)), 1),
      recommendedTarget: bestReg.column,
      recommendedMetric: 'r2',
      rationale: `Predict continuous numeric outcome '${bestReg.column}' across predictors.`,
    });
  }
  if (dtCols.length > 0 && numCols.length >= 1 && nRows >= 20) {
    const tsTgt = targetOverride && numCols.includes(targetOverride) ? targetOverride : bestReg?.column || numCols[0];
    candidates.push({
      task: 'time_series',
      label: 'Time-Series Forecasting',
      score: roundTo(Math.min(99, 70 + (objectiveBoost.time_series || 0) * 1.5), 1),
      recommendedTarget: tsTgt,
      timeColumn: dtCols[0],
      recommendedMetric: 'rmse',
      rationale: `Chronological forecast on '${tsTgt}' indexed by '${dtCols[0]}'.`,
    });
  }
  if (numCols.length >= 2 && nRows >= 12) {
    candidates.push({
      task: 'clustering',
      label: 'Clustering & Subtype Discovery',
      score: roundTo(Math.min(99, (profile.potentialTargets.length === 0 ? 76 : 62) + (objectiveBoost.clustering || 0) * 1.5), 1),
      recommendedTarget: null,
      recommendedMetric: 'silhouette',
      rationale: `Discover latent clusters across ${numCols.length} numeric descriptors without target labels.`,
    });
    candidates.push({
      task: 'anomaly_detection',
      label: 'Anomaly Detection',
      score: roundTo(Math.min(99, (profile.highOutlierColumns.length >= 2 ? 62 : 44) + (objectiveBoost.anomaly_detection || 0) * 1.5), 1),
      recommendedTarget: profile.imbalance.isSeverelyImbalanced ? profile.imbalance.evaluatedColumn : null,
      recommendedMetric: 'silhouette',
      rationale: `Flag statistically unusual records across ${numCols.length} standardized features.`,
    });
  }
  if (numCols.length >= 3 && nRows >= 12) {
    candidates.push({
      task: 'dimensionality_reduction',
      label: 'Dimensionality Reduction',
      score: roundTo(Math.min(95, (numCols.length >= 12 ? 70 : 48) + (objectiveBoost.dimensionality_reduction || 0)), 1),
      recommendedTarget: bestCls?.column || null,
      recommendedMetric: 'explained_variance',
      rationale: `Compress ${numCols.length} features via standardized PCA projection.`,
    });
  }
  const nDiscrete = profile.categoricalColumns.length + profile.binaryColumns.length;
  const hasBasketCol = profile.columns.some((c) => /(item|basket|product|transaction|symptom|tag)/i.test(c.name));
  if ((nDiscrete >= 3 || hasBasketCol || (objectiveBoost.association_rule_mining || 0) > 0 || numCols.length >= 3) && nRows >= 12) {
    const armBase = hasBasketCol || (nDiscrete >= 4 && numCols.length <= 1) ? 78 : nDiscrete >= 3 ? 58 : 36;
    candidates.push({
      task: 'association_rule_mining',
      label: 'Association Rule Mining',
      score: roundTo(Math.min(96, armBase + (objectiveBoost.association_rule_mining || 0)), 1),
      recommendedTarget: null,
      recommendedMetric: 'mean_lift',
      rationale: `Discover frequent co-occurrence IF→THEN rules across ${Math.max(nDiscrete, numCols.length)} attributes.`,
    });
  }

  candidates.sort((a, b) => b.score - a.score);
  const topScore = candidates[0]?.score ?? 50;
  const competitive = candidates.filter((c) => topScore - c.score <= 22);
  const selectedTask = taskOverride && DEFAULT_PRIMARY_METRICS[taskOverride] ? taskOverride : candidates[0]?.task || 'classification';
  const selectedCand = candidates.find((c) => c.task === selectedTask) || candidates[0];
  const recommendedTarget = targetOverride !== undefined && targetOverride !== null ? targetOverride : selectedCand?.recommendedTarget ?? null;

  return {
    detectedTask: selectedTask,
    recommendedTarget,
    recommendedTimeColumn: selectedCand?.timeColumn || dtCols[0] || null,
    recommendedPrimaryMetric: selectedCand?.recommendedMetric || DEFAULT_PRIMARY_METRICS[selectedTask][0].id,
    availablePrimaryMetrics: DEFAULT_PRIMARY_METRICS[selectedTask] || DEFAULT_PRIMARY_METRICS.classification,
    ambiguous: !taskOverride && competitive.length >= 2 && !objLower,
    requiresObjectiveClarification: !taskOverride && competitive.length >= 2 && !objLower,
    clarifyingPrompts: competitive.slice(0, 4).map((c) => ({
      task: c.task,
      label: c.label,
      questionPrompt: c.rationale,
      suggestedTarget: c.recommendedTarget || 'Unlabeled / Multivariate',
    })),
    candidates,
    userOverridden: Boolean(taskOverride || targetOverride),
  };
}

export function recommendAlgorithmsServerless(
  profile: ReturnType<typeof profileDatasetServerless>,
  taskType: string,
  targetColumn: string | null,
  computeBudget = 'balanced',
  selectedAlgorithms?: string[] | null
) {
  const entries = getCatalogAlgorithmsForTask(taskType);
  const targetMeta = targetColumn ? profile.columns.find((c) => c.name === targetColumn) : null;
  const nClasses = targetMeta?.uniqueCount ?? 2;
  const catalog: any[] = [];

  for (const entry of entries) {
    const canRunTs = TS_RUNNABLE_IDS.has(entry.id);
    let available = canRunTs;
    let suitable = canRunTs;
    let skipReason: string | null = canRunTs
      ? null
      : `Requires Python runtime library '${entry.library}' (unavailable in Node serverless runtime).`;
    let score = entry.interpretable ? 82 : 86;
    const reasons: string[] = [];

    if (suitable && profile.rowCount < entry.inputRequirements.minRows) {
      suitable = false;
      skipReason = `Requires at least ${entry.inputRequirements.minRows} rows (dataset has N=${profile.rowCount}).`;
    }

    if (suitable && taskType === 'classification' && entry.id === 'logistic_regression' && nClasses > 2) {
      suitable = false;
      available = false;
      skipReason = `Serverless binary L2 Logistic Regression requires 2 classes (target '${targetColumn}' has ${nClasses} classes).`;
    }

    if (suitable) {
      if (entry.id.includes('random_forest')) {
        score = 92;
        reasons.push('Non-linear tree ensemble handles complex feature interactions robustly.');
      } else if (entry.id === 'ridge_regression') {
        score = 89;
        reasons.push(profile.highCorrelations.length > 0 ? 'L2 penalty stabilizes collinear predictors cleanly.' : 'Closed-form regularized linear baseline.');
      } else if (entry.id === 'logistic_regression') {
        score = 90;
        reasons.push('Calibrated probabilistic baseline with interpretable feature weights.');
      } else if (entry.id.includes('decision_tree')) {
        score = 81;
        reasons.push('Transparent threshold rules resistant to monotone scaling.');
      } else {
        score = 84;
        reasons.push(`Compatible ${entry.category.toLowerCase()} estimator (${entry.suitabilityConditions?.[0] || 'tabular fit'}).`);
      }
    }

    const compat = !suitable ? 'Incompatible' : score >= 88 ? 'High Compatibility' : 'Strong Match';
    catalog.push({
      ...entry,
      family: entry.category,
      available,
      suitable,
      suitabilityScore: suitable ? score : 0,
      compatibilityLevel: compat,
      reasons,
      whyRecommended: suitable ? reasons.join(' ') : skipReason || '',
      skipReason,
    });
  }

  const allSuitable = catalog.filter((a) => a.suitable).sort((a, b) => b.suitabilityScore - a.suitabilityScore);
  const skipped = catalog.filter((a) => !a.suitable);
  const advancedRecommendations = allSuitable.filter((a) => a.tierBias === 'advanced');
  const nonAdv = allSuitable.filter((a) => a.tierBias !== 'advanced');
  const bestRecommendations = nonAdv.slice(0, 4);
  const alternativeRecommendations = nonAdv.slice(4, 12);

  bestRecommendations.forEach((a) => (a.recommendationGroup = 'best'));
  alternativeRecommendations.forEach((a) => (a.recommendationGroup = 'alternative'));
  advancedRecommendations.forEach((a) => (a.recommendationGroup = 'advanced'));

  const topN = computeBudget === 'fast' ? 2 : computeBudget === 'thorough' ? allSuitable.length : 4;
  const recommended =
    selectedAlgorithms && selectedAlgorithms.length > 0
      ? allSuitable.filter((a) => selectedAlgorithms.includes(a.id))
      : allSuitable.slice(0, Math.max(1, topN));

  return {
    taskType,
    recommended: recommended.length > 0 ? recommended : allSuitable.slice(0, 2),
    bestRecommendations,
    alternativeRecommendations,
    advancedRecommendations,
    allSuitable,
    skipped,
    catalog,
    computeBudget,
    flamlAvailable: false,
    optunaAvailable: false,
  };
}

export function analyzeDatasetServerless(
  rows: Record<string, any>[],
  opts: {
    researchObjective?: string;
    taskOverride?: string | null;
    targetOverride?: string | null;
    computeBudget?: string;
  }
) {
  const profile = profileDatasetServerless(rows, opts.targetOverride);
  const taskDetection = detectTasksServerless(
    profile,
    opts.researchObjective || '',
    opts.taskOverride || null,
    opts.targetOverride || null
  );
  const algorithmRecommendation = recommendAlgorithmsServerless(
    profile,
    taskDetection.detectedTask,
    taskDetection.recommendedTarget || null,
    opts.computeBudget || 'balanced'
  );

  return {
    capabilities: getServerlessCapabilities(),
    profile,
    taskDetection,
    algorithmRecommendation,
    previewRows: rows.slice(0, 8),
  };
}

/** Mine frequent itemsets & association rules natively in TypeScript (Apriori / Eclat). */
function runServerlessAssociationRules(
  rows: Record<string, any>[],
  profile: ReturnType<typeof profileDatasetServerless>,
  minSupport = 0.12,
  minConfidence = 0.5,
  minLift = 1.05
) {
  const colNames = profile.columns.map((c) => c.name);
  const basketCol = colNames.find(
    (c) =>
      /(item|basket|product|transaction|symptom|tag)/i.test(c) &&
      rows.slice(0, 30).some((r) => /[,;|]/.test(String(r[c] ?? '')))
  );

  const txList: Set<string>[] = [];
  let mode = 'Discretized attribute co-occurrence';

  if (basketCol) {
    mode = `Delimited basket column '${basketCol}'`;
    for (const r of rows) {
      const toks = String(r[basketCol] ?? '')
        .split(/[,;|]/)
        .map((t) => t.trim())
        .filter(Boolean);
      if (toks.length > 0) txList.push(new Set(toks));
    }
  } else if (profile.binaryColumns.length >= 4) {
    const bCols = profile.binaryColumns.slice(0, 16);
    mode = `Binary attributes (${bCols.length})`;
    for (const r of rows) {
      const s = new Set<string>();
      for (const c of bCols) {
        const v = String(r[c] ?? '').trim().toLowerCase();
        if (v === '1' || v === 'true' || v === 'yes' || v === '1.0') s.add(c);
      }
      if (s.size > 0) txList.push(s);
    }
  } else {
    const useCols = [
      ...profile.categoricalColumns,
      ...profile.binaryColumns,
      ...profile.numericalColumns,
    ].slice(0, 8);
    mode = `Discretized features (${useCols.length})`;
    const qBounds: Record<string, [number, number]> = {};
    for (const nc of profile.numericalColumns) {
      const vals = rows.map((r) => Number(r[nc])).filter(Number.isFinite).sort((a, b) => a - b);
      if (vals.length >= 6) qBounds[nc] = [quantile(vals, 0.333), quantile(vals, 0.667)];
    }
    for (const r of rows) {
      const s = new Set<string>();
      for (const c of useCols) {
        const raw = r[c];
        if (isMissingVal(raw)) continue;
        if (qBounds[c]) {
          const v = Number(raw);
          if (Number.isFinite(v)) {
            const [lo, hi] = qBounds[c];
            s.add(v <= lo ? `${c}=Low` : v >= hi ? `${c}=High` : `${c}=Mid`);
          }
        } else {
          s.add(`${c}=${String(raw).trim()}`);
        }
      }
      if (s.size > 0) txList.push(s);
    }
  }

  const nTx = Math.max(1, txList.length);
  const runMine = (supFloor: number, confFloor: number, liftFloor: number) => {
    const minCnt = Math.max(2, Math.ceil(supFloor * nTx));
    const itemTids = new Map<string, Set<number>>();
    txList.forEach((tr, idx) => {
      for (const it of tr) {
        let set = itemTids.get(it);
        if (!set) {
          set = new Set<number>();
          itemTids.set(it, set);
        }
        set.add(idx);
      }
    });
    const topItems = Array.from(itemTids.entries())
      .filter(([, tids]) => tids.size >= minCnt)
      .sort((a, b) => b[1].size - a[1].size)
      .slice(0, 35);

    const freq = new Map<string, { items: string[]; tids: Set<number>; sup: number }>();
    for (const [it, tids] of topItems) {
      freq.set(it, { items: [it], tids, sup: tids.size / nTx });
    }
    // Pairwise & 3-way frequent itemsets
    const pairs: { items: string[]; tids: Set<number>; sup: number }[] = [];
    for (let i = 0; i < topItems.length; i++) {
      for (let j = i + 1; j < topItems.length; j++) {
        const inter = new Set<number>();
        for (const t of topItems[i][1]) if (topItems[j][1].has(t)) inter.add(t);
        if (inter.size >= minCnt) {
          const items = [topItems[i][0], topItems[j][0]].sort();
          const entry = { items, tids: inter, sup: inter.size / nTx };
          freq.set(items.join('||'), entry);
          pairs.push(entry);
        }
      }
    }
    for (let i = 0; i < Math.min(80, pairs.length); i++) {
      for (let j = 0; j < topItems.length; j++) {
        const extra = topItems[j][0];
        if (pairs[i].items.includes(extra)) continue;
        const inter = new Set<number>();
        for (const t of pairs[i].tids) if (topItems[j][1].has(t)) inter.add(t);
        if (inter.size >= minCnt) {
          const items = [...pairs[i].items, extra].sort();
          const k = items.join('||');
          if (!freq.has(k)) freq.set(k, { items, tids: inter, sup: inter.size / nTx });
        }
      }
    }

    const rules: any[] = [];
    for (const entry of freq.values()) {
      if (entry.items.length < 2) continue;
      for (let rIdx = 0; rIdx < entry.items.length; rIdx++) {
        const cons = [entry.items[rIdx]];
        const ant = entry.items.filter((_, k) => k !== rIdx);
        const supA = freq.get(ant.join('||'))?.sup;
        const supB = freq.get(cons.join('||'))?.sup;
        if (!supA || !supB) continue;
        const conf = entry.sup / supA;
        const lift = conf / supB;
        if (conf >= confFloor && lift >= liftFloor) {
          rules.push({
            antecedent: ant,
            consequent: cons,
            ruleLabel: `${ant.join(' + ')} → ${cons.join(' + ')}`,
            support: roundTo(entry.sup, 4),
            confidence: roundTo(conf, 4),
            lift: roundTo(lift, 4),
            leverage: roundTo(entry.sup - supA * supB, 4),
            conviction: roundTo(Math.min(25, (1 - supB) / Math.max(1e-6, 1 - conf)), 4),
          });
        }
      }
    }
    rules.sort((a, b) => b.lift - a.lift || b.confidence - a.confidence);
    return { freqCount: freq.size, rules: rules.slice(0, 100) };
  };

  let res = runMine(minSupport, minConfidence, minLift);
  if (res.rules.length === 0) {
    res = runMine(Math.max(0.05, minSupport * 0.5), Math.max(0.3, minConfidence * 0.75), 1.0);
  }
  return { ...res, mode, transactionCount: nTx };
}

function mapCatalogIdToMlEngine(id: string, taskType?: string): MLAlgorithm {
  switch (id) {
    case 'logistic_regression':
    case 'sgd_classifier':
      return 'logistic_regression';
    case 'decision_tree_classifier':
    case 'decision_tree_regressor':
      return 'decision_tree';
    case 'random_forest_classifier':
    case 'random_forest_regressor':
    case 'extra_trees_classifier':
    case 'extra_trees_regressor':
    case 'gradient_boosting_classifier':
    case 'gradient_boosting_regressor':
    case 'hist_gradient_boosting_classifier':
    case 'hist_gradient_boosting_regressor':
    case 'bagging_classifier':
    case 'bagging_regressor':
    case 'adaboost_classifier':
    case 'adaboost_regressor':
    case 'voting_classifier':
    case 'voting_regressor':
    case 'stacking_classifier':
    case 'stacking_regressor':
      return 'random_forest';
    case 'naive_bayes':
    case 'multinomial_nb':
    case 'bernoulli_nb':
    case 'complement_nb':
    case 'gaussian_process_classifier':
      return 'naive_bayes';
    case 'knn_classifier':
    case 'knn_regressor':
    case 'radius_neighbors_classifier':
    case 'radius_neighbors_regressor':
      return 'knn';
    case 'svm_classifier':
    case 'linear_svc':
    case 'nu_svc':
    case 'svr_regressor':
    case 'linear_svr':
    case 'nu_svr':
      return 'svm';
    case 'linear_regression':
      return 'linear_regression';
    case 'ridge_regression':
    case 'lasso_regression':
    case 'elastic_net':
    case 'sgd_regressor':
      return 'ridge_regression';
    case 'kmeans':
      return 'kmeans';
    default:
      return taskType === 'classification' ? 'logistic_regression' : 'ridge_regression';
  }
}

/** Encodes numeric and low-cardinality categorical predictor columns cleanly; fits ONLY on reference trainRows. */
function buildCleanFeatureFrame(
  rawRows: Record<string, any>[],
  profile: ReturnType<typeof profileDatasetServerless>,
  targetColumn: string | null,
  selectedFeatures: string[] | null,
  handleDuplicates: boolean,
  fitSourceRows?: Record<string, any>[]
) {
  let rows = rawRows;
  if (handleDuplicates) {
    const seen = new Set<string>();
    rows = rawRows.filter((r) => {
      const k = JSON.stringify(r);
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }

  const candidateCols =
    selectedFeatures && selectedFeatures.length > 0
      ? selectedFeatures.filter((c) => c !== targetColumn)
      : [...profile.numericalColumns, ...profile.binaryColumns, ...profile.categoricalColumns].filter(
          (c) => c !== targetColumn && !profile.identifierColumns.includes(c) && !profile.datetimeColumns.includes(c)
        );

  const fitRows = fitSourceRows && fitSourceRows.length > 0 ? fitSourceRows : rows;
  const categoricalMappings: Record<string, Record<string, number>> = {};
  const medians: Record<string, number> = {};

  for (const col of candidateCols) {
    const isNumCol = profile.numericalColumns.includes(col);
    if (isNumCol) {
      const vals = fitRows.map((r) => Number(r[col])).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
      medians[col] = vals.length > 0 ? quantile(vals, 0.5) : 0;
    } else {
      const uniq = Array.from(new Set(fitRows.map((r) => String(r[col] ?? '')).filter((s) => s !== ''))).sort();
      const map: Record<string, number> = {};
      uniq.forEach((lbl, idx) => (map[lbl] = idx));
      categoricalMappings[col] = map;
      medians[col] = 0;
    }
  }

  const encodeRows = (input: Record<string, any>[]) =>
    input
      .filter((r) => !targetColumn || !isMissingVal(r[targetColumn]))
      .map((r) => {
        const out: Record<string, any> = {};
        for (const col of candidateCols) {
          const raw = r[col];
          if (categoricalMappings[col]) {
            out[col] = !isMissingVal(raw) ? (categoricalMappings[col][String(raw).trim()] ?? -1) : -1;
          } else {
            const num = Number(raw);
            out[col] = Number.isFinite(num) ? num : medians[col];
          }
        }
        if (targetColumn) out[targetColumn] = r[targetColumn];
        return out;
      });

  return {
    cleanRows: encodeRows(rows),
    encodeRows,
    features: candidateCols,
    categoricalMappings,
    medians,
  };
}

/** Computes real holdout permutation feature importance on cleanRows slice. */
function computeHoldoutPermutationImportance(
  artifact: MLModelArtifact,
  holdoutRows: Record<string, any>[],
  features: string[],
  targetColumn: string,
  taskType: 'classification' | 'regression'
): { feature: string; importance: number }[] {
  if (holdoutRows.length < 6 || features.length === 0) {
    return features.map((f) => ({ feature: f, importance: roundTo(1 / Math.max(1, features.length), 4) }));
  }

  const evalRows =
    holdoutRows.length > 140
      ? holdoutRows.filter((_, i) => i % Math.ceil(holdoutRows.length / 140) === 0)
      : holdoutRows;

  const scoreFn = (rowsSubset: Record<string, any>[]) => {
    if (taskType === 'classification') {
      let ok = 0;
      for (const r of rowsSubset) {
        const pred = String(predictSample(artifact, r as Record<string, number>).prediction);
        if (pred === String(r[targetColumn])) ok++;
      }
      return ok / rowsSubset.length;
    }
    const acts = rowsSubset.map((r) => Number(r[targetColumn]) || 0);
    const meanY = acts.reduce((a, b) => a + b, 0) / acts.length;
    let sse = 0;
    let sst = 0;
    for (let i = 0; i < rowsSubset.length; i++) {
      const p = Number(predictSample(artifact, rowsSubset[i] as Record<string, number>).prediction) || 0;
      sse += Math.pow(acts[i] - p, 2);
      sst += Math.pow(acts[i] - meanY, 2);
    }
    return sst > 0 ? 1 - sse / sst : 0;
  };

  const baseScore = scoreFn(evalRows);
  const rawDrops = features.map((f, fIdx) => {
    const colVals = evalRows.map((r) => r[f]);
    const rotated = evalRows.map((r, i) => ({
      ...r,
      [f]: colVals[(i + 7 + fIdx) % colVals.length],
    }));
    const permScore = scoreFn(rotated);
    return Math.max(0.0001, baseScore - permScore);
  });

  const sumDrop = rawDrops.reduce((a, b) => a + b, 0) || 1;
  return features
    .map((f, idx) => ({ feature: f, importance: roundTo(rawDrops[idx] / sumDrop, 4) }))
    .sort((a, b) => b.importance - a.importance);
}

/** Builds local interventional feature attribution explanations compatible with ExplainabilityPanel. */
function buildServerlessLocalExplanations(
  artifact: MLModelArtifact,
  holdoutRows: Record<string, any>[],
  medians: Record<string, number>,
  featImp: { feature: string; importance: number }[],
  targetColumn: string,
  taskType: 'classification' | 'regression'
) {
  const topFeats = featImp.slice(0, 6).map((f) => f.feature);
  const samplePool = holdoutRows.slice(0, 120);
  if (samplePool.length === 0 || topFeats.length === 0) {
    return { baseValue: 0, individualExplanations: [], beeswarmSample: [] };
  }

  const medianBaselineRow: Record<string, number> = { ...medians };
  const getScalarOutput = (res: { prediction: any; confidence?: number }, refLabel?: string): number => {
    if (taskType === 'regression') {
      const n = Number(res.prediction);
      return Number.isFinite(n) ? n : 0;
    }
    const conf = typeof res.confidence === 'number' ? res.confidence : 0.75;
    if (refLabel !== undefined) {
      return String(res.prediction) === refLabel ? conf : 1 - conf;
    }
    return conf;
  };

  const medianPred = predictSample(artifact, medianBaselineRow);
  const baseValue =
    taskType === 'regression'
      ? roundTo(Number(medianPred.prediction) || 0, 4)
      : roundTo(samplePool.reduce((s, r) => s + getScalarOutput(predictSample(artifact, r as Record<string, number>)), 0) / samplePool.length, 4);

  const scored = samplePool.map((row, idx) => {
    const res = predictSample(artifact, row as Record<string, number>);
    const sortKey =
      taskType === 'regression'
        ? Number(res.prediction) || 0
        : (res.confidence ?? 0.5) * (String(res.prediction) === String(row[targetColumn]) ? 1 : -1);
    return { idx, row, res, sortKey };
  });
  scored.sort((a, b) => a.sortKey - b.sortKey);

  const pickIndices = Array.from(
    new Set([0, Math.floor(scored.length / 2), Math.max(0, scored.length - 1)])
  );

  const individualExplanations = pickIndices.map((sIdx) => {
    const item = scored[sIdx];
    const predRaw = item.res.prediction;
    const predLabel =
      taskType === 'regression' && Number.isFinite(Number(predRaw))
        ? roundTo(Number(predRaw), 4)
        : String(predRaw);
    const fullScore = getScalarOutput(item.res, String(predRaw));

    const contribs = topFeats.map((fname) => {
      const masked = { ...item.row, [fname]: medians[fname] ?? 0 };
      const maskedRes = predictSample(artifact, masked as Record<string, number>);
      const maskedScore = getScalarOutput(maskedRes, String(predRaw));
      let delta = fullScore - maskedScore;
      if (Math.abs(delta) < 1e-6 && artifact.weights) {
        const fPos = artifact.features.indexOf(fname);
        if (fPos >= 0) {
          const zDiff =
            ((Number(item.row[fname]) || 0) - (medians[fname] ?? 0)) /
            (artifact.scaler?.stds?.[fPos] || 1);
          delta = artifact.weights[fPos] * zDiff;
        }
      }
      return {
        feature: fname,
        value: roundTo(Number(item.row[fname]) || 0, 4),
        shapContribution: roundTo(delta, 5),
        direction: delta >= 0 ? 'positive' : 'negative',
      };
    });
    contribs.sort((a, b) => Math.abs(b.shapContribution) - Math.abs(a.shapContribution));

    const netShift = roundTo(contribs.reduce((s, c) => s + c.shapContribution, 0), 4);
    const topPos = contribs.find((c) => c.shapContribution > 0);
    const topNeg = contribs.find((c) => c.shapContribution < 0);
    let explanation = `Predicted ${predLabel} (actual ${item.row[targetColumn]}, net attribution shift ${netShift >= 0 ? '+' : ''}${netShift}).`;
    if (topPos) explanation += ` Raised primarily by '${topPos.feature}' (${topPos.value}).`;
    if (topNeg) explanation += ` Offset downward by '${topNeg.feature}' (${topNeg.value}).`;

    return {
      sampleIndex: item.idx + 1,
      predictedOutput: predLabel,
      actual: item.row[targetColumn],
      baseValue,
      netShapSum: netShift,
      topContributions: contribs,
      explanation,
    };
  });

  // Compact 12-row beeswarm sample across top 5 features
  const swarmFeats = topFeats.slice(0, 5);
  const swarmRows = scored.filter((_, i) => i % Math.max(1, Math.floor(scored.length / 12)) === 0).slice(0, 12);
  const beeswarmSample: { feature: string; featureValue: number; shapValue: number; normalizedValue: number }[] = [];
  for (const fname of swarmFeats) {
    const vals = swarmRows.map((s) => Number(s.row[fname]) || 0);
    const minV = Math.min(...vals);
    const span = Math.max(1e-6, Math.max(...vals) - minV);
    for (let rIdx = 0; rIdx < swarmRows.length; rIdx++) {
      const s = swarmRows[rIdx];
      const fullS = getScalarOutput(s.res, String(s.res.prediction));
      const maskedRes = predictSample(artifact, { ...s.row, [fname]: medians[fname] ?? 0 } as Record<string, number>);
      const delta = fullS - getScalarOutput(maskedRes, String(s.res.prediction));
      beeswarmSample.push({
        feature: fname,
        featureValue: roundTo(vals[rIdx], 4),
        shapValue: roundTo(delta, 5),
        normalizedValue: roundTo((vals[rIdx] - minV) / span, 3),
      });
    }
  }

  return { baseValue, individualExplanations, beeswarmSample };
}

/** Computes real standardized 2D PCA projection on numeric matrix. */
function computePca2D(rows: Record<string, any>[], features: string[]) {
  const n = rows.length;
  const d = features.length;
  if (n < 3 || d < 2) return { points: [] as { x: number; y: number }[], explainedVariancePerComponent: [1, 0], pc1: [] as number[], pc2: [] as number[] };

  const X = rows.map((r) => features.map((f) => Number(r[f]) || 0));
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);
  for (let j = 0; j < d; j++) {
    means[j] = X.reduce((s, r) => s + r[j], 0) / n;
    const v = X.reduce((s, r) => s + Math.pow(r[j] - means[j], 2), 0) / Math.max(1, n - 1);
    stds[j] = Math.sqrt(v) || 1;
  }
  const Z = X.map((r) => r.map((v, j) => (v - means[j]) / stds[j]));
  const Zmat = new Matrix(Z);
  const cov = Zmat.transpose().mmul(Zmat).div(Math.max(1, n - 1));
  const eig = new EigenvalueDecomposition(cov, { assumeSymmetric: true });
  const vals = eig.realEigenvalues;
  const vecs = eig.eigenvectorMatrix;
  const order = Array.from({ length: d }, (_, i) => i).sort((a, b) => vals[b] - vals[a]);
  const totalVar = vals.reduce((s, v) => s + Math.max(0, v), 0) || 1;
  const ev = order.slice(0, Math.min(5, d)).map((idx) => roundTo(Math.max(0, vals[idx]) / totalVar, 4));

  const pc1Idx = order[0] ?? 0;
  const pc2Idx = order[1] ?? order[0] ?? 0;
  const pc1Vec = vecs.getColumn(pc1Idx);
  const pc2Vec = vecs.getColumn(pc2Idx);

  const points = Z.map((z) => ({
    x: roundTo(z.reduce((s, v, j) => s + v * pc1Vec[j], 0), 4),
    y: roundTo(z.reduce((s, v, j) => s + v * pc2Vec[j], 0), 4),
  }));

  // Compute real neighborhood trustworthiness (Venna-Kaski) on up to 150 sampled points
  const kNN = Math.max(2, Math.min(5, Math.floor(n / 4)));
  const strideT = Math.max(1, Math.floor(n / 150));
  const subZ: number[][] = [];
  const subP: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i += strideT) {
    subZ.push(Z[i]);
    subP.push(points[i]);
  }
  const m = subZ.length;
  let trust = 0;
  if (m > kNN + 2 && kNN >= 1) {
    let penalty = 0;
    for (let i = 0; i < m; i++) {
      const origDists = subZ
        .map((r, j) => ({ j, d: r.reduce((s, v, f) => s + Math.pow(v - subZ[i][f], 2), 0) }))
        .filter((x) => x.j !== i)
        .sort((a, b) => a.d - b.d);
      const lowDists = subP
        .map((p, j) => ({ j, d: Math.pow(p.x - subP[i].x, 2) + Math.pow(p.y - subP[i].y, 2) }))
        .filter((x) => x.j !== i)
        .sort((a, b) => a.d - b.d);
      const origRank = new Map<number, number>();
      origDists.forEach((x, r) => origRank.set(x.j, r + 1));
      const origTop = new Set(origDists.slice(0, kNN).map((x) => x.j));
      for (const item of lowDists.slice(0, kNN)) {
        if (!origTop.has(item.j)) {
          penalty += Math.max(0, (origRank.get(item.j) || kNN + 1) - kNN);
        }
      }
    }
    const norm = m * kNN * (2 * m - 3 * kNN - 1);
    trust = norm > 0 ? Math.max(0, Math.min(1, 1 - (2 / norm) * penalty)) : 1;
  }

  return { points, explainedVariancePerComponent: ev, pc1: pc1Vec, pc2: pc2Vec, trustworthiness: roundTo(trust, 3) };
}

export function runServerlessAutoMlTraining(params: {
  jobId: string;
  rows: Record<string, any>[];
  datasetName: string;
  researchObjective?: string;
  taskOverride?: string | null;
  targetOverride?: string | null;
  timeColumn?: string | null;
  primaryMetric?: string;
  computeBudget?: string;
  selectedAlgorithms?: string[] | null;
  selectedFeatures?: string[] | null;
  preprocessingOptions?: Record<string, any>;
}) {
  const {
    jobId,
    rows,
    datasetName,
    researchObjective = '',
    taskOverride = null,
    targetOverride = null,
    timeColumn = null,
    primaryMetric: metricOverride = '',
    computeBudget = 'balanced',
    selectedAlgorithms = null,
    selectedFeatures = null,
    preprocessingOptions = {},
  } = params;

  const profile = profileDatasetServerless(rows, targetOverride);
  const taskDetection = detectTasksServerless(profile, researchObjective, taskOverride, targetOverride);
  const taskType = taskDetection.detectedTask;
  const targetCol = targetOverride !== undefined && targetOverride !== null ? targetOverride : taskDetection.recommendedTarget || null;
  const primaryMetric = metricOverride || taskDetection.recommendedPrimaryMetric || 'accuracy';
  const algoRec = recommendAlgorithmsServerless(profile, taskType, targetCol, computeBudget, selectedAlgorithms);
  const chosenAlgos = algoRec.recommended;
  const manualMap: Record<string, Record<string, any>> = (preprocessingOptions?.manualHyperparameters as Record<string, any>) || {};
  const handleDuplicates = preprocessingOptions.handleDuplicates !== false;
  const kFolds = Math.min(5, Math.max(2, Number(preprocessingOptions.kFolds || 5)));

  // Split supervised cohorts BEFORE fitting numeric medians or categorical mappings to eliminate leakage
  const usableRawRows = (() => {
    let base = rows;
    if (handleDuplicates) {
      const seen = new Set<string>();
      base = rows.filter((r) => {
        const k = JSON.stringify(r);
        if (seen.has(k)) return false;
        seen.add(k);
        return true;
      });
    }
    if ((taskType === 'classification' || taskType === 'regression') && targetCol) {
      return base.filter((r) => !isMissingVal(r[targetCol]));
    }
    return base;
  })();

  let fitRefRows = usableRawRows;
  let preHoldoutRows: Record<string, any>[] = [];
  if ((taskType === 'classification' || taskType === 'regression') && targetCol && usableRawRows.length >= 10) {
    const rawSplit =
      taskType === 'classification'
        ? stratifiedTrainTestSplit(usableRawRows, (r) => r[targetCol], 0.25, 42)
        : trainTestSplit(usableRawRows, 0.25, 42);
    fitRefRows = rawSplit.train;
    preHoldoutRows = rawSplit.test;
  }

  const { cleanRows, encodeRows, features, categoricalMappings, medians } = buildCleanFeatureFrame(
    usableRawRows,
    profile,
    taskType === 'clustering' || taskType === 'dimensionality_reduction' || taskType === 'time_series' || taskType === 'association_rule_mining'
      ? null
      : targetCol,
    selectedFeatures,
    false,
    fitRefRows
  );

  if (cleanRows.length < 10 && taskType !== 'association_rule_mining') {
    throw new Error(`Dataset needs at least 10 complete rows for AutoML training (${cleanRows.length} usable).`);
  }

  const preprocessingPlan = {
    numericFeatures: features.filter((f) => !categoricalMappings[f]),
    categoricalFeatures: features.filter((f) => Boolean(categoricalMappings[f])),
    inputColumns: features,
    deduplicated: handleDuplicates,
    imputation: 'Median (Numeric) + Mode Index (Categorical) fit on train split',
    scaling: 'Z-Score StandardScaler (training-fold only)',
  };

  const effectiveKFolds = cleanRows.length > 2000 ? Math.min(3, kFolds) : kFolds;

  let splitMeta: Record<string, any> = {
    splitStrategy: '75/25 Stratified Holdout (Seed=42)',
    cvStrategy: `${effectiveKFolds}-Fold Cross-Validation`,
  };
  const leaderboard: any[] = [];
  const artifactsMap: Record<string, any> = {};

  const stratifiedCapRows = (source: Record<string, any>[], targetKey: string | null, cap: number) => {
    if (source.length <= cap) return source;
    if (!targetKey) {
      const step = source.length / cap;
      const out: Record<string, any>[] = [];
      for (let i = 0; i < cap; i++) out.push(source[Math.floor(i * step)]);
      return out;
    }
    const groups = new Map<string, Record<string, any>[]>();
    for (const r of source) {
      const k = String(r[targetKey] ?? '');
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k)!.push(r);
    }
    const out: Record<string, any>[] = [];
    for (const bucket of groups.values()) {
      const quota = Math.max(2, Math.round((bucket.length / source.length) * cap));
      if (bucket.length <= quota) {
        out.push(...bucket);
      } else {
        const step = bucket.length / quota;
        for (let i = 0; i < quota; i++) out.push(bucket[Math.floor(i * step)]);
      }
    }
    return out;
  };

  const buildClassificationReportFromCm = (cmPayload: any) => {
    if (!cmPayload || !Array.isArray(cmPayload.labels) || !Array.isArray(cmPayload.matrix)) return null;
    const lbls: string[] = cmPayload.labels.map(String);
    const mat: number[][] = cmPayload.matrix;
    const perClass: any[] = [];
    let totalSupport = 0;
    for (let i = 0; i < lbls.length; i++) {
      const rowSum = (mat[i] || []).reduce((a, b) => a + (Number(b) || 0), 0);
      totalSupport += rowSum;
    }
    const safeTotal = totalSupport || 1;
    let wPrec = 0;
    let wRec = 0;
    let wF1 = 0;
    for (let i = 0; i < lbls.length; i++) {
      const rowSum = (mat[i] || []).reduce((a, b) => a + (Number(b) || 0), 0);
      let colSum = 0;
      for (let r = 0; r < lbls.length; r++) colSum += Number(mat[r]?.[i] || 0);
      const tp = Number(mat[i]?.[i] || 0);
      const precision = colSum > 0 ? tp / colSum : 0;
      const recall = rowSum > 0 ? tp / rowSum : 0;
      const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
      perClass.push({
        label: lbls[i],
        precision: roundTo(precision, 4),
        recall: roundTo(recall, 4),
        f1Score: roundTo(f1Score, 4),
        support: rowSum,
      });
      wPrec += precision * rowSum;
      wRec += recall * rowSum;
      wF1 += f1Score * rowSum;
    }
    const nCls = Math.max(1, perClass.length);
    return {
      perClass,
      macroAvg: {
        precision: roundTo(perClass.reduce((s, r) => s + r.precision, 0) / nCls, 4),
        recall: roundTo(perClass.reduce((s, r) => s + r.recall, 0) / nCls, 4),
        f1Score: roundTo(perClass.reduce((s, r) => s + r.f1Score, 0) / nCls, 4),
        support: totalSupport,
      },
      weightedAvg: {
        precision: roundTo(wPrec / safeTotal, 4),
        recall: roundTo(wRec / safeTotal, 4),
        f1Score: roundTo(wF1 / safeTotal, 4),
        support: totalSupport,
      },
    };
  };

  if (taskType === 'classification' || taskType === 'regression') {
    if (!targetCol) throw new Error(`A valid target column is required for ${taskType}.`);
    if (features.length === 0) throw new Error('No numeric/categorical predictor columns remain after excluding target and IDs.');

    const holdoutRows = preHoldoutRows.length >= 6 ? encodeRows(preHoldoutRows) : cleanRows.slice(-Math.max(6, Math.floor(cleanRows.length * 0.25)));
    const permHoldoutSample = stratifiedCapRows(holdoutRows.length >= 6 ? holdoutRows : cleanRows, targetCol, 450);
    const cvSampleRows = cleanRows.length > 6000 ? stratifiedCapRows(cleanRows, targetCol, 4500) : cleanRows;
    const trainEvalRows = cleanRows.length > 10000 ? stratifiedCapRows(cleanRows, targetCol, 9000) : cleanRows;

    for (const algoMeta of chosenAlgos) {
      const t0 = Date.now();
      const mlAlgo = mapCatalogIdToMlEngine(algoMeta.id, taskType);
      const hp = { ...(manualMap[algoMeta.id] || {}), seed: 42, testRatio: 0.25 };
      const trained = trainModel(trainEvalRows, taskType, mlAlgo, features, targetCol, hp);
      const cv = crossValidateModel(
        cvSampleRows,
        taskType,
        mlAlgo,
        features,
        targetCol,
        Math.min(effectiveKFolds, Math.max(2, Math.floor(cvSampleRows.length / 8))),
        42,
        primaryMetric
      );

      const featImp = computeHoldoutPermutationImportance(
        trained.artifact,
        permHoldoutSample,
        features,
        targetCol,
        taskType
      );
      const localExplain = buildServerlessLocalExplanations(
        trained.artifact,
        permHoldoutSample,
        medians,
        featImp,
        targetCol,
        taskType
      );

      const m: Record<string, any> = { ...trained.metrics, targetColumn: targetCol };
      const charts: Record<string, any> = {};

      if (taskType === 'classification') {
        splitMeta.classLabels = trained.artifact.classes?.map(String) || [];
        charts.confusionMatrix = m.confusionMatrix;
        charts.rocCurve = m.rocCurve;
        m.classificationReport = buildClassificationReportFromCm(m.confusionMatrix);

        // Compute real PR points if binary probabilities exist, sampled cleanly to <= 45 points
        if (Array.isArray(m.testPredictions) && m.confusionMatrix?.labels?.length === 2) {
          const posLbl = String(m.confusionMatrix.labels[1]);
          const preds = m.testPredictions.filter((p: any) => typeof p.probability === 'number');
          const totalPos = preds.filter((p: any) => p.actual === posLbl).length || 1;
          const sorted = [...preds].sort((a: any, b: any) => b.probability - a.probability);
          let tp = 0;
          let fp = 0;
          let prAucSum = 0;
          let prevRecall = 0;
          const rawPrCurve: { recall: number; precision: number; threshold: number }[] = [];
          for (const item of sorted) {
            if (item.actual === posLbl) tp++;
            else fp++;
            const rec = tp / totalPos;
            const prec = tp / (tp + fp);
            prAucSum += (rec - prevRecall) * prec;
            prevRecall = rec;
            rawPrCurve.push({ recall: roundTo(rec, 4), precision: roundTo(prec, 4), threshold: item.probability });
          }
          const prStep = Math.max(1, Math.floor(rawPrCurve.length / 40));
          const prCurve = rawPrCurve.filter((_, idx) => idx % prStep === 0 || idx === rawPrCurve.length - 1);
          m.prAuc = roundTo(prAucSum, 4);
          charts.prCurve = prCurve;
        }
        if (Array.isArray(m.testPredictions) && m.testPredictions.length > 60) {
          m.testPredictions = m.testPredictions.slice(0, 60);
        }
      } else {
        // Compute genuine regression holdout scatter & residuals directly from serialized model artifact
        const actualVsPredicted = holdoutRows.slice(0, 120).map((r) => {
          const act = Number(r[targetCol]) || 0;
          const pred = Number(predictSample(trained.artifact, r as Record<string, number>).prediction) || 0;
          return { actual: roundTo(act, 4), predicted: roundTo(pred, 4) };
        });
        charts.actualVsPredicted = actualVsPredicted;
        charts.residualPlot = actualVsPredicted.map((p) => ({
          predicted: p.predicted,
          residual: roundTo(p.actual - p.predicted, 4),
        }));
      }

      const durationMs = Math.max(12, Date.now() - t0);
      let primaryVal = 0;
      if (taskType === 'classification') {
        if (primaryMetric === 'accuracy') primaryVal = m.accuracy ?? 0;
        else if (primaryMetric === 'roc_auc') primaryVal = m.rocAuc ?? m.accuracy ?? 0;
        else if (primaryMetric === 'pr_auc') primaryVal = m.prAuc ?? m.f1Score ?? 0;
        else if (primaryMetric === 'balanced_accuracy') primaryVal = m.balancedAccuracy ?? m.accuracy ?? 0;
        else if (primaryMetric === 'log_loss') primaryVal = m.logLoss ?? 0;
        else primaryVal = m.f1Score ?? m.accuracy ?? 0;
      } else {
        if (primaryMetric === 'rmse') primaryVal = m.rmse ?? 0;
        else if (primaryMetric === 'mae') primaryVal = m.mae ?? 0;
        else if (primaryMetric === 'mse') primaryVal = m.mse ?? 0;
        else primaryVal = m.r2 ?? 0;
      }

      const serializedPayload = {
        kind: 'ts_automl_v1',
        algorithmId: algoMeta.id,
        algorithmLabel: algoMeta.name,
        taskType,
        targetColumn: targetCol,
        inputColumns: features,
        categoricalMappings,
        medians,
        artifact: trained.artifact,
      };
      const artifactKey = `${jobId}_${algoMeta.id}`;
      artifactsMap[artifactKey] = serializedPayload;

      leaderboard.push({
        id: artifactKey,
        algorithm: algoMeta.id,
        algorithmLabel: algoMeta.name,
        primaryMetric,
        validationScore: roundTo(cv.meanMetric, 4),
        testScore: roundTo(primaryVal, 4),
        cvMean: roundTo(cv.meanMetric, 4),
        cvStd: roundTo(cv.stdMetric, 4),
        cvScores: cv.foldScores,
        hyperparameters: { engine: 'typescript-serverless', seed: 42, testRatio: 0.25 },
        metrics: m,
        featureImportance: featImp,
        explainability: {
          supported: true,
          method: 'Holdout Permutation Attribution',
          baseValue: localExplain.baseValue,
          narrative: `Top predictor for ${targetCol} under ${algoMeta.name} is "${featImp[0]?.feature || features[0]}" (${roundTo((featImp[0]?.importance || 0) * 100, 1)}% relative holdout impact).`,
          globalShap: featImp.map((fi) => ({ feature: fi.feature, normalizedImportance: fi.importance })),
          permutationImportance: featImp,
          beeswarmSample: localExplain.beeswarmSample,
          individualExplanations: localExplain.individualExplanations,
        },
        charts,
        limitations: [
          'Executed using TypeScript in-process ML runtime (Python gradient-boosting libraries excluded in serverless deployment).',
        ],
        trainingDurationMs: durationMs,
        inputColumns: features,
        serializedArtifact: serializedPayload,
      });
    }
  } else if (taskType === 'clustering') {
    const t0 = Date.now();
    const pca = computePca2D(cleanRows, features);
    const maxK = Math.min(6, Math.max(2, Math.floor(cleanRows.length / 4)));
    const kSweep: { k: number; silhouette: number }[] = [];
    let bestModel: any = null;
    let bestSil = -2;

    const Xnum = cleanRows.map((r) => features.map((f) => Number(r[f]) || 0));
    const n = Xnum.length;
    const d = features.length;
    const means = features.map((_, j) => Xnum.reduce((s, r) => s + r[j], 0) / n);
    const stds = features.map((_, j) => Math.sqrt(Xnum.reduce((s, r) => s + Math.pow(r[j] - means[j], 2), 0) / Math.max(1, n - 1)) || 1);
    const Z = Xnum.map((r) => r.map((v, j) => (v - means[j]) / stds[j]));

    for (let k = 2; k <= maxK; k++) {
      const trained = trainModel(cleanRows, 'clustering', 'kmeans', features, undefined, { k, seed: 42 });
      const cents = trained.artifact.centroids || [];
      const labels = Z.map((z) => {
        let best = 0;
        let minD = Infinity;
        cents.forEach((c, idx) => {
          const dist = c.reduce((s, cv, j) => s + Math.pow(z[j] - cv, 2), 0);
          if (dist < minD) {
            minD = dist;
            best = idx;
          }
        });
        return best;
      });
      // Compute genuine sample silhouette score on up to 180 points
      const cap = Math.min(n, 180);
      let silSum = 0;
      for (let i = 0; i < cap; i++) {
        const own = labels[i];
        const clusterDists = new Map<number, number[]>();
        for (let j = 0; j < cap; j++) {
          if (i === j) continue;
          const dist = Math.sqrt(Z[i].reduce((s, v, colIdx) => s + Math.pow(v - Z[j][colIdx], 2), 0));
          const arr = clusterDists.get(labels[j]) || [];
          arr.push(dist);
          clusterDists.set(labels[j], arr);
        }
        const ownArr = clusterDists.get(own) || [];
        const a = ownArr.length > 0 ? ownArr.reduce((s, v) => s + v, 0) / ownArr.length : 0;
        let b = Infinity;
        for (const [cid, arr] of clusterDists.entries()) {
          if (cid === own || arr.length === 0) continue;
          const meanOther = arr.reduce((s, v) => s + v, 0) / arr.length;
          if (meanOther < b) b = meanOther;
        }
        if (!Number.isFinite(b)) b = a;
        const sil = Math.max(a, b) > 0 ? (b - a) / Math.max(a, b) : 0;
        silSum += sil;
      }
      const meanSil = roundTo(silSum / cap, 4);
      kSweep.push({ k, silhouette: meanSil });
      if (meanSil > bestSil) {
        bestSil = meanSil;
        bestModel = { k, trained, labels, meanSil };
      }
    }

    const artifactKey = `${jobId}_kmeans`;
    const serializedPayload = {
      kind: 'ts_automl_v1',
      algorithmId: 'kmeans',
      algorithmLabel: `K-Means Clustering (K=${bestModel.k})`,
      taskType,
      targetColumn: null,
      inputColumns: features,
      categoricalMappings,
      medians,
      artifact: bestModel.trained.artifact,
    };
    artifactsMap[artifactKey] = serializedPayload;

    leaderboard.push({
      id: artifactKey,
      algorithm: 'kmeans',
      algorithmLabel: `K-Means Clustering (K=${bestModel.k})`,
      primaryMetric: 'silhouette',
      validationScore: bestModel.meanSil,
      testScore: bestModel.meanSil,
      cvMean: bestModel.meanSil,
      cvStd: 0,
      cvScores: [bestModel.meanSil],
      hyperparameters: { k: bestModel.k, seed: 42 },
      metrics: {
        silhouetteScore: bestModel.meanSil,
        inertia: roundTo(bestModel.trained.metrics.inertia || 0, 2),
        nClusters: bestModel.k,
      },
      featureImportance: features.map((f, j) => ({ feature: f, importance: roundTo(Math.abs(pca.pc1[j] || 0), 4) })),
      explainability: {
        method: 'PCA Variance Contribution',
        narrative: `Selected K=${bestModel.k} maximizing mean Euclidean silhouette score (${bestModel.meanSil}).`,
      },
      charts: {
        kSweep,
        clusterScatter2D: pca.points.slice(0, 250).map((pt, i) => ({ x: pt.x, y: pt.y, cluster: bestModel.labels[i] })),
      },
      limitations: ['Unsupervised clustering metric evaluated on standardized Euclidean distances.'],
      trainingDurationMs: Math.max(15, Date.now() - t0),
      inputColumns: features,
      serializedArtifact: serializedPayload,
    });
  } else if (taskType === 'dimensionality_reduction') {
    const t0 = Date.now();
    const pca = computePca2D(cleanRows, features);
    const evSum = roundTo((pca.explainedVariancePerComponent[0] || 0) + (pca.explainedVariancePerComponent[1] || 0), 4);
    const artifactKey = `${jobId}_pca`;
    leaderboard.push({
      id: artifactKey,
      algorithm: 'pca',
      algorithmLabel: 'Principal Component Analysis (PCA)',
      primaryMetric: 'explained_variance',
      validationScore: evSum,
      testScore: evSum,
      cvMean: evSum,
      cvStd: 0,
      cvScores: [evSum],
      hyperparameters: { nComponents: Math.min(5, features.length) },
      metrics: {
        explainedVariance: evSum,
        explainedVariancePerComponent: pca.explainedVariancePerComponent,
        trustworthiness: pca.trustworthiness,
      },
      featureImportance: features.map((f, j) => ({ feature: f, importance: roundTo(Math.abs(pca.pc1[j] || 0), 4) })),
      explainability: { method: 'PC1 Eigen-Loadings', narrative: `Top two orthogonal components explain ${(evSum * 100).toFixed(1)}% total standardized variance.` },
      charts: {
        embedding2D: pca.points.slice(0, 250).map((pt, i) => ({ x: pt.x, y: pt.y, label: targetCol ? String(rows[i]?.[targetCol] ?? '') : '' })),
      },
      limitations: ['PCA captures linear orthogonal variance directions.'],
      trainingDurationMs: Math.max(10, Date.now() - t0),
      inputColumns: features,
    });
  } else if (taskType === 'anomaly_detection') {
    const t0 = Date.now();
    const pca = computePca2D(cleanRows, features);
    const X = cleanRows.map((r) => features.map((f) => Number(r[f]) || 0));
    const n = X.length;
    const means = features.map((_, j) => X.reduce((s, r) => s + r[j], 0) / n);
    const stds = features.map((_, j) => Math.sqrt(X.reduce((s, r) => s + Math.pow(r[j] - means[j], 2), 0) / Math.max(1, n - 1)) || 1);
    const scores = X.map((r) => Math.sqrt(r.reduce((s, v, j) => s + Math.pow((v - means[j]) / stds[j], 2), 0) / Math.max(1, features.length)));
    const sortedS = [...scores].sort((a, b) => a - b);
    const cutoff = quantile(sortedS, 0.92);
    const flags = scores.map((sc) => (sc >= cutoff ? 1 : 0));
    const anomCount = flags.filter((f) => f === 1).length;
    const meanAnom = scores.filter((_, i) => flags[i] === 1).reduce((a, b) => a + b, 0) / Math.max(1, anomCount);
    const meanNorm = scores.filter((_, i) => flags[i] === 0).reduce((a, b) => a + b, 0) / Math.max(1, n - anomCount);
    const contrast = roundTo(meanAnom / Math.max(0.01, meanNorm), 3);

    leaderboard.push({
      id: `${jobId}_zscore_isolation`,
      algorithm: 'zscore_isolation',
      algorithmLabel: 'Multivariate Z-Score Isolation Detector',
      primaryMetric: 'silhouette',
      validationScore: contrast,
      testScore: contrast,
      cvMean: contrast,
      cvStd: 0,
      cvScores: [contrast],
      hyperparameters: { quantileThreshold: 0.92 },
      metrics: {
        anomalyCount: anomCount,
        anomalyRate: roundTo(anomCount / n, 4),
        scoreContrast: contrast,
      },
      featureImportance: features.map((f) => ({ feature: f, importance: roundTo(1 / features.length, 4) })),
      explainability: { method: 'Standardized Z-Distance', narrative: `Flagged ${anomCount} extreme multivariate records (92nd percentile Z-distance >= ${cutoff.toFixed(2)}).` },
      charts: {
        anomalyScatter2D: pca.points.slice(0, 250).map((pt, i) => ({ x: pt.x, y: pt.y, anomaly: flags[i] })),
      },
      limitations: ['Threshold set at top 8% multivariate Z-distance unless labeled ground truth is verified.'],
      trainingDurationMs: Math.max(10, Date.now() - t0),
      inputColumns: features,
    });
  } else if (taskType === 'time_series') {
    const t0 = Date.now();
    const tgt = targetCol || profile.numericalColumns[0];
    const dtCol = timeColumn || profile.datetimeColumns[0];
    const ordered = [...rows]
      .filter((r) => Number.isFinite(Number(r[tgt])))
      .sort((a, b) => (dtCol ? Date.parse(String(a[dtCol])) - Date.parse(String(b[dtCol])) : 0));
    const series = ordered.map((r) => Number(r[tgt]));
    if (series.length < 12) throw new Error('Time-series forecasting requires at least 12 valid numerical steps.');

    const splitIdx = Math.max(8, Math.floor(series.length * 0.8));
    const trainS = series.slice(0, splitIdx);
    const testS = series.slice(splitIdx);

    // Holt double exponential smoothing (alpha=0.35, beta=0.15)
    let level = trainS[0];
    let trend = trainS.length > 1 ? trainS[1] - trainS[0] : 0;
    const alpha = 0.35;
    const beta = 0.15;
    for (let i = 1; i < trainS.length; i++) {
      const prevLevel = level;
      level = alpha * trainS[i] + (1 - alpha) * (level + trend);
      trend = beta * (level - prevLevel) + (1 - beta) * trend;
    }

    const preds = testS.map((_, h) => level + (h + 1) * trend);
    const residuals = testS.map((act, i) => act - preds[i]);
    const mse = residuals.reduce((s, r) => s + r * r, 0) / residuals.length;
    const rmse = roundTo(Math.sqrt(mse), 4);
    const mae = roundTo(residuals.reduce((s, r) => s + Math.abs(r), 0) / residuals.length, 4);
    const smape = roundTo(
      (testS.reduce((s, act, i) => s + (2 * Math.abs(act - preds[i])) / Math.max(1e-6, Math.abs(act) + Math.abs(preds[i])), 0) /
        testS.length) *
        100,
      2
    );

    const artifactKey = `${jobId}_exponential_smoothing`;
    const serializedPayload = {
      kind: 'ts_automl_v1',
      algorithmId: 'exponential_smoothing',
      algorithmLabel: 'Holt Linear Exponential Smoothing',
      taskType: 'time_series',
      targetColumn: tgt,
      inputColumns: [],
      holtState: { level, trend, rmse },
    };
    artifactsMap[artifactKey] = serializedPayload;

    leaderboard.push({
      id: artifactKey,
      algorithm: 'exponential_smoothing',
      algorithmLabel: 'Holt Linear Exponential Smoothing',
      primaryMetric,
      validationScore: rmse,
      testScore: primaryMetric === 'mae' ? mae : primaryMetric === 'smape' ? smape : rmse,
      cvMean: rmse,
      cvStd: 0,
      cvScores: [rmse],
      hyperparameters: { alpha, beta },
      metrics: { rmse, mae, smape },
      featureImportance: [{ feature: dtCol || 'Time Index', importance: 1 }],
      explainability: { method: 'Level + Trend Decomposition', narrative: `Holt smoothing estimates final level=${level.toFixed(2)}, slope=${trend.toFixed(3)} per step.` },
      charts: {
        forecastPlot: {
          history: trainS.slice(-60).map((actual) => ({ actual })),
          forecast: testS.map((actual, i) => ({
            actual,
            predicted: roundTo(preds[i], 4),
            lower: roundTo(preds[i] - 1.96 * rmse, 4),
            upper: roundTo(preds[i] + 1.96 * rmse, 4),
          })),
        },
        residualPlot: preds.map((predicted, i) => ({ predicted: roundTo(predicted, 4), residual: roundTo(residuals[i], 4) })),
      },
      limitations: ['Single-series Holt linear forecast evaluated on untouched final 20% chronological holdout.'],
      trainingDurationMs: Math.max(10, Date.now() - t0),
      inputColumns: [],
      serializedArtifact: serializedPayload,
    });
  } else if (taskType === 'association_rule_mining') {
    for (const algoMeta of chosenAlgos) {
      const t0 = Date.now();
      const mp = manualMap[algoMeta.id] || {};
      const minSup = Number(mp.min_support ?? 0.12);
      const minConf = Number(mp.min_confidence ?? 0.5);
      const minLift = Number(mp.min_lift ?? 1.05);
      const mined = runServerlessAssociationRules(rows, profile, minSup, minConf, minLift);
      const meanLift = mined.rules.length ? roundTo(mined.rules.reduce((s, r) => s + r.lift, 0) / mined.rules.length, 4) : 1;
      const maxLift = mined.rules.length ? roundTo(Math.max(...mined.rules.map((r) => r.lift)), 4) : 1;
      const meanConf = mined.rules.length ? roundTo(mined.rules.reduce((s, r) => s + r.confidence, 0) / mined.rules.length, 4) : 0;
      const meanSup = mined.rules.length ? roundTo(mined.rules.reduce((s, r) => s + r.support, 0) / mined.rules.length, 4) : 0;

      const score =
        primaryMetric === 'max_lift'
          ? maxLift
          : primaryMetric === 'mean_confidence'
          ? meanConf
          : primaryMetric === 'rule_count'
          ? mined.rules.length
          : meanLift;

      const artifactKey = `${jobId}_${algoMeta.id}`;
      const serializedPayload = {
        kind: 'ts_automl_v1',
        algorithmId: algoMeta.id,
        algorithmLabel: algoMeta.name,
        taskType,
        targetColumn: null,
        inputColumns: [],
        rules: mined.rules,
      };
      artifactsMap[artifactKey] = serializedPayload;

      leaderboard.push({
        id: artifactKey,
        algorithm: algoMeta.id,
        algorithmLabel: algoMeta.name,
        primaryMetric,
        validationScore: score,
        testScore: score,
        cvMean: null,
        cvStd: null,
        cvScores: [],
        hyperparameters: { min_support: minSup, min_confidence: minConf, min_lift: minLift },
        metrics: {
          ruleCount: mined.rules.length,
          frequentItemsetCount: mined.freqCount,
          meanSupport: meanSup,
          meanConfidence: meanConf,
          meanLift,
          maxLift,
          topRules: mined.rules.slice(0, 25),
        },
        featureImportance: mined.rules.slice(0, 12).map((r) => ({
          feature: r.ruleLabel,
          importance: roundTo(Math.min(1, r.lift / Math.max(1, maxLift)), 4),
        })),
        explainability: {
          supported: false,
          method: 'Symbolic Support / Confidence / Lift Audit',
          narrative: `Mined ${mined.rules.length} co-occurrence rules (mean lift=${meanLift}, mean confidence=${(meanConf * 100).toFixed(1)}%) across ${mined.transactionCount} transactions (${mined.mode}).`,
        },
        charts: {
          rulesScatter: mined.rules.slice(0, 60).map((r) => ({ x: r.support, y: r.confidence, lift: r.lift, label: r.ruleLabel })),
          topRules: mined.rules.slice(0, 20),
        },
        limitations: ['Association rule discovery reflects statistical co-occurrence without implying causal direction.'],
        trainingDurationMs: Math.max(8, Date.now() - t0),
        inputColumns: [],
        serializedArtifact: serializedPayload,
      });
    }
  }

  // Sort leaderboard cleanly: minimize error metrics (rmse, mae, mse, smape, log_loss, davies_bouldin), maximize others
  const lowerIsBetter = ['rmse', 'mae', 'mse', 'smape', 'log_loss', 'davies_bouldin'].includes(primaryMetric);
  leaderboard.sort((a, b) => {
    const sa = Number(a.testScore ?? a.validationScore ?? 0);
    const sb = Number(b.testScore ?? b.validationScore ?? 0);
    return lowerIsBetter ? sa - sb : sb - sa;
  });

  leaderboard.forEach((item, idx) => {
    item.rank = idx + 1;
    item.isRecommended = idx === 0;
  });

  const best = leaderboard[0];
  const runnerUp = leaderboard[1] || null;
  const bestScoreVal = Number(best.testScore ?? best.validationScore ?? 0);
  const runnerScoreVal = runnerUp ? Number(runnerUp.testScore ?? runnerUp.validationScore ?? 0) : null;
  const closeContest =
    runnerUp !== null &&
    runnerScoreVal !== null &&
    Math.abs(bestScoreVal - runnerScoreVal) <= (Math.abs(bestScoreVal) <= 1.5 ? 0.015 : Math.abs(bestScoreVal) * 0.02);
  const tradeoffSummary =
    closeContest && runnerUp
      ? `Close performance detected between ${best.algorithmLabel} (${best.testScore}) and ${runnerUp.algorithmLabel} (${runnerUp.testScore}). Compare latency (${best.trainingDurationMs} ms vs ${runnerUp.trainingDurationMs} ms) and interpretability before final deployment.`
      : null;

  const bestRecommendation = {
    recommendedModelId: best.id,
    recommendedAlgorithm: best.algorithm,
    recommendedLabel: best.algorithmLabel,
    primaryMetric,
    validationScore: best.validationScore,
    testScore: best.testScore,
    cvMean: best.cvMean,
    cvStd: best.cvStd,
    trainingDurationMs: best.trainingDurationMs,
    stabilityLabel: (best.cvStd ?? 0) <= 0.04 ? 'High CV Stability' : 'Moderate CV Variance',
    hyperparameters: best.hyperparameters,
    closeContest,
    closeTies: closeContest && runnerUp ? [runnerUp.algorithmLabel] : [],
    tradeoffSummary,
    runnerUp: runnerUp
      ? {
          algorithm: runnerUp.algorithm,
          algorithmLabel: runnerUp.algorithmLabel,
          testScore: runnerUp.testScore,
          validationScore: runnerUp.validationScore,
          cvStd: runnerUp.cvStd,
          trainingDurationMs: runnerUp.trainingDurationMs,
        }
      : null,
    reason: `Ranked #1 across ${leaderboard.length} evaluated candidate(s) (${primaryMetric.toUpperCase()} = ${best.testScore}).`,
    advantages: getCatalogAlgorithmById(best.algorithm)?.advantages || [
      `Outperformed ${Math.max(0, leaderboard.length - 1)} competing candidate(s) using leakage-free fold preprocessing.`,
      best.explainability?.narrative || 'Deterministic feature weights recorded cleanly.',
    ],
    limitations: best.limitations || ['Trained on current active dataset cohort.'],
    disclaimer: 'Evaluate external validation cohort before clinical or production deployment.',
  };

  const mdLines = [
    `# ResearchMate AutoML Scientific Report — ${datasetName}`,
    '',
    `- **Task Paradigm**: ${taskType}`,
    `- **Target Column**: ${targetCol || 'Unsupervised / Multivariate'}`,
    `- **Dataset Dimensions**: ${profile.rowCount} rows × ${profile.columnCount} columns (Quality: ${profile.qualityScore}/100)`,
    `- **Recommended Model**: ${best.algorithmLabel} (${primaryMetric.toUpperCase()} = ${best.testScore})`,
    '',
    '## Model Comparison Leaderboard',
    '| Rank | Model | CV / Val | Test Score |',
    '|---|---|---|---|',
    ...leaderboard.map((m) => `| #${m.rank} | ${m.algorithmLabel} | ${m.validationScore} | ${m.testScore} |`),
  ];

  const report = {
    title: `AutoML Benchmark Report — ${datasetName}`,
    markdown: mdLines.join('\n'),
    sections: [
      { title: '1. Dataset Summary', content: `Evaluated ${profile.rowCount} observations across ${profile.columnCount} columns.` },
      { title: '2. Recommended Model', content: bestRecommendation.reason },
    ],
  };

  return {
    jobId,
    status: 'completed',
    progressPct: 100,
    currentStage: 'AutoML pipeline completed cleanly',
    taskType,
    targetColumn: targetCol,
    primaryMetric,
    profile,
    taskDetection,
    algorithmRecommendation: algoRec,
    preprocessingPlan,
    splitMeta,
    bestRecommendation,
    leaderboard,
    report,
    artifactsMap,
  };
}

export function predictServerlessArtifact(
  serialized: any,
  records: Record<string, any>[] = [],
  horizonSteps = 12
) {
  if (!serialized) {
    throw new Error('Serialized AutoML artifact data is unavailable.');
  }

  if (serialized.taskType === 'time_series' && serialized.holtState) {
    const { level, trend, rmse = 0 } = serialized.holtState;
    const predictions = Array.from({ length: Math.max(1, horizonSteps) }, (_, i) => {
      const pred = roundTo(level + (i + 1) * trend, 4);
      return {
        step: i + 1,
        prediction: pred,
        lower: roundTo(pred - 1.96 * rmse, 4),
        upper: roundTo(pred + 1.96 * rmse, 4),
      };
    });
    const csvContent = ['step,prediction,lower,upper', ...predictions.map((p) => `${p.step},${p.prediction},${p.lower},${p.upper}`)].join('\n');
    return { predictions, summary: { count: predictions.length, taskType: 'time_series' }, csvContent };
  }

  if (serialized.taskType === 'association_rule_mining' && Array.isArray(serialized.rules)) {
    const rules = serialized.rules as any[];
    const predictions = rules.slice(0, 200).map((r, idx) => ({
      rowIndex: idx + 1,
      prediction: r.ruleLabel,
      confidence: r.confidence,
      explanation: `Support=${r.support}, Confidence=${r.confidence}, Lift=${r.lift}`,
    }));
    const csvContent = ['rowIndex,rule,support,confidence,lift', ...rules.map((r, i) => `${i + 1},"${String(r.ruleLabel).replace(/"/g, '""')}",${r.support},${r.confidence},${r.lift}`)].join('\n');
    return { predictions, summary: { count: rules.length, taskType: 'association_rule_mining' }, csvContent };
  }

  const artifact: MLModelArtifact = serialized.artifact;
  if (!artifact) {
    throw new Error('Model artifact does not contain executable inference weights.');
  }

  const inputCols: string[] = serialized.inputColumns || artifact.features || [];
  const catMaps: Record<string, Record<string, number>> = serialized.categoricalMappings || {};
  const medians: Record<string, number> = serialized.medians || {};

  if (!Array.isArray(records) || records.length === 0) {
    throw new Error('At least one input observation record is required for model prediction.');
  }
  const hasAnyFeatureValue = records.some(
    (rec) => rec && typeof rec === 'object' && inputCols.some((c) => !isMissingVal(rec[c]))
  );
  if (inputCols.length > 0 && !hasAnyFeatureValue) {
    throw new Error(
      `Prediction payload does not match any expected model features (${inputCols.slice(0, 6).join(', ')}).`
    );
  }

  const predictions = records.map((rec, idx) => {
    const numericInputs: Record<string, number> = {};
    for (const col of inputCols) {
      const raw = rec?.[col];
      if (catMaps[col]) {
        numericInputs[col] = !isMissingVal(raw) ? (catMaps[col][String(raw).trim()] ?? 0) : 0;
      } else {
        const n = Number(raw);
        numericInputs[col] = Number.isFinite(n) ? n : medians[col] ?? 0;
      }
    }
    const out = predictSample(artifact, numericInputs);
    return {
      rowIndex: idx + 1,
      prediction: out.prediction,
      confidence: out.confidence ?? null,
      explanation: out.explanation || '',
    };
  });

  const csvContent = [
    'rowIndex,prediction,confidence',
    ...predictions.map((p) => `${p.rowIndex},"${String(p.prediction).replace(/"/g, '""')}",${p.confidence ?? ''}`),
  ].join('\n');

  return {
    predictions,
    summary: { count: predictions.length, taskType: serialized.taskType },
    csvContent,
  };
}
