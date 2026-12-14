import * as d3 from 'd3';
import { Matrix, EigenvalueDecomposition } from 'ml-matrix';
import {
  calculateDescriptive,
  runCorrelation,
  runIndependentTTest,
  runLinearRegression,
  runOneWayANOVA,
} from '@/lib/stats-engine';
import { trainModel } from '@/lib/ml-engine';
import { JOURNAL_PRESETS, COLOR_PALETTES, JournalPreset, ColorPalette } from '@/lib/journal-presets';

export const RENDERER_VERSION = '2.0.0';

export type CanonicalChartType =
  | 'box_jitter'
  | 'grouped_bar_error'
  | 'bar'
  | 'pie_chart'
  | 'violin'
  | 'histogram_kde'
  | 'scatter_regression'
  | 'actual_vs_predicted'
  | 'line_graph'
  | 'roc_curve'
  | 'confusion_matrix'
  | 'pca_plot'
  | 'heatmap_corr'
  | 'heatmap'
  | 'volcano'
  | 'kaplan_meier'
  | 'forest_plot';

export interface MLEvaluationSnapshot {
  modelId?: string;
  modelName?: string;
  algorithm?: string;
  taskType?: string;
  targetColumn?: string;
  positiveClass?: string;
  negativeClass?: string;
  testSize?: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  specificity?: number;
  f1Score?: number;
  balancedAccuracy?: number;
  rocAuc?: number;
  r2?: number;
  rmse?: number;
  mae?: number;
  confusionMatrix?: {
    labels: string[];
    matrix: number[][];
    tp?: number;
    tn?: number;
    fp?: number;
    fn?: number;
    total?: number;
  };
  rocCurve?: { fpr: number; tpr: number; threshold: number }[];
  testPredictions?: { actual: string; predicted: string; probability?: number }[];
}

export interface ScientificFigureConfig {
  title?: string;
  xLabel?: string;
  yLabel?: string;
  unitX?: string;
  unitY?: string;
  width?: number;
  height?: number;
  showLegend?: boolean;
  showJitter?: boolean;
  showPoints?: boolean;
  showBracket?: boolean;
  pText?: string;
  errorBarType?: 'sem' | 'sd' | 'ci95';
  panelLabel?: string;
  pBracket?: {
    group1Idx: number;
    group2Idx: number;
    pValueText: string;
    yPos?: number;
  };
  volcanoCutoffs?: {
    pValCutoff: number;
    log2FcCutoff: number;
  };
  mlEvaluation?: MLEvaluationSnapshot;
  // Backward compatibility fields stored by older Figure Studio records
  rocData?: { fpr: number; tpr: number; threshold?: number }[];
  auc?: number;
  confusionMatrix?: {
    labels: string[];
    matrix: number[][];
    tp?: number;
    tn?: number;
    fp?: number;
    fn?: number;
    total?: number;
  };
}

export interface ColumnMappings {
  x?: string;
  y?: string;
  hue?: string;
  size?: string;
  yColumns?: string[];
  actualCol?: string;
  predictedCol?: string;
}

export interface FigureComputationResult {
  valid: boolean;
  error?: string;
  warnings: string[];
  normalizedType: CanonicalChartType;
  statistics: Record<string, any>;
  xLabelResolved: string;
  yLabelResolved: string;
  margin: { top: number; right: number; bottom: number; left: number };
  innerWidth: number;
  innerHeight: number;
  preset: JournalPreset;
  palette: ColorPalette;
  chart: any;
}

export function normalizeChartType(rawType: string): CanonicalChartType {
  switch ((rawType || '').toLowerCase()) {
    case 'box_plot':
    case 'box_jitter':
      return 'box_jitter';
    case 'grouped_bar':
    case 'grouped_bar_error':
      return 'grouped_bar_error';
    case 'bar_sem':
    case 'bar':
      return 'bar';
    case 'pie':
    case 'pie_chart':
    case 'donut':
      return 'pie_chart';
    case 'violin':
      return 'violin';
    case 'histogram':
    case 'histogram_kde':
      return 'histogram_kde';
    case 'scatter':
    case 'scatter_ols':
    case 'scatter_regression':
      return 'scatter_regression';
    case 'actual_vs_predicted':
    case 'predicted_vs_actual':
      return 'actual_vs_predicted';
    case 'line_trajectory':
    case 'line_graph':
      return 'line_graph';
    case 'roc_curve':
      return 'roc_curve';
    case 'confusion_matrix':
      return 'confusion_matrix';
    case 'pca_2d':
    case 'pca_biplot':
    case 'pca_plot':
      return 'pca_plot';
    case 'correlation_matrix':
    case 'heatmap_corr':
      return 'heatmap_corr';
    case 'heatmap_2d':
    case 'heatmap':
      return 'heatmap';
    case 'volcano':
      return 'volcano';
    case 'kaplan_meier':
      return 'kaplan_meier';
    case 'forest_plot':
      return 'forest_plot';
    default:
      return 'box_jitter';
  }
}

/**
 * Excludes identifier/index columns from quantitative statistical matrices (PCA, Heatmaps, Correlations).
 */
export function isIdentifierColumn(colName: string, rows: Record<string, any>[] = []): boolean {
  const lower = colName.toLowerCase().trim();
  if (
    lower === 'id' ||
    lower === 'index' ||
    lower === 'unnamed: 0' ||
    lower.endsWith('_id') ||
    lower.startsWith('id_') ||
    lower.includes('sample_id') ||
    lower.includes('patient_id') ||
    lower.includes('subject_id') ||
    lower.includes('record_id') ||
    lower.includes('case_id')
  ) {
    return true;
  }

  if (rows.length >= 10) {
    const vals = rows.map((r) => r[colName]).filter((v) => v !== null && v !== undefined && v !== '');
    if (vals.length > 0 && vals.every((v) => Number.isInteger(Number(v)))) {
      const uniq = new Set(vals.map((v) => Number(v)));
      if (uniq.size === vals.length && (lower.includes('code') || lower.includes('serial') || lower.includes('key'))) {
        return true;
      }
    }
  }
  return false;
}

export function getNumericColumns(rows: Record<string, any>[], excludeIds = true): string[] {
  if (!rows || rows.length === 0) return [];
  const keys = Object.keys(rows[0]);
  return keys.filter((k) => {
    if (excludeIds && isIdentifierColumn(k, rows)) return false;
    const vals = rows.map((r) => r[k]).filter((v) => v !== null && v !== undefined && v !== '');
    if (vals.length < Math.max(3, Math.floor(rows.length * 0.4))) return false;
    const numCount = vals.filter((v) => !isNaN(Number(v)) && isFinite(Number(v))).length;
    return numCount / vals.length >= 0.9;
  });
}

export function getCategoricalColumns(rows: Record<string, any>[]): string[] {
  if (!rows || rows.length === 0) return [];
  const keys = Object.keys(rows[0]);
  return keys.filter((k) => {
    if (isIdentifierColumn(k, rows)) return false;
    const vals = rows.map((r) => r[k]).filter((v) => v !== null && v !== undefined && v !== '');
    if (vals.length === 0) return false;
    const uniq = new Set(vals.map((v) => String(v).trim()));
    if (uniq.size < 2 || uniq.size > 15) return false;
    // Also permit discrete categorical/integer codes up to 6 categories if strings or low-cardinality
    const allStrings = vals.some((v) => isNaN(Number(v)));
    return allStrings || uniq.size <= 6;
  });
}

export function extractMlEvaluationFromConfig(config: ScientificFigureConfig): MLEvaluationSnapshot | null {
  if (config.mlEvaluation && (config.mlEvaluation.confusionMatrix || config.mlEvaluation.rocCurve)) {
    return config.mlEvaluation;
  }
  if (config.confusionMatrix?.matrix || config.rocData) {
    return {
      confusionMatrix: config.confusionMatrix,
      rocCurve: config.rocData as any,
      rocAuc: config.auc,
    };
  }
  return null;
}

export function buildMlEvaluationSnapshot(modelRecord: any): MLEvaluationSnapshot | null {
  if (!modelRecord) return null;
  let metrics: any = {};
  try {
    metrics = typeof modelRecord.metrics === 'string' ? JSON.parse(modelRecord.metrics) : modelRecord.metrics || {};
  } catch { }
  const cm = metrics.confusionMatrix;
  const labels: string[] = Array.isArray(cm?.labels) ? cm.labels : [];
  return {
    modelId: modelRecord.id,
    modelName: modelRecord.name,
    algorithm: modelRecord.algorithm,
    taskType: modelRecord.taskType,
    targetColumn: modelRecord.targetColumn || undefined,
    negativeClass: labels[0],
    positiveClass: labels[1] || labels[0],
    testSize: cm?.total ?? (Array.isArray(metrics.testPredictions) ? metrics.testPredictions.length : undefined),
    accuracy: metrics.accuracy,
    precision: metrics.precision,
    recall: metrics.recall,
    specificity: metrics.specificity,
    f1Score: metrics.f1Score,
    balancedAccuracy: metrics.balancedAccuracy,
    rocAuc: metrics.rocAuc,
    r2: metrics.r2,
    rmse: metrics.rmse,
    mae: metrics.mae,
    confusionMatrix: cm,
    rocCurve: metrics.rocCurve,
    testPredictions: metrics.testPredictions,
  };
}

function cleanAxisName(col?: string, fallback = 'Value'): string {
  if (!col) return fallback;
  return col.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase());
}

/**
 * Computes ALL mathematical geometries, statistical metrics, scales, margins, and validation errors
 * for all 15 scientific chart topologies. Zero fake fallbacks or hardcoded statistics.
 */
export function computeFigureGeometry(params: {
  chartType: string;
  data: Record<string, any>[];
  columnMappings: ColumnMappings;
  journalPreset?: string;
  colorPalette?: string;
  config?: ScientificFigureConfig;
}): FigureComputationResult {
  const {
    chartType: rawChartType,
    data = [],
    columnMappings = {},
    journalPreset = 'nature',
    colorPalette = 'grayscale',
    config = {},
  } = params;

  const normalizedType = normalizeChartType(rawChartType);
  const preset = JOURNAL_PRESETS[journalPreset] || JOURNAL_PRESETS.nature;
  const palette = COLOR_PALETTES[colorPalette] || COLOR_PALETTES.grayscale;
  const width = config.width || 620;
  const height = config.height || 420;

  const warnings: string[] = [];
  const defaultMargin = { top: 42, right: 32, bottom: 64, left: 68 };

  const fail = (errorMsg: string): FigureComputationResult => ({
    valid: false,
    error: errorMsg,
    warnings,
    normalizedType,
    statistics: {},
    xLabelResolved: config.xLabel || cleanAxisName(columnMappings.x, 'Variable X'),
    yLabelResolved: config.yLabel || cleanAxisName(columnMappings.y, 'Variable Y'),
    margin: defaultMargin,
    innerWidth: Math.max(100, width - defaultMargin.left - defaultMargin.right),
    innerHeight: Math.max(100, height - defaultMargin.top - defaultMargin.bottom),
    preset,
    palette,
    chart: null,
  });

  if (!data || data.length === 0) {
    if (normalizedType !== 'roc_curve' && normalizedType !== 'confusion_matrix') {
      return fail('Dataset contains zero rows. Upload or select a dataset with observations.');
    }
  }

  const rowKeys = data.length > 0 ? Object.keys(data[0]) : [];
  const xCol = columnMappings.x;
  const yCol = columnMappings.y;
  const hueCol = columnMappings.hue;
  const mlEval = extractMlEvaluationFromConfig(config);

  const hasCol = (name?: string) => Boolean(name && rowKeys.includes(name));

  // ------------------------------------------------------------------
  // 1. BOX PLOT & STATISTICAL SIGNIFICANCE
  // ------------------------------------------------------------------
  if (normalizedType === 'box_jitter') {
    if (!hasCol(xCol) || !hasCol(yCol)) {
      return fail(`Box plot requires valid grouping column X ("${xCol || 'unset'}") and numerical column Y ("${yCol || 'unset'}").`);
    }
    const groupedMap: Record<string, number[]> = {};
    for (const r of data) {
      const g = r[xCol!];
      const v = Number(r[yCol!]);
      if (g !== null && g !== undefined && g !== '' && !isNaN(v) && isFinite(v)) {
        const key = String(g);
        if (!groupedMap[key]) groupedMap[key] = [];
        groupedMap[key].push(v);
      }
    }
    const groups = Object.keys(groupedMap);
    if (groups.length < 1 || groups.every((g) => groupedMap[g].length === 0)) {
      return fail(`No paired numerical values found for Y="${yCol}" across X="${xCol}".`);
    }

    const margin = {
      top: config.showBracket || groups.length >= 2 ? 48 : 40,
      right: 28,
      bottom: groups.some((g) => g.length > 12) ? 78 : 66,
      left: 72,
    };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xScale = d3.scaleBand().domain(groups).range([0, innerWidth]).padding(0.38);
    const allY = groups.flatMap((g) => groupedMap[g]);
    const yMin = d3.min(allY)!;
    const yMax = d3.max(allY)!;
    const yPad = (yMax - yMin) * 0.14 || 1;
    const yScale = d3.scaleLinear().domain([yMin - yPad * 0.4, yMax + yPad]).range([innerHeight, 0]);

    const boxStats = groups.map((grp, idx) => {
      const vals = [...groupedMap[grp]].sort(d3.ascending);
      const q1 = d3.quantile(vals, 0.25)!;
      const median = d3.quantile(vals, 0.5)!;
      const q3 = d3.quantile(vals, 0.75)!;
      const iqr = q3 - q1;
      const lowFence = q1 - 1.5 * iqr;
      const highFence = q3 + 1.5 * iqr;
      const inliers = vals.filter((v) => v >= lowFence && v <= highFence);
      const whiskerLow = inliers.length > 0 ? inliers[0] : vals[0];
      const whiskerHigh = inliers.length > 0 ? inliers[inliers.length - 1] : vals[vals.length - 1];
      const outliers = vals.filter((v) => v < lowFence || v > highFence);

      const xCenter = (xScale(grp) || 0) + xScale.bandwidth() / 2;
      const outlierPoints = outliers.map((v) => ({
        x: xCenter,
        y: yScale(v),
        val: v,
        isOutlier: true,
      }));

      return {
        group: grp,
        n: vals.length,
        q1,
        median,
        q3,
        iqr,
        whiskerLow,
        whiskerHigh,
        outlierCount: outliers.length,
        color: palette.colors[idx % palette.colors.length],
        jitterPoints: outlierPoints,
      };
    });

    let statTestSummary: any = null;
    try {
      if (groups.length === 2 && groupedMap[groups[0]].length >= 2 && groupedMap[groups[1]].length >= 2) {
        const tRes = runIndependentTTest(groupedMap[groups[0]], groupedMap[groups[1]], false, 0.05);
        statTestSummary = {
          test: "Welch's t-test",
          statistic: tRes.tStatistic,
          df: tRes.degreesOfFreedom,
          pValue: tRes.pValue,
          cohensD: tRes.cohensD,
          pLabel:
            tRes.pValue < 0.001
              ? '*** p < 0.001'
              : tRes.pValue < 0.01
                ? `** p = ${tRes.pValue.toFixed(3)}`
                : tRes.pValue < 0.05
                  ? `* p = ${tRes.pValue.toFixed(3)}`
                  : `ns (p = ${tRes.pValue.toFixed(3)})`,
        };
      } else if (groups.length >= 3) {
        const anova = runOneWayANOVA(groupedMap, 0.05);
        statTestSummary = {
          test: 'One-Way ANOVA',
          statistic: anova.fStatistic,
          pValue: anova.pValue,
          etaSquared: anova.etaSquared,
          pLabel:
            anova.pValue < 0.001
              ? '*** ANOVA p < 0.001'
              : anova.pValue < 0.05
                ? `* ANOVA p = ${anova.pValue.toFixed(3)}`
                : `ns (ANOVA p = ${anova.pValue.toFixed(3)})`,
        };
      }
    } catch { }

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        totalN: allY.length,
        groups: boxStats.map((b) => ({
          group: b.group,
          n: b.n,
          median: Number(b.median.toFixed(4)),
          q1: Number(b.q1.toFixed(4)),
          q3: Number(b.q3.toFixed(4)),
          iqr: Number(b.iqr.toFixed(4)),
          outliers: b.outlierCount,
        })),
        statTest: statTestSummary,
      },
      xLabelResolved: config.xLabel || cleanAxisName(xCol),
      yLabelResolved: config.yLabel || cleanAxisName(yCol),
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'box_jitter',
        xScale,
        yScale,
        boxStats,
        groups,
        statTestSummary,
      },
    };
  }

  // ------------------------------------------------------------------
  // 2. GROUPED BAR CHART WITH SEM & BAR CHART WITH SEM
  // ------------------------------------------------------------------
  if (normalizedType === 'grouped_bar_error' || normalizedType === 'bar') {
    if (!hasCol(xCol)) {
      return fail(`Bar chart requires valid categorical grouping column X ("${xCol || 'unset'}").`);
    }

    const multiYCols =
      normalizedType === 'grouped_bar_error' && Array.isArray(columnMappings.yColumns) && columnMappings.yColumns.length >= 2
        ? columnMappings.yColumns.filter((c) => hasCol(c))
        : null;

    const validHue = normalizedType === 'grouped_bar_error' && hasCol(hueCol) && hueCol !== xCol ? hueCol : undefined;

    if (!multiYCols && !hasCol(yCol)) {
      return fail(`Bar chart requires a continuous numerical variable Y ("${yCol || 'unset'}").`);
    }

    const xGroups = Array.from(
      new Set(
        data
          .map((r) => r[xCol!])
          .filter((v) => v !== null && v !== undefined && v !== '')
          .map((v) => String(v))
      )
    );
    if (xGroups.length === 0) return fail(`Grouping column "${xCol}" has no valid categories.`);

    // Sub-case A: Multi-series Grouped Bar Chart (either via `hueCol` or multiple comparable `yColumns`)
    if (normalizedType === 'grouped_bar_error' && (validHue || multiYCols)) {
      const margin = {
        top: 52,
        right: 28,
        bottom: xGroups.some((g) => g.length > 12) ? 78 : 66,
        left: 72,
      };
      const innerWidth = Math.max(120, width - margin.left - margin.right);
      const innerHeight = Math.max(120, height - margin.top - margin.bottom);

      const subGroups = validHue
        ? Array.from(
          new Set(
            data
              .map((r) => r[validHue])
              .filter((v) => v !== null && v !== undefined && v !== '')
              .map((v) => String(v))
          )
        )
        : multiYCols!;

      const items: {
        xGroup: string;
        subGroup: string;
        mean: number;
        sd: number;
        sem: number;
        n: number;
        color: string;
      }[] = [];

      xGroups.forEach((xg) => {
        subGroups.forEach((sg, sIdx) => {
          const vals = data
            .filter((r) => String(r[xCol!]) === xg && (!validHue || String(r[validHue]) === sg))
            .map((r) => Number(r[validHue ? yCol! : sg]))
            .filter((v) => !isNaN(v) && isFinite(v));

          if (vals.length > 0) {
            const desc = calculateDescriptive(vals);
            items.push({
              xGroup: xg,
              subGroup: sg,
              mean: desc.mean,
              sd: desc.std,
              sem: desc.sem,
              n: desc.count,
              color: palette.colors[sIdx % palette.colors.length],
            });
          }
        });
      });

      if (items.length === 0) return fail('No valid grouped observations for bar calculation.');

      const xScale = d3.scaleBand().domain(xGroups).range([0, innerWidth]).padding(0.28);
      const xSubScale = d3.scaleBand().domain(subGroups).range([0, xScale.bandwidth()]).padding(0.12);
      const rawMaxTop = d3.max(items, (d) => d.mean + d.sem) ?? 0;
      const rawMinBottom = d3.min(items, (d) => d.mean - d.sem) ?? 0;
      const maxTop = rawMaxTop > 0 ? rawMaxTop * 1.2 : 0;
      const minBottom = rawMinBottom < 0 ? rawMinBottom * 1.2 : 0;
      const safeTop = maxTop === minBottom ? 1 : maxTop;
      const yScale = d3.scaleLinear().domain([minBottom, safeTop]).range([innerHeight, 0]);

      return {
        valid: true,
        warnings,
        normalizedType,
        statistics: {
          mode: validHue ? 'stratified_by_hue' : 'multi_variable_comparison',
          subGroups,
          bars: items.map((b) => ({
            group: b.xGroup,
            subgroup: b.subGroup,
            n: b.n,
            mean: Number(b.mean.toFixed(4)),
            sem: Number(b.sem.toFixed(4)),
          })),
        },
        xLabelResolved: config.xLabel || cleanAxisName(xCol),
        yLabelResolved:
          config.yLabel || (validHue ? cleanAxisName(yCol) : multiYCols!.map((c) => cleanAxisName(c)).join(' vs ')),
        margin,
        innerWidth,
        innerHeight,
        preset,
        palette,
        chart: {
          type: 'grouped_bar_error',
          isMultiSeries: true,
          xScale,
          xSubScale,
          yScale,
          subGroups,
          items,
          xGroups,
        },
      };
    }

    // Sub-case B: Single-series Bar Chart with SEM (or grouped bar when only 1 categorical column & 1 Y column)
    if (normalizedType === 'grouped_bar_error') {
      warnings.push('Only one categorical grouping column and one Y metric selected; rendering cohort mean ± SEM bars.');
    }

    const margin = {
      top: 48,
      right: 28,
      bottom: xGroups.some((g) => g.length > 12) ? 78 : 66,
      left: 72,
    };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const barStats = xGroups
      .map((grp, idx) => {
        const vals = data
          .filter((d) => String(d[xCol!]) === grp)
          .map((d) => Number(d[yCol!]))
          .filter((v) => !isNaN(v) && isFinite(v));
        if (vals.length === 0) return null;
        const desc = calculateDescriptive(vals);
        return {
          group: grp,
          mean: desc.mean,
          sd: desc.std,
          sem: desc.sem,
          n: desc.count,
          color: palette.colors[idx % palette.colors.length],
        };
      })
      .filter(Boolean) as { group: string; mean: number; sd: number; sem: number; n: number; color: string }[];

    if (barStats.length === 0) return fail('No valid numeric data found for bar chart.');

    const xScale = d3.scaleBand().domain(barStats.map((b) => b.group)).range([0, innerWidth]).padding(0.36);
    const rawMaxVal = d3.max(barStats, (b) => b.mean + b.sem) ?? 0;
    const rawMinVal = d3.min(barStats, (b) => b.mean - b.sem) ?? 0;
    const maxVal = rawMaxVal > 0 ? rawMaxVal * 1.24 : 0;
    const minVal = rawMinVal < 0 ? rawMinVal * 1.24 : 0;
    const safeMax = maxVal === minVal ? 1 : maxVal;
    const yScale = d3.scaleLinear().domain([minVal, safeMax]).range([innerHeight, 0]);

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        bars: barStats.map((b) => ({
          group: b.group,
          n: b.n,
          mean: Number(b.mean.toFixed(4)),
          sem: Number(b.sem.toFixed(4)),
          sd: Number(b.sd.toFixed(4)),
        })),
      },
      xLabelResolved: config.xLabel || cleanAxisName(xCol),
      yLabelResolved: config.yLabel || cleanAxisName(yCol),
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'bar',
        isMultiSeries: false,
        xScale,
        yScale,
        barStats,
      },
    };
  }

  // ------------------------------------------------------------------
  // 3. VIOLIN PLOT (Silverman KDE + Quartile Box + Jitter)
  // ------------------------------------------------------------------
  if (normalizedType === 'violin') {
    if (!hasCol(xCol) || !hasCol(yCol)) {
      return fail(`Violin plot requires valid grouping column X ("${xCol || 'unset'}") and continuous Y ("${yCol || 'unset'}").`);
    }

    const groupsMap: Record<string, number[]> = {};
    for (const r of data) {
      const g = r[xCol!];
      const v = Number(r[yCol!]);
      if (g !== null && g !== undefined && g !== '' && !isNaN(v) && isFinite(v)) {
        const key = String(g);
        if (!groupsMap[key]) groupsMap[key] = [];
        groupsMap[key].push(v);
      }
    }
    const groups = Object.keys(groupsMap).filter((g) => groupsMap[g].length >= 2);
    if (groups.length === 0) {
      return fail('Violin plot requires at least 2 valid numeric observations per group to compute KDE envelopes.');
    }

    const margin = { top: 44, right: 28, bottom: 70, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xScale = d3.scaleBand().domain(groups).range([0, innerWidth]).padding(0.28);
    const allY = groups.flatMap((g) => groupsMap[g]);
    const yMin = d3.min(allY)!;
    const yMax = d3.max(allY)!;
    const ySpan = yMax - yMin || 1;
    const yPad = ySpan * 0.12;
    const yScale = d3.scaleLinear().domain([yMin - yPad * 0.5, yMax + yPad]).range([innerHeight, 0]);

    const violins = groups.map((grp, idx) => {
      const vals = [...groupsMap[grp]].sort(d3.ascending);
      const q1 = d3.quantile(vals, 0.25)!;
      const median = d3.quantile(vals, 0.5)!;
      const q3 = d3.quantile(vals, 0.75)!;
      const sd = d3.deviation(vals) || ySpan / 6 || 1;
      const iqr = q3 - q1 || sd * 1.34;
      const silvermanH = Math.max(
        1e-4,
        ySpan / 40,
        0.9 * Math.min(sd, iqr / 1.34) * Math.pow(vals.length, -0.2)
      );

      const gMin = Math.max(yMin - yPad * 0.3, vals[0] - silvermanH);
      const gMax = Math.min(yMax + yPad * 0.8, vals[vals.length - 1] + silvermanH);
      const steps = 44;
      const stepSize = (gMax - gMin) / steps || 1;
      const kde = d3.range(steps + 1).map((s) => {
        const y = gMin + s * stepSize;
        const density =
          d3.mean(vals, (v) => {
            const u = (y - v) / silvermanH;
            return Math.abs(u) <= 3.5 ? Math.exp(-0.5 * u * u) / (Math.sqrt(2 * Math.PI) * silvermanH) : 0;
          }) || 0;
        return { y, density };
      });

      const maxDensity = d3.max(kde, (d) => d.density) || 1;
      const xCenter = (xScale(grp) || 0) + xScale.bandwidth() / 2;
      const maxW = (xScale.bandwidth() / 2) * 0.88;

      let rightPath = '';
      let leftPath = '';
      kde.forEach((pt, i) => {
        const w = (pt.density / maxDensity) * maxW;
        const py = yScale(pt.y);
        if (i === 0) {
          rightPath += `M ${xCenter + w} ${py} `;
          leftPath = `L ${xCenter - w} ${py} ` + leftPath;
        } else {
          rightPath += `L ${xCenter + w} ${py} `;
          leftPath = `L ${xCenter - w} ${py} ` + leftPath;
        }
      });

      const showPts = config.showPoints !== false && vals.length <= 400;
      const jitterPts = showPts
        ? vals
          .filter((_, i) => vals.length <= 180 || i % Math.ceil(vals.length / 180) === 0)
          .map((v, i) => {
            const h = ((Math.sin((i + 1) * 19.13 + idx * 41.7) * 29311.13) % 1 + 1) % 1;
            return { x: xCenter + (h - 0.5) * Math.min(10, maxW * 0.45), y: yScale(v) };
          })
        : [];

      return {
        group: grp,
        n: vals.length,
        median,
        q1,
        q3,
        pathData: rightPath + leftPath + ' Z',
        xCenter,
        medianY: yScale(median),
        q1Y: yScale(q1),
        q3Y: yScale(q3),
        jitterPts,
        color: palette.colors[idx % palette.colors.length],
      };
    });

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        groups: violins.map((v) => ({
          group: v.group,
          n: v.n,
          median: Number(v.median.toFixed(4)),
          iqr: Number((v.q3 - v.q1).toFixed(4)),
        })),
      },
      xLabelResolved: config.xLabel || cleanAxisName(xCol),
      yLabelResolved: config.yLabel || cleanAxisName(yCol),
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'violin',
        xScale,
        yScale,
        violins,
      },
    };
  }

  // ------------------------------------------------------------------
  // 4. HISTOGRAM + SMOOTH KDE CURVE
  // ------------------------------------------------------------------
  if (normalizedType === 'histogram_kde') {
    const col = hasCol(xCol) ? xCol! : hasCol(yCol) ? yCol! : undefined;
    if (!col) return fail('Histogram + KDE requires a valid continuous numerical column on the X-axis.');
    const vals = data.map((d) => Number(d[col])).filter((v) => !isNaN(v) && isFinite(v)).sort(d3.ascending);
    if (vals.length < 3) return fail(`Column "${col}" has fewer than 3 valid numeric observations.`);

    const margin = { top: 44, right: 28, bottom: 64, left: 68 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const desc = calculateDescriptive(vals);
    const xMin = vals[0];
    const xMax = vals[vals.length - 1];
    const xScale = d3.scaleLinear().domain([xMin, xMax === xMin ? xMin + 1 : xMax]).range([0, innerWidth]);

    const binCount = Math.min(24, Math.max(8, Math.ceil(Math.log2(vals.length) + 1)));
    const bins = d3.bin().domain(xScale.domain() as [number, number]).thresholds(binCount)(vals);
    const yMax = d3.max(bins, (b) => b.length) || 1;
    const yScale = d3.scaleLinear().domain([0, yMax * 1.18]).range([innerHeight, 0]);

    const bw = xMax === xMin ? 0.25 : Math.max((xMax - xMin) / 25, 1.06 * (desc.std || 1) * Math.pow(vals.length, -0.2));
    const domMin = xMax === xMin ? xMin - 0.5 : xMin;
    const domMax = xMax === xMin ? xMax + 0.5 : xMax;
    const binWidthAvg = bins.length > 0 && bins[0].x1 !== undefined && bins[0].x0 !== undefined ? Math.max(1e-6, bins[0].x1 - bins[0].x0) : (domMax - domMin) / binCount;
    const kdeSteps = 60;
    const kdePoints = d3.range(kdeSteps + 1).map((i) => {
      const x = domMin + (i / kdeSteps) * (domMax - domMin);
      const density =
        d3.mean(vals, (v) => {
          const u = (x - v) / bw;
          return Math.abs(u) <= 3.5 ? Math.exp(-0.5 * u * u) / (Math.sqrt(2 * Math.PI) * bw) : 0;
        }) || 0;
      const expectedCount = density * vals.length * binWidthAvg;
      return [xScale(x), yScale(Math.min(yMax * 1.12, expectedCount))] as [number, number];
    });

    const kdePath = d3.line().curve(d3.curveBasis)(kdePoints);

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        variable: col,
        n: desc.count,
        mean: Number(desc.mean.toFixed(4)),
        median: Number(desc.median.toFixed(4)),
        sd: Number(desc.std.toFixed(4)),
        skewness: Number(desc.skewness.toFixed(3)),
      },
      xLabelResolved: config.xLabel || cleanAxisName(col),
      yLabelResolved: 'Observation Frequency (Count)',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'histogram_kde',
        xScale,
        yScale,
        bins,
        kdePath,
        summaryBadge: `n=${desc.count} | Mean=${desc.mean.toFixed(2)} ± ${desc.std.toFixed(2)}`,
      },
    };
  }

  // ------------------------------------------------------------------
  // 5. SCATTER PLOT + OLS LINEAR FIT + 95% CONFIDENCE BAND
  // ------------------------------------------------------------------
  if (normalizedType === 'scatter_regression') {
    if (!hasCol(xCol) || !hasCol(yCol)) {
      return fail(`Scatter + OLS plot requires valid numeric X ("${xCol || 'unset'}") and Y ("${yCol || 'unset'}") columns.`);
    }
    if (xCol === yCol) {
      return fail('X and Y axes must reference distinct numerical variables for bivariate regression.');
    }

    const validPoints = data
      .map((d) => ({
        x: Number(d[xCol!]),
        y: Number(d[yCol!]),
        hue: hueCol && d[hueCol] !== null && d[hueCol] !== undefined ? String(d[hueCol]) : 'All',
      }))
      .filter((p) => !isNaN(p.x) && isFinite(p.x) && !isNaN(p.y) && isFinite(p.y));

    if (validPoints.length < 3) {
      return fail(`Scatter OLS regression requires at least 3 valid numeric pairs (found ${validPoints.length}).`);
    }

    const margin = { top: 48, right: 32, bottom: 68, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xMin = d3.min(validPoints, (d) => d.x)!;
    const xMax = d3.max(validPoints, (d) => d.x)!;
    const yMin = d3.min(validPoints, (d) => d.y)!;
    const yMax = d3.max(validPoints, (d) => d.y)!;
    const xPad = (xMax - xMin) * 0.08 || 1;
    const yPad = (yMax - yMin) * 0.1 || 1;

    const xScale = d3.scaleLinear().domain([xMin - xPad, xMax + xPad]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([yMin - yPad, yMax + yPad]).range([innerHeight, 0]);

    const xArr = validPoints.map((p) => p.x);
    const yArr = validPoints.map((p) => p.y);
    const reg = runLinearRegression(xArr, yArr, 0.05);
    const corr = runCorrelation(xArr, yArr, 'pearson', 0.05);

    const meanX = d3.mean(xArr)!;
    const sxx = xArr.reduce((acc, xi) => acc + Math.pow(xi - meanX, 2), 0);
    const seFitAt = (x0: number) => {
      if (validPoints.length <= 2 || sxx <= 0) return 0;
      const se = reg.stdError * Math.sqrt(1 / validPoints.length + Math.pow(x0 - meanX, 2) / sxx);
      return 1.96 * se;
    };

    const bandSteps = 30;
    const ciPoints = d3.range(bandSteps + 1).map((i) => {
      const xv = xMin + (i / bandSteps) * (xMax - xMin);
      const yHat = reg.slope * xv + reg.intercept;
      const half = seFitAt(xv);
      return { x: xv, lower: yHat - half, upper: yHat + half };
    });

    const areaGen = d3
      .area<any>()
      .x((d) => xScale(d.x))
      .y0((d) => yScale(d.lower))
      .y1((d) => yScale(d.upper));
    const ciBandPath = areaGen(ciPoints) || '';

    const hueGroups = Array.from(new Set(validPoints.map((p) => p.hue)));

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        n: validPoints.length,
        slope: Number(reg.slope.toFixed(4)),
        intercept: Number(reg.intercept.toFixed(4)),
        rSquared: Number(reg.rSquared.toFixed(4)),
        pearsonR: Number(corr.coefficient.toFixed(4)),
        pValue: corr.pValue,
        equation: `y = ${reg.slope.toFixed(3)}x ${reg.intercept >= 0 ? '+' : '-'} ${Math.abs(reg.intercept).toFixed(3)}`,
      },
      xLabelResolved: config.xLabel || cleanAxisName(xCol),
      yLabelResolved: config.yLabel || cleanAxisName(yCol),
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'scatter_regression',
        xScale,
        yScale,
        points: validPoints,
        hueGroups,
        hasHueLegend: hueCol && hueGroups.length > 1,
        ciBandPath,
        regressionLine: {
          x1: xScale(xMin),
          y1: yScale(reg.slope * xMin + reg.intercept),
          x2: xScale(xMax),
          y2: yScale(reg.slope * xMax + reg.intercept),
          slope: reg.slope,
          intercept: reg.intercept,
          rSquared: reg.rSquared,
          pValue: corr.pValue,
          n: validPoints.length,
        },
      },
    };
  }

  // ------------------------------------------------------------------
  // 6. LINE GRAPH / TRAJECTORY PLOT (NUMERIC OR CHRONOLOGICAL DATE X)
  // ------------------------------------------------------------------
  if (normalizedType === 'line_graph') {
    const resolvedY = hasCol(yCol) ? yCol! : getNumericColumns(data, true)[0];
    if (!resolvedY) {
      return fail('Trajectory line plot requires a measured numerical Y column.');
    }

    let isDateX = false;
    if (hasCol(xCol)) {
      const sampleX = data.slice(0, 20).map((d) => d[xCol!]).filter((v) => v !== null && v !== undefined && v !== '');
      const numHits = sampleX.filter((v) => !isNaN(Number(v)) && isFinite(Number(v))).length;
      if (numHits < sampleX.length * 0.5) {
        const dateHits = sampleX.filter((v) => !isNaN(Date.parse(String(v)))).length;
        if (dateHits >= Math.max(2, sampleX.length * 0.6)) {
          isDateX = true;
        }
      }
    }

    const useRowIndex = !hasCol(xCol) || (!isDateX && data.every((d) => isNaN(Number(d[xCol!]))));
    if (useRowIndex) {
      warnings.push('No continuous or date X column specified; plotting trajectory against sequential observation index.');
    }

    const validPoints = data
      .map((d, rowIdx) => {
        const xVal = useRowIndex
          ? rowIdx + 1
          : isDateX
            ? Date.parse(String(d[xCol!]))
            : Number(d[xCol!]);
        return {
          x: xVal,
          y: Number(d[resolvedY]),
          hue: hueCol && d[hueCol] !== null && d[hueCol] !== undefined ? String(d[hueCol]) : 'Series',
        };
      })
      .filter((p) => !isNaN(p.x) && isFinite(p.x) && !isNaN(p.y) && isFinite(p.y))
      .sort((a, b) => a.x - b.x);

    if (validPoints.length < 2) return fail('Line trajectory requires at least 2 valid ordered points.');

    const margin = { top: 44, right: 32, bottom: isDateX ? 74 : 64, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xMin = d3.min(validPoints, (d) => d.x)!;
    const xMax = d3.max(validPoints, (d) => d.x)!;
    const yMin = d3.min(validPoints, (d) => d.y)!;
    const yMax = d3.max(validPoints, (d) => d.y)!;
    const ySpan = yMax - yMin || 1;
    const xScale = d3.scaleLinear().domain([xMin, xMax === xMin ? xMin + 1 : xMax]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([yMin - ySpan * 0.08, yMax + ySpan * 0.1]).range([innerHeight, 0]);

    const hues = Array.from(new Set(validPoints.map((p) => p.hue)));
    const lineGen = d3.line<any>().x((d) => xScale(d.x)).y((d) => yScale(d.y));
    const lines = hues.map((h, idx) => {
      const pts = validPoints.filter((p) => p.hue === h).slice(0, 250);
      return {
        hue: h,
        path: lineGen(pts) || '',
        points: pts,
        color: palette.colors[idx % palette.colors.length],
      };
    });

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: { nPoints: validPoints.length, seriesCount: hues.length, isDateX },
      xLabelResolved: config.xLabel || (useRowIndex ? 'Observation Index' : cleanAxisName(xCol)),
      yLabelResolved: config.yLabel || cleanAxisName(resolvedY),
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: { type: 'line_graph', xScale, yScale, lines, hues, isDateX },
    };
  }

  // Helper: deterministic holdout classification evaluation when ML figures lack a pre-saved model
  const resolveOrComputeMlEval = (): MLEvaluationSnapshot | null => {
    if (mlEval) return mlEval;
    if (!data || data.length < 12) return null;
    const numFeatures = getNumericColumns(data, true).slice(0, 12);
    const catCandidates = getCategoricalColumns(data);
    const preferredTarget =
      (hasCol(columnMappings.y) && catCandidates.includes(columnMappings.y!) ? columnMappings.y! : undefined) ||
      (hasCol(columnMappings.x) && catCandidates.includes(columnMappings.x!) ? columnMappings.x! : undefined) ||
      catCandidates.find((c) => /diagnosis|target|class|label|status|outcome|species/i.test(c)) ||
      catCandidates[0];

    if (!preferredTarget || numFeatures.length < 2) return null;

    const targetVals = Array.from(new Set(data.map((r) => String(r[preferredTarget] ?? '')).filter(Boolean)));
    if (targetVals.length < 2 || targetVals.length > 10) return null;

    const algo = targetVals.length === 2 ? 'logistic_regression' : 'naive_bayes';
    try {
      const trained = trainModel(data, 'classification', algo, numFeatures.filter((f) => f !== preferredTarget), preferredTarget, {
        seed: 42,
        testRatio: 0.25,
      });
      warnings.push(
        `Evaluated live holdout ${algo.replace(/_/g, ' ')} on "${preferredTarget}" (75/25 stratified split, seed=42).`
      );
      return buildMlEvaluationSnapshot({
        id: 'live-holdout-preview',
        name: `Live Holdout ${algo === 'logistic_regression' ? 'Logistic Regression' : 'Naive Bayes'}`,
        algorithm: algo,
        taskType: 'classification',
        targetColumn: preferredTarget,
        metrics: trained.metrics,
      });
    } catch {
      return null;
    }
  };

  // ------------------------------------------------------------------
  // 7. ROC CURVE (FROM SAVED ML MODEL OR DETERMINISTIC HOLDOUT EVALUATION)
  // ------------------------------------------------------------------
  if (normalizedType === 'roc_curve') {
    const resolvedMlEval = resolveOrComputeMlEval();
    if (!resolvedMlEval || !Array.isArray(resolvedMlEval.rocCurve) || resolvedMlEval.rocCurve.length < 2) {
      return fail(
        'ROC Curve requires a binary classification target with >= 2 numerical features (or a saved classification model).'
      );
    }

    const margin = { top: 44, right: 32, bottom: 64, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xScale = d3.scaleLinear().domain([0, 1]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([0, 1]).range([innerHeight, 0]);

    const sortedPts = [...resolvedMlEval.rocCurve].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
    if (sortedPts[0].fpr > 0 || sortedPts[0].tpr > 0) sortedPts.unshift({ fpr: 0, tpr: 0, threshold: 1 });
    const lastPt = sortedPts[sortedPts.length - 1];
    if (lastPt.fpr < 1 || lastPt.tpr < 1) sortedPts.push({ fpr: 1, tpr: 1, threshold: 0 });

    const rocPath = d3.line<any>().x((d) => xScale(d.fpr)).y((d) => yScale(d.tpr))(sortedPts) || '';
    const areaPath =
      d3
        .area<any>()
        .x((d) => xScale(d.fpr))
        .y0(() => yScale(0))
        .y1((d) => yScale(d.tpr))(sortedPts) || '';

    const aucVal =
      typeof resolvedMlEval.rocAuc === 'number' && Number.isFinite(resolvedMlEval.rocAuc)
        ? resolvedMlEval.rocAuc
        : 0;

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        modelId: resolvedMlEval.modelId,
        modelName: resolvedMlEval.modelName,
        algorithm: resolvedMlEval.algorithm,
        targetColumn: resolvedMlEval.targetColumn,
        positiveClass: resolvedMlEval.positiveClass,
        negativeClass: resolvedMlEval.negativeClass,
        testSize: resolvedMlEval.testSize,
        rocAuc: aucVal,
      },
      xLabelResolved: 'False Positive Rate (1 - Specificity)',
      yLabelResolved: 'True Positive Rate (Sensitivity)',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'roc_curve',
        xScale,
        yScale,
        rocPath,
        areaPath,
        auc: aucVal.toFixed(3),
        modelName: resolvedMlEval.modelName || resolvedMlEval.algorithm || 'Classifier',
        positiveClass: resolvedMlEval.positiveClass,
        testSize: resolvedMlEval.testSize,
      },
    };
  }

  // ------------------------------------------------------------------
  // 8. CONFUSION MATRIX HEATMAP (ACTUAL VS PREDICTED CLASSES)
  // ------------------------------------------------------------------
  if (normalizedType === 'confusion_matrix') {
    let cmLabels: string[] = [];
    let cmMatrix: number[][] = [];
    let cmTotal = 0;

    const resolvedCmMlEval = mlEval || resolveOrComputeMlEval();

    if (resolvedCmMlEval?.confusionMatrix?.matrix && Array.isArray(resolvedCmMlEval.confusionMatrix.labels) && resolvedCmMlEval.confusionMatrix.labels.length >= 2) {
      cmLabels = resolvedCmMlEval.confusionMatrix.labels;
      cmMatrix = resolvedCmMlEval.confusionMatrix.matrix;
      cmTotal = cmMatrix.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0);
    } else if (columnMappings.actualCol && columnMappings.predictedCol && hasCol(columnMappings.actualCol) && hasCol(columnMappings.predictedCol)) {
      const actualVals = data.map((r) => String(r[columnMappings.actualCol!] ?? '')).filter(Boolean);
      const predVals = data.map((r) => String(r[columnMappings.predictedCol!] ?? '')).filter(Boolean);
      const labels = Array.from(new Set([...actualVals, ...predVals])).sort();
      if (labels.length < 2 || labels.length > 10) {
        return fail('Actual/Predicted columns must contain between 2 and 10 discrete class labels.');
      }
      cmLabels = labels;
      cmMatrix = labels.map(() => new Array(labels.length).fill(0));
      data.forEach((r) => {
        const a = String(r[columnMappings.actualCol!] ?? '');
        const p = String(r[columnMappings.predictedCol!] ?? '');
        const ai = labels.indexOf(a);
        const pi = labels.indexOf(p);
        if (ai >= 0 && pi >= 0) cmMatrix[ai][pi]++;
      });
      cmTotal = cmMatrix.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0);
    } else {
      return fail(
        'Confusion Matrix Heatmap requires a categorical classification target column (2–10 classes) with numerical predictors or a saved ML model.'
      );
    }

    if (cmTotal === 0) {
      return fail('Confusion Matrix has zero evaluated holdout observations.');
    }

    const margin = { top: 46, right: 32, bottom: 72, left: 95 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const xScale = d3.scaleBand().domain(cmLabels).range([0, innerWidth]).padding(0.06);
    const yScale = d3.scaleBand().domain(cmLabels).range([0, innerHeight]).padding(0.06);

    const tn = cmLabels.length === 2 ? cmMatrix[0]?.[0] ?? 0 : undefined;
    const fp = cmLabels.length === 2 ? cmMatrix[0]?.[1] ?? 0 : undefined;
    const fn = cmLabels.length === 2 ? cmMatrix[1]?.[0] ?? 0 : undefined;
    const tp = cmLabels.length === 2 ? cmMatrix[1]?.[1] ?? 0 : undefined;

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        modelId: resolvedCmMlEval?.modelId,
        modelName: resolvedCmMlEval?.modelName,
        targetColumn: resolvedCmMlEval?.targetColumn,
        labels: cmLabels,
        matrix: cmMatrix,
        total: cmTotal,
        tn,
        fp,
        fn,
        tp,
        accuracy: resolvedCmMlEval?.accuracy,
        precision: resolvedCmMlEval?.precision,
        recall: resolvedCmMlEval?.recall,
        specificity: resolvedCmMlEval?.specificity,
      },
      xLabelResolved: `Predicted Class (${resolvedCmMlEval?.targetColumn || 'Label'})`,
      yLabelResolved: `Actual Class (${resolvedCmMlEval?.targetColumn || 'Label'})`,
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'confusion_matrix',
        xScale,
        yScale,
        labels: cmLabels,
        matrix: cmMatrix,
        total: cmTotal,
        maxCellVal: Math.max(...cmMatrix.flat(), 1),
      },
    };
  }

  // ------------------------------------------------------------------
  // 9. PCA 2D PROJECTION (REAL STANDARDIZED EIGENDECOMPOSITION via ml-matrix)
  // ------------------------------------------------------------------
  if (normalizedType === 'pca_plot') {
    const requestedCols = Array.isArray(columnMappings.yColumns) && columnMappings.yColumns.length >= 3
      ? columnMappings.yColumns.filter((c) => hasCol(c))
      : getNumericColumns(data, true);

    if (requestedCols.length < 3) {
      return fail('PCA 2D Projection requires at least 3 continuous numerical predictor columns (excluding ID columns).');
    }

    const activeCols = requestedCols.slice(0, 30);
    // Complete cases matrix with non-zero variance filtering
    const completeRows = data.filter((r) =>
      activeCols.every((c) => r[c] !== null && r[c] !== undefined && r[c] !== '' && !isNaN(Number(r[c])))
    );
    if (completeRows.length < 5) {
      return fail(`PCA requires at least 5 complete multivariate observations (found ${completeRows.length}).`);
    }

    const usableCols: string[] = [];
    const colMeans: number[] = [];
    const colStds: number[] = [];

    for (const c of activeCols) {
      const vals = completeRows.map((r) => Number(r[c]));
      const mean = d3.mean(vals) || 0;
      const std = d3.deviation(vals) || 0;
      if (std > 1e-9 && isFinite(std)) {
        usableCols.push(c);
        colMeans.push(mean);
        colStds.push(std);
      }
    }

    if (usableCols.length < 3) {
      return fail('PCA requires at least 3 non-constant numeric features after zero-variance screening.');
    }

    const n = completeRows.length;
    const d = usableCols.length;
    const Z: number[][] = completeRows.map((r) =>
      usableCols.map((c, j) => (Number(r[c]) - colMeans[j]) / colStds[j])
    );

    // Build d x d correlation matrix R = (Z^T Z) / (n - 1)
    const ZMat = new Matrix(Z);
    const corrMat = ZMat.transpose().mmul(ZMat).div(Math.max(1, n - 1));
    const evd = new EigenvalueDecomposition(corrMat, { assumeSymmetric: true });
    const evals = evd.realEigenvalues;
    const evecMat = evd.eigenvectorMatrix;

    const sortedIdx = evals
      .map((val, i) => ({ val: Math.max(0, val), i }))
      .sort((a, b) => b.val - a.val);

    const totalVar = sortedIdx.reduce((acc, e) => acc + e.val, 0) || d;
    const pc1Idx = sortedIdx[0].i;
    const pc2Idx = sortedIdx[1].i;
    const varPC1 = ((sortedIdx[0].val / totalVar) * 100).toFixed(1);
    const varPC2 = ((sortedIdx[1].val / totalVar) * 100).toFixed(1);

    const v1 = Array.from({ length: d }, (_, r) => evecMat.get(r, pc1Idx));
    const v2 = Array.from({ length: d }, (_, r) => evecMat.get(r, pc2Idx));

    const points = Z.map((row, rowIdx) => {
      let pc1 = 0;
      let pc2 = 0;
      for (let j = 0; j < d; j++) {
        pc1 += row[j] * v1[j];
        pc2 += row[j] * v2[j];
      }
      const grp = hueCol && completeRows[rowIdx][hueCol] !== undefined ? String(completeRows[rowIdx][hueCol]) : 'All';
      return { pc1, pc2, hue: grp };
    });

    const hues = Array.from(new Set(points.map((p) => p.hue)));
    const margin = { top: 48, right: 32, bottom: 68, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const minPC1 = d3.min(points, (p) => p.pc1)!;
    const maxPC1 = d3.max(points, (p) => p.pc1)!;
    const minPC2 = d3.min(points, (p) => p.pc2)!;
    const maxPC2 = d3.max(points, (p) => p.pc2)!;
    const pad1 = (maxPC1 - minPC1) * 0.1 || 1;
    const pad2 = (maxPC2 - minPC2) * 0.1 || 1;

    const xScale = d3.scaleLinear().domain([minPC1 - pad1, maxPC1 + pad1]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([minPC2 - pad2, maxPC2 + pad2]).range([innerHeight, 0]);

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        nObservations: n,
        nFeaturesStandardized: d,
        featuresUsed: usableCols,
        varianceExplainedPC1Pct: Number(varPC1),
        varianceExplainedPC2Pct: Number(varPC2),
        cumulativeVariancePct: Number((Number(varPC1) + Number(varPC2)).toFixed(1)),
      },
      xLabelResolved: `PC1 (${varPC1}% variance explained)`,
      yLabelResolved: `PC2 (${varPC2}% variance explained)`,
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'pca_plot',
        xScale,
        yScale,
        points,
        hues,
        hasHueLegend: Boolean(hueCol && hues.length > 1),
        varPC1: `${varPC1}%`,
        varPC2: `${varPC2}%`,
      },
    };
  }

  // ------------------------------------------------------------------
  // 10. CORRELATION MATRIX HEATMAP (PAIRWISE COMPLETE CASES)
  // ------------------------------------------------------------------
  if (normalizedType === 'heatmap_corr') {
    const candidates = Array.isArray(columnMappings.yColumns) && columnMappings.yColumns.length >= 2
      ? columnMappings.yColumns.filter((c) => hasCol(c))
      : getNumericColumns(data, true);

    const numericCols = candidates.slice(0, 8);
    if (numericCols.length < 2) {
      return fail('Correlation Matrix Heatmap requires at least 2 numerical predictor variables (excluding ID columns).');
    }

    const matrix: { col1: string; col2: string; r: number; n: number; i: number; j: number }[] = [];
    for (let i = 0; i < numericCols.length; i++) {
      for (let j = 0; j < numericCols.length; j++) {
        const c1 = numericCols[i];
        const c2 = numericCols[j];
        const x: number[] = [];
        const y: number[] = [];
        for (const row of data) {
          const vx = Number(row[c1]);
          const vy = Number(row[c2]);
          if (row[c1] !== null && row[c2] !== null && !isNaN(vx) && !isNaN(vy) && isFinite(vx) && isFinite(vy)) {
            x.push(vx);
            y.push(vy);
          }
        }
        let rVal = i === j ? 1 : 0;
        if (i !== j && x.length >= 3) {
          try {
            rVal = runCorrelation(x, y, 'pearson').coefficient;
          } catch { }
        }
        matrix.push({ col1: c1, col2: c2, r: Math.round(rVal * 100) / 100, n: x.length, i, j });
      }
    }

    const shortLabel = (s: string) => (s.length > 14 ? s.slice(0, 12) + '..' : s);
    const margin = { top: 44, right: 64, bottom: 92, left: 112 };
    const innerWidth = Math.max(140, width - margin.left - margin.right);
    const innerHeight = Math.max(140, height - margin.top - margin.bottom);

    const xScale = d3.scaleBand().domain(numericCols).range([0, innerWidth]).padding(0.04);
    const yScale = d3.scaleBand().domain(numericCols).range([0, innerHeight]).padding(0.04);

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        variables: numericCols,
        nObservations: data.length,
        strongestPair: matrix
          .filter((c) => c.i < c.j)
          .sort((a, b) => Math.abs(b.r) - Math.abs(a.r))[0] || null,
      },
      xLabelResolved: 'Numerical Variables',
      yLabelResolved: 'Numerical Variables',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'heatmap_corr',
        numericCols,
        shortLabel,
        matrix,
        xScale,
        yScale,
      },
    };
  }

  // ------------------------------------------------------------------
  // 11. 2D NUMERICAL MATRIX HEATMAP (Z-SCORED OBSERVATION/GROUP PROFILE)
  // ------------------------------------------------------------------
  if (normalizedType === 'heatmap') {
    const numericCols = getNumericColumns(data, true).slice(0, 8);
    if (numericCols.length < 2) {
      return fail('2D Numerical Matrix Heatmap requires at least 2 continuous numeric columns.');
    }

    // Standardize Z-scores per column
    const colStats = numericCols.map((c) => {
      const vals = data.map((r) => Number(r[c])).filter((v) => !isNaN(v) && isFinite(v));
      return { col: c, mean: d3.mean(vals) || 0, std: d3.deviation(vals) || 1 };
    });

    // Build stratified sample rows (up to 16 evenly spaced rows) so labels & annotations remain legible
    const step = Math.max(1, Math.floor(data.length / 16));
    const sampledIndices: number[] = [];
    for (let i = 0; i < data.length && sampledIndices.length < 16; i += step) {
      sampledIndices.push(i);
    }

    const rowLabels = sampledIndices.map((idx, k) => {
      const r = data[idx];
      const lbl = hueCol && r[hueCol] ? `${String(r[hueCol]).slice(0, 6)} #${idx + 1}` : `Obs #${idx + 1}`;
      return `${lbl}`;
    });

    const cells: { rowLabel: string; col: string; z: number; raw: number }[] = [];
    sampledIndices.forEach((dataIdx, rIdx) => {
      const r = data[dataIdx];
      colStats.forEach(({ col, mean, std }) => {
        const raw = Number(r[col]);
        const z = !isNaN(raw) && isFinite(raw) ? (raw - mean) / std : 0;
        cells.push({ rowLabel: rowLabels[rIdx], col, z: Math.round(z * 100) / 100, raw });
      });
    });

    const margin = { top: 44, right: 64, bottom: 92, left: 105 };
    const innerWidth = Math.max(140, width - margin.left - margin.right);
    const innerHeight = Math.max(140, height - margin.top - margin.bottom);

    const xScale = d3.scaleBand().domain(numericCols).range([0, innerWidth]).padding(0.04);
    const yScale = d3.scaleBand().domain(rowLabels).range([0, innerHeight]).padding(0.04);

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: { rowCountDisplayed: rowLabels.length, totalDatasetRows: data.length, features: numericCols, metric: 'Standardized Z-Score' },
      xLabelResolved: 'Features (Standardized Z-Score)',
      yLabelResolved: 'Stratified Sampled Observations',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'heatmap',
        numericCols,
        rowLabels,
        cells,
        xScale,
        yScale,
      },
    };
  }

  // ------------------------------------------------------------------
  // 12. VOLCANO PLOT (EXPLICIT P/FC COLUMNS OR AUTO WELCH COHORT VOLCANO)
  // ------------------------------------------------------------------
  if (normalizedType === 'volcano') {
    const pCutoff = config.volcanoCutoffs?.pValCutoff || 0.05;
    const fcCutoff = config.volcanoCutoffs?.log2FcCutoff || 0.5;

    const hasExplicitCols =
      hasCol(xCol) &&
      hasCol(yCol) &&
      (() => {
        const vals = data.map((d) => Number(d[yCol!])).filter((v) => !isNaN(v) && isFinite(v));
        return vals.length >= 3 && vals.every((p) => p >= 0 && p <= 1);
      })();

    let points: { id: string; log2Fc: number; rawP: number; negLogP: number; status: string }[] = [];
    let resolvedFcCutoff = config.volcanoCutoffs?.log2FcCutoff || 1.0;

    if (hasExplicitCols) {
      points = data
        .filter((d) => !isNaN(Number(d[xCol!])) && !isNaN(Number(d[yCol!])))
        .map((d, idx) => {
          const log2Fc = Number(d[xCol!]);
          const rawP = Math.max(1e-12, Number(d[yCol!]));
          const negLogP = -Math.log10(rawP);
          const isSig = rawP < pCutoff && Math.abs(log2Fc) >= resolvedFcCutoff;
          return {
            id: String(d.gene || d.feature || d.id || `Feature-${idx + 1}`),
            log2Fc,
            rawP,
            negLogP,
            status: isSig && log2Fc > 0 ? 'up' : isSig && log2Fc < 0 ? 'down' : 'ns',
          };
        });
    } else {
      // Compute differential feature Volcano across 2 cohorts (Welch's t-test p-value + Log2 fold change per feature)
      const catCols = getCategoricalColumns(data);
      const grpCol =
        (hueCol && catCols.includes(hueCol) ? hueCol : undefined) ||
        (hasCol(xCol) && catCols.includes(xCol!) ? xCol! : undefined) ||
        catCols[0];
      const numCols = getNumericColumns(data, true);

      if (!grpCol || numCols.length < 2) {
        return fail('Volcano plot requires differential Fold Change + p-value columns, OR >= 2 numeric features across a binary cohort column.');
      }

      const grpKeys = Array.from(new Set(data.map((d) => String(d[grpCol] ?? '')).filter(Boolean))).slice(0, 2);
      if (grpKeys.length < 2) {
        return fail(`Cohort column "${grpCol}" requires at least 2 groups for differential Volcano computation.`);
      }

      resolvedFcCutoff = config.volcanoCutoffs?.log2FcCutoff || 0.25;
      warnings.push(`Computed empirical feature-level Welch t-test -log10(p) vs Log2 Fold Change (${grpKeys[1]} vs ${grpKeys[0]} across "${grpCol}").`);

      for (const feat of numCols.slice(0, 40)) {
        const gA = data.filter((r) => String(r[grpCol]) === grpKeys[0]).map((r) => Number(r[feat])).filter((v) => !isNaN(v) && isFinite(v));
        const gB = data.filter((r) => String(r[grpCol]) === grpKeys[1]).map((r) => Number(r[feat])).filter((v) => !isNaN(v) && isFinite(v));
        if (gA.length < 2 || gB.length < 2) continue;
        try {
          const tRes = runIndependentTTest(gB, gA, false, pCutoff);
          const meanA = Math.abs(d3.mean(gA) || 0);
          const meanB = Math.abs(d3.mean(gB) || 0);
          const ratio = (meanB + 1e-6) / (meanA + 1e-6);
          const signedDir = (d3.mean(gB) || 0) >= (d3.mean(gA) || 0) ? 1 : -1;
          const rawLog2Fc = ratio > 0 ? Math.log2(ratio) : 0;
          const log2Fc = signedDir * Math.abs(rawLog2Fc || ((d3.mean(gB)! - d3.mean(gA)!) / (Math.max(1e-6, d3.deviation([...gA, ...gB]) || 1))));
          const rawP = Math.max(1e-12, tRes.pValue);
          const negLogP = -Math.log10(rawP);
          const isSig = rawP < pCutoff && Math.abs(log2Fc) >= resolvedFcCutoff;
          points.push({
            id: feat,
            log2Fc,
            rawP,
            negLogP,
            status: isSig && log2Fc > 0 ? 'up' : isSig && log2Fc < 0 ? 'down' : 'ns',
          });
        } catch { }
      }
    }

    if (points.length === 0) return fail('No valid differential feature statistics available for Volcano plot.');

    const margin = { top: 44, right: 32, bottom: 64, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const maxAbsFc = Math.max(1.2, (d3.max(points, (p) => Math.abs(p.log2Fc)) || 1) * 1.18);
    const maxNegLogP = Math.max(2.5, (d3.max(points, (p) => p.negLogP) || 2) * 1.15);

    const xScale = d3.scaleLinear().domain([-maxAbsFc, maxAbsFc]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([0, maxNegLogP]).range([innerHeight, 0]);

    const upCount = points.filter((p) => p.status === 'up').length;
    const downCount = points.filter((p) => p.status === 'down').length;

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: { totalFeatures: points.length, upregulated: upCount, downregulated: downCount, pCutoff, fcCutoff: resolvedFcCutoff },
      xLabelResolved: config.xLabel || 'Log2 Fold Change',
      yLabelResolved: config.yLabel || '-log10(p-value)',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: { type: 'volcano', xScale, yScale, points, pCutoffNegLog: -Math.log10(pCutoff), fcCutoff: resolvedFcCutoff, upCount, downCount },
    };
  }

  // ------------------------------------------------------------------
  // 13. KAPLAN–MEIER SURVIVAL CURVE (ANY NON-NEGATIVE X + BINARY EVENT Y)
  // ------------------------------------------------------------------
  if (normalizedType === 'kaplan_meier') {
    const resolvedX = hasCol(xCol) ? xCol! : getNumericColumns(data, true)[0];
    const resolvedY = hasCol(yCol) ? yCol! : getCategoricalColumns(data)[0];
    if (!resolvedX || !resolvedY) {
      return fail('Kaplan–Meier curve requires a non-negative numeric horizon column (X) and binary event column (Y).');
    }
    const lowerX = resolvedX.toLowerCase();
    const lowerY = resolvedY.toLowerCase();
    if (
      !/(time|month|day|year|duration|followup|survival|age|radius|size)/.test(lowerX) &&
      !/(status|event|vital|death|censor|recurrence|diagnosis|target|outcome|class)/.test(lowerY)
    ) {
      warnings.push(`Computed Kaplan–Meier survival curve treating X="${resolvedX}" as exposure/duration axis and Y="${resolvedY}" as binary outcome indicator.`);
    }

    const rawYStrings = Array.from(new Set(data.map((d) => String(d[resolvedY] ?? '')).filter(Boolean))).sort();
    const fallbackPositiveLabel = rawYStrings.length >= 2 ? rawYStrings[rawYStrings.length - 1] : '';

    const records = data
      .map((d) => {
        const rawEv = d[resolvedY];
        const lowerEv = String(rawEv ?? '').trim().toLowerCase();
        const ev =
          rawEv === 1 ||
            rawEv === true ||
            ['1', 'true', 'dead', 'deceased', 'event', 'malignant', 'positive', 'yes', 'recurrence', 'fraud'].includes(lowerEv) ||
            (rawYStrings.length === 2 && !['0', 'false', 'alive', 'living', 'benign', 'negative', 'no', 'normal', 'censored', 'remission', 'survived', 'healthy'].includes(lowerEv) && String(rawEv) === fallbackPositiveLabel)
            ? 1
            : 0;
        return {
          time: Number(d[resolvedX]),
          event: ev,
          group: hueCol && d[hueCol] !== undefined ? String(d[hueCol]) : 'Overall Cohort',
        };
      })
      .filter((r) => !isNaN(r.time) && isFinite(r.time) && r.time >= 0);

    if (records.length < 4) return fail('Kaplan–Meier curve requires at least 4 valid non-negative records.');

    const margin = { top: 44, right: 32, bottom: 72, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const maxTime = d3.max(records, (r) => r.time) || 1;
    const xScale = d3.scaleLinear().domain([0, maxTime]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([0, 1.05]).range([innerHeight, 0]);

    const groupNames = Array.from(new Set(records.map((r) => r.group)));
    const curves = groupNames.map((grp, idx) => {
      const grpRecs = records.filter((r) => r.group === grp).sort((a, b) => a.time - b.time);
      let nAtRisk = grpRecs.length;
      let surv = 1.0;
      const steps: { time: number; surv: number }[] = [{ time: 0, surv: 1.0 }];
      const censoredPts: { x: number; y: number }[] = [];

      const byTime = d3.group(grpRecs, (r) => r.time);
      Array.from(byTime.keys())
        .sort((a, b) => a - b)
        .forEach((t) => {
          const items = byTime.get(t)!;
          const evs = items.filter((it) => it.event === 1).length;
          const cens = items.filter((it) => it.event === 0).length;
          if (evs > 0 && nAtRisk > 0) {
            surv = surv * (1 - evs / nAtRisk);
            steps.push({ time: t, surv });
          }
          if (cens > 0) censoredPts.push({ x: xScale(t), y: yScale(surv) });
          nAtRisk -= evs + cens;
        });

      let stepPath = `M ${xScale(0)} ${yScale(1.0)} `;
      for (let i = 1; i < steps.length; i++) {
        stepPath += `H ${xScale(steps[i].time)} V ${yScale(steps[i].surv)} `;
      }
      stepPath += `H ${xScale(maxTime)} `;

      return {
        group: grp,
        nInitial: grpRecs.length,
        events: grpRecs.filter((r) => r.event === 1).length,
        stepPath,
        censoredPts,
        color: palette.colors[idx % palette.colors.length],
      };
    });

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: { nSubjects: records.length, curves: curves.map((c) => ({ group: c.group, n: c.nInitial, events: c.events })) },
      xLabelResolved: config.xLabel || cleanAxisName(resolvedX, 'Time'),
      yLabelResolved: 'Survival Probability S(t)',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: { type: 'kaplan_meier', xScale, yScale, curves, medianSurvY: yScale(0.5) },
    };
  }

  // ------------------------------------------------------------------
  // 14. META-ANALYSIS / SUBGROUP EFFECT FOREST PLOT
  // ------------------------------------------------------------------
  if (normalizedType === 'forest_plot') {
    const resolvedX = hasCol(xCol) ? xCol! : getCategoricalColumns(data)[0];
    const resolvedY = hasCol(yCol) ? yCol! : getNumericColumns(data, true)[0];
    const groups = resolvedX
      ? Array.from(
        new Set(
          data
            .map((r) => r[resolvedX])
            .filter((v) => v !== null && v !== undefined && v !== '')
            .map((v) => String(v))
        )
      )
      : [];

    let rows: { group: string; mean: number; sem: number; ciLower: number; ciUpper: number; n: number; weight: number }[] = [];
    let resolvedXLabel = `${cleanAxisName(resolvedY)} Estimate (95% CI)`;
    let resolvedYLabel = cleanAxisName(resolvedX);

    if (resolvedX && resolvedY && groups.length >= 2 && groups.length <= 20) {
      rows = groups
        .slice(0, 12)
        .map((grp) => {
          const vals = data
            .filter((d) => String(d[resolvedX]) === grp)
            .map((d) => Number(d[resolvedY]))
            .filter((v) => !isNaN(v) && isFinite(v));
          if (vals.length === 0) return null;
          const desc = calculateDescriptive(vals);
          const ciLower = desc.ci95Lower;
          const ciUpper = desc.ci95Upper;
          const weight = desc.sem > 0 ? 1 / (desc.sem * desc.sem) : 1;
          return { group: grp, mean: desc.mean, sem: desc.sem, ciLower, ciUpper, n: desc.count, weight };
        })
        .filter(Boolean) as typeof rows;
    } else {
      // Fallback on all-numeric datasets: summarize 95% CI across top continuous parameters
      const numCols = getNumericColumns(data, true).slice(0, 8);
      if (numCols.length < 2) {
        return fail('Forest plot requires valid study/subgroup column (X) + effect variable (Y), or >= 2 numerical metrics.');
      }
      warnings.push('No discrete subgroup column active; plotting continuous variable 95% confidence interval forest summary.');
      rows = numCols
        .map((col) => {
          const vals = data.map((d) => Number(d[col])).filter((v) => !isNaN(v) && isFinite(v));
          if (vals.length < 2) return null;
          const desc = calculateDescriptive(vals);
          const weight = desc.sem > 0 ? 1 / (desc.sem * desc.sem) : 1;
          return { group: col, mean: desc.mean, sem: desc.sem, ciLower: desc.ci95Lower, ciUpper: desc.ci95Upper, n: desc.count, weight };
        })
        .filter(Boolean) as typeof rows;
      resolvedXLabel = 'Mean Estimate (95% CI)';
      resolvedYLabel = 'Numerical Variables';
    }

    if (rows.length < 2) return fail('Insufficient subgroup numeric records for Forest plot.');

    const sumW = rows.reduce((a, r) => a + r.weight, 0) || 1;
    const pooledMean = rows.reduce((a, r) => a + r.mean * r.weight, 0) / sumW;
    const pooledSe = Math.sqrt(1 / sumW);
    const pooledLower = pooledMean - 1.96 * pooledSe;
    const pooledUpper = pooledMean + 1.96 * pooledSe;

    const domainLabels = [...rows.map((r) => r.group), 'Pooled Estimate'];
    const margin = { top: 44, right: 32, bottom: 64, left: 110 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const yScale = d3.scaleBand().domain(domainLabels).range([0, innerHeight]).padding(0.35);
    const allMin = Math.min(0, d3.min(rows, (r) => r.ciLower) ?? 0, pooledLower);
    const allMax = Math.max(0, d3.max(rows, (r) => r.ciUpper) ?? 1, pooledUpper);
    const pad = (allMax - allMin) * 0.12 || 1;
    const xScale = d3.scaleLinear().domain([allMin - pad, allMax + pad]).range([0, innerWidth]);

    const plottedRows = rows.map((r) => ({ ...r, yPos: (yScale(r.group) || 0) + yScale.bandwidth() / 2 }));

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        subgroups: rows.length,
        pooledEstimate: Number(pooledMean.toFixed(4)),
        pooledCI95: [Number(pooledLower.toFixed(4)), Number(pooledUpper.toFixed(4))],
      },
      xLabelResolved: resolvedXLabel,
      yLabelResolved: resolvedYLabel,
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'forest_plot',
        xScale,
        yScale,
        rows: plottedRows,
        pooled: {
          mean: pooledMean,
          ciLower: pooledLower,
          ciUpper: pooledUpper,
          yPos: (yScale('Pooled Estimate') || 0) + yScale.bandwidth() / 2,
        },
        nullLineX: xScale(0),
      },
    };
  }

  // ------------------------------------------------------------------
  // 15. PIE CHART (PROPORTIONAL CATEGORY COMPOSITION)
  // ------------------------------------------------------------------
  if (normalizedType === 'pie_chart') {
    const col = hasCol(xCol) ? xCol! : hasCol(hueCol) ? hueCol! : getCategoricalColumns(data)[0];
    if (!col) {
      return fail('Pie chart requires a valid categorical or binary column on the X-axis.');
    }

    const countsMap = new Map<string, number>();
    let totalValid = 0;
    for (const r of data) {
      const raw = r[col];
      if (raw === null || raw === undefined || String(raw).trim() === '') continue;
      const label = String(raw).trim();
      countsMap.set(label, (countsMap.get(label) || 0) + 1);
      totalValid++;
    }
    if (countsMap.size < 2 || totalValid === 0) {
      return fail(`Pie chart requires at least 2 distinct categories in "${col}" (found ${countsMap.size}).`);
    }

    let entries = Array.from(countsMap.entries()).sort((a, b) => b[1] - a[1]);
    if (entries.length > 7) {
      const top = entries.slice(0, 6);
      const otherCount = entries.slice(6).reduce((s, e) => s + e[1], 0);
      entries = [...top, ['Other Categories', otherCount]];
    }

    const margin = { top: 36, right: 160, bottom: 28, left: 28 };
    const innerWidth = Math.max(140, width - margin.left - margin.right);
    const innerHeight = Math.max(140, height - margin.top - margin.bottom);
    const radius = Math.max(48, Math.min(innerWidth, innerHeight) / 2 - 12);

    const pieGen = d3.pie<[string, number]>().value((d) => d[1]).sort(null);
    const arcGen = d3.arc<d3.PieArcDatum<[string, number]>>().innerRadius(0).outerRadius(radius);
    const labelArcGen = d3.arc<d3.PieArcDatum<[string, number]>>().innerRadius(radius * 0.62).outerRadius(radius * 0.62);

    const slices = pieGen(entries).map((arcData, idx) => {
      const [label, count] = arcData.data;
      const pct = Math.round((count / totalValid) * 1000) / 10;
      const centroid = labelArcGen.centroid(arcData);
      return {
        label,
        count,
        percentage: pct,
        path: arcGen(arcData) || '',
        centroidX: centroid[0],
        centroidY: centroid[1],
        color: palette.colors[idx % palette.colors.length],
      };
    });

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        variable: col,
        totalObservations: totalValid,
        categoryCount: entries.length,
        categories: slices.map((s) => ({ category: s.label, count: s.count, percentage: s.percentage })),
      },
      xLabelResolved: cleanAxisName(col),
      yLabelResolved: 'Proportion (%)',
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'pie_chart',
        centerX: innerWidth / 2,
        centerY: innerHeight / 2,
        radius,
        slices,
      },
    };
  }

  // ------------------------------------------------------------------
  // 16. ACTUAL VS PREDICTED PLOT (REGRESSION DIAGNOSTICS)
  // ------------------------------------------------------------------
  if (normalizedType === 'actual_vs_predicted') {
    const resolvedMlEval = mlEval || extractMlEvaluationFromConfig(config);
    let points: { actual: number; predicted: number }[] = [];
    let targetName = resolvedMlEval?.targetColumn || '';
    let algoLabel = resolvedMlEval?.algorithm || 'Regression Model';

    if (
      resolvedMlEval?.testPredictions &&
      Array.isArray(resolvedMlEval.testPredictions) &&
      resolvedMlEval.testPredictions.length >= 3
    ) {
      points = resolvedMlEval.testPredictions
        .map((p: any) => ({
          actual: Number(p.actual),
          predicted: Number(p.predicted),
        }))
        .filter((p) => Number.isFinite(p.actual) && Number.isFinite(p.predicted));
    }

    // Fallback 1: explicit paired Actual (xCol) & Predicted (yCol) columns in dataset
    if (points.length < 3 && hasCol(xCol) && hasCol(yCol) && xCol !== yCol && (columnMappings.actualCol || /actual|predicted|y_hat|y_pred/i.test(`${xCol} ${yCol}`))) {
      points = data
        .map((r) => ({ actual: Number(r[xCol!]), predicted: Number(r[yCol!]) }))
        .filter((p) => Number.isFinite(p.actual) && Number.isFinite(p.predicted));
      targetName = xCol!;
      algoLabel = `${yCol} vs ${xCol}`;
    }

    // Fallback 2: live 75/25 holdout linear regression fit predicting continuous target Y from numeric features
    if (points.length < 3) {
      const numCols = getNumericColumns(data, true);
      const yTarget = hasCol(yCol) && numCols.includes(yCol!) ? yCol! : numCols[numCols.length - 1];
      const predCols = numCols.filter((c) => c !== yTarget).slice(0, 8);
      if (yTarget && predCols.length >= 1) {
        try {
          const clean = data.filter(
            (r) => Number.isFinite(Number(r[yTarget])) && predCols.every((c) => Number.isFinite(Number(r[c])))
          );
          if (clean.length >= 10) {
            const trainRes = trainModel(clean, 'regression', 'ridge_regression', predCols, yTarget, {
              seed: 42,
              testRatio: 0.25,
            });
            const splitIdx = Math.floor(clean.length * 0.75);
            // Predict directly on holdout slice using ridge artifact
            const weights = trainRes.artifact.weights || [];
            const bias = trainRes.artifact.bias ?? 0;
            const means = trainRes.artifact.scaler?.means || [];
            const stds = trainRes.artifact.scaler?.stds || [];
            points = clean.slice(splitIdx).map((r) => {
              let pred = bias;
              predCols.forEach((f, j) => {
                const z = (Number(r[f]) - (means[j] || 0)) / (stds[j] || 1);
                pred += (weights[j] || 0) * z;
              });
              return { actual: Number(r[yTarget]), predicted: pred };
            });
            targetName = yTarget;
            algoLabel = `Ridge Holdout Regression (${predCols.length} predictors)`;
          }
        } catch {}
      }
    }

    if (points.length < 3) {
      return fail(
        'Actual vs Predicted plot requires a saved regression ML model or at least 2 continuous numeric columns to fit a holdout regressor.'
      );
    }

    const margin = { top: 44, right: 30, bottom: 64, left: 72 };
    const innerWidth = Math.max(120, width - margin.left - margin.right);
    const innerHeight = Math.max(120, height - margin.top - margin.bottom);

    const allVals = [...points.map((p) => p.actual), ...points.map((p) => p.predicted)];
    const rawMin = d3.min(allVals) ?? 0;
    const rawMax = d3.max(allVals) ?? 1;
    const pad = (rawMax - rawMin) * 0.08 || 1;
    const minDomain = rawMin - pad;
    const maxDomain = rawMax + pad;

    const xScale = d3.scaleLinear().domain([minDomain, maxDomain]).range([0, innerWidth]);
    const yScale = d3.scaleLinear().domain([minDomain, maxDomain]).range([innerHeight, 0]);

    let ssRes = 0;
    let ssAbs = 0;
    const meanAct = d3.mean(points, (p) => p.actual) || 0;
    let ssTot = 0;
    for (const pt of points) {
      const err = pt.actual - pt.predicted;
      ssRes += err * err;
      ssAbs += Math.abs(err);
      ssTot += Math.pow(pt.actual - meanAct, 2);
    }
    const rmse = Math.sqrt(ssRes / points.length);
    const mae = ssAbs / points.length;
    const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;

    return {
      valid: true,
      warnings,
      normalizedType,
      statistics: {
        n: points.length,
        targetColumn: targetName,
        algorithm: algoLabel,
        rSquared: Number(r2.toFixed(4)),
        rmse: Number(rmse.toFixed(4)),
        mae: Number(mae.toFixed(4)),
      },
      xLabelResolved: config.xLabel || `Actual ${cleanAxisName(targetName || 'Observed')}`,
      yLabelResolved: config.yLabel || `Predicted ${cleanAxisName(targetName || 'Fitted')}`,
      margin,
      innerWidth,
      innerHeight,
      preset,
      palette,
      chart: {
        type: 'actual_vs_predicted',
        xScale,
        yScale,
        points: points.slice(0, 400),
        identityLine: {
          x1: xScale(minDomain),
          y1: yScale(minDomain),
          x2: xScale(maxDomain),
          y2: yScale(maxDomain),
        },
        r2: r2.toFixed(3),
        rmse: rmse.toFixed(3),
        n: points.length,
      },
    };
  }

  return fail(`Unsupported chart topology "${rawChartType}".`);
}

/**
 * Generates an accurate scientific caption from computed figure geometry & statistics.
 */
export function buildFigureCaptionFromGeometry(
  title: string,
  geom: FigureComputationResult
): string {
  const { normalizedType, statistics, xLabelResolved, yLabelResolved, preset } = geom;
  const s = statistics || {};

  if (!geom.valid) {
    return `Validation blocked: ${geom.error || 'Incompatible dataset mapping.'}`;
  }

  switch (normalizedType) {
    case 'box_jitter': {
      const grpTxt = Array.isArray(s.groups)
        ? s.groups.map((g: any) => `${g.group} (n=${g.n}, med=${g.median})`).join('; ')
        : '';
      const testTxt = s.statTest ? ` ${s.statTest.test}: p = ${s.statTest.pValue < 0.001 ? '< 0.001' : s.statTest.pValue.toFixed(4)}.` : '';
      return `${title}. Box-and-whisker comparison of ${yLabelResolved} across ${xLabelResolved} cohorts [${grpTxt}]. Boxes span Q1–Q3 (IQR), horizontal bars mark medians, whiskers reflect Tukey 1.5×IQR bounds, and circles mark statistical outliers.${testTxt} (${preset.name} spec).`;
    }
    case 'grouped_bar_error':
    case 'bar': {
      const barTxt = Array.isArray(s.bars)
        ? s.bars
          .slice(0, 6)
          .map((b: any) => `${b.group}${b.subgroup ? ` [${b.subgroup}]` : ''}: ${b.mean.toFixed(2)} ± ${b.sem.toFixed(2)} (n=${b.n})`)
          .join('; ')
        : '';
      return `${title}. Error-bar plot reporting exact arithmetic means ± standard error of the mean (SEM) for ${yLabelResolved} stratified by ${xLabelResolved} [${barTxt}].`;
    }
    case 'violin': {
      const vTxt = Array.isArray(s.groups)
        ? s.groups.map((g: any) => `${g.group} (n=${g.n}, median=${g.median})`).join('; ')
        : '';
      return `${title}. Violin distribution comparing kernel density envelopes (Silverman bandwidth), internal IQR quartile boxes, and medians of ${yLabelResolved} by ${xLabelResolved} [${vTxt}].`;
    }
    case 'histogram_kde':
      return `${title}. Empirical histogram with overlaid Gaussian KDE density curve for ${s.variable || xLabelResolved} across n=${s.n} observations (mean=${s.mean}, median=${s.median}, SD=${s.sd}, skewness=${s.skewness}).`;
    case 'scatter_regression':
      return `${title}. Bivariate OLS linear regression across n=${s.n} complete pairs: ${s.equation} (R² = ${s.rSquared}, Pearson r = ${s.pearsonR}, p = ${s.pValue < 0.001 ? '< 0.001' : s.pValue?.toFixed(4)}). Shaded band indicates the 95% confidence interval of the linear fit.`;
    case 'line_graph':
      return `${title}. Sequential trajectory plot of ${yLabelResolved} across ${xLabelResolved} (${s.nPoints} observations, ${s.seriesCount} series).`;
    case 'roc_curve':
      return `${title}. Receiver Operating Characteristic (ROC) curve evaluated on holdout test set (N=${s.testSize ?? '—'}, target="${s.targetColumn || 'target'}", algorithm=${s.algorithm || 'classifier'}). Area Under the Curve: AUC = ${Number(s.rocAuc || 0).toFixed(3)}. Dashed diagonal denotes chance discrimination (AUC = 0.500).`;
    case 'confusion_matrix':
      return `${title}. Holdout classification confusion matrix (N=${s.total}, target="${s.targetColumn || 'target'}"). Cells display exact counts, row percentages, and overall percentages across true vs predicted classes (${(s.labels || []).join(' vs ')}).`;
    case 'pca_plot':
      return `${title}. Standardized Principal Component Analysis (PCA) of ${s.nObservations} observations across ${s.nFeaturesStandardized} numeric predictors. PC1 explains ${s.varianceExplainedPC1Pct}% and PC2 explains ${s.varianceExplainedPC2Pct}% of variance (${s.cumulativeVariancePct}% cumulative).`;
    case 'heatmap_corr':
      return `${title}. Pairwise Pearson correlation matrix across ${s.variables?.length || 0} numeric variables (N=${s.nObservations}, ID columns excluded).${s.strongestPair ? ` Strongest pair: ${s.strongestPair.col1} vs ${s.strongestPair.col2} (r = ${s.strongestPair.r}).` : ''}`;
    case 'heatmap':
      return `${title}. Two-dimensional standardized Z-score heatmap across ${s.features?.length || 0} variables and ${s.rowCountDisplayed} stratified observations sampled from N=${s.totalDatasetRows}.`;
    case 'volcano':
      return `${title}. Volcano plot across ${s.totalFeatures} features (|Log2FC| ≥ ${s.fcCutoff}, p < ${s.pCutoff}): ${s.upregulated} upregulated, ${s.downregulated} downregulated.`;
    case 'kaplan_meier':
      return `${title}. Kaplan–Meier survival curve (N=${s.nSubjects}) with right-censored markers.`;
    case 'forest_plot':
      return `${title}. Meta-analysis forest plot across ${s.subgroups} subgroups showing 95% CI whiskers and pooled estimate = ${s.pooledEstimate} [${s.pooledCI95?.[0]}, ${s.pooledCI95?.[1]}].`;
    case 'pie_chart': {
      const catTxt = Array.isArray(s.categories)
        ? s.categories.slice(0, 5).map((c: any) => `${c.category}: ${c.percentage}% (n=${c.count})`).join('; ')
        : '';
      return `${title}. Proportional composition pie chart of ${s.variable || xLabelResolved} across N=${s.totalObservations} observations [${catTxt}].`;
    }
    case 'actual_vs_predicted':
      return `${title}. Holdout calibration plot comparing Actual vs Predicted ${s.targetColumn || 'target'} values across N=${s.n} observations (${s.algorithm}: R² = ${s.rSquared}, RMSE = ${s.rmse}, MAE = ${s.mae}). Dashed diagonal indicates exact 1:1 agreement.`;
    default:
      return title;
  }
}

/**
 * Mandatory Pre-Publication Consistency Validation Engine (Section 11).
 */
export function validateFigureForPublication(params: {
  figure: any;
  activeProjectId: string;
  activeDataset: any;
  datasetRows: Record<string, any>[];
  associatedMlModel?: any;
  figureNumber: number;
  seenFigureIds: Set<string>;
  seenFigureNumbers: Set<number>;
}): { valid: boolean; errors: string[]; warnings: string[]; geometry?: FigureComputationResult } {
  const { figure, activeProjectId, activeDataset, datasetRows, associatedMlModel, figureNumber, seenFigureIds, seenFigureNumbers } = params;
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!figure?.id) errors.push('Missing unique Figure ID.');
  else if (seenFigureIds.has(figure.id)) errors.push(`Duplicate Figure ID detected: ${figure.id}`);
  seenFigureIds.add(figure?.id || '');

  if (seenFigureNumbers.has(figureNumber)) errors.push(`Duplicate Figure Number: Figure ${figureNumber}`);
  seenFigureNumbers.add(figureNumber);

  if (figure.projectId && figure.projectId !== activeProjectId) {
    errors.push(`Project mismatch: figure belongs to project ${figure.projectId}, not active project ${activeProjectId}.`);
  }

  if (activeDataset && figure.datasetId && figure.datasetId !== activeDataset.id) {
    errors.push(
      `Dataset mismatch: Figure "${figure.title}" belongs to another dataset (${figure.datasetId}) rather than active dataset "${activeDataset.name}" (${activeDataset.id}).`
    );
  }

  let fConfig: ScientificFigureConfig = {};
  let fMappings: ColumnMappings = {};
  try {
    fConfig = typeof figure.figureConfig === 'string' ? JSON.parse(figure.figureConfig) : figure.figureConfig || {};
    fMappings = typeof figure.columnMappings === 'string' ? JSON.parse(figure.columnMappings) : figure.columnMappings || {};
  } catch {
    errors.push('Invalid JSON in figure configuration or column mappings.');
  }

  const origMlSnap = extractMlEvaluationFromConfig(fConfig);
  if (origMlSnap && associatedMlModel) {
    let modelMetrics: any = {};
    try {
      modelMetrics =
        typeof associatedMlModel.metrics === 'string'
          ? JSON.parse(associatedMlModel.metrics)
          : associatedMlModel.metrics || {};
    } catch {}
    if (origMlSnap.targetColumn && associatedMlModel.targetColumn && origMlSnap.targetColumn !== associatedMlModel.targetColumn) {
      errors.push(`Saved figure ML snapshot target ("${origMlSnap.targetColumn}") mismatches linked model target ("${associatedMlModel.targetColumn}").`);
    }
    if (
      typeof modelMetrics.rocAuc === 'number' &&
      Number.isFinite(modelMetrics.rocAuc) &&
      typeof origMlSnap.rocAuc === 'number' &&
      Number.isFinite(origMlSnap.rocAuc) &&
      Math.abs(Number(modelMetrics.rocAuc) - Number(origMlSnap.rocAuc)) > 0.01
    ) {
      errors.push(`Saved figure ROC-AUC (${origMlSnap.rocAuc}) is out of sync with linked model ROC-AUC (${modelMetrics.rocAuc}). Re-save figure from Figure Studio.`);
    }
  }

  if (associatedMlModel) {
    const freshSnap = buildMlEvaluationSnapshot(associatedMlModel);
    if (freshSnap) fConfig.mlEvaluation = freshSnap;
  }

  const geom = computeFigureGeometry({
    chartType: figure.chartType,
    data: datasetRows,
    columnMappings: fMappings,
    journalPreset: figure.journalPreset || 'nature',
    colorPalette: figure.colorPalette || 'grayscale',
    config: fConfig,
  });

  if (!geom.valid) {
    errors.push(geom.error || 'Figure geometry validation failed.');
  }
  warnings.push(...geom.warnings);

  // Additional strict ML validation checks when chart is ML diagnostic
  if (geom.normalizedType === 'roc_curve' || geom.normalizedType === 'confusion_matrix') {
    const ml = extractMlEvaluationFromConfig(fConfig);
    if (!ml) {
      errors.push('ML figure lacks linked saved ML evaluation snapshot.');
    } else {
      if (!ml.targetColumn) warnings.push('ML target variable name not recorded on figure metadata.');
      if (associatedMlModel) {
        let modelMetrics: any = {};
        try {
          modelMetrics =
            typeof associatedMlModel.metrics === 'string'
              ? JSON.parse(associatedMlModel.metrics)
              : associatedMlModel.metrics || {};
        } catch { }

        if (ml.targetColumn && associatedMlModel.targetColumn && ml.targetColumn !== associatedMlModel.targetColumn) {
          errors.push(`Target mismatch: Figure has "${ml.targetColumn}", model has "${associatedMlModel.targetColumn}".`);
        }
        if (
          modelMetrics.confusionMatrix?.total !== undefined &&
          ml.confusionMatrix?.total !== undefined &&
          modelMetrics.confusionMatrix.total !== ml.confusionMatrix.total
        ) {
          errors.push(`Holdout N mismatch between figure (${ml.confusionMatrix.total}) and ML model (${modelMetrics.confusionMatrix.total}).`);
        }
        if (
          typeof modelMetrics.rocAuc === 'number' &&
          Number.isFinite(modelMetrics.rocAuc) &&
          typeof ml.rocAuc === 'number' &&
          Number.isFinite(ml.rocAuc) &&
          Math.abs(Number(modelMetrics.rocAuc) - Number(ml.rocAuc)) > 0.002
        ) {
          errors.push(`ROC-AUC mismatch between figure (${ml.rocAuc}) and ML model (${modelMetrics.rocAuc}).`);
        }
      }
    }
  }

  // Axis label check
  const rowCols = datasetRows.length > 0 ? new Set(Object.keys(datasetRows[0])) : new Set<string>();
  if (rowCols.size > 0) {
    if (fMappings.x && !rowCols.has(fMappings.x) && geom.normalizedType !== 'roc_curve' && geom.normalizedType !== 'confusion_matrix' && geom.normalizedType !== 'pca_plot' && geom.normalizedType !== 'heatmap_corr' && geom.normalizedType !== 'heatmap') {
      errors.push(`Mapped X variable "${fMappings.x}" does not exist in active dataset.`);
    }
    if (fMappings.y && !rowCols.has(fMappings.y) && geom.normalizedType !== 'histogram_kde' && geom.normalizedType !== 'roc_curve' && geom.normalizedType !== 'confusion_matrix' && geom.normalizedType !== 'pca_plot' && geom.normalizedType !== 'heatmap_corr' && geom.normalizedType !== 'heatmap') {
      errors.push(`Mapped Y variable "${fMappings.y}" does not exist in active dataset.`);
    }
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    geometry: geom,
  };
}
