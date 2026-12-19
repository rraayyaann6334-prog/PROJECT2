import { ColumnMetadata } from './data-processor';
import { FigureConfig } from '@/components/figures/FigureRenderer';
import { pickBestTargetColumn } from './target-selector';

export type ResearchDomain =
  | 'Biomedical & Pharmacology'
  | 'Molecular Oncology & Genomics'
  | 'Machine Learning & Diagnostics'
  | 'Climate & Environmental Sciences'
  | 'Materials Science & Engineering'
  | 'Financial & Economics'
  | 'General Scientific Research';

export interface DatasetProfile {
  dimensions: { rows: number; cols: number };
  numericalCols: string[];
  categoricalCols: string[];
  binaryCols: string[];
  dateCols: string[];
  targetCol: string | null;
  groupingCols: string[];
  doseCol: string | null;
  timeCol: string | null;
  survivalTimeCol: string | null;
  survivalEventCol: string | null;
  volcanoFcCol: string | null;
  volcanoPValCol: string | null;
  domain: ResearchDomain;
  domainConfidence: number;
  domainSummary: string;
}

export interface FigureRecommendation {
  id: string;
  chartType: string;
  title: string;
  rationale: string;
  domainCategory: string;
  columnMappings: {
    x?: string;
    y?: string;
    hue?: string;
    size?: string;
  };
  figureConfig: FigureConfig;
  supported: boolean;
  supportReason?: string;
}

/**
 * Inspects column metadata and sample rows to profile dataset structure and detect research domain.
 */
export function profileDataset(
  columns: ColumnMetadata[],
  rowsSample: Record<string, any>[] = [],
  rowCount: number = 0
): DatasetProfile {
  const colNames = columns.map((c) => c.name.toLowerCase());

  const numericalCols = columns.filter((c) => c.type === 'numerical').map((c) => c.name);
  const categoricalCols = columns.filter((c) => c.type === 'categorical').map((c) => c.name);
  const binaryCols = columns.filter((c) => c.type === 'binary').map((c) => c.name);

  // Grouping candidates: categorical or binary columns with 2 to 12 distinct categories
  const groupingCols = columns
    .filter((c) => (c.type === 'categorical' || c.type === 'binary') && (c.uniqueCount ?? 2) >= 2 && (c.uniqueCount ?? 2) <= 12)
    .map((c) => c.name);

  // Date / Time columns
  const dateCols = columns
    .filter(
      (c) =>
        c.type === 'date' ||
        ['date', 'time', 'year', 'month', 'day', 'timestamp', 'hour'].some((k) => c.name.toLowerCase().includes(k))
    )
    .map((c) => c.name);

  // Inferred Target / Classification column (canonical exact-word scoring beats accidental substring matches like 'outcome' inside 'poutcome')
  const pickedTarget = pickBestTargetColumn(columns, {
    allowedTypes: ['binary', 'categorical', 'numerical'],
  });
  const targetCol: string | null = pickedTarget ? pickedTarget.name : null;

  // Dose column
  let doseCol: string | null = null;
  const doseCandidates = ['dose', 'dosage', 'concentration', 'treatment_amount', 'mg'];
  for (const dc of doseCandidates) {
    const found = columns.find((c) => c.name.toLowerCase().includes(dc));
    if (found) {
      doseCol = found.name;
      break;
    }
  }

  // Time-to-event (Survival)
  let survivalTimeCol: string | null = null;
  let survivalEventCol: string | null = null;
  const timeCandidates = ['survival_months', 'survival_days', 'time', 'duration', 'followup_time', 'days_to_death'];
  for (const tc of timeCandidates) {
    const found = numericalCols.find((c) => c.toLowerCase().includes(tc) || tc.includes(c.toLowerCase()));
    if (found) {
      survivalTimeCol = found;
      break;
    }
  }
  const eventCandidates = ['vital_status', 'event', 'status', 'death', 'censored', 'recurrence'];
  for (const ec of eventCandidates) {
    const found = columns.find((c) => (c.type === 'binary' || c.type === 'categorical') && (c.name.toLowerCase().includes(ec) || ec.includes(c.name.toLowerCase())));
    if (found) {
      survivalEventCol = found.name;
      break;
    }
  }

  // Volcano columns (Log2FC & p-value)
  let volcanoFcCol: string | null = null;
  let volcanoPValCol: string | null = null;
  for (const nc of numericalCols) {
    const l = nc.toLowerCase();
    if (l.includes('log2fc') || l.includes('fold_change') || l.includes('fc') || l.includes('logfc')) {
      volcanoFcCol = nc;
    }
    if (l.includes('pval') || l.includes('p_val') || l.includes('pvalue') || l.includes('padj') || l.includes('fdr')) {
      volcanoPValCol = nc;
    }
  }

  // Time column for time-series
  let timeCol: string | null = dateCols[0] || null;
  if (!timeCol) {
    const timeWord = columns.find((c) => ['month', 'year', 'day', 'step', 'epoch', 'time'].includes(c.name.toLowerCase()));
    if (timeWord) timeCol = timeWord.name;
  }

  // Domain Detection Heuristics
  let domain: ResearchDomain = 'General Scientific Research';
  let domainConfidence = 0.5;
  let domainSummary = 'Multi-variable empirical dataset with continuous and categorical attributes.';

  // 1. Molecular Oncology & Genomics
  const oncologyScore = colNames.filter((c) =>
    ['stage', 'tumor', 'metastasis', 'gene', 'tp53', 'egfr', 'myc', 'ki67', 'rna', 'expression', 'mutation'].some((k) => c.includes(k))
  ).length;

  // 2. Machine Learning / Diagnostic Classification (e.g. Wisconsin Diagnostic Breast Cancer)
  const mlScore = colNames.filter((c) =>
    ['diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'compactness', 'concavity', 'symmetry', 'fractal_dimension'].some((k) => c.includes(k))
  ).length;

  // 3. Clinical Pharmacology & Drug Efficacy
  const pharmacologyScore = colNames.filter((c) =>
    ['cohort', 'patient', 'patient_id', 'crp', 'systolic_bp', 'bp', 'bmi', 'responder', 'adverse_event', 'dose', 'drug', 'placebo'].some((k) => c.includes(k))
  ).length;

  // 4. Climate & Environmental Sciences
  const climateScore = colNames.filter((c) =>
    ['temperature', 'rainfall', 'precipitation', 'humidity', 'co2', 'solar', 'wind', 'weather', 'climate', 'pressure', 'pm25'].some((k) => c.includes(k))
  ).length;

  // 5. Materials Science & Engineering
  const materialsScore = colNames.filter((c) =>
    ['composition', 'annealing', 'bandgap', 'efficiency', 'voc', 'jsc', 'fill_factor', 'stability', 'stress', 'strain', 'hardness', 'tensile'].some((k) => c.includes(k))
  ).length;

  // 6. Finance, Banking & Economics
  const financeScore = colNames.filter((c) =>
    [
      'price',
      'revenue',
      'return',
      'stock',
      'gdp',
      'inflation',
      'cost',
      'profit',
      'dividend',
      'loan',
      'housing',
      'credit',
      'euribor',
      'balance',
      'deposit',
      'campaign',
      'default',
      'interest',
      'mortgage',
      'income',
      'salary',
      'bank',
      'subscription',
      'emp.var',
    ].some((k) => c.includes(k))
  ).length;

  if (mlScore >= 3 || (colNames.includes('diagnosis') && numericalCols.length >= 4)) {
    domain = 'Machine Learning & Diagnostics';
    domainConfidence = 0.95;
    domainSummary = `Diagnostic classification dataset with ${numericalCols.length} continuous morphological features and binary target label.`;
  } else if (oncologyScore >= 2 || (colNames.includes('stage') && colNames.some((c) => c.includes('norm') || c.includes('gene')))) {
    domain = 'Molecular Oncology & Genomics';
    domainConfidence = 0.92;
    domainSummary = 'Tumor grading and genomic biomarker profile evaluating gene expression across disease stages.';
  } else if (pharmacologyScore >= 2 || (colNames.includes('cohort') && colNames.some((c) => c.includes('treatment') || c.includes('crp') || c.includes('dose')))) {
    domain = 'Biomedical & Pharmacology';
    domainConfidence = 0.92;
    domainSummary = 'Clinical trial pharmacology evaluation comparing patient therapeutic cohorts and biomarker responses.';
  } else if (climateScore >= 2 || (colNames.includes('temperature') && (colNames.includes('rainfall') || colNames.includes('co2')))) {
    domain = 'Climate & Environmental Sciences';
    domainConfidence = 0.94;
    domainSummary = 'Observational climate and meteorological time-series tracking environmental indicators.';
  } else if (materialsScore >= 2 || (colNames.includes('composition') && colNames.includes('efficiency'))) {
    domain = 'Materials Science & Engineering';
    domainConfidence = 0.91;
    domainSummary = 'Photovoltaic and solid-state materials characterization testing optoelectronic device performance.';
  } else if (financeScore >= 2) {
    domain = 'Financial & Economics';
    domainConfidence = 0.88;
    const isBankMarketing =
      colNames.includes('campaign') ||
      colNames.includes('poutcome') ||
      colNames.includes('euribor3m') ||
      colNames.includes('deposit') ||
      (colNames.includes('duration') && colNames.includes('housing') && colNames.includes('loan'));
    domainSummary = isBankMarketing
      ? 'Direct retail bank telemarketing campaign dataset profiling customer demographics, banking/loan status, contact telemetry, and macroeconomic indicators targeting term-deposit subscription.'
      : 'Financial, real estate, and economic tabular indicators for predictive modeling and quantitative analysis.';
  }

  return {
    dimensions: { rows: rowCount || rowsSample.length, cols: columns.length },
    numericalCols,
    categoricalCols,
    binaryCols,
    dateCols,
    targetCol,
    groupingCols,
    doseCol,
    timeCol,
    survivalTimeCol,
    survivalEventCol,
    volcanoFcCol,
    volcanoPValCol,
    domain,
    domainConfidence,
    domainSummary,
  };
}

/**
 * Validates whether the dataset structure can mathematically and semantically support the requested figure.
 */
export function validateFigureSupport(
  chartType: string,
  profile: DatasetProfile,
  mappings: { x?: string; y?: string; hue?: string }
): { supported: boolean; reason?: string } {
  const { numericalCols, groupingCols, survivalTimeCol, survivalEventCol, volcanoFcCol, volcanoPValCol } = profile;

  switch (chartType) {
    case 'box_jitter':
    case 'box_plot':
    case 'violin':
    case 'grouped_bar_error':
    case 'grouped_bar':
    case 'bar':
    case 'bar_sem': {
      if (groupingCols.length === 0) {
        return {
          supported: false,
          reason: 'Requires at least one categorical or binary grouping variable with 2+ cohorts on the X-axis.',
        };
      }
      if (numericalCols.length === 0) {
        return {
          supported: false,
          reason: 'Requires at least one continuous numerical variable on the Y-axis.',
        };
      }
      return { supported: true };
    }

    case 'scatter_regression':
    case 'scatter_ols':
    case 'scatter': {
      if (numericalCols.length < 2) {
        return {
          supported: false,
          reason: 'Scatter regression requires at least two continuous numerical variables for X and Y.',
        };
      }
      return { supported: true };
    }

    case 'line_graph':
    case 'line_trajectory': {
      if (numericalCols.length === 0) {
        return {
          supported: false,
          reason: 'Trajectory line plot requires continuous numerical metrics on the Y-axis.',
        };
      }
      return { supported: true };
    }

    case 'histogram_kde':
    case 'histogram': {
      if (numericalCols.length === 0) {
        return {
          supported: false,
          reason: 'Distribution histogram requires a continuous numerical variable.',
        };
      }
      return { supported: true };
    }

    case 'kaplan_meier': {
      if (!survivalTimeCol || !survivalEventCol) {
        return {
          supported: false,
          reason: 'Kaplan–Meier survival analysis requires time-to-event (e.g. survival_months) and event status columns.',
        };
      }
      return { supported: true };
    }

    case 'volcano': {
      if (!volcanoFcCol || !volcanoPValCol) {
        return {
          supported: false,
          reason: 'Volcano plot requires differential effect size (Log2 Fold Change) and significance (p-value/FDR) columns.',
        };
      }
      return { supported: true };
    }

    case 'pca_plot':
    case 'pca_2d': {
      if (numericalCols.length < 3) {
        return {
          supported: false,
          reason: 'Principal Component Analysis (PCA) requires at least 3 continuous numerical variables.',
        };
      }
      return { supported: true };
    }

    case 'heatmap_corr':
    case 'correlation_matrix': {
      if (numericalCols.length < 2) {
        return {
          supported: false,
          reason: 'Correlation matrix requires at least 2 numerical columns.',
        };
      }
      return { supported: true };
    }

    case 'roc_curve':
    case 'confusion_matrix': {
      return {
        supported: true,
        reason:
          chartType === 'confusion_matrix'
            ? 'Requires a trained classification ML model on the active dataset (or paired Actual/Predicted label columns).'
            : 'Requires a trained binary classification ML model with holdout prediction probabilities.',
      };
    }

    case 'forest_plot': {
      if (groupingCols.length === 0 || numericalCols.length === 0) {
        return {
          supported: false,
          reason: 'Meta-analysis forest plot requires subgroup/study categories and continuous effect metrics.',
        };
      }
      return { supported: true };
    }

    case 'pie_chart':
    case 'pie': {
      if (groupingCols.length === 0) {
        return {
          supported: false,
          reason: 'Pie chart requires a categorical or binary column.',
        };
      }
      return { supported: true };
    }

    case 'actual_vs_predicted': {
      if (numericalCols.length < 2) {
        return {
          supported: false,
          reason: 'Actual vs Predicted plot requires at least 2 numerical columns or a trained regression model.',
        };
      }
      return { supported: true };
    }

    default:
      return { supported: true };
  }
}

/**
 * Generates dynamic, domain-aware figure recommendations specifically tailored to the uploaded dataset.
 * Does not repeat fixed charts across distinct datasets.
 */
export function recommendFigures(
  profile: DatasetProfile,
  rowsSample: Record<string, any>[] = []
): FigureRecommendation[] {
  const recommendations: FigureRecommendation[] = [];
  const { numericalCols, groupingCols, targetCol, timeCol, domain } = profile;

  const topNum = numericalCols[0] || 'Variable_Y';
  const secondNum = numericalCols[1] || numericalCols[0] || 'Variable_X';
  const thirdNum = numericalCols[2] || secondNum;
  const primaryGroup = groupingCols[0] || 'Cohort';
  const secondaryGroup = groupingCols[1] || primaryGroup;

  const cleanName = (str: string) => str.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase());

  // 1. DOMAIN SPECIFIC RECOMMENDATIONS:

  // === CASE A: MACHINE LEARNING & DIAGNOSTICS (e.g. Wisconsin Diagnostic Breast Cancer) ===
  if (domain === 'Machine Learning & Diagnostics') {
    const diagGroup = targetCol || primaryGroup;
    const keyMetric = numericalCols.find((c) => c.includes('radius') || c.includes('mean')) || topNum;
    const secondaryMetric = numericalCols.find((c) => c.includes('texture') || c.includes('area') || c.includes('perimeter')) || secondNum;

    // Rec 1: Diagnostic Box Plot
    recommendations.push({
      id: 'rec-diag-box',
      chartType: 'box_jitter',
      title: `Diagnostic Divergence: ${cleanName(keyMetric)} by ${cleanName(diagGroup)}`,
      rationale: `Quantifies empirical distribution separation of ${cleanName(keyMetric)} across malignant versus benign diagnosis classes.`,
      domainCategory: 'Diagnostic Stratification',
      columnMappings: { x: diagGroup, y: keyMetric },
      figureConfig: {
        title: `Diagnostic Divergence: ${cleanName(keyMetric)} by ${cleanName(diagGroup)}`,
        xLabel: cleanName(diagGroup),
        yLabel: cleanName(keyMetric),
        unitY: 'mm',
        showBracket: true,
        pText: '*** p < 0.001',
      },
      supported: true,
    });

    // Rec 2: Scatter with OLS Regression Line
    recommendations.push({
      id: 'rec-diag-scatter',
      chartType: 'scatter_regression',
      title: `Morphological Covariance: ${cleanName(secondaryMetric)} vs ${cleanName(keyMetric)}`,
      rationale: `Fits linear OLS regression evaluating co-linearity between primary cell nuclei dimensions.`,
      domainCategory: 'Feature Covariance',
      columnMappings: { x: keyMetric, y: secondaryMetric, hue: diagGroup },
      figureConfig: {
        title: `Morphological Covariance: ${cleanName(secondaryMetric)} vs ${cleanName(keyMetric)}`,
        xLabel: cleanName(keyMetric),
        yLabel: cleanName(secondaryMetric),
        unitX: 'mm',
        unitY: 'μm²',
      },
      supported: true,
    });

    // Rec 3: Morphometric Correlation Matrix Heatmap
    recommendations.push({
      id: 'rec-diag-corr',
      chartType: 'heatmap_corr',
      title: 'Multivariate Diagnostic Feature Correlation Matrix',
      rationale: 'Pairwise Pearson correlation matrix screening for multicollinearity across cellular morphology descriptors.',
      domainCategory: 'Multivariate Screening',
      columnMappings: {},
      figureConfig: {
        title: 'Diagnostic Feature Correlation Matrix',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 4: PCA 2D Cluster Separation
    recommendations.push({
      id: 'rec-diag-pca',
      chartType: 'pca_plot',
      title: 'PCA 2D Projection of Cellular Morphometry (PC1 vs PC2)',
      rationale: 'Unsupervised dimensionality reduction projecting high-dimensional descriptors onto maximal orthogonal variance planes.',
      domainCategory: 'Dimensionality Reduction',
      columnMappings: { hue: diagGroup },
      figureConfig: {
        title: 'PCA 2D Cluster Separation',
        xLabel: 'Principal Component 1',
        yLabel: 'Principal Component 2',
      },
      supported: numericalCols.length >= 3,
    });

    // Rec 5: Feature Distribution Density (KDE)
    recommendations.push({
      id: 'rec-diag-hist',
      chartType: 'histogram_kde',
      title: `Empirical Density Distribution of ${cleanName(keyMetric)}`,
      rationale: 'Gaussian kernel density estimation assessing bi-modal diagnostic clustering.',
      domainCategory: 'Density Profiling',
      columnMappings: { x: keyMetric },
      figureConfig: {
        title: `Empirical Density Distribution of ${cleanName(keyMetric)}`,
        xLabel: cleanName(keyMetric),
        unitX: 'mm',
      },
      supported: true,
    });
  }

  // === CASE B: CLIMATE & ENVIRONMENTAL SCIENCES ===
  else if (domain === 'Climate & Environmental Sciences') {
    const tempCol = numericalCols.find((c) => c.includes('temp')) || topNum;
    const rainCol = numericalCols.find((c) => c.includes('rain') || c.includes('precip')) || secondNum;
    const co2Col = numericalCols.find((c) => c.includes('co2')) || thirdNum;
    const dateOrMonthCol = timeCol || primaryGroup;

    // Rec 1: Longitudinal Trajectory
    recommendations.push({
      id: 'rec-climate-line',
      chartType: 'line_graph',
      title: `Longitudinal Temperature Trajectory Across Observation Periods`,
      rationale: `Tracks temporal temperature progression over sequential measurement intervals.`,
      domainCategory: 'Temporal Dynamics',
      columnMappings: { x: dateOrMonthCol, y: tempCol },
      figureConfig: {
        title: `Longitudinal Progression: ${cleanName(tempCol)} over ${cleanName(dateOrMonthCol)}`,
        xLabel: cleanName(dateOrMonthCol),
        yLabel: cleanName(tempCol),
        unitY: '°C',
      },
      supported: true,
    });

    // Rec 2: Bivariate Scatter (Temp vs Rain / CO2)
    recommendations.push({
      id: 'rec-climate-scatter',
      chartType: 'scatter_regression',
      title: `Atmospheric Coupling: ${cleanName(tempCol)} vs ${cleanName(co2Col)}`,
      rationale: `Evaluates empirical climate forcing through linear regression between thermal and atmospheric metrics.`,
      domainCategory: 'Atmospheric Coupling',
      columnMappings: { x: co2Col, y: tempCol },
      figureConfig: {
        title: `Atmospheric Coupling: ${cleanName(tempCol)} vs ${cleanName(co2Col)}`,
        xLabel: cleanName(co2Col),
        yLabel: cleanName(tempCol),
        unitX: 'ppm',
        unitY: '°C',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 3: Rainfall Histogram & KDE
    recommendations.push({
      id: 'rec-climate-hist',
      chartType: 'histogram_kde',
      title: `Precipitation Frequency Distribution & Empirical Density Curve`,
      rationale: `Examines skewed precipitation distributions and extreme hydrological events.`,
      domainCategory: 'Hydrological Distribution',
      columnMappings: { x: rainCol },
      figureConfig: {
        title: `Precipitation Frequency Distribution: ${cleanName(rainCol)}`,
        xLabel: cleanName(rainCol),
        unitX: 'mm',
      },
      supported: true,
    });

    // Rec 4: Environmental Correlation Matrix
    recommendations.push({
      id: 'rec-climate-corr',
      chartType: 'heatmap_corr',
      title: 'Atmospheric & Meteorological Parameter Correlation Heatmap',
      rationale: 'Pairwise correlation analysis across temperature, precipitation, humidity, and atmospheric carbon.',
      domainCategory: 'Multivariate Correlation',
      columnMappings: {},
      figureConfig: {
        title: 'Meteorological Correlation Matrix',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 5: Seasonal Box Plot
    if (groupingCols.length > 0) {
      recommendations.push({
        id: 'rec-climate-box',
        chartType: 'box_jitter',
        title: `Seasonal Thermal Variance across ${cleanName(primaryGroup)} Cohorts`,
        rationale: `Depicts median and IQR thermal spread across monitoring seasons or regional stations.`,
        domainCategory: 'Seasonal Stratification',
        columnMappings: { x: primaryGroup, y: tempCol },
        figureConfig: {
          title: `Thermal Variance across ${cleanName(primaryGroup)}`,
          xLabel: cleanName(primaryGroup),
          yLabel: cleanName(tempCol),
          unitY: '°C',
        },
        supported: true,
      });
    }
  }

  // === CASE C: MOLECULAR ONCOLOGY & GENOMICS ===
  else if (domain === 'Molecular Oncology & Genomics') {
    const stageCol = groupingCols.find((c) => c.includes('stage')) || primaryGroup;
    const geneCol = numericalCols.find((c) => c.includes('tp53') || c.includes('egfr') || c.includes('myc') || c.includes('norm')) || topNum;
    const tumorSizeCol = numericalCols.find((c) => c.includes('size') || c.includes('tumor')) || secondNum;

    // Rec 1: Gene Expression by Stage Violin
    recommendations.push({
      id: 'rec-onco-violin',
      chartType: 'violin',
      title: `Genomic Biomarker Expression (${cleanName(geneCol)}) across Tumor Stages`,
      rationale: `Displays probability density envelopes and median downregulation across advancing cancer stages.`,
      domainCategory: 'Genomic Profiling',
      columnMappings: { x: stageCol, y: geneCol },
      figureConfig: {
        title: `Oncogene Expression Profile: ${cleanName(geneCol)} by ${cleanName(stageCol)}`,
        xLabel: cleanName(stageCol),
        yLabel: cleanName(geneCol),
        unitY: 'Normalized RPKM',
      },
      supported: true,
    });

    // Rec 2: Tumor Size vs Gene Expression Scatter
    recommendations.push({
      id: 'rec-onco-scatter',
      chartType: 'scatter_regression',
      title: `Phenotypic Tumor Burden vs Genomic Expression (${cleanName(geneCol)})`,
      rationale: `Tests correlation between anatomical tumor burden and molecular driver expression.`,
      domainCategory: 'Translational Regression',
      columnMappings: { x: geneCol, y: tumorSizeCol, hue: stageCol },
      figureConfig: {
        title: `Tumor Burden vs Genomic Expression: ${cleanName(tumorSizeCol)} vs ${cleanName(geneCol)}`,
        xLabel: cleanName(geneCol),
        yLabel: cleanName(tumorSizeCol),
        unitX: 'RPKM',
        unitY: 'cm',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 3: PCA Biplot
    recommendations.push({
      id: 'rec-onco-pca',
      chartType: 'pca_plot',
      title: 'PCA 2D Transcriptomic Mapping across Histologic Stages',
      rationale: 'Separates tumor cohorts along principal components capturing multi-gene expression variance.',
      domainCategory: 'Transcriptomics',
      columnMappings: { hue: stageCol },
      figureConfig: {
        title: 'PCA 2D Transcriptomic Mapping',
        xLabel: 'PC1 (Expression Variance)',
        yLabel: 'PC2',
      },
      supported: numericalCols.length >= 3,
    });

    // Rec 4: Kaplan-Meier Survival Curve if survival columns exist
    if (profile.survivalTimeCol && profile.survivalEventCol) {
      recommendations.push({
        id: 'rec-onco-km',
        chartType: 'kaplan_meier',
        title: `Kaplan–Meier Product-Limit Survival Analysis by ${cleanName(stageCol)}`,
        rationale: 'Computes empirical patient survival curves with right-censored observation tracking.',
        domainCategory: 'Survival Analysis',
        columnMappings: { x: profile.survivalTimeCol, y: profile.survivalEventCol, hue: stageCol },
        figureConfig: {
          title: `Kaplan–Meier Survival Probability over ${cleanName(profile.survivalTimeCol)}`,
          xLabel: 'Time (Months)',
          yLabel: 'Survival Probability S(t)',
        },
        supported: true,
      });
    }

    // Rec 5: Volcano plot if fold change exists
    if (profile.volcanoFcCol && profile.volcanoPValCol) {
      recommendations.push({
        id: 'rec-onco-volcano',
        chartType: 'volcano',
        title: 'Volcano Plot of Differential Gene Expression',
        rationale: 'Screens for biologically and statistically significant upregulated and downregulated targets.',
        domainCategory: 'Differential Expression',
        columnMappings: { x: profile.volcanoFcCol, y: profile.volcanoPValCol },
        figureConfig: {
          title: 'Differential Gene Expression Volcano Plot',
          xLabel: 'Log2 Fold Change',
          yLabel: '-log10(p-value)',
        },
        supported: true,
      });
    }
  }

  // === CASE D: CLINICAL PHARMACOLOGY & DRUG EFFICACY ===
  else if (domain === 'Biomedical & Pharmacology') {
    const cohortCol = groupingCols.find((c) => c.includes('cohort') || c.includes('arm')) || primaryGroup;
    const responseCol =
      numericalCols.find((c) => c.toLowerCase().includes('post')) ||
      numericalCols.find((c) => c.toLowerCase().includes('response')) ||
      numericalCols.find((c) => c.toLowerCase().includes('crp') && !c.toLowerCase().includes('base')) ||
      topNum;
    const baselineCol =
      numericalCols.find((c) => c.toLowerCase().includes('base') || c.toLowerCase().includes('pre')) ||
      (numericalCols.length > 1 ? numericalCols.find((c) => c !== responseCol) || secondNum : secondNum);

    // Rec 1: Primary Efficacy Box Plot
    recommendations.push({
      id: 'rec-pharm-box',
      chartType: 'box_jitter',
      title: `Therapeutic Suppression: ${cleanName(responseCol)} across ${cleanName(cohortCol)} Arms`,
      rationale: `Evaluates primary trial endpoint divergence across randomized intervention cohorts using box-and-whisker quartiles.`,
      domainCategory: 'Primary Endpoint',
      columnMappings: { x: cohortCol, y: responseCol },
      figureConfig: {
        title: `Therapeutic Suppression: ${cleanName(responseCol)} across ${cleanName(cohortCol)}`,
        xLabel: cleanName(cohortCol),
        yLabel: cleanName(responseCol),
        unitY: 'mg/L',
        showBracket: true,
        pText: '*** p < 0.001',
      },
      supported: true,
    });

    // Rec 2: Grouped Bar Chart with SEM Error Bars
    recommendations.push({
      id: 'rec-pharm-bar',
      chartType: 'grouped_bar_error',
      title: `Mean Biomarker Concentration with SEM Error Bars across Dosing Cohorts`,
      rationale: `Compares mean cohort biomarker suppression with standard error of the mean error bars.`,
      domainCategory: 'Efficacy Comparisons',
      columnMappings: { x: cohortCol, y: responseCol },
      figureConfig: {
        title: `Mean ${cleanName(responseCol)} across ${cleanName(cohortCol)}`,
        xLabel: cleanName(cohortCol),
        yLabel: cleanName(responseCol),
        unitY: 'mg/L',
      },
      supported: true,
    });

    // Rec 3: Baseline vs Post-Treatment Scatter
    recommendations.push({
      id: 'rec-pharm-scatter',
      chartType: 'scatter_regression',
      title: `Patient-Level Biomarker Shift: ${cleanName(baselineCol)} vs ${cleanName(responseCol)}`,
      rationale: `Quantifies individual response trajectories by regressing post-treatment levels against baseline entry values.`,
      domainCategory: 'Individual Response',
      columnMappings: { x: baselineCol, y: responseCol, hue: cohortCol },
      figureConfig: {
        title: `Individual Biomarker Shift: ${cleanName(baselineCol)} vs ${cleanName(responseCol)}`,
        xLabel: cleanName(baselineCol),
        yLabel: cleanName(responseCol),
        unitX: 'mg/L',
        unitY: 'mg/L',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 4: Clinical Covariates Correlation Matrix
    recommendations.push({
      id: 'rec-pharm-corr',
      chartType: 'heatmap_corr',
      title: 'Clinical Trial Demographics & Biomarker Covariance Matrix',
      rationale: 'Screens for confounding relationships across age, BMI, blood pressure, and inflammation markers.',
      domainCategory: 'Covariate Screening',
      columnMappings: {},
      figureConfig: {
        title: 'Clinical Covariate Correlation Matrix',
      },
      supported: numericalCols.length >= 2,
    });
  }

  // === CASE E: MATERIALS SCIENCE & ENGINEERING ===
  else if (domain === 'Materials Science & Engineering') {
    const compCol = groupingCols.find((c) => c.includes('composition')) || primaryGroup;
    const effCol = numericalCols.find((c) => c.includes('efficiency') || c.includes('pct')) || topNum;
    const bandgapCol = numericalCols.find((c) => c.includes('bandgap') || c.includes('voc')) || secondNum;

    // Rec 1: Box Plot of Efficiency across Compositions
    recommendations.push({
      id: 'rec-mat-box',
      chartType: 'box_jitter',
      title: `Photovoltaic Power Conversion Efficiency across ${cleanName(compCol)} Variants`,
      rationale: `Evaluates optoelectronic performance distributions across compositional stoichiometry.`,
      domainCategory: 'Device Performance',
      columnMappings: { x: compCol, y: effCol },
      figureConfig: {
        title: `Power Conversion Efficiency across ${cleanName(compCol)}`,
        xLabel: cleanName(compCol),
        yLabel: cleanName(effCol),
        unitY: '%',
      },
      supported: true,
    });

    // Rec 2: Bandgap vs Efficiency Scatter
    recommendations.push({
      id: 'rec-mat-scatter',
      chartType: 'scatter_regression',
      title: `Shockley-Queisser Trade-Off: ${cleanName(bandgapCol)} vs ${cleanName(effCol)}`,
      rationale: `Regresses device photovoltaic efficiency against semiconductor electronic bandgap.`,
      domainCategory: 'Solid-State Physics',
      columnMappings: { x: bandgapCol, y: effCol, hue: compCol },
      figureConfig: {
        title: `Bandgap vs Photovoltaic Efficiency: ${cleanName(bandgapCol)} vs ${cleanName(effCol)}`,
        xLabel: cleanName(bandgapCol),
        yLabel: cleanName(effCol),
        unitX: 'eV',
        unitY: '%',
      },
      supported: numericalCols.length >= 2,
    });

    // Rec 3: Correlation Matrix
    recommendations.push({
      id: 'rec-mat-corr',
      chartType: 'heatmap_corr',
      title: 'Optoelectronic Performance Parameter Correlation Matrix',
      rationale: 'Analyzes pairwise associations between Voc, Jsc, Fill Factor, and stability.',
      domainCategory: 'Device Characterization',
      columnMappings: {},
      figureConfig: {
        title: 'Photovoltaic Metrics Correlation Matrix',
      },
      supported: numericalCols.length >= 2,
    });
  }

  // === FALLBACK: GENERAL SCIENTIFIC RESEARCH ===
  else {
    if (groupingCols.length > 0 && numericalCols.length > 0) {
      recommendations.push({
        id: 'rec-gen-box',
        chartType: 'box_jitter',
        title: `Distribution of ${cleanName(topNum)} by ${cleanName(primaryGroup)}`,
        rationale: `Examines distribution spread and median differences across ${cleanName(primaryGroup)} groups.`,
        domainCategory: 'Group Comparisons',
        columnMappings: { x: primaryGroup, y: topNum },
        figureConfig: {
          title: `Distribution of ${cleanName(topNum)} by ${cleanName(primaryGroup)}`,
          xLabel: cleanName(primaryGroup),
          yLabel: cleanName(topNum),
        },
        supported: true,
      });
    }

    if (numericalCols.length >= 2) {
      recommendations.push({
        id: 'rec-gen-scatter',
        chartType: 'scatter_regression',
        title: `Bivariate Regression: ${cleanName(secondNum)} vs ${cleanName(topNum)}`,
        rationale: `Evaluates linear association between primary continuous parameters.`,
        domainCategory: 'Regression Modeling',
        columnMappings: { x: topNum, y: secondNum },
        figureConfig: {
          title: `Bivariate Regression: ${cleanName(secondNum)} vs ${cleanName(topNum)}`,
          xLabel: cleanName(topNum),
          yLabel: cleanName(secondNum),
        },
        supported: true,
      });

      recommendations.push({
        id: 'rec-gen-corr',
        chartType: 'heatmap_corr',
        title: 'Multivariate Correlation Matrix Heatmap',
        rationale: 'Pairwise Pearson correlation matrix screening for parameter dependencies.',
        domainCategory: 'Correlation Analysis',
        columnMappings: {},
        figureConfig: {
          title: 'Multivariate Correlation Matrix',
        },
        supported: true,
      });
    }

    if (numericalCols.length > 0) {
      recommendations.push({
        id: 'rec-gen-hist',
        chartType: 'histogram_kde',
        title: `Distribution Histogram & KDE: ${cleanName(topNum)}`,
        rationale: `Profiles empirical frequency distribution and assesses unimodal normality.`,
        domainCategory: 'Density Analysis',
        columnMappings: { x: topNum },
        figureConfig: {
          title: `Distribution Histogram: ${cleanName(topNum)}`,
          xLabel: cleanName(topNum),
        },
        supported: true,
      });
    }
  }

  return recommendations;
}
