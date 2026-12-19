import { ColumnMetadata, DataQualityReport } from '@/lib/data-processor';
import { pickBestTargetColumn, scoreTargetColumnCandidate } from '@/lib/target-selector';

export type AnalyticsTaskSuitability =
  | 'classification'
  | 'regression'
  | 'clustering'
  | 'time_series'
  | 'descriptive_only';

export interface TargetCandidateSummary {
  column: string;
  type: string;
  score: number;
  reasons: string[];
  uniqueCount: number;
  classes: { value: string; count: number; pct: number }[];
}

export interface VariableCorrelationEntry {
  featureA: string;
  featureB: string;
  pearsonR: number;
  strength: 'strong' | 'moderate' | 'weak';
  direction: 'positive' | 'negative';
}

export interface FeatureTargetAssociation {
  feature: string;
  metric: 'point_biserial_r' | 'pearson_r' | 'cramers_association';
  magnitude: number;
  summary: string;
}

export interface DatasetColumnUnderstanding {
  name: string;
  type: string;
  role: 'target' | 'identifier' | 'datetime' | 'numerical_predictor' | 'categorical_predictor' | 'constant';
  uniqueCount: number;
  missingCount: number;
  missingPercentage: number;
  summaryStats?: {
    mean?: number;
    median?: number;
    std?: number;
    min?: number;
    max?: number;
    iqr?: number;
    skewness?: number;
    outlierCount?: number;
  };
  topValues?: { value: string; count: number; percentage: number }[];
}

export interface DatasetUnderstanding {
  version: string;
  datasetId: string;
  projectId: string;
  datasetName: string;
  originalFilename: string;
  fileType: string;
  sourceHint: string;
  generatedAt: string;
  rowCount: number;
  columnCount: number;
  fileSizeBytes: number;
  qualityScore: number;
  missingCellsTotal: number;
  missingValueRate: number;
  duplicateRowsCount: number;
  totalOutliersDetected: number;

  // Schema breakdown
  columns: DatasetColumnUnderstanding[];
  numericalVariables: string[];
  categoricalVariables: string[];
  binaryVariables: string[];
  dateTimeVariables: string[];
  identifierVariables: string[];

  // Domain & Research Topic Semantic Understanding (column + content driven, NEVER filename alone)
  domain: string;
  domainSubtopic: string;
  domainConfidence: number;
  domainSummary: string;
  suggestedStudyTitle: string;
  suggestedProblemFocus: string;
  literatureSearchTerms: string[];
  foreignDomainTerms: string[];

  // Target & Task Suitability
  targetVariable: string | null;
  targetType: string | null;
  targetConfidence: number;
  needsTargetConfirmation: boolean;
  targetClasses: string[];
  classDistribution: { value: string; count: number; pct: number }[];
  isImbalanced: boolean;
  imbalanceRatio: number | null;
  targetCandidates: TargetCandidateSummary[];
  suitableForMl: boolean;
  primaryTask: AnalyticsTaskSuitability;
  recommendedTasks: AnalyticsTaskSuitability[];
  suitabilityWarnings: string[];

  // Relationships computed directly from data
  numericCorrelations: VariableCorrelationEntry[];
  targetAssociations: FeatureTargetAssociation[];

  // Researcher confirmation metadata
  userConfirmed: boolean;
  userConfirmedTarget?: string | null;
  userConfirmedTopic?: string | null;
}

const ID_COL_RE = /^(id|uuid|index|row_id|record_id|customer_id|client_id|patient_id|sample_id|unnamed:\s*0)$/i;

interface DomainSignature {
  id: string;
  domain: string;
  subtopic: string;
  check: (lowerCols: Set<string>, cols: ColumnMetadata[], targetName: string | null) => number;
  buildSummary: (cols: ColumnMetadata[], targetName: string | null, rowsCount: number) => {
    domainSummary: string;
    suggestedStudyTitle: string;
    suggestedProblemFocus: string;
    sourceHint: string;
    literatureSearchTerms: string[];
    foreignDomainTerms: string[];
  };
}

const DOMAIN_SIGNATURES: DomainSignature[] = [
  {
    id: 'bank_marketing',
    domain: 'Banking & Direct Financial Marketing',
    subtopic: 'Customer Term-Deposit Subscription & Telemarketing Response Analytics',
    check: (lc) => {
      const markers = [
        'job',
        'marital',
        'education',
        'housing',
        'loan',
        'contact',
        'duration',
        'campaign',
        'pdays',
        'previous',
        'poutcome',
        'emp.var.rate',
        'cons.price.idx',
        'cons.conf.idx',
        'euribor3m',
        'nr.employed',
        'deposit',
      ];
      return markers.filter((m) => lc.has(m)).length;
    },
    buildSummary: (_cols, target, rowCount) => {
      const t = target || 'y';
      return {
        domainSummary: `Direct retail bank telemarketing campaign dataset (N=${rowCount.toLocaleString()}) capturing customer socio-demographics, credit/loan obligations, contact-history telemetry, and macroeconomic indicators to examine term-deposit subscription outcome ("${t}").`,
        suggestedStudyTitle: `Predictive Modeling of Customer Term-Deposit Subscriptions in Direct Bank Marketing Campaigns Using Socio-Demographic, Contact, and Macroeconomic Features`,
        suggestedProblemFocus: `Identifying customer profiles, telemarketing contact dynamics, and macroeconomic conditions driving term-deposit subscription ("${t}") while managing class imbalance in retail banking campaigns.`,
        sourceHint: 'Direct retail bank telemarketing campaign records (UCI Bank Marketing schema pattern)',
        literatureSearchTerms: [
          'bank marketing',
          'term deposit subscription prediction',
          'telemarketing customer response machine learning',
          'direct marketing imbalanced classification banking',
        ],
        foreignDomainTerms: ['breast cancer', 'tumor malignancy', 'biopsy', 'boston housing', 'seismic earthquake', 'solar cell', 'perovskite', 'stock price'],
      };
    },
  },
  {
    id: 'credit_fraud',
    domain: 'Financial Fraud & Anomaly Detection',
    subtopic: 'Payment Transaction Fraud & Risk Scoring',
    check: (lc) => {
      let s = ['is_fraud', 'fraud', 'isfraud', 'transaction_amount', 'amount', 'merchant', 'chargeback', 'credit_card', 'card_present'].filter((k) => lc.has(k)).length;
      if ([...lc].some((c) => /^v\d+$/.test(c)) && lc.has('amount')) s += 4;
      return s;
    },
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Financial transaction risk dataset (N=${rowCount.toLocaleString()}) tracking transaction amounts, anonymized behavioral/card features, and anomaly indicators targeting "${target || 'fraud'}".`,
      suggestedStudyTitle: `Machine Learning Detection of Fraudulent Financial Transactions Under Extreme Class Imbalance`,
      suggestedProblemFocus: `Distinguishing rare fraudulent transactions ("${target || 'is_fraud'}") from legitimate payment activity using cost-sensitive classification and anomaly detection.`,
      sourceHint: 'Financial transaction anomaly & fraud monitoring schema',
      literatureSearchTerms: ['credit card fraud detection', 'imbalanced anomaly detection', 'financial transaction classification'],
      foreignDomainTerms: ['term deposit', 'breast cancer', 'tumor', 'weather temperature', 'earthquake'],
    }),
  },
  {
    id: 'breast_cancer_diagnostics',
    domain: 'Clinical Oncology & Diagnostic Classification',
    subtopic: 'Histopathological Nuclear Morphology Diagnostics',
    check: (lc) =>
      ['diagnosis', 'radius_mean', 'mean radius', 'texture_mean', 'mean texture', 'perimeter_mean', 'area_mean', 'compactness_mean', 'concavity_mean'].filter(
        (k) => lc.has(k)
      ).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Diagnostic cellular morphology dataset (N=${rowCount.toLocaleString()}) quantifying fine-needle aspirate nuclear features for tumor status ("${target || 'diagnosis'}").`,
      suggestedStudyTitle: `Supervised Diagnostic Classification of Tumor Malignancy from Quantitative Nuclear Morphology`,
      suggestedProblemFocus: `Evaluating morphological cell-nuclei predictors differentiating diagnostic tumor classes ("${target || 'diagnosis'}") with high sensitivity.`,
      sourceHint: 'Diagnostic cellular morphology dataset (Wisconsin Breast Cancer schema pattern)',
      literatureSearchTerms: ['breast cancer diagnosis machine learning', 'fine needle aspirate nuclear features classification'],
      foreignDomainTerms: ['term deposit', 'bank marketing', 'euribor', 'housing price', 'earthquake'],
    }),
  },
  {
    id: 'cardiology_clinical',
    domain: 'Biomedical & Cardiovascular Clinical Analytics',
    subtopic: 'Clinical Biomarkers & Patient Risk Stratification',
    check: (lc) =>
      ['cholesterol', 'resting_bp', 'bp', 'systolic_bp', 'thalach', 'chest_pain', 'ejection_fraction', 'serum_creatinine', 'crp', 'bmi', 'patient_id', 'readmitted'].filter(
        (k) => lc.has(k)
      ).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Clinical patient health dataset (N=${rowCount.toLocaleString()}) capturing physiological vitals, laboratory biomarkers, and outcome "${target || 'clinical outcome'}".`,
      suggestedStudyTitle: `Empirical Risk Stratification and Clinical Outcome Prediction Using Patient Biomarkers`,
      suggestedProblemFocus: `Quantifying clinical and demographic biomarkers associated with patient risk outcome ("${target || 'outcome'}").`,
      sourceHint: 'Clinical biomedical & patient cohort dataset',
      literatureSearchTerms: ['clinical risk prediction machine learning', 'cardiovascular biomarkers outcome prediction'],
      foreignDomainTerms: ['term deposit', 'bank marketing', 'housing median', 'earthquake magnitude'],
    }),
  },
  {
    id: 'housing_real_estate',
    domain: 'Real Estate Valuation & Urban Economics',
    subtopic: 'Residential Property Price Modeling',
    check: (lc) =>
      ['medv', 'lstat', 'rm', 'crim', 'zn', 'indus', 'nox', 'ptratio', 'sqft', 'bedrooms', 'bathrooms', 'house_age', 'zipcode', 'price'].filter((k) => lc.has(k))
        .length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Residential property valuation dataset (N=${rowCount.toLocaleString()}) linking structural housing attributes and neighborhood socioeconomic indicators to "${target || 'price'}".`,
      suggestedStudyTitle: `Empirical Regression Modeling of Residential Property Values Using Structural and Neighborhood Attributes`,
      suggestedProblemFocus: `Explaining and predicting housing valuation ("${target || 'medv'}") across spatial, structural, and neighborhood determinants.`,
      sourceHint: 'Real estate valuation & urban housing economics schema',
      literatureSearchTerms: ['housing price prediction regression machine learning', 'real estate valuation determinants'],
      foreignDomainTerms: ['term deposit', 'telemarketing', 'tumor malignancy', 'earthquake'],
    }),
  },
  {
    id: 'seismology',
    domain: 'Geophysics & Seismological Hazard Analysis',
    subtopic: 'Earthquake Magnitude, Depth, and Spatiotemporal Distribution',
    check: (lc) =>
      ['magnitude', 'mag', 'depth', 'latitude', 'longitude', 'epicenter', 'tsunami', 'focal_depth', 'seismic'].filter((k) => lc.has(k)).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Geophysical seismic catalog (N=${rowCount.toLocaleString()}) recording geospatial coordinates, focal depths, and event magnitudes targeting "${target || 'magnitude'}".`,
      suggestedStudyTitle: `Statistical and Machine Learning Characterization of Seismic Event Magnitude and Geophysical Depth Patterns`,
      suggestedProblemFocus: `Analyzing spatial-geophysical determinants of seismic magnitude ("${target || 'magnitude'}") and event hazard patterns.`,
      sourceHint: 'Geophysical earthquake catalog records',
      literatureSearchTerms: ['earthquake magnitude prediction machine learning', 'seismology statistical analysis depth'],
      foreignDomainTerms: ['term deposit', 'bank marketing', 'cholesterol', 'breast cancer'],
    }),
  },
  {
    id: 'climate_weather',
    domain: 'Climate & Meteorological Sciences',
    subtopic: 'Atmospheric Time-Series & Weather Pattern Modeling',
    check: (lc) =>
      ['temperature', 'temp', 'humidity', 'precipitation', 'rainfall', 'wind_speed', 'wind', 'pressure', 'solar', 'co2', 'weather'].filter((k) => lc.has(k)).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Meteorological observation dataset (N=${rowCount.toLocaleString()}) measuring atmospheric temperature, moisture, pressure, and environmental signals targeting "${target || 'weather metric'}".`,
      suggestedStudyTitle: `Empirical Analysis and Predictive Modeling of Atmospheric and Meteorological Dynamics`,
      suggestedProblemFocus: `Quantifying cross-variable atmospheric dependencies and predicting target weather indicator "${target || 'temperature'}".`,
      sourceHint: 'Meteorological & environmental monitoring observations',
      literatureSearchTerms: ['weather forecasting machine learning regression', 'meteorological time series prediction'],
      foreignDomainTerms: ['term deposit', 'bank marketing', 'tumor malignancy', 'credit card fraud'],
    }),
  },
  {
    id: 'customer_churn',
    domain: 'Customer Retention & Subscription Analytics',
    subtopic: 'Service Tenure, Usage & Churn Risk Modeling',
    check: (lc) =>
      ['churn', 'tenure', 'monthly_charges', 'total_charges', 'contract', 'internet_service', 'tech_support', 'paperless_billing'].filter((k) => lc.has(k)).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Subscription service behavioral dataset (N=${rowCount.toLocaleString()}) examining customer tenure, contract plans, billing charges, and attrition ("${target || 'churn'}").`,
      suggestedStudyTitle: `Predictive Analysis of Customer Attrition and Retention Drivers in Subscription Services`,
      suggestedProblemFocus: `Uncovering contractual and behavioral drivers of customer churn ("${target || 'churn'}") to inform retention interventions.`,
      sourceHint: 'Customer subscription & retention telemetry',
      literatureSearchTerms: ['customer churn prediction machine learning', 'subscription retention classification'],
      foreignDomainTerms: ['term deposit', 'breast cancer', 'earthquake', 'seismology'],
    }),
  },
  {
    id: 'botany_iris',
    domain: 'Quantitative Botany & Morphological Taxonomy',
    subtopic: 'Multivariate Floral Morphometrics & Species Discrimination',
    check: (lc) =>
      ['sepal_length', 'sepal.length', 'sepal_width', 'sepal.width', 'petal_length', 'petal.length', 'petal_width', 'petal.width', 'species'].filter((k) =>
        lc.has(k)
      ).length,
    buildSummary: (_cols, target, rowCount) => ({
      domainSummary: `Botanical morphometric dataset (N=${rowCount.toLocaleString()}) recording sepal and petal dimensions across floral taxa targeting "${target || 'species'}".`,
      suggestedStudyTitle: `Multivariate Classification and Morphological Clustering of Botanical Species`,
      suggestedProblemFocus: `Evaluating linear and non-linear boundary separation across floral morphometric traits predicting "${target || 'species'}".`,
      sourceHint: 'Botanical morphometrics dataset (Iris taxonomy schema)',
      literatureSearchTerms: ['morphometric species classification machine learning', 'iris discriminant analysis'],
      foreignDomainTerms: ['term deposit', 'bank marketing', 'credit card fraud', 'cholesterol'],
    }),
  },
];

function inferDomainUnderstanding(params: {
  cols: ColumnMetadata[];
  targetVariable: string | null;
  rowCount: number;
  projectTitle?: string;
  fieldOfStudy?: string;
  datasetName: string;
}) {
  const lowerSet = new Set(params.cols.map((c) => c.name.toLowerCase().trim()));
  let bestSig: DomainSignature | null = null;
  let bestHits = 0;

  for (const sig of DOMAIN_SIGNATURES) {
    const hits = sig.check(lowerSet, params.cols, params.targetVariable);
    if (hits > bestHits) {
      bestHits = hits;
      bestSig = sig;
    }
  }

  if (bestSig && bestHits >= 2) {
    const info = bestSig.buildSummary(params.cols, params.targetVariable, params.rowCount);
    const confidence = Math.min(0.98, 0.65 + bestHits * 0.06);
    return {
      domain: bestSig.domain,
      domainSubtopic: bestSig.subtopic,
      domainConfidence: Math.round(confidence * 100) / 100,
      ...info,
    };
  }

  // Fallback: synthesize strictly from actual column names & target variable (never generic ResearchMate boilerplate!)
  const nonIdFeatures = params.cols
    .filter((c) => c.name !== params.targetVariable && !ID_COL_RE.test(c.name))
    .slice(0, 6)
    .map((c) => c.name.replace(/[_\-.]+/g, ' '));
  const cleanField =
    params.fieldOfStudy && !/general\s+science|general\s+scientific/i.test(params.fieldOfStudy)
      ? params.fieldOfStudy
      : 'Applied Quantitative Analytics';
  const cleanTgt = (params.targetVariable || 'primary outcome').replace(/[_\-.]+/g, ' ');
  const cleanTitle =
    params.projectTitle && !/^(untitled|test|project|new\s+research)/i.test(params.projectTitle.trim())
      ? params.projectTitle
      : `Empirical Analysis of ${cleanTgt.replace(/\b\w/g, (l) => l.toUpperCase())} Using ${params.cols.length} Recorded Variables`;

  return {
    domain: cleanField,
    domainSubtopic: params.targetVariable
      ? `Multivariate Analysis & Modeling of "${params.targetVariable}"`
      : 'Exploratory Multivariate Structure & Pattern Discovery',
    domainConfidence: 0.62,
    domainSummary: `Tabular dataset "${params.datasetName}" (N=${params.rowCount.toLocaleString()}, P=${params.cols.length}) comprising predictors [${nonIdFeatures.join(', ')}${params.cols.length > 7 ? ', ...' : ''}]${params.targetVariable ? ` organized around outcome variable "${params.targetVariable}".` : '.'}`,
    sourceHint: `Uploaded dataset "${params.datasetName}" (${params.cols.length} recorded variables)`,
    suggestedStudyTitle: cleanTitle,
    suggestedProblemFocus: params.targetVariable
      ? `Quantifying empirical associations between measured attributes (${nonIdFeatures.slice(0, 4).join(', ')}) and outcome "${params.targetVariable}".`
      : `Characterizing multivariate distributions, latent groupings, and statistical associations across ${params.cols.length} measured attributes.`,
    literatureSearchTerms: [
      ...nonIdFeatures.slice(0, 3),
      ...(params.targetVariable ? [cleanTgt] : []),
      ...(cleanField !== 'Applied Quantitative Analytics' ? [cleanField] : []),
    ],
    foreignDomainTerms: [] as string[],
  };
}

function pearsonFromArrays(xs: number[], ys: number[]): number | null {
  if (xs.length !== ys.length || xs.length < 15) return null;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < xs.length; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / xs.length;
  const my = sy / ys.length;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < xs.length; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const denom = Math.sqrt(dx * dy);
  if (!Number.isFinite(denom) || denom === 0) return null;
  return Math.round((num / denom) * 1000) / 1000;
}

function computeRelationshipsFromRows(
  rows: Record<string, any>[],
  cols: ColumnMetadata[],
  targetVariable: string | null,
  targetType: string | null
): { numericCorrelations: VariableCorrelationEntry[]; targetAssociations: FeatureTargetAssociation[] } {
  if (!Array.isArray(rows) || rows.length < 15) {
    return { numericCorrelations: [], targetAssociations: [] };
  }
  const sample = rows.length > 2000 ? rows.slice(0, 2000) : rows;
  const numCols = cols.filter((c) => c.type === 'numerical' && !ID_COL_RE.test(c.name)).slice(0, 12);

  const numericCorrelations: VariableCorrelationEntry[] = [];
  for (let i = 0; i < numCols.length; i++) {
    for (let j = i + 1; j < numCols.length; j++) {
      const a = numCols[i].name;
      const b = numCols[j].name;
      const xs: number[] = [];
      const ys: number[] = [];
      for (const r of sample) {
        const vx = Number(r[a]);
        const vy = Number(r[b]);
        if (Number.isFinite(vx) && Number.isFinite(vy)) {
          xs.push(vx);
          ys.push(vy);
        }
      }
      const rVal = pearsonFromArrays(xs, ys);
      if (rVal !== null && Math.abs(rVal) >= 0.15) {
        numericCorrelations.push({
          featureA: a,
          featureB: b,
          pearsonR: rVal,
          strength: Math.abs(rVal) >= 0.6 ? 'strong' : Math.abs(rVal) >= 0.3 ? 'moderate' : 'weak',
          direction: rVal >= 0 ? 'positive' : 'negative',
        });
      }
    }
  }
  numericCorrelations.sort((a, b) => Math.abs(b.pearsonR) - Math.abs(a.pearsonR));

  const targetAssociations: FeatureTargetAssociation[] = [];
  if (targetVariable) {
    const tgtCol = cols.find((c) => c.name === targetVariable);
    if (targetType === 'binary' && tgtCol?.topCategories?.length === 2) {
      const posLabel = String(tgtCol.topCategories[1]?.value ?? tgtCol.topCategories[0]?.value);
      for (const nc of numCols) {
        if (nc.name === targetVariable) continue;
        const xs: number[] = [];
        const ys: number[] = [];
        for (const r of sample) {
          const vx = Number(r[nc.name]);
          const tv = r[targetVariable];
          if (Number.isFinite(vx) && tv !== null && tv !== undefined && tv !== '') {
            xs.push(vx);
            ys.push(String(tv).trim().toLowerCase() === posLabel.trim().toLowerCase() ? 1 : 0);
          }
        }
        const pb = pearsonFromArrays(xs, ys);
        if (pb !== null && Math.abs(pb) >= 0.04) {
          targetAssociations.push({
            feature: nc.name,
            metric: 'point_biserial_r',
            magnitude: Math.round(Math.abs(pb) * 1000) / 1000,
            summary: `${nc.name} exhibits r=${pb.toFixed(3)} with "${targetVariable}"="${posLabel}".`,
          });
        }
      }
    } else if (targetType === 'numerical') {
      for (const nc of numCols) {
        if (nc.name === targetVariable) continue;
        const xs: number[] = [];
        const ys: number[] = [];
        for (const r of sample) {
          const vx = Number(r[nc.name]);
          const vy = Number(r[targetVariable]);
          if (Number.isFinite(vx) && Number.isFinite(vy)) {
            xs.push(vx);
            ys.push(vy);
          }
        }
        const pr = pearsonFromArrays(xs, ys);
        if (pr !== null && Math.abs(pr) >= 0.05) {
          targetAssociations.push({
            feature: nc.name,
            metric: 'pearson_r',
            magnitude: Math.round(Math.abs(pr) * 1000) / 1000,
            summary: `${nc.name} correlates with "${targetVariable}" (r=${pr.toFixed(3)}).`,
          });
        }
      }
    }
    targetAssociations.sort((a, b) => b.magnitude - a.magnitude);
  }

  return {
    numericCorrelations: numericCorrelations.slice(0, 10),
    targetAssociations: targetAssociations.slice(0, 8),
  };
}

/**
 * Central Dataset Understanding Engine.
 * Extracts comprehensive schema, domain semantics, target candidates, ML suitability,
 * and empirical variable relationships for version-isolated storage on Dataset.
 */
export function buildDatasetUnderstanding(params: {
  datasetId: string;
  projectId: string;
  datasetName: string;
  originalFilename: string;
  fileType: string;
  rowCount: number;
  columnCount: number;
  fileSizeBytes: number;
  columns: ColumnMetadata[];
  qualityReport: Partial<DataQualityReport>;
  rowsSample?: Record<string, any>[];
  projectTitle?: string;
  fieldOfStudy?: string;
  userConfirmedTarget?: string | null;
  userConfirmedTask?: AnalyticsTaskSuitability | null;
  userConfirmedTopic?: string | null;
  existingUnderstanding?: Partial<DatasetUnderstanding> | null;
}): DatasetUnderstanding {
  const {
    datasetId,
    projectId,
    datasetName,
    originalFilename,
    fileType,
    rowCount,
    columnCount,
    fileSizeBytes,
    columns,
    qualityReport,
    rowsSample = [],
  } = params;

  const totalRows = Math.max(rowCount || rowsSample.length, 0);
  const confirmedTarget =
    params.userConfirmedTarget !== undefined
      ? params.userConfirmedTarget
      : params.existingUnderstanding?.userConfirmedTarget ?? null;
  const confirmedTopic =
    params.userConfirmedTopic !== undefined
      ? params.userConfirmedTopic
      : params.existingUnderstanding?.userConfirmedTopic ?? null;
  const confirmedTask =
    params.userConfirmedTask !== undefined
      ? params.userConfirmedTask
      : params.existingUnderstanding?.primaryTask ?? null;

  // Rank target candidates transparently using column names + types + cardinalities
  const rankedCandidates: TargetCandidateSummary[] = columns
    .map((c, idx) => {
      const scored = scoreTargetColumnCandidate(c, idx, columns.length, confirmedTarget);
      const classes = Array.isArray(c.topCategories)
        ? c.topCategories.slice(0, 6).map((tc) => ({
            value: String(tc.value),
            count: Number(tc.count || 0),
            pct: totalRows > 0 ? Math.round((Number(tc.count || 0) / totalRows) * 1000) / 10 : 0,
          }))
        : [];
      return {
        column: c.name,
        type: c.type,
        score: scored.score,
        reasons: scored.reasons,
        uniqueCount: c.uniqueCount ?? 0,
        classes,
      };
    })
    .filter((c) => c.score > -100)
    .sort((a, b) => b.score - a.score)
    .slice(0, 6);

  const picked = pickBestTargetColumn(columns, {
    preferredTarget: confirmedTarget,
    allowedTypes: ['binary', 'categorical', 'numerical'],
  });
  const targetVariable = confirmedTarget && columns.some((c) => c.name === confirmedTarget)
    ? confirmedTarget
    : picked?.name || rankedCandidates[0]?.column || null;
  const targetMeta = targetVariable ? columns.find((c) => c.name === targetVariable) || null : null;

  const topScore = rankedCandidates[0]?.score ?? 0;
  const secondScore = rankedCandidates[1]?.score ?? 0;
  const targetConfidence = confirmedTarget
    ? 1.0
    : !targetVariable
      ? 0
      : Math.min(0.99, Math.max(0.35, 0.5 + (topScore - secondScore) / 120));
  const needsTargetConfirmation =
    !confirmedTarget && (!targetVariable || rankedCandidates.length === 0 || (topScore - secondScore < 12 && topScore < 100));

  const classDistribution: { value: string; count: number; pct: number }[] = [];
  if (targetMeta?.topCategories && Array.isArray(targetMeta.topCategories)) {
    for (const tc of targetMeta.topCategories.slice(0, 10)) {
      const cnt = Number(tc.count || 0);
      classDistribution.push({
        value: String(tc.value),
        count: cnt,
        pct: totalRows > 0 ? Math.round((cnt / totalRows) * 1000) / 10 : 0,
      });
    }
  }
  let isImbalanced = false;
  let imbalanceRatio: number | null = null;
  if (classDistribution.length >= 2) {
    const counts = classDistribution.map((d) => d.count).filter((c) => c > 0);
    if (counts.length >= 2) {
      const ratio = Math.max(...counts) / Math.min(...counts);
      imbalanceRatio = Math.round(ratio * 100) / 100;
      isImbalanced = ratio >= 2.0;
    }
  }

  const numericalVariables = columns.filter((c) => c.type === 'numerical' && !ID_COL_RE.test(c.name)).map((c) => c.name);
  const categoricalVariables = columns.filter((c) => c.type === 'categorical').map((c) => c.name);
  const binaryVariables = columns.filter((c) => c.type === 'binary').map((c) => c.name);
  const dateTimeVariables = columns
    .filter(
      (c) =>
        c.type === 'date' ||
        /(^date$|_date$|^timestamp$|^time$|^datetime$|^year$|^month$)/i.test(c.name.trim())
    )
    .map((c) => c.name);
  const identifierVariables = columns.filter((c) => ID_COL_RE.test(c.name.trim())).map((c) => c.name);

  const nonIdPredictors = columns.filter((c) => c.name !== targetVariable && !ID_COL_RE.test(c.name.trim()));
  const suitabilityWarnings: string[] = [];
  if (totalRows < 50) suitabilityWarnings.push(`Small sample size (N=${totalRows} rows); cross-validation variance may be high.`);
  if ((qualityReport.missingValueRate ?? 0) > 20) {
    suitabilityWarnings.push(`Elevated missingness (${qualityReport.missingValueRate}%); fold-isolated imputation required.`);
  }
  if (isImbalanced && imbalanceRatio) {
    suitabilityWarnings.push(`Class imbalance (${imbalanceRatio}:1) in "${targetVariable}"; evaluate balanced accuracy, PR-AUC, F1, and ROC-AUC rather than accuracy alone.`);
  }
  if (nonIdPredictors.length < 2) {
    suitabilityWarnings.push('Fewer than 2 non-identifier predictors exist; descriptive/univariate statistics may be more appropriate than complex ML.');
  }

  const recommendedTasks: AnalyticsTaskSuitability[] = [];
  if (totalRows >= 30 && nonIdPredictors.length >= 2 && targetMeta) {
    if (targetMeta.type === 'binary' || (targetMeta.type === 'categorical' && (targetMeta.uniqueCount ?? 0) <= 20)) {
      recommendedTasks.push('classification');
    } else if (targetMeta.type === 'numerical') {
      recommendedTasks.push('regression');
    }
  }
  if (totalRows >= 30 && numericalVariables.length >= 2) {
    recommendedTasks.push('clustering');
  }
  if (dateTimeVariables.length > 0 && numericalVariables.length >= 1 && totalRows >= 24) {
    recommendedTasks.push('time_series');
  }
  recommendedTasks.push('descriptive_only');

  const suitableForMl = recommendedTasks.some((t) => t !== 'descriptive_only');
  const primaryTask: AnalyticsTaskSuitability =
    confirmedTask && recommendedTasks.includes(confirmedTask)
      ? confirmedTask
      : recommendedTasks[0] || 'descriptive_only';

  const domainInfo = inferDomainUnderstanding({
    cols: columns,
    targetVariable,
    rowCount: totalRows,
    projectTitle: confirmedTopic || params.projectTitle,
    fieldOfStudy: params.fieldOfStudy,
    datasetName,
  });

  const rels =
    rowsSample.length >= 15
      ? computeRelationshipsFromRows(rowsSample, columns, targetVariable, targetMeta?.type ?? null)
      : {
          numericCorrelations: params.existingUnderstanding?.numericCorrelations || [],
          targetAssociations: params.existingUnderstanding?.targetAssociations || [],
        };

  const missingCellsTotal = columns.reduce((acc, c) => acc + (c.missingCount || 0), 0);

  const structuredColumns: DatasetColumnUnderstanding[] = columns.map((c) => {
    let role: DatasetColumnUnderstanding['role'] =
      c.type === 'numerical' ? 'numerical_predictor' : 'categorical_predictor';
    if (c.name === targetVariable) role = 'target';
    else if (ID_COL_RE.test(c.name.trim())) role = 'identifier';
    else if (dateTimeVariables.includes(c.name)) role = 'datetime';
    else if ((c.uniqueCount ?? 2) <= 1) role = 'constant';

    return {
      name: c.name,
      type: c.type,
      role,
      uniqueCount: c.uniqueCount ?? 0,
      missingCount: c.missingCount ?? 0,
      missingPercentage: Math.round((c.missingPercentage ?? 0) * 100) / 100,
      ...(c.type === 'numerical'
        ? {
            summaryStats: {
              mean: c.mean,
              median: c.median,
              std: c.std,
              min: c.min,
              max: c.max,
              iqr: c.iqr,
              skewness: c.skewness,
              outlierCount: c.outlierCount,
            },
          }
        : {}),
      ...(Array.isArray(c.topCategories) && c.topCategories.length > 0
        ? {
            topValues: c.topCategories.slice(0, 6).map((tc) => ({
              value: String(tc.value),
              count: Number(tc.count || 0),
              percentage: Math.round((tc.percentage ?? 0) * 10) / 10,
            })),
          }
        : {}),
    };
  });

  return {
    version: '2.0.0',
    datasetId,
    projectId,
    datasetName,
    originalFilename,
    fileType,
    sourceHint: domainInfo.sourceHint,
    generatedAt: new Date().toISOString(),
    rowCount: totalRows,
    columnCount: columnCount || columns.length,
    fileSizeBytes,
    qualityScore: qualityReport.qualityScore ?? 100,
    missingCellsTotal,
    missingValueRate: qualityReport.missingValueRate ?? 0,
    duplicateRowsCount: qualityReport.duplicateRowsCount ?? 0,
    totalOutliersDetected: qualityReport.totalOutliersDetected ?? 0,
    columns: structuredColumns,
    numericalVariables,
    categoricalVariables,
    binaryVariables,
    dateTimeVariables,
    identifierVariables,
    domain: domainInfo.domain,
    domainSubtopic: domainInfo.domainSubtopic,
    domainConfidence: domainInfo.domainConfidence,
    domainSummary: domainInfo.domainSummary,
    suggestedStudyTitle: confirmedTopic || domainInfo.suggestedStudyTitle,
    suggestedProblemFocus: domainInfo.suggestedProblemFocus,
    literatureSearchTerms: domainInfo.literatureSearchTerms,
    foreignDomainTerms: domainInfo.foreignDomainTerms,
    targetVariable,
    targetType: targetMeta?.type || null,
    targetConfidence: Math.round(targetConfidence * 100) / 100,
    needsTargetConfirmation,
    targetClasses: classDistribution.map((d) => d.value),
    classDistribution,
    isImbalanced,
    imbalanceRatio,
    targetCandidates: rankedCandidates,
    suitableForMl,
    primaryTask,
    recommendedTasks,
    suitabilityWarnings,
    numericCorrelations: rels.numericCorrelations,
    targetAssociations: rels.targetAssociations,
    userConfirmed: Boolean(params.userConfirmedTarget || params.existingUnderstanding?.userConfirmed),
    userConfirmedTarget: confirmedTarget,
    userConfirmedTopic: confirmedTopic,
  };
}
