import * as ss from 'simple-statistics';
import { Matrix, inverse } from 'ml-matrix';

// ==========================================
// 1. STATISTICAL DISTRIBUTIONS & CDF HELPERS
// ==========================================

export function normalCDF(z: number): number {
  return (1 + ss.erf(z / Math.sqrt(2))) / 2;
}

// Student's t-distribution CDF (Hill's continued fraction approximation)
export function studentTCDF(t: number, df: number): number {
  if (df <= 0) return 0.5;
  const x = df / (df + t * t);
  const p = 0.5 * incompleteBeta(df / 2, 0.5, x);
  return t > 0 ? 1 - p : p;
}

// Log-Gamma function (Lanczos approximation, accurate to 15 digits)
export function logGamma(z: number): number {
  if (z <= 0) return 0;
  const p = [
    76.18009172947146,
    -86.50532032941677,
    24.01409824083091,
    -1.231739572450155,
    0.1208650973866179e-2,
    -0.5395239384953e-5,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) {
    y += 1;
    ser += p[j] / y;
  }
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

// Incomplete beta function with symmetry transformation
export function incompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;

  if (x > (a + 1) / (a + b + 2)) {
    return 1 - incompleteBeta(b, a, 1 - x);
  }

  const lbeta = logGamma(a) + logGamma(b) - logGamma(a + b);
  const front = Math.exp(Math.log(x) * a + Math.log(1 - x) * b - lbeta) / a;

  const maxIter = 100;
  const eps = 1e-12;
  let c = 1.0;
  let d = 1.0 / (1.0 - ((a + b) * x) / (a + 1.0));
  let h = d;

  for (let m = 1; m <= maxIter; m++) {
    // Even step
    let num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1.0 + num * d;
    if (Math.abs(d) < eps) d = eps;
    c = 1.0 + num / c;
    if (Math.abs(c) < eps) c = eps;
    d = 1.0 / d;
    h *= d * c;

    // Odd step
    num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1.0 + num * d;
    if (Math.abs(d) < eps) d = eps;
    c = 1.0 + num / c;
    if (Math.abs(c) < eps) c = eps;
    d = 1.0 / d;
    const del = d * c;
    h *= del;

    if (Math.abs(del - 1.0) < eps) break;
  }

  return Math.min(1.0, Math.max(0.0, front * h));
}

// F-Distribution CDF
export function fDistCDF(f: number, df1: number, df2: number): number {
  if (f <= 0 || df1 <= 0 || df2 <= 0) return 0;
  const x = (df1 * f) / (df1 * f + df2);
  return incompleteBeta(df1 / 2, df2 / 2, x);
}

export function roundStat(v: number): number {
  if (!Number.isFinite(v) || v === 0) return 0;
  const abs = Math.abs(v);
  if (abs < 0.01) return Number(v.toPrecision(4));
  return Math.round(v * 10000) / 10000;
}

export function roundP(p: number): number {
  if (!Number.isFinite(p)) return 1;
  const c = Math.max(0, Math.min(1, p));
  if (c === 0 || c === 1) return c;
  if (c < 0.0001) return Number(c.toPrecision(4));
  return Math.round(c * 100000) / 100000;
}

export function isMissingCell(val: unknown): boolean {
  if (val === null || val === undefined) return true;
  if (typeof val === 'number') return !Number.isFinite(val);
  if (typeof val === 'string') {
    const t = val.trim().toLowerCase();
    return t === '' || t === 'na' || t === 'n/a' || t === 'nan' || t === 'null' || t === 'none' || t === 'undefined' || t === '-';
  }
  return false;
}

export function parseStrictNumber(val: unknown): number | null {
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  if (typeof val === 'boolean' || isMissingCell(val)) return null;
  if (typeof val === 'string') {
    const trimmed = val.trim();
    const cleaned = /^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][+-]?\d+)?$/.test(trimmed)
      ? trimmed.replace(/,/g, '')
      : trimmed;
    const n = Number(cleaned);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function sampleMean(arr: number[]): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length > 0 ? s / arr.length : 0;
}

function sampleVar(arr: number[]): number {
  const n = arr.length;
  if (n < 2) return 0;
  const m = sampleMean(arr);
  let ssAcc = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - m;
    ssAcc += d * d;
  }
  return ssAcc / (n - 1);
}

function averageRanks(arr: number[]): number[] {
  const indexed = arr.map((v, idx) => ({ v, idx })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(arr.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j < indexed.length && indexed[j].v === indexed[i].v) {
      j++;
    }
    const avg = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      ranks[indexed[k].idx] = avg;
    }
    i = j;
  }
  return ranks;
}

// Two-tailed critical t value (inverse Student t CDF via bisection)
export function tCritical(alpha: number, df: number): number {
  if (df <= 0 || alpha <= 0 || alpha >= 1) return 1.96;
  const target = 1 - alpha / 2;
  let lo = 0;
  let hi = 200;
  while (studentTCDF(hi, df) < target && hi < 1e6) {
    hi *= 2;
  }
  for (let iter = 0; iter < 64; iter++) {
    const mid = (lo + hi) / 2;
    if (studentTCDF(mid, df) < target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return (lo + hi) / 2;
}

// Chi-Square Distribution CDF (series for x < s+1, continued fraction for x >= s+1)
export function chiSquareCDF(x: number, df: number): number {
  if (x <= 0 || df <= 0) return 0;
  const k = df / 2;
  const z = x / 2;
  return regularizedLowerGamma(k, z);
}

function regularizedLowerGamma(a: number, x: number): number {
  if (x <= 0) return 0;
  if (x < a + 1) {
    // Series representation
    const gln = logGamma(a);
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 1; n <= 600; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) <= Math.abs(sum) * 1e-14) {
        return Math.min(1, Math.max(0, sum * Math.exp(-x + a * Math.log(x) - gln)));
      }
    }
    return Math.min(1, Math.max(0, sum * Math.exp(-x + a * Math.log(x) - gln)));
  }
  // Upper incomplete gamma via modified Lentz continued fraction
  const gln = logGamma(a);
  const fpmin = 1e-300;
  let b = x + 1 - a;
  let c = 1 / fpmin;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 600; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < fpmin) d = fpmin;
    c = b + an / c;
    if (Math.abs(c) < fpmin) c = fpmin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-14) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - gln) * h;
  return Math.min(1, Math.max(0, 1 - q));
}

// Studentized Range Q survival P(Q_{k, df} >= q) using Gauss-Legendre / Simpson integration
function tukeyPValue(q: number, k: number, df: number): number {
  if (q <= 0 || k < 2) return 1.0;
  // Normal PDF & CDF for range integrand
  const invSqrt2Pi = 1 / Math.sqrt(2 * Math.PI);
  const phi = (z: number) => invSqrt2Pi * Math.exp(-0.5 * z * z);

  // Integral over u in [uMin, uMax] for P(W <= w) = k * int phi(u) [Phi(u+w) - Phi(u)]^(k-1) du
  const rangeCDF = (w: number): number => {
    if (w <= 0) return 0;
    const uMin = -6.0;
    const uMax = 6.0;
    const steps = 60;
    const h = (uMax - uMin) / steps;
    let sum = 0;
    for (let i = 0; i <= steps; i++) {
      const u = uMin + i * h;
      const diff = Math.max(0, normalCDF(u + w) - normalCDF(u));
      const f = phi(u) * Math.pow(diff, k - 1);
      const weight = i === 0 || i === steps ? 1 : i % 2 === 1 ? 4 : 2;
      sum += weight * f;
    }
    return Math.min(1, Math.max(0, k * (h / 3) * sum));
  };

  if (df > 200) {
    return Math.min(1, Math.max(0, 1 - rangeCDF(q)));
  }

  // Integrate over chi = sqrt(chisq / df) scaling variable s in [0.05, 4.5]
  const nuHalf = df / 2;
  const logNormConst =
    Math.log(2) +
    nuHalf * Math.log(nuHalf) -
    logGamma(nuHalf);
  const sMin = 0.05;
  const sMax = Math.min(5.0, 1 + 6 / Math.sqrt(Math.max(1, df)));
  const sSteps = 36;
  const hs = (sMax - sMin) / sSteps;
  let totalCdf = 0;
  for (let i = 0; i <= sSteps; i++) {
    const s = sMin + i * hs;
    const densityS = Math.exp(logNormConst + (df - 1) * Math.log(s) - nuHalf * s * s);
    const weight = i === 0 || i === sSteps ? 1 : i % 2 === 1 ? 4 : 2;
    totalCdf += weight * densityS * rangeCDF(q * s);
  }
  const cdf = Math.min(1, Math.max(0, (hs / 3) * totalCdf));
  return Math.min(1, Math.max(0, 1 - cdf));
}

// Log factorial helper
function logFactorial(n: number): number {
  return logGamma(n + 1);
}

// ==========================================
// 2. ASSUMPTIONS VALIDATION & MULTIPLE TESTING
// ==========================================

export interface AssumptionCheck {
  name: string;
  passed: boolean;
  statistic?: number;
  pValue?: number;
  details: string;
  warning?: string;
}

export function checkNormality(values: number[]): AssumptionCheck {
  const clean = values.filter((v) => Number.isFinite(v));
  const n = clean.length;
  if (n < 3) {
    return {
      name: 'Normality Assumption',
      passed: true,
      details: 'Insufficient sample size for formal normality testing (N < 3).',
    };
  }

  const v = sampleVar(clean);
  if (v === 0) {
    return {
      name: 'Normality Assumption',
      passed: true,
      statistic: 0,
      pValue: 1,
      details: 'Zero variance (all observations identical).',
      warning: 'Constant values detected; dispersion-based inference is degenerate.',
    };
  }

  let skew = 0;
  try {
    const sk = ss.sampleSkewness(clean);
    if (Number.isFinite(sk)) skew = sk;
  } catch {}

  let kurt = 0;
  try {
    if (n >= 4) {
      const kt = ss.sampleKurtosis(clean);
      if (Number.isFinite(kt)) kurt = kt;
    }
  } catch {}

  // Compute Jarque-Bera statistic (and chi-sq(2) p-value for n >= 20)
  const mean = sampleMean(clean);
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = clean[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;
  const popSkew = m2 > 0 ? m3 / Math.pow(m2, 1.5) : 0;
  const popExcessKurt = m2 > 0 ? m4 / (m2 * m2) - 3 : 0;
  const jb = (n / 6) * (popSkew * popSkew + (popExcessKurt * popExcessKurt) / 4);
  const jbP = n >= 8 ? roundP(1 - chiSquareCDF(jb, 2)) : undefined;

  const isNormal = n >= 20 && jbP !== undefined
    ? jbP >= 0.05 && Math.abs(skew) <= 1.5
    : Math.abs(skew) <= 1.5 && Math.abs(kurt) <= 3.0;
  let warning: string | undefined;
  if (!isNormal) {
    warning = `Distribution departs from normality (skewness = ${skew.toFixed(2)}, excess kurtosis = ${kurt.toFixed(2)}). Consider non-parametric testing.`;
  }

  return {
    name: 'Normality Assumption',
    passed: isNormal,
    statistic: roundStat(n >= 8 ? jb : skew),
    pValue: jbP,
    details: `Sample skewness = ${skew.toFixed(2)}, excess kurtosis = ${kurt.toFixed(2)}${jbP !== undefined ? `, Jarque–Bera χ²(2) = ${jb.toFixed(2)} (p = ${jbP < 0.001 ? '< .001' : jbP.toFixed(3)})` : ''}.`,
    warning,
  };
}

export function checkEqualVariance(group1: number[], group2: number[]): AssumptionCheck {
  const g1 = group1.filter((v) => Number.isFinite(v));
  const g2 = group2.filter((v) => Number.isFinite(v));
  const v1 = sampleVar(g1);
  const v2 = sampleVar(g2);

  if (v1 === 0 && v2 === 0) {
    return { name: 'Homoscedasticity (Equal Variance)', passed: true, statistic: 1, details: 'Zero variance across both groups.' };
  }

  if (v1 === 0 || v2 === 0) {
    return {
      name: 'Homoscedasticity (Equal Variance)',
      passed: false,
      details: `One group exhibits zero variance (s₁² = ${roundStat(v1)}, s₂² = ${roundStat(v2)}).`,
      warning: 'Variance ratio is undefined due to a constant group. Welch’s t-test or non-parametric test required.',
    };
  }

  const maxV = Math.max(v1, v2);
  const minV = Math.min(v1, v2);
  const df1 = v1 >= v2 ? Math.max(1, g1.length - 1) : Math.max(1, g2.length - 1);
  const df2 = v1 >= v2 ? Math.max(1, g2.length - 1) : Math.max(1, g1.length - 1);
  const fRatio = maxV / minV;
  const fP = roundP(Math.min(1, 2 * (1 - fDistCDF(fRatio, df1, df2))));
  // Standard rule of thumb: ratio < 4 is acceptable for equal variance
  const passed = fRatio < 4.0 && fP >= 0.01;
  return {
    name: 'Homoscedasticity (Equal Variance)',
    passed,
    statistic: roundStat(fRatio),
    pValue: fP,
    details: `Sample variance ratio F = ${fRatio.toFixed(2)} (s₁² = ${roundStat(v1)}, s₂² = ${roundStat(v2)}, p = ${fP < 0.001 ? '< .001' : fP.toFixed(3)}).`,
    warning: !passed ? `Variances diverge noticeably (F = ${fRatio.toFixed(2)}). Welch's t-test recommended.` : undefined,
  };
}

// Multiple Comparison Correction Methods
export function adjustPValues(
  pValues: number[],
  method: 'bonferroni' | 'holm' | 'fdr_bh' = 'bonferroni'
): number[] {
  const m = pValues.length;
  if (m <= 1) return pValues;

  if (method === 'bonferroni') {
    return pValues.map((p) => Math.min(1.0, Math.max(0.0, p * m)));
  }

  if (method === 'holm') {
    // Holm-Bonferroni step-down
    const indexed = pValues.map((p, idx) => ({ p, idx })).sort((a, b) => a.p - b.p);
    const adjusted = new Array(m);
    let maxP = 0;
    for (let i = 0; i < m; i++) {
      const multiplier = m - i;
      const rawAdj = Math.min(1.0, indexed[i].p * multiplier);
      maxP = Math.max(maxP, rawAdj);
      adjusted[indexed[i].idx] = Math.min(1.0, maxP);
    }
    return adjusted;
  }

  if (method === 'fdr_bh') {
    // Benjamini-Hochberg False Discovery Rate
    const indexed = pValues.map((p, idx) => ({ p, idx })).sort((a, b) => a.p - b.p);
    const adjusted = new Array(m);
    for (let i = 0; i < m; i++) {
      const rank = i + 1;
      adjusted[i] = Math.min(1.0, (indexed[i].p * m) / rank);
    }
    // Enforce monotonicity backwards
    for (let i = m - 2; i >= 0; i--) {
      adjusted[i] = Math.min(adjusted[i], adjusted[i + 1]);
    }
    const finalAdj = new Array(m);
    for (let i = 0; i < m; i++) {
      finalAdj[indexed[i].idx] = Math.min(1.0, Math.max(0.0, adjusted[i]));
    }
    return finalAdj;
  }

  return pValues;
}

// Effect Size Magnitude Descriptor
export function classifyEffectSize(name: string, value: number): { magnitude: 'trivial' | 'small' | 'medium' | 'large'; clinicalNotes: string } {
  const abs = Math.abs(value);
  if (name === "cohen_d" || name === "hedges_g") {
    if (abs < 0.2) return { magnitude: 'trivial', clinicalNotes: 'Trivial effect size (d < 0.20).' };
    if (abs < 0.5) return { magnitude: 'small', clinicalNotes: 'Small experimental divergence (0.20 ≤ d < 0.50).' };
    if (abs < 0.8) return { magnitude: 'medium', clinicalNotes: 'Moderate practically meaningful divergence (0.50 ≤ d < 0.80).' };
    return { magnitude: 'large', clinicalNotes: 'Large clinical/experimental significance (d ≥ 0.80).' };
  }
  if (name === "eta_squared" || name === "partial_eta_squared") {
    if (abs < 0.01) return { magnitude: 'trivial', clinicalNotes: 'Negligible variance explained (η² < 0.01).' };
    if (abs < 0.06) return { magnitude: 'small', clinicalNotes: 'Small effect (0.01 ≤ η² < 0.06).' };
    if (abs < 0.14) return { magnitude: 'medium', clinicalNotes: 'Medium effect (0.06 ≤ η² < 0.14).' };
    return { magnitude: 'large', clinicalNotes: 'Substantial variance accounted for by factor (η² ≥ 0.14).' };
  }
  if (name === "pearson_r" || name === "spearman_rho") {
    if (abs < 0.1) return { magnitude: 'trivial', clinicalNotes: 'Negligible correlation (|r| < 0.10).' };
    if (abs < 0.3) return { magnitude: 'small', clinicalNotes: 'Weak relationship (0.10 ≤ |r| < 0.30).' };
    if (abs < 0.5) return { magnitude: 'medium', clinicalNotes: 'Moderate association (0.30 ≤ |r| < 0.50).' };
    return { magnitude: 'large', clinicalNotes: 'Strong linear relationship (|r| ≥ 0.50).' };
  }
  if (name === "cramers_v") {
    if (abs < 0.1) return { magnitude: 'trivial', clinicalNotes: 'Negligible association (V < 0.10).' };
    if (abs < 0.3) return { magnitude: 'small', clinicalNotes: 'Weak categorical contingency (0.10 ≤ V < 0.30).' };
    if (abs < 0.5) return { magnitude: 'medium', clinicalNotes: 'Moderate categorical dependence (0.30 ≤ V < 0.50).' };
    return { magnitude: 'large', clinicalNotes: 'Strong categorical association (V ≥ 0.50).' };
  }
  return { magnitude: 'medium', clinicalNotes: 'Standard observed effect.' };
}

// ==========================================
// 3. DESCRIPTIVE STATISTICS
// ==========================================

export interface DescriptiveStats {
  count: number;
  missingCount?: number;
  mean: number;
  median: number;
  mode?: number;
  std: number;
  variance: number;
  sem: number;
  ci95Lower: number;
  ci95Upper: number;
  min: number;
  max: number;
  range?: number;
  q25: number;
  q75: number;
  iqr: number;
  skewness: number;
  kurtosis: number;
  percentiles?: {
    p5: number;
    p10: number;
    p25: number;
    p50: number;
    p75: number;
    p90: number;
    p95: number;
  };
  outliers?: {
    iqrLowerFence: number;
    iqrUpperFence: number;
    iqrCount: number;
    zCount: number;
    values: number[];
  };
}

function computeRawDescriptive(values: number[]) {
  const clean = values.filter((v) => typeof v === 'number' && Number.isFinite(v)).sort((a, b) => a - b);
  const n = clean.length;
  if (n === 0) {
    return {
      clean,
      n: 0,
      mean: 0,
      median: 0,
      mode: undefined as number | undefined,
      std: 0,
      variance: 0,
      sem: 0,
      ci95Lower: 0,
      ci95Upper: 0,
      min: 0,
      max: 0,
      range: 0,
      q25: 0,
      q75: 0,
      iqr: 0,
      skewness: 0,
      kurtosis: 0,
    };
  }
  const mean = sampleMean(clean);
  const median = ss.median(clean);
  let mode: number | undefined;
  try {
    const m = ss.mode(clean);
    if (Number.isFinite(m)) mode = m;
  } catch {}

  const variance = sampleVar(clean);
  const std = Math.sqrt(variance);
  const sem = n > 1 ? std / Math.sqrt(n) : 0;
  const tCrit = n > 1 ? tCritical(0.05, n - 1) : 0;
  const ci95Margin = tCrit * sem;
  const q25 = ss.quantile(clean, 0.25);
  const q75 = ss.quantile(clean, 0.75);
  const iqr = q75 - q25;

  let skewness = 0;
  if (n >= 3 && std > 0) {
    try {
      const sk = ss.sampleSkewness(clean);
      if (Number.isFinite(sk)) skewness = sk;
    } catch {}
  }

  let kurtosis = 0;
  if (n >= 4 && std > 0) {
    try {
      const kt = ss.sampleKurtosis(clean);
      if (Number.isFinite(kt)) kurtosis = kt;
    } catch {}
  }

  return {
    clean,
    n,
    mean,
    median,
    mode,
    std,
    variance,
    sem,
    ci95Lower: mean - ci95Margin,
    ci95Upper: mean + ci95Margin,
    min: clean[0],
    max: clean[n - 1],
    range: clean[n - 1] - clean[0],
    q25,
    q75,
    iqr,
    skewness,
    kurtosis,
  };
}

export function calculateDescriptive(values: number[], missingCount = 0): DescriptiveStats {
  const raw = computeRawDescriptive(values);
  const n = raw.n;
  if (n === 0) {
    return {
      count: 0,
      missingCount,
      mean: 0,
      median: 0,
      std: 0,
      variance: 0,
      sem: 0,
      ci95Lower: 0,
      ci95Upper: 0,
      min: 0,
      max: 0,
      range: 0,
      q25: 0,
      q75: 0,
      iqr: 0,
      skewness: 0,
      kurtosis: 0,
    };
  }

  const p5 = ss.quantile(raw.clean, 0.05);
  const p10 = ss.quantile(raw.clean, 0.1);
  const p90 = ss.quantile(raw.clean, 0.9);
  const p95 = ss.quantile(raw.clean, 0.95);
  const iqrLower = raw.q25 - 1.5 * raw.iqr;
  const iqrUpper = raw.q75 + 1.5 * raw.iqr;
  const iqrOutliers = raw.clean.filter((v) => v < iqrLower || v > iqrUpper);
  const zCount = raw.std > 0 ? raw.clean.filter((v) => Math.abs((v - raw.mean) / raw.std) > 3).length : 0;

  return {
    count: n,
    missingCount,
    mean: roundStat(raw.mean),
    median: roundStat(raw.median),
    mode: raw.mode !== undefined ? roundStat(raw.mode) : undefined,
    std: roundStat(raw.std),
    variance: roundStat(raw.variance),
    sem: roundStat(raw.sem),
    ci95Lower: roundStat(raw.ci95Lower),
    ci95Upper: roundStat(raw.ci95Upper),
    min: roundStat(raw.min),
    max: roundStat(raw.max),
    range: roundStat(raw.range),
    q25: roundStat(raw.q25),
    q75: roundStat(raw.q75),
    iqr: roundStat(raw.iqr),
    skewness: roundStat(raw.skewness),
    kurtosis: roundStat(raw.kurtosis),
    percentiles: {
      p5: roundStat(p5),
      p10: roundStat(p10),
      p25: roundStat(raw.q25),
      p50: roundStat(raw.median),
      p75: roundStat(raw.q75),
      p90: roundStat(p90),
      p95: roundStat(p95),
    },
    outliers: {
      iqrLowerFence: roundStat(iqrLower),
      iqrUpperFence: roundStat(iqrUpper),
      iqrCount: iqrOutliers.length,
      zCount,
      values: iqrOutliers.slice(0, 25).map(roundStat),
    },
  };
}

export interface DistributionAnalysisResult {
  variableName: string;
  descriptive: DescriptiveStats;
  normalityTest: AssumptionCheck;
  histogram: { binStart: number; binEnd: number; label: string; count: number; density: number }[];
  kde: { x: number; y: number }[];
  boxPlot: {
    min: number;
    whiskerLow: number;
    q25: number;
    median: number;
    q75: number;
    whiskerHigh: number;
    max: number;
    outliers: number[];
  };
  significant: boolean;
  pValue?: number;
  clinicalSignificance: string;
  apaString: string;
}

export function runDistributionAnalysis(
  values: number[],
  missingCount = 0,
  variableName = 'Variable'
): DistributionAnalysisResult {
  const clean = values.filter((v) => typeof v === 'number' && Number.isFinite(v)).sort((a, b) => a - b);
  if (clean.length === 0) {
    throw new Error(`Column "${variableName}" has no valid numeric values for distribution analysis.`);
  }
  const desc = calculateDescriptive(clean, missingCount);
  const norm = checkNormality(clean);
  const n = clean.length;
  const min = clean[0];
  const max = clean[n - 1];
  const range = max - min;

  // Histogram (Freedman-Diaconis / Sturges)
  let histogram: DistributionAnalysisResult['histogram'] = [];
  if (range === 0) {
    histogram = [{ binStart: min, binEnd: max, label: `${roundStat(min)}`, count: n, density: 1 }];
  } else {
    const iqr = ss.quantile(clean, 0.75) - ss.quantile(clean, 0.25);
    const fdWidth = iqr > 0 ? (2 * iqr) / Math.cbrt(n) : 0;
    const sturgesBins = Math.ceil(Math.log2(n) + 1);
    const rawBins = fdWidth > 0 ? Math.round(range / fdWidth) : sturgesBins;
    const numBins = Math.max(5, Math.min(24, rawBins));
    const width = range / numBins;
    const counts = new Array<number>(numBins).fill(0);
    for (const v of clean) {
      const idx = Math.min(numBins - 1, Math.floor((v - min) / width));
      counts[idx]++;
    }
    histogram = counts.map((count, i) => {
      const b0 = min + i * width;
      const b1 = min + (i + 1) * width;
      return {
        binStart: roundStat(b0),
        binEnd: roundStat(b1),
        label: `${roundStat(b0)}–${roundStat(b1)}`,
        count,
        density: roundStat(count / (n * width)),
      };
    });
  }

  // Gaussian KDE with Silverman bandwidth
  const kde: { x: number; y: number }[] = [];
  if (range === 0) {
    kde.push({ x: min, y: 1 });
  } else {
    const sd = Math.sqrt(sampleVar(clean));
    const iqr = ss.quantile(clean, 0.75) - ss.quantile(clean, 0.25);
    const scale = iqr > 0 ? Math.min(sd, iqr / 1.34) : sd;
    const bw = Math.max(range * 0.02, 0.9 * (scale || range / 4) * Math.pow(n, -0.2));
    const points = 40;
    const pad = range * 0.08;
    const startX = min - pad;
    const endX = max + pad;
    const stepX = (endX - startX) / (points - 1);
    const invSqrt2Pi = 1 / Math.sqrt(2 * Math.PI);
    for (let i = 0; i < points; i++) {
      const x = startX + i * stepX;
      let sumK = 0;
      for (let j = 0; j < n; j++) {
        const u = (x - clean[j]) / bw;
        sumK += invSqrt2Pi * Math.exp(-0.5 * u * u);
      }
      kde.push({ x: roundStat(x), y: roundStat(sumK / (n * bw)) });
    }
  }

  const fenceLow = desc.q25 - 1.5 * desc.iqr;
  const fenceHigh = desc.q75 + 1.5 * desc.iqr;
  const inliers = clean.filter((v) => v >= fenceLow && v <= fenceHigh);
  const whiskerLow = inliers.length > 0 ? inliers[0] : min;
  const whiskerHigh = inliers.length > 0 ? inliers[inliers.length - 1] : max;

  const boxPlot = {
    min: desc.min,
    whiskerLow: roundStat(whiskerLow),
    q25: desc.q25,
    median: desc.median,
    q75: desc.q75,
    whiskerHigh: roundStat(whiskerHigh),
    max: desc.max,
    outliers: desc.outliers?.values || [],
  };

  const outCount = desc.outliers?.iqrCount ?? 0;
  const pFormat = norm.pValue !== undefined ? (norm.pValue < 0.001 ? 'p < .001' : `p = ${norm.pValue.toFixed(3)}`) : 'shape heuristic';
  const apaString = `Descriptive analysis of ${variableName} (N = ${n}${missingCount > 0 ? `, ${missingCount} missing excluded` : ''}): M = ${desc.mean}, SD = ${desc.std}, Mdn = ${desc.median} (IQR = ${desc.iqr}, range [${desc.min}, ${desc.max}]), skewness = ${desc.skewness}, kurtosis = ${desc.kurtosis}. Normality check (${pFormat}): ${norm.passed ? 'consistent with normality' : 'non-normal distribution'}; ${outCount} IQR outlier(s) detected.`;

  return {
    variableName,
    descriptive: desc,
    normalityTest: norm,
    histogram,
    kde,
    boxPlot,
    significant: norm.pValue !== undefined ? norm.pValue < 0.05 : !norm.passed,
    pValue: norm.pValue,
    clinicalSignificance: norm.passed
      ? `Normally shaped distribution (${outCount} outlier(s)); parametric methods appropriate.`
      : `Non-normal / skewed distribution (${outCount} outlier(s)); consider median/IQR summaries and non-parametric tests.`,
    apaString,
  };
}

// ==========================================
// 4. INDEPENDENT & PAIRED T-TESTS
// ==========================================

export interface TTestResult {
  tStatistic: number;
  pValue: number;
  degreesOfFreedom: number;
  meanDifference: number;
  cohensD: number;
  hedgesG: number;
  ci95Lower: number;
  ci95Upper: number;
  group1Stats: DescriptiveStats;
  group2Stats: DescriptiveStats;
  assumptions: AssumptionCheck[];
  significant: boolean;
  clinicalSignificance: string;
  apaString: string;
}

export function runIndependentTTest(
  group1: number[],
  group2: number[],
  equalVarAssumed = false,
  alpha = 0.05
): TTestResult {
  const g1 = group1.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const g2 = group2.filter((v) => typeof v === 'number' && Number.isFinite(v));

  if (g1.length < 2 || g2.length < 2) {
    throw new Error(
      `Independent t-test requires at least 2 valid numeric observations per cohort (found N₁=${g1.length}, N₂=${g2.length}).`
    );
  }

  const raw1 = computeRawDescriptive(g1);
  const raw2 = computeRawDescriptive(g2);
  const stats1 = calculateDescriptive(g1);
  const stats2 = calculateDescriptive(g2);

  const n1 = raw1.n;
  const n2 = raw2.n;
  const m1 = raw1.mean;
  const m2 = raw2.mean;
  const v1 = raw1.variance;
  const v2 = raw2.variance;

  const diff = m1 - m2;

  let t = 0;
  let df = n1 + n2 - 2;
  let seDiff = 0;

  if (equalVarAssumed) {
    // Student's t-test (Pooled Variance)
    df = Math.max(1, n1 + n2 - 2);
    const pooledVariance = ((n1 - 1) * v1 + (n2 - 1) * v2) / df;
    seDiff = Math.sqrt(Math.max(0, pooledVariance * (1 / n1 + 1 / n2)));
    t = seDiff === 0 ? 0 : diff / seDiff;
  } else {
    // Welch's t-test (Unequal Variance)
    seDiff = Math.sqrt(Math.max(0, v1 / n1 + v2 / n2));
    t = seDiff === 0 ? 0 : diff / seDiff;
    const num = Math.pow(v1 / n1 + v2 / n2, 2);
    const den = Math.pow(v1 / n1, 2) / Math.max(1, n1 - 1) + Math.pow(v2 / n2, 2) / Math.max(1, n2 - 1);
    df = den === 0 ? n1 + n2 - 2 : Math.round((num / den) * 100) / 100;
  }

  // Two-tailed p-value
  const cdf = studentTCDF(Math.abs(t), df);
  const pValue = seDiff === 0 && diff === 0 ? 1.0 : roundP(2 * (1 - cdf));

  // Cohen's d & Hedges' g using exact unrounded pooled SD and pooled df
  const dfPooled = Math.max(1, n1 + n2 - 2);
  const pooledSD = Math.sqrt(Math.max(0, ((n1 - 1) * v1 + (n2 - 1) * v2) / dfPooled));
  const cohensDRaw = pooledSD === 0 ? 0 : diff / pooledSD;
  const j = dfPooled > 1 ? 1 - 3 / (4 * dfPooled - 1) : 1;
  const cohensD = roundStat(cohensDRaw);
  const hedgesG = roundStat(cohensDRaw * j);

  const tCrit = tCritical(0.05, df);
  const margin = tCrit * seDiff;
  const ci95Lower = roundStat(diff - margin);
  const ci95Upper = roundStat(diff + margin);
  const significant = pValue < alpha;

  // Assumptions
  const assumptions: AssumptionCheck[] = [
    checkNormality(g1),
    checkNormality(g2),
    checkEqualVariance(g1, g2),
  ];
  if (n1 < 10 || n2 < 10) {
    assumptions.push({
      name: 'Sample Size Recommendation',
      passed: false,
      details: `Group sizes (N₁=${n1}, N₂=${n2}) are below the recommended threshold (N ≥ 10 per group).`,
      warning: 'Small sample size may limit statistical power.',
    });
  }

  const effectClass = classifyEffectSize('cohen_d', cohensD);
  const testName = equalVarAssumed ? "Student's independent-samples t-test" : "Welch's independent-samples t-test";
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A ${testName} demonstrated a ${
    significant ? 'statistically significant' : 'non-significant'
  } mean difference between groups, t(${df}) = ${roundStat(t)}, ${pFormat}, Cohen's d = ${cohensD}, Hedges' g = ${hedgesG}, 95% CI [${ci95Lower}, ${ci95Upper}]. ${effectClass.clinicalNotes}`;

  return {
    tStatistic: roundStat(t),
    pValue,
    degreesOfFreedom: df,
    meanDifference: roundStat(diff),
    cohensD,
    hedgesG,
    ci95Lower,
    ci95Upper,
    group1Stats: stats1,
    group2Stats: stats2,
    assumptions,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

export function runPairedTTest(before: number[], after: number[], alpha = 0.05): TTestResult {
  const pairs: [number, number][] = [];
  const minLen = Math.min(before.length, after.length);
  for (let i = 0; i < minLen; i++) {
    if (
      typeof before[i] === 'number' &&
      Number.isFinite(before[i]) &&
      typeof after[i] === 'number' &&
      Number.isFinite(after[i])
    ) {
      pairs.push([before[i], after[i]]);
    }
  }

  if (pairs.length < 2) {
    throw new Error(`Paired t-test requires at least 2 complete numeric pairs (found N=${pairs.length}).`);
  }

  const diffs = pairs.map(([b, a]) => a - b);
  const n = diffs.length;
  const rawDiff = computeRawDescriptive(diffs);
  const diffStats = calculateDescriptive(diffs);
  const df = Math.max(1, n - 1);

  const t = rawDiff.sem === 0 ? 0 : rawDiff.mean / rawDiff.sem;
  const cdf = studentTCDF(Math.abs(t), df);
  const pValue = rawDiff.sem === 0 && rawDiff.mean === 0 ? 1.0 : roundP(2 * (1 - cdf));

  const cohensDRaw = rawDiff.std === 0 ? 0 : rawDiff.mean / rawDiff.std;
  const j = df > 1 ? 1 - 3 / (4 * df - 1) : 1;
  const cohensD = roundStat(cohensDRaw);
  const hedgesG = roundStat(cohensDRaw * j);

  const significant = pValue < alpha;
  const effectClass = classifyEffectSize('cohen_d', cohensD);
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;

  const assumptions: AssumptionCheck[] = [checkNormality(diffs)];

  const apaString = `A paired-samples t-test demonstrated a ${
    significant ? 'statistically significant' : 'non-significant'
  } mean change of ${diffStats.mean}, t(${df}) = ${roundStat(t)}, ${pFormat}, Cohen's d_z = ${cohensD}, 95% CI [${diffStats.ci95Lower}, ${diffStats.ci95Upper}]. ${effectClass.clinicalNotes}`;

  return {
    tStatistic: roundStat(t),
    pValue,
    degreesOfFreedom: df,
    meanDifference: diffStats.mean,
    cohensD,
    hedgesG,
    ci95Lower: diffStats.ci95Lower,
    ci95Upper: diffStats.ci95Upper,
    group1Stats: calculateDescriptive(pairs.map((p) => p[0])),
    group2Stats: calculateDescriptive(pairs.map((p) => p[1])),
    assumptions,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

// ==========================================
// 5. ONE-WAY & REPEATED MEASURES ANOVA
// ==========================================

export interface ANOVAResult {
  fStatistic: number;
  pValue: number;
  dfBetween: number;
  dfWithin: number;
  sumSquaresBetween: number;
  sumSquaresWithin: number;
  meanSquareBetween: number;
  meanSquareWithin: number;
  etaSquared: number;
  omegaSquared: number;
  groupStats: Record<string, DescriptiveStats>;
  postHocComparisons: {
    groupA: string;
    groupB: string;
    diff: number;
    rawPValue: number;
    adjustedPValue: number;
    correctionMethod: string;
    significant: boolean;
  }[];
  assumptions: AssumptionCheck[];
  significant: boolean;
  clinicalSignificance: string;
  apaString: string;
}

export function runOneWayANOVA(
  groups: Record<string, number[]>,
  alpha = 0.05,
  postHocMethod: 'tukey' | 'bonferroni' | 'holm' | 'fdr_bh' = 'tukey'
): ANOVAResult {
  const cleanGroups: Record<string, number[]> = {};
  for (const name of Object.keys(groups)) {
    const vals = groups[name].filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (vals.length > 0) cleanGroups[name] = vals;
  }
  const groupNames = Object.keys(cleanGroups);
  const k = groupNames.length;
  if (k < 2) {
    throw new Error(`One-way ANOVA requires at least 2 non-empty groups (found ${k}).`);
  }

  const groupStats: Record<string, DescriptiveStats> = {};
  const rawByGroup: Record<string, ReturnType<typeof computeRawDescriptive>> = {};

  let totalN = 0;
  let grandSum = 0;

  for (const name of groupNames) {
    const vals = cleanGroups[name];
    const raw = computeRawDescriptive(vals);
    rawByGroup[name] = raw;
    groupStats[name] = calculateDescriptive(vals);
    totalN += raw.n;
    grandSum += raw.mean * raw.n;
  }

  if (totalN <= k) {
    throw new Error(`One-way ANOVA requires total observations N > k groups (N=${totalN}, k=${k}).`);
  }

  const grandMean = grandSum / totalN;

  let ssBetween = 0;
  let ssWithin = 0;

  for (const name of groupNames) {
    const raw = rawByGroup[name];
    ssBetween += raw.n * Math.pow(raw.mean - grandMean, 2);
    ssWithin += Math.max(0, raw.n - 1) * raw.variance;
  }

  const dfBetween = k - 1;
  const dfWithin = totalN - k;
  const msBetween = ssBetween / dfBetween;
  const msWithin = ssWithin / dfWithin;

  let f = 0;
  let pValue = 1.0;
  if (msWithin === 0) {
    if (msBetween > 0) {
      f = 999999;
      pValue = 0;
    } else {
      f = 0;
      pValue = 1.0;
    }
  } else {
    f = msBetween / msWithin;
    pValue = roundP(1 - fDistCDF(f, dfBetween, dfWithin));
  }

  const ssTotal = ssBetween + ssWithin;
  const etaSquared = ssTotal === 0 ? 0 : roundStat(ssBetween / ssTotal);
  const omegaSquared =
    ssTotal + msWithin === 0 ? 0 : Math.max(0, roundStat((ssBetween - dfBetween * msWithin) / (ssTotal + msWithin)));

  const significant = pValue < alpha;

  // Post-hoc pairwise comparisons using unrounded means & msWithin
  interface RawComparison {
    groupA: string;
    groupB: string;
    diff: number;
    rawP: number;
    t: number;
  }
  const rawComparisons: RawComparison[] = [];

  for (let i = 0; i < k; i++) {
    for (let j = i + 1; j < k; j++) {
      const gA = groupNames[i];
      const gB = groupNames[j];
      const rA = rawByGroup[gA];
      const rB = rawByGroup[gB];
      const diff = rA.mean - rB.mean;
      const se = Math.sqrt(Math.max(0, msWithin * (1 / rA.n + 1 / rB.n)));
      let t = 0;
      let rawP = 1;
      if (se === 0) {
        if (diff !== 0) {
          t = 999999;
          rawP = 0;
        }
      } else {
        t = Math.abs(diff) / se;
        rawP = 2 * (1 - studentTCDF(t, dfWithin));
      }
      rawComparisons.push({ groupA: gA, groupB: gB, diff, rawP, t });
    }
  }

  const rawPList = rawComparisons.map((c) => c.rawP);
  let adjPList: number[] = [];

  if (postHocMethod === 'tukey') {
    adjPList = rawComparisons.map((c) => {
      if (c.rawP === 0) return 0;
      if (c.t === 0) return 1;
      const q = c.t * Math.sqrt(2);
      return roundP(tukeyPValue(q, k, dfWithin));
    });
  } else {
    adjPList = adjustPValues(rawPList, postHocMethod).map((p) => roundP(p));
  }

  const postHoc = rawComparisons.map((c, idx) => ({
    groupA: c.groupA,
    groupB: c.groupB,
    diff: roundStat(c.diff),
    rawPValue: roundP(c.rawP),
    adjustedPValue: adjPList[idx],
    correctionMethod: postHocMethod.toUpperCase(),
    significant: adjPList[idx] < alpha,
  }));

  // Assumptions
  const assumptions: AssumptionCheck[] = [];
  const rawVariances = groupNames.map((n) => rawByGroup[n].variance);
  const nonZeroVars = rawVariances.filter((v) => v > 0);
  const minV = Math.min(...rawVariances);
  const maxV = Math.max(...rawVariances);
  let fMax = 1;
  let fMaxPassed = true;
  if (nonZeroVars.length === 0) {
    fMax = 1;
    fMaxPassed = true;
  } else if (minV === 0 && maxV > 0) {
    fMax = Infinity;
    fMaxPassed = false;
  } else {
    fMax = maxV / minV;
    fMaxPassed = fMax < 4.0;
  }
  assumptions.push({
    name: 'Homogeneity of Variance (Hartley’s F_max)',
    passed: fMaxPassed,
    statistic: Number.isFinite(fMax) ? roundStat(fMax) : undefined,
    details: Number.isFinite(fMax)
      ? `Variance ratio F_max = ${fMax.toFixed(2)}. ${fMaxPassed ? 'Variances are sufficiently homogeneous.' : 'Variance heterogeneity detected.'}`
      : 'At least one group has zero variance while others vary.',
    warning: !fMaxPassed ? 'Violates equal variance assumption. Consider Kruskal–Wallis test.' : undefined,
  });

  const effectClass = classifyEffectSize('eta_squared', etaSquared);
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A one-way between-subjects ANOVA revealed a ${
    significant ? 'statistically significant' : 'non-significant'
  } effect of cohort on the outcome metric, F(${dfBetween}, ${dfWithin}) = ${roundStat(f)}, ${pFormat}, η² = ${etaSquared}, ω² = ${omegaSquared}. ${effectClass.clinicalNotes}`;

  return {
    fStatistic: roundStat(f),
    pValue,
    dfBetween,
    dfWithin,
    sumSquaresBetween: roundStat(ssBetween),
    sumSquaresWithin: roundStat(ssWithin),
    meanSquareBetween: roundStat(msBetween),
    meanSquareWithin: roundStat(msWithin),
    etaSquared,
    omegaSquared,
    groupStats,
    postHocComparisons: postHoc,
    assumptions,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

export interface RepeatedMeasuresANOVAResult {
  fStatistic: number;
  pValue: number;
  dfCondition: number;
  dfError: number;
  partialEtaSquared: number;
  conditionMeans: Record<string, number>;
  significant: boolean;
  clinicalSignificance: string;
  apaString: string;
}

export function runRepeatedMeasuresANOVA(
  matrix: number[][], // rows = subjects, columns = conditions
  conditionNames: string[],
  alpha = 0.05
): RepeatedMeasuresANOVAResult {
  const cleanMatrix = matrix.filter(
    (row) => row.length === conditionNames.length && row.every((v) => typeof v === 'number' && Number.isFinite(v))
  );
  const n = cleanMatrix.length;
  const k = conditionNames.length;
  if (n < 2 || k < 2) {
    throw new Error('Repeated measures ANOVA requires at least 2 complete subjects and 2 repeated conditions.');
  }

  // Unrounded subject means and condition means
  const subjectMeans = cleanMatrix.map((row) => sampleMean(row));
  const rawCondMeans: number[] = [];
  const conditionMeans: Record<string, number> = {};
  for (let c = 0; c < k; c++) {
    const m = sampleMean(cleanMatrix.map((row) => row[c]));
    rawCondMeans.push(m);
    conditionMeans[conditionNames[c]] = roundStat(m);
  }

  const grandMean = sampleMean(subjectMeans);

  let ssTotal = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < k; c++) {
      ssTotal += Math.pow(cleanMatrix[r][c] - grandMean, 2);
    }
  }

  let ssCond = 0;
  for (let c = 0; c < k; c++) {
    ssCond += n * Math.pow(rawCondMeans[c] - grandMean, 2);
  }

  let ssSubj = 0;
  for (let r = 0; r < n; r++) {
    ssSubj += k * Math.pow(subjectMeans[r] - grandMean, 2);
  }

  const ssError = Math.max(0, ssTotal - ssCond - ssSubj);

  const dfCond = k - 1;
  const dfError = (n - 1) * (k - 1);
  const msCond = dfCond > 0 ? ssCond / dfCond : 0;
  const msError = dfError > 0 ? ssError / dfError : 0;

  let f = 0;
  let pValue = 1.0;
  if (msError === 0) {
    if (msCond > 0) {
      f = 999999;
      pValue = 0;
    } else {
      f = 0;
      pValue = 1.0;
    }
  } else {
    f = msCond / msError;
    pValue = roundP(1 - fDistCDF(f, dfCond, dfError));
  }

  const partialEtaSquared =
    ssCond + ssError === 0 ? 0 : roundStat(ssCond / (ssCond + ssError));
  const significant = pValue < alpha;
  const effectClass = classifyEffectSize('partial_eta_squared', partialEtaSquared);

  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A repeated-measures ANOVA revealed a ${
    significant ? 'statistically significant' : 'non-significant'
  } within-subjects effect across repeated conditions (N = ${n}), F(${dfCond}, ${dfError}) = ${roundStat(f)}, ${pFormat}, partial η² = ${partialEtaSquared}. ${effectClass.clinicalNotes}`;

  return {
    fStatistic: roundStat(f),
    pValue,
    dfCondition: dfCond,
    dfError,
    partialEtaSquared,
    conditionMeans,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

// ==========================================
// 6. NON-PARAMETRIC TESTS
// ==========================================

export interface MannWhitneyResult {
  uStatistic: number;
  zScore: number;
  pValue: number;
  rankBiserialCorr: number;
  median1: number;
  median2: number;
  significant: boolean;
  apaString: string;
}

export function runMannWhitneyUTest(group1: number[], group2: number[], alpha = 0.05): MannWhitneyResult {
  const g1 = group1.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const g2 = group2.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n1 = g1.length;
  const n2 = g2.length;

  if (n1 === 0 || n2 === 0) {
    throw new Error(`Mann-Whitney U test requires non-empty groups (found N₁=${n1}, N₂=${n2}).`);
  }

  interface TaggedVal {
    val: number;
    group: 1 | 2;
    rank?: number;
  }

  const combined: TaggedVal[] = [
    ...g1.map((val) => ({ val, group: 1 as const })),
    ...g2.map((val) => ({ val, group: 2 as const })),
  ].sort((a, b) => a.val - b.val);

  // Assign average ranks for ties and accumulate tie correction sum (t^3 - t)
  let i = 0;
  let tieCorrectionSum = 0;
  while (i < combined.length) {
    let j = i;
    while (j < combined.length && combined[j].val === combined[i].val) {
      j++;
    }
    const tCount = j - i;
    if (tCount > 1) {
      tieCorrectionSum += Math.pow(tCount, 3) - tCount;
    }
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      combined[k].rank = avgRank;
    }
    i = j;
  }

  const r1 = combined.filter((c) => c.group === 1).reduce((acc, c) => acc + (c.rank || 0), 0);
  const u1 = r1 - (n1 * (n1 + 1)) / 2;
  const u2 = n1 * n2 - u1;
  const u = Math.min(u1, u2);

  const N = n1 + n2;
  const meanU = (n1 * n2) / 2;
  const denomTerm = N > 1 ? tieCorrectionSum / (N * (N - 1)) : 0;
  const varU = ((n1 * n2) / 12) * Math.max(0, N + 1 - denomTerm);
  const sdU = Math.sqrt(varU);

  // Continuity-corrected normal approximation toward meanU
  const diffFromMean = u - meanU;
  const ccNumerator = Math.abs(diffFromMean) > 0.5 ? (diffFromMean < 0 ? diffFromMean + 0.5 : diffFromMean - 0.5) : 0;
  const z = sdU === 0 ? 0 : ccNumerator / sdU;
  const pValue = sdU === 0 ? 1.0 : roundP(2 * (1 - normalCDF(Math.abs(z))));

  // Signed rank-biserial correlation: +1 if group1 > group2, -1 if group1 < group2
  const rankBiserial = roundStat((u1 - u2) / (n1 * n2));
  const significant = pValue < alpha;

  const med1 = roundStat(ss.median(g1));
  const med2 = roundStat(ss.median(g2));
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A Mann-Whitney U test indicated a ${
    significant ? 'statistically significant' : 'non-significant'
  } divergence between groups (Mdn₁ = ${med1}, Mdn₂ = ${med2}), U = ${roundStat(u)}, Z = ${roundStat(z)}, ${pFormat}, rank-biserial r = ${rankBiserial}.`;

  return {
    uStatistic: roundStat(u),
    zScore: roundStat(z),
    pValue,
    rankBiserialCorr: rankBiserial,
    median1: med1,
    median2: med2,
    significant,
    apaString,
  };
}

export interface WilcoxonSignedRankResult {
  wStatistic: number;
  zScore: number;
  pValue: number;
  nPairs: number;
  rankBiserialCorr?: number;
  significant: boolean;
  apaString: string;
}

export function runWilcoxonSignedRank(before: number[], after: number[], alpha = 0.05): WilcoxonSignedRankResult {
  const diffs: number[] = [];
  let validPairs = 0;
  const minLen = Math.min(before.length, after.length);
  for (let i = 0; i < minLen; i++) {
    if (
      typeof before[i] === 'number' &&
      Number.isFinite(before[i]) &&
      typeof after[i] === 'number' &&
      Number.isFinite(after[i])
    ) {
      validPairs++;
      const d = after[i] - before[i];
      if (d !== 0) diffs.push(d);
    }
  }

  if (validPairs === 0) {
    throw new Error('Wilcoxon signed-rank test requires at least 1 complete numeric pair.');
  }

  const n = diffs.length;
  if (n === 0) {
    return {
      wStatistic: 0,
      zScore: 0,
      pValue: 1.0,
      nPairs: validPairs,
      rankBiserialCorr: 0,
      significant: false,
      apaString: `All ${validPairs} paired observations had zero difference (W = 0, p = 1.000).`,
    };
  }

  const absDiffs = diffs.map((d) => ({ d, abs: Math.abs(d) })).sort((a, b) => a.abs - b.abs);

  // Assign average ranks with tie handling & tie sum
  const ranked: { d: number; abs: number; rank: number }[] = [];
  let i = 0;
  let tieCorrectionSum = 0;
  while (i < absDiffs.length) {
    let j = i;
    while (j < absDiffs.length && absDiffs[j].abs === absDiffs[i].abs) {
      j++;
    }
    const tCount = j - i;
    if (tCount > 1) {
      tieCorrectionSum += Math.pow(tCount, 3) - tCount;
    }
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      ranked.push({ ...absDiffs[k], rank: avgRank });
    }
    i = j;
  }

  let wPlus = 0;
  let wMinus = 0;
  for (const item of ranked) {
    if (item.d > 0) wPlus += item.rank;
    else wMinus += item.rank;
  }

  const w = Math.min(wPlus, wMinus);
  const meanW = (n * (n + 1)) / 4;
  const varW = Math.max(0, (n * (n + 1) * (2 * n + 1) - 0.5 * tieCorrectionSum) / 24);
  const sdW = Math.sqrt(varW);

  const diffFromMean = w - meanW;
  const ccNumerator = Math.abs(diffFromMean) > 0.5 ? (diffFromMean < 0 ? diffFromMean + 0.5 : diffFromMean - 0.5) : 0;
  const z = sdW === 0 ? 0 : ccNumerator / sdW;
  const pValue = sdW === 0 ? 1.0 : roundP(2 * (1 - normalCDF(Math.abs(z))));
  const totalRank = wPlus + wMinus;
  const rankBiserial = totalRank > 0 ? roundStat((wPlus - wMinus) / totalRank) : 0;
  const significant = pValue < alpha;

  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A Wilcoxon signed-rank test indicated a ${
    significant ? 'statistically significant' : 'non-significant'
  } paired change (N_nonzero = ${n}), W = ${roundStat(w)}, Z = ${roundStat(z)}, ${pFormat}, r = ${rankBiserial}.`;

  return {
    wStatistic: roundStat(w),
    zScore: roundStat(z),
    pValue,
    nPairs: n,
    rankBiserialCorr: rankBiserial,
    significant,
    apaString,
  };
}

export interface KruskalWallisResult {
  hStatistic: number;
  degreesOfFreedom: number;
  pValue: number;
  epsilonSquared: number;
  groupMedians: Record<string, number>;
  significant: boolean;
  apaString: string;
}

export function runKruskalWallis(groups: Record<string, number[]>, alpha = 0.05): KruskalWallisResult {
  const cleanGroups: Record<string, number[]> = {};
  for (const name of Object.keys(groups)) {
    const clean = groups[name].filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (clean.length > 0) cleanGroups[name] = clean;
  }
  const groupNames = Object.keys(cleanGroups);
  const k = groupNames.length;
  if (k < 2) {
    throw new Error(`Kruskal-Wallis H test requires at least 2 non-empty groups (found ${k}).`);
  }

  interface TaggedItem {
    group: string;
    val: number;
    rank?: number;
  }

  const allItems: TaggedItem[] = [];
  const groupMedians: Record<string, number> = {};

  for (const name of groupNames) {
    const clean = cleanGroups[name];
    groupMedians[name] = roundStat(ss.median(clean));
    for (const val of clean) {
      allItems.push({ group: name, val });
    }
  }

  const n = allItems.length;
  if (n <= k) {
    const df = k - 1;
    return {
      hStatistic: 0,
      degreesOfFreedom: df,
      pValue: 1,
      epsilonSquared: 0,
      groupMedians,
      significant: false,
      apaString: `Insufficient sample size (N = ${n}) across ${k} groups for Kruskal-Wallis H inference.`,
    };
  }

  allItems.sort((a, b) => a.val - b.val);

  // Assign average ranks for ties and track ties
  let i = 0;
  let tieSum = 0;
  while (i < allItems.length) {
    let j = i;
    while (j < allItems.length && allItems[j].val === allItems[i].val) {
      j++;
    }
    const count = j - i;
    if (count > 1) {
      tieSum += Math.pow(count, 3) - count;
    }
    const avgRank = (i + 1 + j) / 2;
    for (let m = i; m < j; m++) {
      allItems[m].rank = avgRank;
    }
    i = j;
  }

  let rSquaredOverN = 0;
  for (const name of groupNames) {
    const groupItems = allItems.filter((item) => item.group === name);
    const ni = groupItems.length;
    if (ni > 0) {
      const ri = groupItems.reduce((acc, item) => acc + (item.rank || 0), 0);
      rSquaredOverN += (ri * ri) / ni;
    }
  }

  const df = k - 1;
  const nCubedMinusN = Math.pow(n, 3) - n;
  const tieCorrection = nCubedMinusN > 0 ? 1 - tieSum / nCubedMinusN : 0;

  let h = 0;
  let pValue = 1.0;
  if (tieCorrection <= 0) {
    // All observations identical
    h = 0;
    pValue = 1.0;
  } else {
    h = Math.max(0, ((12 / (n * (n + 1))) * rSquaredOverN - 3 * (n + 1)) / tieCorrection);
    pValue = roundP(1 - chiSquareCDF(h, df));
  }

  const epsilonSquared = n > k ? Math.max(0, roundStat((h - k + 1) / (n - k))) : 0;
  const significant = pValue < alpha;

  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A Kruskal-Wallis H test demonstrated a ${
    significant ? 'statistically significant' : 'non-significant'
  } divergence across groups, H(${df}) = ${roundStat(h)}, ${pFormat}, ε² = ${epsilonSquared}.`;

  return {
    hStatistic: roundStat(h),
    degreesOfFreedom: df,
    pValue,
    epsilonSquared,
    groupMedians,
    significant,
    apaString,
  };
}

// ==========================================
// 7. CONTINGENCY & CATEGORICAL TESTS
// ==========================================

export interface ChiSquareResult {
  chiSquare: number;
  pValue: number;
  degreesOfFreedom: number;
  cramersV: number;
  oddsRatio?: number;
  oddsRatioCI?: [number, number];
  contingencyTable: {
    rowLabels: string[];
    colLabels: string[];
    observed: number[][];
    expected: number[][];
  };
  assumptions: AssumptionCheck[];
  significant: boolean;
  apaString: string;
}

export function runChiSquareTest(
  rowsOrMatrix: string[] | number[][],
  colsOrAlpha?: string[] | number,
  maybeAlpha = 0.05
): ChiSquareResult {
  let observed: number[][] = [];
  let rowLabels: string[] = [];
  let colLabels: string[] = [];
  let alpha = 0.05;

  if (Array.isArray(rowsOrMatrix) && rowsOrMatrix.length > 0 && Array.isArray(rowsOrMatrix[0])) {
    observed = rowsOrMatrix as number[][];
    alpha = typeof colsOrAlpha === 'number' ? colsOrAlpha : maybeAlpha;
    rowLabels = observed.map((_, i) => `Row ${i + 1}`);
    colLabels = (observed[0] || []).map((_, j) => `Col ${j + 1}`);
  } else {
    const rows = rowsOrMatrix as string[];
    const cols = (Array.isArray(colsOrAlpha) ? colsOrAlpha : []) as string[];
    alpha = typeof maybeAlpha === 'number' ? maybeAlpha : 0.05;

    const pairs: [string, string][] = [];
    const minLen = Math.min(rows.length, cols.length);
    for (let i = 0; i < minLen; i++) {
      if (!isMissingCell(rows[i]) && !isMissingCell(cols[i])) {
        pairs.push([String(rows[i]).trim(), String(cols[i]).trim()]);
      }
    }

    rowLabels = Array.from(new Set(pairs.map((p) => p[0]))).sort();
    colLabels = Array.from(new Set(pairs.map((p) => p[1]))).sort();

    observed = Array.from({ length: rowLabels.length }, () =>
      new Array(colLabels.length).fill(0)
    );

    for (const [rVal, cVal] of pairs) {
      const rIdx = rowLabels.indexOf(rVal);
      const cIdx = colLabels.indexOf(cVal);
      if (rIdx >= 0 && cIdx >= 0) {
        observed[rIdx][cIdx]++;
      }
    }
  }

  if (rowLabels.length < 2 || colLabels.length < 2) {
    throw new Error(`Chi-square test requires at least 2 categories per variable (found ${rowLabels.length} × ${colLabels.length}).`);
  }

  const rowTotals = observed.map((r) => r.reduce((a, b) => a + b, 0));
  const colTotals = colLabels.map((_, c) => observed.reduce((acc, row) => acc + row[c], 0));
  const grandTotal = rowTotals.reduce((a, b) => a + b, 0);

  if (grandTotal === 0) {
    throw new Error('Chi-square contingency table is empty (0 complete observations).');
  }

  const expected: number[][] = observed.map((r, i) =>
    r.map((_, j) => (grandTotal > 0 ? (rowTotals[i] * colTotals[j]) / grandTotal : 0))
  );

  let chiSq = 0;
  let cellsUnderFive = 0;
  const totalCells = rowLabels.length * colLabels.length;

  for (let i = 0; i < rowLabels.length; i++) {
    for (let j = 0; j < colLabels.length; j++) {
      const exp = expected[i][j];
      if (exp < 5) cellsUnderFive++;
      if (exp > 0) {
        const diff = Math.abs(observed[i][j] - exp);
        // Yates continuity correction for 2x2
        const correctedDiff = totalCells === 4 ? Math.max(0, diff - 0.5) : diff;
        chiSq += (correctedDiff * correctedDiff) / exp;
      }
    }
  }

  const df = Math.max(1, (rowLabels.length - 1) * (colLabels.length - 1));
  const pValue = roundP(1 - chiSquareCDF(chiSq, df));

  const minDim = Math.min(rowLabels.length - 1, colLabels.length - 1);
  const cramersV = grandTotal * minDim > 0 ? Math.sqrt(chiSq / (grandTotal * minDim)) : 0;
  const significant = pValue < alpha;

  // Odds ratio for 2x2 table with consistent Haldane-Anscombe (+0.5) correction when any cell is 0
  let oddsRatio: number | undefined;
  let oddsRatioCI: [number, number] | undefined;
  if (rowLabels.length === 2 && colLabels.length === 2) {
    const a = observed[0][0];
    const b = observed[0][1];
    const c = observed[1][0];
    const d = observed[1][1];
    const hasZero = a === 0 || b === 0 || c === 0 || d === 0;
    const adj = hasZero ? 0.5 : 0;
    const a1 = a + adj;
    const b1 = b + adj;
    const c1 = c + adj;
    const d1 = d + adj;
    const rawOR = (a1 * d1) / (b1 * c1);
    const seLnOR = Math.sqrt(1 / a1 + 1 / b1 + 1 / c1 + 1 / d1);
    const lnOR = Math.log(rawOR);
    oddsRatioCI = [
      roundStat(Math.exp(Math.max(-20, Math.min(20, lnOR - 1.96 * seLnOR)))),
      roundStat(Math.exp(Math.max(-20, Math.min(20, lnOR + 1.96 * seLnOR)))),
    ];
    oddsRatio = roundStat(rawOR);
  }

  const underFivePercent = Math.round((cellsUnderFive / totalCells) * 100);
  const assumptions: AssumptionCheck[] = [
    {
      name: 'Expected Cell Frequencies Check',
      passed: underFivePercent <= 20,
      details: `${cellsUnderFive} of ${totalCells} cells (${underFivePercent}%) have expected count < 5.`,
      warning: underFivePercent > 20 ? 'More than 20% of cells have expected frequency < 5. Chi-square approximation may be inaccurate; Fisher’s exact test recommended.' : undefined,
    },
  ];

  const effectClass = classifyEffectSize('cramers_v', cramersV);
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `A chi-square test of independence${totalCells === 4 ? " (with Yates' continuity correction)" : ''} demonstrated a ${
    significant ? 'statistically significant' : 'non-significant'
  } association, χ²(${df}, N = ${grandTotal}) = ${roundStat(chiSq)}, ${pFormat}, Cramér's V = ${roundStat(cramersV)}${
    oddsRatio !== undefined ? `, Odds Ratio = ${oddsRatio} (95% CI [${oddsRatioCI?.[0]}, ${oddsRatioCI?.[1]}])` : ''
  }. ${effectClass.clinicalNotes}`;

  return {
    chiSquare: roundStat(chiSq),
    pValue,
    degreesOfFreedom: df,
    cramersV: roundStat(cramersV),
    oddsRatio,
    oddsRatioCI,
    contingencyTable: {
      rowLabels,
      colLabels,
      observed,
      expected: expected.map((r) => r.map((val) => Math.round(val * 10) / 10)),
    },
    assumptions,
    significant,
    apaString,
  };
}

export interface FisherExactResult {
  pValue: number;
  oddsRatio: number;
  ci95Lower: number;
  ci95Upper: number;
  contingencyTable: [[number, number], [number, number]];
  significant: boolean;
  apaString: string;
}

export function runFisherExactTest(a: number, b: number, c: number, d: number, alpha = 0.05): FisherExactResult {
  const counts = [a, b, c, d].map((v) => Math.max(0, Math.round(Number.isFinite(v) ? v : 0)));
  const [aa, bb, cc, dd] = counts;
  const n = aa + bb + cc + dd;
  const row1 = aa + bb;
  const row2 = cc + dd;
  const col1 = aa + cc;
  const col2 = bb + dd;

  if (n === 0 || row1 === 0 || row2 === 0 || col1 === 0 || col2 === 0) {
    return {
      pValue: 1.0,
      oddsRatio: 1.0,
      ci95Lower: 0,
      ci95Upper: 1,
      contingencyTable: [[aa, bb], [cc, dd]],
      significant: false,
      apaString: `Fisher's exact test cannot reject independence due to empty marginal totals (N = ${n}, p = 1.000).`,
    };
  }

  function hyperProb(x: number): number {
    return Math.exp(
      logFactorial(row1) +
        logFactorial(row2) +
        logFactorial(col1) +
        logFactorial(col2) -
        (logFactorial(x) +
          logFactorial(row1 - x) +
          logFactorial(col1 - x) +
          logFactorial(row2 - col1 + x) +
          logFactorial(n))
    );
  }

  const pObs = hyperProb(aa);
  const minA = Math.max(0, col1 - row2);
  const maxA = Math.min(row1, col1);

  let pTwoTailed = 0;
  for (let x = minA; x <= maxA; x++) {
    const pX = hyperProb(x);
    if (pX <= pObs * (1 + 1e-9)) {
      pTwoTailed += pX;
    }
  }

  const pValue = roundP(Math.min(1.0, pTwoTailed));

  const hasZero = aa === 0 || bb === 0 || cc === 0 || dd === 0;
  const adj = hasZero ? 0.5 : 0;
  const oddsRatio = ((aa + adj) * (dd + adj)) / ((bb + adj) * (cc + adj));
  const se = Math.sqrt(1 / (aa + adj) + 1 / (bb + adj) + 1 / (cc + adj) + 1 / (dd + adj));
  const lnOR = Math.log(oddsRatio);
  const ci95Lower = Math.exp(Math.max(-20, Math.min(20, lnOR - 1.96 * se)));
  const ci95Upper = Math.exp(Math.max(-20, Math.min(20, lnOR + 1.96 * se)));

  const significant = pValue < alpha;
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;
  const apaString = `Fisher's exact test (two-tailed) indicated a ${
    significant ? 'statistically significant' : 'non-significant'
  } association (N = ${n}), ${pFormat}, Odds Ratio = ${roundStat(oddsRatio)}, 95% CI [${roundStat(ci95Lower)}, ${roundStat(ci95Upper)}].`;

  return {
    pValue,
    oddsRatio: roundStat(oddsRatio),
    ci95Lower: roundStat(ci95Lower),
    ci95Upper: roundStat(ci95Upper),
    contingencyTable: [[aa, bb], [cc, dd]],
    significant,
    apaString,
  };
}

// ==========================================
// 8. CORRELATION & REGRESSION
// ==========================================

export interface CorrelationResult {
  coefficient: number;
  rSquared: number;
  tStatistic: number;
  pValue: number;
  degreesOfFreedom: number;
  ci95Lower: number;
  ci95Upper: number;
  method: 'pearson' | 'spearman';
  assumptions: AssumptionCheck[];
  significant: boolean;
  clinicalSignificance: string;
  apaString: string;
}

export function runCorrelation(
  x: number[],
  y: number[],
  method: 'pearson' | 'spearman' = 'pearson',
  alpha = 0.05
): CorrelationResult {
  const cleanPairs: [number, number][] = [];
  const minLen = Math.min(x.length, y.length);

  for (let i = 0; i < minLen; i++) {
    if (typeof x[i] === 'number' && typeof y[i] === 'number' && Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      cleanPairs.push([x[i], y[i]]);
    }
  }

  const n = cleanPairs.length;
  if (n < 2) {
    throw new Error(`Correlation requires at least 2 complete numeric pairs (found N=${n}).`);
  }

  const xs = cleanPairs.map((p) => p[0]);
  const ys = cleanPairs.map((p) => p[1]);
  const sx = Math.sqrt(sampleVar(xs));
  const sy = Math.sqrt(sampleVar(ys));
  const df = Math.max(0, n - 2);

  if (sx === 0 || sy === 0) {
    const symbol = method === 'pearson' ? 'r' : 'r_s';
    return {
      coefficient: 0,
      rSquared: 0,
      tStatistic: 0,
      pValue: 1,
      degreesOfFreedom: df,
      ci95Lower: 0,
      ci95Upper: 0,
      method,
      assumptions: [
        {
          name: 'Zero Variance Check',
          passed: false,
          details: 'At least one variable has zero variance (all values identical). Correlation is mathematically undefined (reported as 0, p = 1).',
          warning: 'Constant variable detected.',
        },
      ],
      significant: false,
      clinicalSignificance: 'Undefined / no monotonic variation in at least one variable.',
      apaString: `A ${method} correlation could not detect covariance due to zero variance in at least one variable (${symbol}(${df}) = 0.00, p = 1.000).`,
    };
  }

  let r = 0;
  if (method === 'pearson') {
    r = ss.sampleCorrelation(xs, ys);
  } else {
    const rx = averageRanks(xs);
    const ry = averageRanks(ys);
    const rxStd = Math.sqrt(sampleVar(rx));
    const ryStd = Math.sqrt(sampleVar(ry));
    r = rxStd === 0 || ryStd === 0 ? 0 : ss.sampleCorrelation(rx, ry);
  }

  if (!Number.isFinite(r)) r = 0;
  r = Math.max(-1, Math.min(1, r));

  let t = 0;
  let pValue = 1;
  if (n === 2) {
    t = 0;
    pValue = 1;
  } else if (Math.abs(r) >= 1 - 1e-12) {
    t = r >= 0 ? 999 : -999;
    pValue = 0;
  } else {
    t = (r * Math.sqrt(df)) / Math.sqrt(1 - r * r);
    const cdf = studentTCDF(Math.abs(t), df);
    pValue = roundP(2 * (1 - cdf));
  }

  // Fisher Z transform for 95% CI (defined only when n > 3)
  let ciLower = -1;
  let ciUpper = 1;
  if (n > 3 && Math.abs(r) < 1 - 1e-12) {
    const rBounded = Math.max(-0.999999, Math.min(0.999999, r));
    const z = 0.5 * Math.log((1 + rBounded) / (1 - rBounded));
    const seZ = 1 / Math.sqrt(n - 3);
    const zLower = z - 1.96 * seZ;
    const zUpper = z + 1.96 * seZ;
    ciLower = (Math.exp(2 * zLower) - 1) / (Math.exp(2 * zLower) + 1);
    ciUpper = (Math.exp(2 * zUpper) - 1) / (Math.exp(2 * zUpper) + 1);
  } else if (Math.abs(r) >= 1 - 1e-12 && n > 3) {
    ciLower = r >= 0 ? 1 : -1;
    ciUpper = r >= 0 ? 1 : -1;
  }

  const significant = pValue < alpha;
  const effectClass = classifyEffectSize('pearson_r', r);
  const symbol = method === 'pearson' ? 'r' : 'r_s';
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;

  const assumptions: AssumptionCheck[] = [
    checkNormality(xs),
    checkNormality(ys),
  ];
  if (n <= 3) {
    assumptions.push({
      name: 'Confidence Interval Reliability',
      passed: false,
      details: `Sample size (N = ${n}) is too small for Fisher Z confidence interval estimation (requires N ≥ 4).`,
      warning: '95% CI spans full [-1, 1] range.',
    });
  }

  const apaString = `A ${method} correlation demonstrated a ${
    significant ? 'statistically significant' : 'non-significant'
  } association, ${symbol}(${df}) = ${roundStat(r)}, ${pFormat}, 95% CI [${roundStat(ciLower)}, ${roundStat(ciUpper)}]. ${effectClass.clinicalNotes}`;

  return {
    coefficient: roundStat(r),
    rSquared: roundStat(r * r),
    tStatistic: roundStat(t),
    pValue,
    degreesOfFreedom: df,
    ci95Lower: roundStat(ciLower),
    ci95Upper: roundStat(ciUpper),
    method,
    assumptions,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

export interface CorrelationMatrixResult {
  columns: string[];
  method: 'pearson' | 'spearman';
  matrix: number[][];
  pValues: number[][];
  adjustedPValues: number[][];
  sampleCounts: number[][];
  correctionMethod: string;
  skippedColumns: { name: string; reason: string }[];
  topPairs: {
    var1: string;
    var2: string;
    coefficient: number;
    pValue: number;
    adjustedPValue: number;
    n: number;
    significant: boolean;
  }[];
  pValue?: number;
  significant: boolean;
  clinicalSignificance: string;
  apaString: string;
}

export function runCorrelationMatrix(
  rows: Record<string, any>[],
  candidateColumns: string[],
  method: 'pearson' | 'spearman' = 'pearson',
  alpha = 0.05,
  correction: 'bonferroni' | 'holm' | 'fdr_bh' = 'fdr_bh'
): CorrelationMatrixResult {
  const activeCols: string[] = [];
  const skippedColumns: { name: string; reason: string }[] = [];

  for (const col of candidateColumns) {
    const nums = rows.map((r) => parseStrictNumber(r[col])).filter((v): v is number => v !== null);
    if (nums.length < 3) {
      skippedColumns.push({ name: col, reason: `Too few valid numbers (${nums.length})` });
      continue;
    }
    if (sampleVar(nums) === 0) {
      skippedColumns.push({ name: col, reason: 'Zero variance (constant column)' });
      continue;
    }
    activeCols.push(col);
  }

  if (activeCols.length < 2) {
    throw new Error('Correlation matrix requires at least 2 non-constant numeric columns.');
  }

  const m = activeCols.length;
  const matrix: number[][] = Array.from({ length: m }, () => new Array(m).fill(1));
  const pValues: number[][] = Array.from({ length: m }, () => new Array(m).fill(0));
  const adjustedPValues: number[][] = Array.from({ length: m }, () => new Array(m).fill(0));
  const sampleCounts: number[][] = Array.from({ length: m }, () => new Array(m).fill(0));

  for (let i = 0; i < m; i++) {
    const nonMissingI = rows.filter((r) => parseStrictNumber(r[activeCols[i]]) !== null).length;
    sampleCounts[i][i] = nonMissingI;
  }

  interface RawPair {
    i: number;
    j: number;
    coeff: number;
    pVal: number;
    n: number;
  }
  const pairs: RawPair[] = [];

  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const xi: number[] = [];
      const yj: number[] = [];
      for (const row of rows) {
        const vx = parseStrictNumber(row[activeCols[i]]);
        const vy = parseStrictNumber(row[activeCols[j]]);
        if (vx !== null && vy !== null) {
          xi.push(vx);
          yj.push(vy);
        }
      }
      if (xi.length < 2) {
        matrix[i][j] = matrix[j][i] = 0;
        pValues[i][j] = pValues[j][i] = 1;
        sampleCounts[i][j] = sampleCounts[j][i] = xi.length;
        pairs.push({ i, j, coeff: 0, pVal: 1, n: xi.length });
      } else {
        const res = runCorrelation(xi, yj, method, alpha);
        matrix[i][j] = matrix[j][i] = res.coefficient;
        pValues[i][j] = pValues[j][i] = res.pValue;
        sampleCounts[i][j] = sampleCounts[j][i] = xi.length;
        pairs.push({ i, j, coeff: res.coefficient, pVal: res.pValue, n: xi.length });
      }
    }
  }

  const adjList = adjustPValues(
    pairs.map((p) => p.pVal),
    correction
  ).map(roundP);

  const topPairs = pairs
    .map((p, idx) => {
      const adjP = adjList[idx];
      adjustedPValues[p.i][p.j] = adjustedPValues[p.j][p.i] = adjP;
      return {
        var1: activeCols[p.i],
        var2: activeCols[p.j],
        coefficient: p.coeff,
        pValue: p.pVal,
        adjustedPValue: adjP,
        n: p.n,
        significant: adjP < alpha,
      };
    })
    .sort((a, b) => Math.abs(b.coefficient) - Math.abs(a.coefficient));

  const sigCount = topPairs.filter((p) => p.significant).length;
  const strongest = topPairs[0];
  const sym = method === 'pearson' ? 'r' : 'r_s';
  const apaString = strongest
    ? `A ${m}×${m} ${method} correlation matrix evaluated ${topPairs.length} variable pairs (${correction.toUpperCase()}-adjusted). ${sigCount} pair(s) reached significance (α = ${alpha}). Strongest association: ${strongest.var1} vs ${strongest.var2} (${sym} = ${strongest.coefficient}, p_adj = ${strongest.adjustedPValue < 0.001 ? '< .001' : strongest.adjustedPValue.toFixed(3)}).`
    : `A ${m}×${m} ${method} correlation matrix was computed.`;

  return {
    columns: activeCols,
    method,
    matrix,
    pValues,
    adjustedPValues,
    sampleCounts,
    correctionMethod: correction === 'fdr_bh' ? 'FDR (BH)' : correction.toUpperCase(),
    skippedColumns,
    topPairs: topPairs.slice(0, 30),
    pValue: strongest?.adjustedPValue,
    significant: sigCount > 0,
    clinicalSignificance:
      sigCount > 0
        ? `${sigCount} of ${topPairs.length} pair(s) retained statistical significance after ${correction.toUpperCase()} multiple-testing correction.`
        : `No variable pairs survived ${correction.toUpperCase()} multiple-testing correction.`,
    apaString,
  };
}

export interface LinearRegressionResult {
  slope: number;
  intercept: number;
  rSquared: number;
  adjustedRSquared: number;
  stdError: number;
  rmse?: number;
  mae?: number;
  slopeSE?: number;
  slopeT?: number;
  slopeP?: number;
  slopeCI95?: [number, number];
  fStatistic: number;
  pValue: number;
  degreesOfFreedom?: [number, number];
  equation: string;
  residuals: { x: number; y: number; predicted: number; residual: number }[];
  assumptions: AssumptionCheck[];
  significant: boolean;
  clinicalSignificance?: string;
  apaString: string;
}

export function runLinearRegression(x: number[], y: number[], alpha = 0.05): LinearRegressionResult {
  const points: [number, number][] = [];
  const minLen = Math.min(x.length, y.length);
  for (let i = 0; i < minLen; i++) {
    if (typeof x[i] === 'number' && typeof y[i] === 'number' && Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      points.push([x[i], y[i]]);
    }
  }

  const n = points.length;
  if (n < 3) {
    throw new Error(`Simple linear regression requires at least 3 complete numeric observations (found N=${n}).`);
  }

  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const xMean = sampleMean(xs);
  const yMean = sampleMean(ys);

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - xMean;
    const dy = ys[i] - yMean;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }

  if (sxx === 0) {
    throw new Error('Predictor variable has zero variance; simple linear regression cannot estimate a slope.');
  }

  const slope = sxy / sxx;
  const intercept = yMean - slope * xMean;
  const df = n - 2;

  let ssRes = 0;
  let sumAbsRes = 0;
  const rawRes: number[] = [];
  const residuals = points.map(([px, py]) => {
    const predicted = slope * px + intercept;
    const residual = py - predicted;
    ssRes += residual * residual;
    sumAbsRes += Math.abs(residual);
    rawRes.push(residual);
    return {
      x: px,
      y: py,
      predicted: roundStat(predicted),
      residual: roundStat(residual),
    };
  });

  const rmse = Math.sqrt(ssRes / n);
  const mae = sumAbsRes / n;
  const se = Math.sqrt(ssRes / df);
  const slopeSE = se / Math.sqrt(sxx);
  const slopeT = slopeSE === 0 ? (slope === 0 ? 0 : 999) : slope / slopeSE;
  const slopeP = slopeSE === 0 && slope !== 0 ? 0 : roundP(2 * (1 - studentTCDF(Math.abs(slopeT), df)));
  const tCrit = tCritical(0.05, df);
  const slopeCI95: [number, number] = [
    roundStat(slope - tCrit * slopeSE),
    roundStat(slope + tCrit * slopeSE),
  ];

  const r2 = syy === 0 ? 0 : Math.max(0, Math.min(1, 1 - ssRes / syy));
  const adjR2 = df > 0 ? 1 - ((1 - r2) * (n - 1)) / df : r2;

  const f = syy === 0 ? 0 : 1 - r2 <= 1e-12 ? 999999 : (r2 * df) / (1 - r2);
  const pValue = syy === 0 ? 1 : 1 - r2 <= 1e-12 ? 0 : roundP(1 - fDistCDF(f, 1, df));
  const significant = pValue < alpha;

  const sign = intercept >= 0 ? '+' : '-';
  const equation = `y = ${roundStat(slope)}x ${sign} ${roundStat(Math.abs(intercept))}`;
  const pFormat = pValue < 0.001 ? 'p < .001' : `p = ${pValue.toFixed(3)}`;

  const assumptions: AssumptionCheck[] = [checkNormality(rawRes)];
  const effectClass = classifyEffectSize('pearson_r', Math.sqrt(r2) * (slope >= 0 ? 1 : -1));

  const apaString = `A simple linear regression predicted outcome from predictor (F(1, ${df}) = ${roundStat(f)}, ${pFormat}), R² = ${roundStat(r2)}, Adjusted R² = ${roundStat(adjR2)}, RMSE = ${roundStat(rmse)}, residual SE = ${roundStat(se)}, slope β₁ = ${roundStat(slope)} (95% CI [${slopeCI95[0]}, ${slopeCI95[1]}]).`;

  return {
    slope: roundStat(slope),
    intercept: roundStat(intercept),
    rSquared: roundStat(r2),
    adjustedRSquared: roundStat(adjR2),
    stdError: roundStat(se),
    rmse: roundStat(rmse),
    mae: roundStat(mae),
    slopeSE: roundStat(slopeSE),
    slopeT: roundStat(slopeT),
    slopeP,
    slopeCI95,
    fStatistic: roundStat(f),
    pValue,
    degreesOfFreedom: [1, df],
    equation,
    residuals,
    assumptions,
    significant,
    clinicalSignificance: effectClass.clinicalNotes,
    apaString,
  };
}

export interface MultipleLinearRegressionResult {
  coefficients: {
    feature: string;
    coefficient: number;
    stdError: number;
    tStatistic: number;
    pValue: number;
    ci95Lower: number;
    ci95Upper: number;
  }[];
  intercept: number;
  rSquared: number;
  adjustedRSquared: number;
  stdError?: number;
  rmse?: number;
  fStatistic: number;
  pValue: number;
  degreesOfFreedom: [number, number]; // [dfModel, dfRes]
  residuals?: { actual: number; predicted: number; residual: number }[];
  significant: boolean;
  apaString: string;
}

export function runMultipleLinearRegression(
  X: number[][],
  y: number[],
  featureNames: string[],
  alpha = 0.05
): MultipleLinearRegressionResult {
  const p = featureNames.length;
  if (p === 0) {
    throw new Error('Multiple linear regression requires at least 1 predictor column.');
  }

  const cleanX: number[][] = [];
  const cleanY: number[] = [];
  const rowLimit = Math.min(X.length, y.length);
  for (let i = 0; i < rowLimit; i++) {
    const row = X[i];
    if (
      Array.isArray(row) &&
      row.length === p &&
      row.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
      typeof y[i] === 'number' &&
      Number.isFinite(y[i])
    ) {
      cleanX.push(row);
      cleanY.push(y[i]);
    }
  }

  const n = cleanX.length;
  if (n <= p + 1) {
    throw new Error(`Insufficient complete observations (N = ${n}) for ${p} predictors. Must have N > p + 1.`);
  }

  for (let j = 0; j < p; j++) {
    const colVals = cleanX.map((r) => r[j]);
    if (sampleVar(colVals) === 0) {
      throw new Error(`Predictor "${featureNames[j]}" has zero variance (constant column) and causes matrix singularity.`);
    }
  }

  const designData = cleanX.map((row) => [1, ...row]);
  const Xmat = new Matrix(designData);
  const Ymat = Matrix.columnVector(cleanY);

  const Xt = Xmat.transpose();
  const XtX = Xt.mmul(Xmat);
  let XtX_inv: Matrix;
  try {
    XtX_inv = inverse(XtX);
  } catch {
    throw new Error('Predictors are perfectly collinear (singular design matrix). Remove redundant predictors and try again.');
  }
  const beta = XtX_inv.mmul(Xt).mmul(Ymat);

  const yPred = Xmat.mmul(beta);
  const e = Ymat.clone().sub(yPred);

  const ssRes = e.transpose().mmul(e).get(0, 0);
  const yMean = sampleMean(cleanY);
  let ssTot = 0;
  for (let i = 0; i < n; i++) ssTot += Math.pow(cleanY[i] - yMean, 2);

  const dfRes = n - p - 1;
  const dfModel = p;
  const s2 = dfRes > 0 ? ssRes / dfRes : 0;
  const se = Math.sqrt(Math.max(0, s2));
  const rmse = Math.sqrt(Math.max(0, ssRes / n));
  const covBeta = XtX_inv.clone().mul(s2);

  const r2 = ssTot > 0 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 0;
  const adjR2 = dfRes > 0 ? 1 - ((1 - r2) * (n - 1)) / dfRes : r2;

  const msModel = dfModel > 0 ? Math.max(0, ssTot - ssRes) / dfModel : 0;
  const f = s2 === 0 ? (msModel > 0 ? 999999 : 0) : msModel / s2;
  const pValModel = s2 === 0 ? (msModel > 0 ? 0 : 1) : roundP(1 - fDistCDF(f, dfModel, dfRes));

  const tCrit = tCritical(0.05, dfRes);
  const coefficients: MultipleLinearRegressionResult['coefficients'] = [];
  const intercept = beta.get(0, 0);

  for (let j = 1; j <= p; j++) {
    const b = beta.get(j, 0);
    const colSe = Math.sqrt(Math.max(0, covBeta.get(j, j)));
    const t = colSe === 0 ? (b === 0 ? 0 : 999) : b / colSe;
    const pVal = colSe === 0 && b !== 0 ? 0 : roundP(2 * (1 - studentTCDF(Math.abs(t), dfRes)));
    coefficients.push({
      feature: featureNames[j - 1],
      coefficient: roundStat(b),
      stdError: roundStat(colSe),
      tStatistic: roundStat(t),
      pValue: pVal,
      ci95Lower: roundStat(b - tCrit * colSe),
      ci95Upper: roundStat(b + tCrit * colSe),
    });
  }

  const stepSample = Math.max(1, Math.floor(n / 400));
  const residuals: { actual: number; predicted: number; residual: number }[] = [];
  for (let i = 0; i < n; i += stepSample) {
    const act = cleanY[i];
    const pred = yPred.get(i, 0);
    residuals.push({
      actual: roundStat(act),
      predicted: roundStat(pred),
      residual: roundStat(act - pred),
    });
  }

  const pFormat = pValModel < 0.001 ? 'p < .001' : `p = ${pValModel.toFixed(3)}`;
  const apaString = `A multiple linear regression analysis was conducted with ${p} predictors (N = ${n}). The overall model was ${
    pValModel < alpha ? 'statistically significant' : 'non-significant'
  }, F(${dfModel}, ${dfRes}) = ${roundStat(f)}, ${pFormat}, R² = ${roundStat(r2)}, Adjusted R² = ${roundStat(adjR2)}, RMSE = ${roundStat(rmse)}.`;

  return {
    coefficients,
    intercept: roundStat(intercept),
    rSquared: roundStat(r2),
    adjustedRSquared: roundStat(adjR2),
    stdError: roundStat(se),
    rmse: roundStat(rmse),
    fStatistic: roundStat(f),
    pValue: pValModel,
    degreesOfFreedom: [dfModel, dfRes],
    residuals,
    significant: pValModel < alpha,
    apaString,
  };
}

export interface LogisticRegressionStatsResult {
  coefficients: {
    feature: string;
    coefficient: number;
    stdError: number;
    zScore: number;
    pValue: number;
    oddsRatio: number;
    ci95Lower: number;
    ci95Upper: number;
  }[];
  intercept: number;
  logLikelihood: number;
  nullLogLikelihood: number;
  mcfaddenPseudoR2: number;
  aic: number;
  chiSquare: number;
  degreesOfFreedom: number;
  pValue: number;
  significant: boolean;
  apaString: string;
}

export function runLogisticRegressionStats(
  X: number[][],
  y: number[], // binary 0/1
  featureNames: string[],
  alpha = 0.05
): LogisticRegressionStatsResult {
  const p = featureNames.length;
  if (p === 0) {
    throw new Error('Logistic regression requires at least 1 numeric predictor.');
  }

  const cleanX: number[][] = [];
  const cleanY: number[] = [];
  const rowLimit = Math.min(X.length, y.length);
  for (let i = 0; i < rowLimit; i++) {
    const row = X[i];
    if (
      Array.isArray(row) &&
      row.length === p &&
      row.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
      (y[i] === 0 || y[i] === 1)
    ) {
      cleanX.push(row);
      cleanY.push(y[i]);
    }
  }

  const n = cleanX.length;
  if (n <= p + 1) {
    throw new Error(`Insufficient complete binary observations (N = ${n}) for ${p} predictor(s).`);
  }

  const posCount = cleanY.filter((v) => v === 1).length;
  if (posCount === 0 || posCount === n) {
    throw new Error('Logistic regression requires both binary classes (0 and 1) to be present in the outcome column.');
  }

  for (let j = 0; j < p; j++) {
    const colVals = cleanX.map((r) => r[j]);
    if (sampleVar(colVals) === 0) {
      throw new Error(`Predictor "${featureNames[j]}" has zero variance (constant column).`);
    }
  }

  const designData = cleanX.map((row) => [1, ...row]);
  const Xmat = new Matrix(designData);
  const yMat = Matrix.columnVector(cleanY);

  const computeLogLik = (bMat: Matrix): number => {
    const eta = Xmat.mmul(bMat);
    let ll = 0;
    for (let i = 0; i < n; i++) {
      const prob = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, eta.get(i, 0)))));
      const pClamped = Math.max(1e-12, Math.min(1 - 1e-12, prob));
      ll += cleanY[i] * Math.log(pClamped) + (1 - cleanY[i]) * Math.log(1 - pClamped);
    }
    return ll;
  };

  let beta = Matrix.zeros(p + 1, 1);
  let currentLL = computeLogLik(beta);

  // IRLS with ridge stabilization fallback and step-halving line search to prevent divergence
  const maxIter = 30;
  for (let iter = 0; iter < maxIter; iter++) {
    const eta = Xmat.mmul(beta);
    const pi = new Matrix(n, 1);
    const wDiag: number[] = [];
    for (let i = 0; i < n; i++) {
      const val = eta.get(i, 0);
      const p_i = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, val))));
      pi.set(i, 0, p_i);
      wDiag.push(Math.max(1e-6, p_i * (1 - p_i)));
    }
    const W = Matrix.diag(wDiag);
    const diff = yMat.clone().sub(pi);
    const score = Xmat.transpose().mmul(diff);
    const info = Xmat.transpose().mmul(W).mmul(Xmat);

    let infoInv: Matrix;
    try {
      infoInv = inverse(info);
    } catch {
      try {
        infoInv = inverse(info.clone().add(Matrix.eye(p + 1, p + 1).mul(1e-4)));
      } catch {
        break;
      }
    }

    const delta = infoInv.mmul(score);
    let step = 1.0;
    let accepted = false;
    while (step >= 0.0625) {
      const candidate = beta.clone().add(delta.clone().mul(step));
      const candLL = computeLogLik(candidate);
      if (candLL >= currentLL - 1e-9) {
        beta = candidate;
        currentLL = candLL;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;

    let maxDelta = 0;
    for (let i = 0; i <= p; i++) {
      maxDelta = Math.max(maxDelta, Math.abs(delta.get(i, 0) * step));
    }
    if (maxDelta < 1e-6) break;
  }

  const eta = Xmat.mmul(beta);
  const wDiag: number[] = [];
  let logLik = 0;
  for (let i = 0; i < n; i++) {
    const prob = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, eta.get(i, 0)))));
    const p_i = Math.max(1e-12, Math.min(1 - 1e-12, prob));
    wDiag.push(Math.max(1e-6, p_i * (1 - p_i)));
    logLik += cleanY[i] * Math.log(p_i) + (1 - cleanY[i]) * Math.log(1 - p_i);
  }

  const pNull = Math.max(1e-12, Math.min(1 - 1e-12, posCount / n));
  let nullLogLik = 0;
  for (let i = 0; i < n; i++) {
    nullLogLik += cleanY[i] * Math.log(pNull) + (1 - cleanY[i]) * Math.log(1 - pNull);
  }

  const mcfaddenR2 = nullLogLik !== 0 ? Math.max(0, Math.min(1, 1 - logLik / nullLogLik)) : 0;
  const aic = 2 * (p + 1) - 2 * logLik;

  const W = Matrix.diag(wDiag);
  let covBeta: Matrix;
  const rawInfo = Xmat.transpose().mmul(W).mmul(Xmat);
  try {
    covBeta = inverse(rawInfo);
  } catch {
    try {
      covBeta = inverse(rawInfo.clone().add(Matrix.eye(p + 1, p + 1).mul(1e-4)));
    } catch {
      covBeta = Matrix.eye(p + 1, p + 1);
    }
  }

  const coefficients: LogisticRegressionStatsResult['coefficients'] = [];
  const intercept = beta.get(0, 0);

  for (let j = 1; j <= p; j++) {
    const b = beta.get(j, 0);
    const se = Math.sqrt(Math.max(1e-12, covBeta.get(j, j)));
    const z = se > 0 ? b / se : 0;
    const pVal = roundP(2 * (1 - normalCDF(Math.abs(z))));
    const or = Math.exp(Math.max(-15, Math.min(15, b)));
    const ciLower = Math.exp(Math.max(-20, Math.min(20, b - 1.96 * se)));
    const ciUpper = Math.exp(Math.max(-20, Math.min(20, b + 1.96 * se)));

    coefficients.push({
      feature: featureNames[j - 1],
      coefficient: roundStat(b),
      stdError: roundStat(se),
      zScore: roundStat(z),
      pValue: pVal,
      oddsRatio: roundStat(or),
      ci95Lower: roundStat(ciLower),
      ci95Upper: roundStat(ciUpper),
    });
  }

  const lrChiSq = Math.max(0, 2 * (logLik - nullLogLik));
  const lrP = roundP(1 - chiSquareCDF(lrChiSq, p));
  const significant = lrP < alpha;

  const pFormat = lrP < 0.001 ? 'p < .001' : `p = ${lrP.toFixed(3)}`;
  const apaString = `A binary logistic regression model with ${p} predictor(s) was evaluated (N = ${n}). The omnibus likelihood ratio test was ${
    significant ? 'statistically significant' : 'non-significant'
  }, χ²(${p}) = ${roundStat(lrChiSq)}, ${pFormat}, McFadden's pseudo-R² = ${roundStat(mcfaddenR2)}, AIC = ${roundStat(aic)}.`;

  return {
    coefficients,
    intercept: roundStat(intercept),
    logLikelihood: roundStat(logLik),
    nullLogLikelihood: roundStat(nullLogLik),
    mcfaddenPseudoR2: roundStat(mcfaddenR2),
    aic: roundStat(aic),
    chiSquare: roundStat(lrChiSq),
    degreesOfFreedom: p,
    pValue: lrP,
    significant,
    apaString,
  };
}

// ==========================================
// 9. STATISTICAL TEST RECOMMENDATION ENGINE
// ==========================================

export interface AnalysisRecommendation {
  testType: string;
  testName: string;
  reason: string;
  assumptions: string[];
  recommendedChart: string;
}

export function recommendStatisticalAnalysis(
  var1Type: 'numerical' | 'categorical' | 'binary' | 'date' | 'text',
  var2Type?: 'numerical' | 'categorical' | 'binary' | 'date' | 'text',
  numCategoriesVar1 = 0,
  numCategoriesVar2 = 0
): AnalysisRecommendation {
  if (!var2Type) {
    if (var1Type === 'numerical') {
      return {
        testType: 'distribution',
        testName: 'Descriptive Statistics, Histogram & Normality Check',
        reason: 'Recommended for single continuous variable to evaluate central tendency, dispersion, skewness, kurtosis, outliers, and distribution normality.',
        assumptions: ['Continuous or interval scale', 'Independent observations'],
        recommendedChart: 'histogram_kde',
      };
    } else {
      return {
        testType: 'descriptive',
        testName: 'Categorical Frequency Distribution',
        reason: 'Recommended for evaluating discrete category frequencies and proportions.',
        assumptions: ['Discrete mutually exclusive categories'],
        recommendedChart: 'bar',
      };
    }
  }

  // Two numerical variables
  if (var1Type === 'numerical' && var2Type === 'numerical') {
    return {
      testType: 'pearson_corr',
      testName: 'Pearson Correlation & Linear Regression',
      reason: 'Both variables are continuous numerical. Use Pearson correlation to evaluate linear relationship strength and OLS regression for predictive modeling.',
      assumptions: ['Linearity between variables', 'Bivariate normality', 'Absence of severe outliers'],
      recommendedChart: 'scatter_regression',
    };
  }

  // One categorical/binary + One numerical
  if (
    (var1Type === 'binary' && var2Type === 'numerical') ||
    (var1Type === 'numerical' && var2Type === 'binary') ||
    (var1Type === 'categorical' && numCategoriesVar1 === 2 && var2Type === 'numerical') ||
    (var2Type === 'categorical' && numCategoriesVar2 === 2 && var1Type === 'numerical')
  ) {
    return {
      testType: 'welch_ttest',
      testName: 'Welch’s Independent Two-Sample t-test',
      reason: 'Comparing a continuous numerical metric across two independent cohorts (e.g., Control vs Treated). Welch’s formulation protects against unequal variances.',
      assumptions: ['Normally distributed dependent variable in each group', 'Independent observations between cohorts'],
      recommendedChart: 'box_jitter',
    };
  }

  // One categorical with >2 groups + One numerical
  if (
    (var1Type === 'categorical' && var2Type === 'numerical') ||
    (var2Type === 'categorical' && var1Type === 'numerical')
  ) {
    return {
      testType: 'anova_oneway',
      testName: 'One-Way Analysis of Variance (ANOVA)',
      reason: 'Comparing a continuous outcome metric across 3 or more experimental cohorts, with Tukey HSD or Bonferroni post-hoc corrections.',
      assumptions: ['Normally distributed residuals', 'Homogeneity of variances (Levene test)', 'Independent observations'],
      recommendedChart: 'violin',
    };
  }

  // Two categorical / binary variables
  if (
    (var1Type === 'categorical' || var1Type === 'binary') &&
    (var2Type === 'categorical' || var2Type === 'binary')
  ) {
    return {
      testType: 'chi_square',
      testName: 'Chi-Square Test of Independence',
      reason: 'Both variables are categorical/binary. Evaluates whether there is a statistically significant association between the two factors.',
      assumptions: ['Expected cell frequencies ≥ 5 in at least 80% of cells', 'Independent observations'],
      recommendedChart: 'heatmap',
    };
  }

  return {
    testType: 'descriptive',
    testName: 'Descriptive Comparison',
    reason: 'Standard descriptive summary across available variables.',
    assumptions: [],
    recommendedChart: 'scatter_regression',
  };
}
