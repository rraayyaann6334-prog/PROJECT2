import { Matrix, inverse } from 'ml-matrix';

export type MLTaskType = 'classification' | 'regression' | 'clustering';
export type MLAlgorithm =
  | 'logistic_regression'
  | 'decision_tree'
  | 'random_forest'
  | 'linear_regression'
  | 'ridge_regression'
  | 'naive_bayes'
  | 'knn'
  | 'svm'
  | 'kmeans';

export interface MLModelArtifact {
  algorithm: MLAlgorithm;
  taskType: MLTaskType;
  features: string[];
  targetColumn?: string;
  classes?: (string | number)[];
  weights?: number[];
  bias?: number;
  multiclassModels?: { weights: number[]; bias: number }[];
  treeRoot?: any;
  forestTrees?: any[];
  centroids?: number[][];
  classPriors?: Record<string, number>;
  classMeans?: Record<string, number[]>;
  classVars?: Record<string, number[]>;
  knnTrainX?: number[][];
  knnTrainY?: number[];
  knnK?: number;
  categoricalMappings?: Record<string, Record<string, number>>;
  numericMedians?: number[];
  scaler?: {
    means: number[];
    stds: number[];
  };
  randomSeed?: number;
}

export interface MLMetrics {
  // Classification
  accuracy?: number;
  precision?: number;
  recall?: number;
  specificity?: number;
  f1Score?: number;
  balancedAccuracy?: number;
  rocAuc?: number;
  logLoss?: number;
  confusionMatrix?: {
    labels: string[];
    matrix: number[][]; // [actual][predicted]
    tp?: number;
    tn?: number;
    fp?: number;
    fn?: number;
    total?: number;
  };
  rocCurve?: { fpr: number; tpr: number; threshold: number }[];
  testPredictions?: { actual: string; predicted: string; probability?: number }[];

  // Regression
  r2?: number;
  mse?: number;
  rmse?: number;
  mae?: number;

  // Clustering
  inertia?: number;
  silhouetteScore?: number;
  clusterCounts?: Record<string, number>;
}

export interface FeatureImportance {
  feature: string;
  importance: number; // 0 - 1
}

export interface MLTrainResult {
  modelId?: string;
  algorithm: MLAlgorithm;
  taskType: MLTaskType;
  features: string[];
  targetColumn?: string;
  metrics: MLMetrics;
  featureImportance: FeatureImportance[];
  trainSize: number;
  testSize: number;
  artifact: MLModelArtifact;
  crossValidation?: {
    kFolds: number;
    meanMetric: number;
    stdMetric: number;
    metricName: string;
    foldScores: number[];
  };
}

export interface ModelComparisonLeaderboardItem {
  algorithm: MLAlgorithm;
  name: string;
  taskType: MLTaskType;
  primaryMetric: string;
  primaryScore: number;
  metrics: MLMetrics;
  trainTimeMs: number;
}

// --------------------------------------------------------------------------
// 1. LEAKAGE-FREE STANDARD SCALER
// --------------------------------------------------------------------------
export class StandardScaler {
  means: number[] = [];
  stds: number[] = [];

  fit(X: number[][]) {
    if (X.length === 0) return;
    const numFeatures = X[0].length;
    this.means = new Array(numFeatures).fill(0);
    this.stds = new Array(numFeatures).fill(0);

    for (let j = 0; j < numFeatures; j++) {
      let sum = 0;
      for (let i = 0; i < X.length; i++) sum += X[i][j];
      this.means[j] = sum / X.length;

      let sumSq = 0;
      for (let i = 0; i < X.length; i++) {
        sumSq += Math.pow(X[i][j] - this.means[j], 2);
      }
      const variance = sumSq / Math.max(1, X.length - 1);
      this.stds[j] = Math.sqrt(variance) || 1e-6;
    }
  }

  transform(X: number[][]): number[][] {
    return X.map((row) =>
      row.map((val, j) => {
        const mean = this.means[j] ?? 0;
        const std = this.stds[j] || 1;
        return (val - mean) / std;
      })
    );
  }

  fitTransform(X: number[][]): number[][] {
    this.fit(X);
    return this.transform(X);
  }
}

// --------------------------------------------------------------------------
// 2. REPRODUCIBLE PSEUDO-RANDOM & TRAIN/TEST SPLITS
// --------------------------------------------------------------------------
export function trainTestSplit<T>(
  data: T[],
  testRatio = 0.25,
  seed = 42
): { train: T[]; test: T[] } {
  let currentSeed = seed;
  const pseudoRandom = () => {
    currentSeed = (1103515245 * currentSeed + 12345) % 0x80000000;
    return currentSeed / (0x80000000 - 1);
  };

  const shuffled = [...data];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(pseudoRandom() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }

  const splitIdx = Math.floor(shuffled.length * (1 - testRatio));
  return {
    train: shuffled.slice(0, splitIdx),
    test: shuffled.slice(splitIdx),
  };
}

export function stratifiedTrainTestSplit<T>(
  data: T[],
  classGetter: (item: T) => string | number,
  testRatio = 0.25,
  seed = 42
): { train: T[]; test: T[] } {
  const buckets: Record<string, T[]> = {};
  for (const item of data) {
    const key = String(classGetter(item));
    if (!buckets[key]) buckets[key] = [];
    buckets[key].push(item);
  }

  let currentSeed = seed;
  const pseudoRandom = () => {
    currentSeed = (1103515245 * currentSeed + 12345) % 0x80000000;
    return currentSeed / (0x80000000 - 1);
  };

  const train: T[] = [];
  const test: T[] = [];

  for (const key of Object.keys(buckets)) {
    const items = [...buckets[key]];
    for (let i = items.length - 1; i > 0; i--) {
      const j = Math.floor(pseudoRandom() * (i + 1));
      [items[i], items[j]] = [items[j], items[i]];
    }
    const splitIdx = Math.max(1, Math.floor(items.length * (1 - testRatio)));
    train.push(...items.slice(0, splitIdx));
    test.push(...items.slice(splitIdx));
  }

  return { train, test };
}

// --------------------------------------------------------------------------
// 3. DECISION TREE (CART)
// --------------------------------------------------------------------------
interface TreeNode {
  isLeaf: boolean;
  prediction?: any;
  classProbs?: Record<string, number>;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  impurity?: number;
  samples?: number;
  gain?: number;
}

function sampleFeatureIndices(numFeatures: number, maxFeatures: number | undefined, seed: number): number[] {
  const all = Array.from({ length: numFeatures }, (_, i) => i);
  if (!maxFeatures || maxFeatures >= numFeatures || maxFeatures < 1) {
    return all;
  }
  let s = (Math.abs(seed) || 1) % 0x7fffffff;
  for (let i = 0; i < maxFeatures; i++) {
    s = (1103515245 * s + 12345) % 0x80000000;
    const j = i + (s % (numFeatures - i));
    const tmp = all[i];
    all[i] = all[j];
    all[j] = tmp;
  }
  return all.slice(0, maxFeatures);
}

function buildDecisionTree(
  X: number[][],
  y: any[],
  depth = 0,
  maxDepth = 5,
  minSamplesSplit = 4,
  isClassification = true,
  maxFeatures?: number,
  seed = 42
): TreeNode {
  const n = X.length;
  if (n === 0) return { isLeaf: true, prediction: null };

  const numFeatures = X[0]?.length || 0;
  let leafPred: any;
  let classCount = 0;
  let yInt: Int32Array | null = null;
  let totalCounts: Int32Array | null = null;
  let yNum: Float64Array | null = null;
  let meanY = 0;
  let totalDeltaSq = 0;
  let baseImpurity = 0;

  if (isClassification) {
    const classKeys: string[] = [];
    const classMap = new Map<string, number>();
    yInt = new Int32Array(n);
    const rawCounts: number[] = [];
    for (let i = 0; i < n; i++) {
      const k = String(y[i]);
      let cid = classMap.get(k);
      if (cid === undefined) {
        cid = classKeys.length;
        classMap.set(k, cid);
        classKeys.push(k);
        rawCounts.push(0);
      }
      yInt[i] = cid;
      rawCounts[cid]++;
    }
    classCount = classKeys.length;
    totalCounts = Int32Array.from(rawCounts);
    let bestCls = 0;
    let totalSq = 0;
    for (let c = 0; c < classCount; c++) {
      if (rawCounts[c] > rawCounts[bestCls]) bestCls = c;
      totalSq += rawCounts[c] * rawCounts[c];
    }
    leafPred = classKeys[bestCls];
    baseImpurity = 1 - totalSq / (n * n);
    const leafProbs: Record<string, number> = {};
    for (let c = 0; c < classCount; c++) {
      leafProbs[classKeys[c]] = (rawCounts[c] + 0.25) / (n + 0.25 * classCount);
    }
    if (depth >= maxDepth || n < minSamplesSplit || classCount <= 1 || numFeatures === 0) {
      return { isLeaf: true, prediction: leafPred, classProbs: leafProbs, samples: n };
    }
  } else {
    yNum = new Float64Array(n);
    let sumY = 0;
    for (let i = 0; i < n; i++) {
      const v = Number(y[i]);
      yNum[i] = v;
      sumY += v;
    }
    meanY = sumY / n;
    leafPred = meanY;
    for (let i = 0; i < n; i++) {
      const d = yNum[i] - meanY;
      totalDeltaSq += d * d;
    }
    baseImpurity = totalDeltaSq / n;
    if (depth >= maxDepth || n < minSamplesSplit || baseImpurity <= 1e-12 || numFeatures === 0) {
      return { isLeaf: true, prediction: leafPred, samples: n };
    }
  }

  let bestGain = -Infinity;
  let bestFeat = -1;
  let bestThresh = 0;

  const candidateFeatures = sampleFeatureIndices(
    numFeatures,
    maxFeatures,
    seed + depth * 97 + n * 31
  );
  const order = new Int32Array(n);
  const leftCounts = isClassification ? new Int32Array(classCount) : null;

  for (let fi = 0; fi < candidateFeatures.length; fi++) {
    const f = candidateFeatures[fi];
    for (let i = 0; i < n; i++) order[i] = i;
    order.sort((a, b) => X[a][f] - X[b][f]);

    if (!(X[order[0]][f] < X[order[n - 1]][f])) continue;

    if (isClassification && yInt && totalCounts && leftCounts) {
      leftCounts.fill(0);
      for (let pos = 0; pos < n - 1; pos++) {
        const idx = order[pos];
        leftCounts[yInt[idx]]++;
        const curVal = X[idx][f];
        const nextVal = X[order[pos + 1]][f];
        if (curVal >= nextVal) continue;

        const leftN = pos + 1;
        const rightN = n - leftN;
        let leftSq = 0;
        let rightSq = 0;
        for (let c = 0; c < classCount; c++) {
          const lc = leftCounts[c];
          const rc = totalCounts[c] - lc;
          leftSq += lc * lc;
          rightSq += rc * rc;
        }
        const leftGini = 1 - leftSq / (leftN * leftN);
        const rightGini = 1 - rightSq / (rightN * rightN);
        const splitImpurity = (leftN * leftGini + rightN * rightGini) / n;
        const gain = baseImpurity - splitImpurity;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = (curVal + nextVal) * 0.5;
        }
      }
    } else if (yNum) {
      let leftSum = 0;
      let leftSumSq = 0;
      for (let pos = 0; pos < n - 1; pos++) {
        const idx = order[pos];
        const dy = yNum[idx] - meanY;
        leftSum += dy;
        leftSumSq += dy * dy;
        const curVal = X[idx][f];
        const nextVal = X[order[pos + 1]][f];
        if (curVal >= nextVal) continue;

        const leftN = pos + 1;
        const rightN = n - leftN;
        const rightSum = -leftSum;
        const rightSumSq = Math.max(0, totalDeltaSq - leftSumSq);
        const leftVar = Math.max(0, leftSumSq / leftN - (leftSum / leftN) * (leftSum / leftN));
        const rightVar = Math.max(0, rightSumSq / rightN - (rightSum / rightN) * (rightSum / rightN));
        const splitImpurity = (leftN * leftVar + rightN * rightVar) / n;
        const gain = baseImpurity - splitImpurity;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = (curVal + nextVal) * 0.5;
        }
      }
    }
  }

  if (bestGain <= 1e-12 || bestFeat < 0) {
    let fallbackProbs: Record<string, number> | undefined;
    if (isClassification && totalCounts) {
      fallbackProbs = {};
      const uniq = Array.from(new Set(y.map(String)));
      uniq.forEach((k) => {
        const cnt = y.filter((v) => String(v) === k).length;
        fallbackProbs![k] = (cnt + 0.25) / (n + 0.25 * uniq.length);
      });
    }
    return { isLeaf: true, prediction: leafPred, classProbs: fallbackProbs, samples: n };
  }

  const leftX: number[][] = [];
  const leftY: any[] = [];
  const rightX: number[][] = [];
  const rightY: any[] = [];
  for (let r = 0; r < n; r++) {
    if (X[r][bestFeat] <= bestThresh) {
      leftX.push(X[r]);
      leftY.push(y[r]);
    } else {
      rightX.push(X[r]);
      rightY.push(y[r]);
    }
  }

  if (leftX.length === 0 || rightX.length === 0) {
    return { isLeaf: true, prediction: leafPred, samples: n };
  }

  return {
    isLeaf: false,
    featureIndex: bestFeat,
    threshold: bestThresh,
    samples: n,
    impurity: baseImpurity,
    gain: bestGain,
    left: buildDecisionTree(leftX, leftY, depth + 1, maxDepth, minSamplesSplit, isClassification, maxFeatures, seed),
    right: buildDecisionTree(rightX, rightY, depth + 1, maxDepth, minSamplesSplit, isClassification, maxFeatures, seed),
  };
}

function predictTreeLeaf(node: TreeNode, x: number[]): TreeNode {
  if (node.isLeaf || node.featureIndex === undefined || node.threshold === undefined) {
    return node;
  }
  if (x[node.featureIndex] <= node.threshold) {
    return predictTreeLeaf(node.left!, x);
  }
  return predictTreeLeaf(node.right!, x);
}

function predictTree(node: TreeNode, x: number[]): any {
  return predictTreeLeaf(node, x).prediction;
}

function accumulateTreeImportance(node: TreeNode | undefined, acc: number[]) {
  if (!node || node.isLeaf || node.featureIndex === undefined) return;
  acc[node.featureIndex] += Math.max(0, (node.gain || 0) * (node.samples || 1));
  accumulateTreeImportance(node.left, acc);
  accumulateTreeImportance(node.right, acc);
}

function normalizeImportanceVector(raw: number[], featureNames: string[]): FeatureImportance[] {
  const sum = raw.reduce((a, b) => a + Math.abs(b), 0);
  if (sum <= 1e-12) {
    return featureNames.map((f) => ({
      feature: f,
      importance: Math.round((1 / Math.max(1, featureNames.length)) * 1000) / 1000,
    }));
  }
  return featureNames.map((f, i) => ({
    feature: f,
    importance: Math.round((Math.abs(raw[i]) / sum) * 1000) / 1000,
  }));
}

// --------------------------------------------------------------------------
// 4. RANDOM FOREST
// --------------------------------------------------------------------------
function trainRandomForest(
  X: number[][],
  y: any[],
  numTrees = 10,
  maxDepth = 5,
  isClassification = true,
  seed = 42
): TreeNode[] {
  const trees: TreeNode[] = [];
  const n = X.length;
  const numFeatures = X[0]?.length || 0;
  const mtry = isClassification
    ? Math.max(1, Math.round(Math.sqrt(numFeatures)))
    : Math.max(1, Math.ceil(numFeatures * 0.6));
  const bootSize = Math.min(n, 1500);
  let currentSeed = seed;

  const pseudoRandom = () => {
    currentSeed = (1103515245 * currentSeed + 12345) % 0x80000000;
    return currentSeed / (0x80000000 - 1);
  };

  for (let t = 0; t < numTrees; t++) {
    // Bootstrap sampling with replacement
    const bootX: number[][] = [];
    const bootY: any[] = [];
    for (let i = 0; i < bootSize; i++) {
      const idx = Math.floor(pseudoRandom() * n);
      bootX.push(X[idx]);
      bootY.push(y[idx]);
    }
    const tree = buildDecisionTree(bootX, bootY, 0, maxDepth, 4, isClassification, mtry, seed + t * 131);
    trees.push(tree);
  }
  return trees;
}

// --------------------------------------------------------------------------
// 5. LOGISTIC REGRESSION (IRLS / Gradient Descent)
// --------------------------------------------------------------------------
function trainLogisticRegression(
  X: number[][],
  y: number[],
  epochs = 200,
  lr = 0.05
): { weights: number[]; bias: number } {
  const n = X.length;
  const numFeatures = X[0].length;
  const weights = new Array(numFeatures).fill(0);
  let bias = 0;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(numFeatures).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < numFeatures; j++) z += weights[j] * X[i][j];
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = p - y[i];

      for (let j = 0; j < numFeatures; j++) gradW[j] += err * X[i][j];
      gradB += err;
    }

    for (let j = 0; j < numFeatures; j++) {
      weights[j] -= (lr * gradW[j]) / n;
    }
    bias -= (lr * gradB) / n;
  }

  return { weights, bias };
}

// --------------------------------------------------------------------------
// 6. LINEAR & RIDGE REGRESSION
// --------------------------------------------------------------------------
function trainRidgeRegression(
  X: number[][],
  y: number[],
  alpha = 1.0
): { weights: number[]; bias: number } {
  const n = X.length;
  const d = X[0].length;

  const X_aug: number[][] = X.map((row) => [1, ...row]);
  const X_mat = new Matrix(X_aug);
  const y_mat = Matrix.columnVector(y);

  const Xt = X_mat.transpose();
  const XtX = Xt.mmul(X_mat);

  // Add L2 penalty to features (not intercept)
  for (let i = 1; i <= d; i++) {
    XtX.set(i, i, XtX.get(i, i) + alpha);
  }

  try {
    const invXtX = inverse(XtX);
    const beta = invXtX.mmul(Xt).mmul(y_mat);
    const bias = beta.get(0, 0);
    const weights: number[] = [];
    for (let i = 1; i <= d; i++) weights.push(beta.get(i, 0));
    return { weights, bias };
  } catch {
    return { weights: new Array(d).fill(0), bias: y.reduce((a, b) => a + b, 0) / n };
  }
}

// --------------------------------------------------------------------------
// 7. GAUSSIAN NAIVE BAYES
// --------------------------------------------------------------------------
function trainGaussianNaiveBayes(
  X: number[][],
  y: number[]
): {
  classPriors: Record<string, number>;
  classMeans: Record<string, number[]>;
  classVars: Record<string, number[]>;
  classes: number[];
} {
  const n = X.length;
  const numFeatures = X[0].length;
  const classes = Array.from(new Set(y));

  const classPriors: Record<string, number> = {};
  const classMeans: Record<string, number[]> = {};
  const classVars: Record<string, number[]> = {};

  for (const c of classes) {
    const cIdx = y.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0);
    const Nc = cIdx.length;
    classPriors[String(c)] = Nc / n;

    const means = new Array(numFeatures).fill(0);
    for (let j = 0; j < numFeatures; j++) {
      let sum = 0;
      for (const i of cIdx) sum += X[i][j];
      means[j] = sum / Nc;
    }
    classMeans[String(c)] = means;

    const vars = new Array(numFeatures).fill(0);
    for (let j = 0; j < numFeatures; j++) {
      let sumSq = 0;
      for (const i of cIdx) sumSq += Math.pow(X[i][j] - means[j], 2);
      vars[j] = sumSq / Math.max(1, Nc - 1) + 1e-4; // smoothing
    }
    classVars[String(c)] = vars;
  }

  return { classPriors, classMeans, classVars, classes };
}

function predictGaussianNaiveBayes(
  x: number[],
  model: {
    classPriors: Record<string, number>;
    classMeans: Record<string, number[]>;
    classVars: Record<string, number[]>;
    classes: number[];
  }
): { pred: number; proba: number; posProba: number } {
  let bestLogLikelihood = -Infinity;
  let bestClass = model.classes[0];
  const scores: Record<number, number> = {};

  for (const c of model.classes) {
    const prior = model.classPriors[String(c)] || 1e-6;
    let logProb = Math.log(prior);
    const means = model.classMeans[String(c)];
    const vars = model.classVars[String(c)];

    for (let j = 0; j < x.length; j++) {
      const v = vars[j];
      const diff = x[j] - means[j];
      logProb -= 0.5 * (Math.log(2 * Math.PI * v) + (diff * diff) / v);
    }
    scores[c] = logProb;
    if (logProb > bestLogLikelihood) {
      bestLogLikelihood = logProb;
      bestClass = c;
    }
  }

  const expScores = model.classes.map((c) => Math.exp(scores[c] - bestLogLikelihood));
  const sumExp = expScores.reduce((a, b) => a + b, 0) || 1;
  const proba = (expScores[model.classes.indexOf(bestClass)] || 0) / sumExp;
  const posIdx = model.classes.indexOf(1);
  const posProba = posIdx >= 0 ? expScores[posIdx] / sumExp : (bestClass === 0 ? 1 - proba : proba);

  return { pred: bestClass, proba, posProba };
}

// --------------------------------------------------------------------------
// 8. K-MEANS CLUSTERING
// --------------------------------------------------------------------------
function trainKMeans(
  X: number[][],
  k = 3,
  maxIter = 50,
  seed = 42
): { centroids: number[][]; labels: number[]; inertia: number } {
  const n = X.length;
  const d = X[0].length;
  let currentSeed = seed;

  const pseudoRandom = () => {
    currentSeed = (1103515245 * currentSeed + 12345) % 0x80000000;
    return currentSeed / (0x80000000 - 1);
  };

  const centroids: number[][] = [];
  const chosenIndices = new Set<number>();
  while (centroids.length < k && centroids.length < n) {
    const idx = Math.floor(pseudoRandom() * n);
    if (!chosenIndices.has(idx)) {
      chosenIndices.add(idx);
      centroids.push([...X[idx]]);
    }
  }

  let labels = new Array(n).fill(0);
  let prevInertia = Infinity;
  let finalInertia = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    finalInertia = 0;

    for (let i = 0; i < n; i++) {
      let minDist = Infinity;
      let bestCluster = 0;
      for (let c = 0; c < centroids.length; c++) {
        let dist = 0;
        for (let j = 0; j < d; j++) dist += Math.pow(X[i][j] - centroids[c][j], 2);
        if (dist < minDist) {
          minDist = dist;
          bestCluster = c;
        }
      }
      labels[i] = bestCluster;
      finalInertia += minDist;
    }

    // Recompute centroids
    const counts = new Array(centroids.length).fill(0);
    const newCentroids = Array.from({ length: centroids.length }, () => new Array(d).fill(0));

    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      for (let j = 0; j < d; j++) newCentroids[c][j] += X[i][j];
    }

    for (let c = 0; c < centroids.length; c++) {
      if (counts[c] > 0) {
        for (let j = 0; j < d; j++) centroids[c][j] = newCentroids[c][j] / counts[c];
      }
    }

    if (Math.abs(prevInertia - finalInertia) < 1e-4) break;
    prevInertia = finalInertia;
  }

  return { centroids, labels, inertia: Math.round(finalInertia * 100) / 100 };
}

function computeRealSilhouetteScore(X: number[][], labels: number[]): number {
  const nTotal = X.length;
  if (nTotal < 3) return 0;
  const distinct = new Set(labels);
  if (distinct.size < 2 || distinct.size >= nTotal) return 0;

  // Deterministic subsample up to 350 rows so O(N^2) stays instant even on large datasets
  const stride = Math.max(1, Math.floor(nTotal / 350));
  const subX: number[][] = [];
  const subLabels: number[] = [];
  for (let i = 0; i < nTotal; i += stride) {
    subX.push(X[i]);
    subLabels.push(labels[i]);
  }
  const n = subX.length;
  const d = subX[0]?.length || 0;
  const clusters = Array.from(new Set(subLabels));
  if (clusters.length < 2) return 0;

  let silSum = 0;
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const ci = subLabels[i];
    const distSums: Record<number, number> = {};
    const counts: Record<number, number> = {};
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      let distSq = 0;
      for (let f = 0; f < d; f++) {
        const diff = subX[i][f] - subX[j][f];
        distSq += diff * diff;
      }
      const cj = subLabels[j];
      distSums[cj] = (distSums[cj] || 0) + Math.sqrt(distSq);
      counts[cj] = (counts[cj] || 0) + 1;
    }
    const ownCount = counts[ci] || 0;
    if (ownCount === 0) continue;
    const a_i = distSums[ci] / ownCount;
    let b_i = Infinity;
    for (const c of clusters) {
      if (c === ci || !counts[c]) continue;
      const avgDist = distSums[c] / counts[c];
      if (avgDist < b_i) b_i = avgDist;
    }
    if (!Number.isFinite(b_i)) continue;
    const denom = Math.max(a_i, b_i);
    if (denom > 0) {
      silSum += (b_i - a_i) / denom;
    }
    validCount++;
  }
  return validCount > 0 ? Math.round((silSum / validCount) * 1000) / 1000 : 0;
}

// --------------------------------------------------------------------------
// 8B. K-NEAREST NEIGHBORS & SUPPORT VECTOR MACHINES (CLASSIFICATION & REGRESSION)
// --------------------------------------------------------------------------
function trainLinearSVMClassifier(
  X: number[][],
  yBinary: number[], // 0 or 1
  C = 1.0,
  epochs = 240
): { weights: number[]; bias: number } {
  const n = X.length;
  const d = X[0]?.length || 1;
  const weights = new Array(d).fill(0);
  let bias = 0;
  const lambda = 1 / Math.max(0.01, C * n);
  const eta0 = 0.25;

  const nPos = yBinary.filter((v) => v === 1).length;
  const nNeg = Math.max(1, n - nPos);
  const wPos = n / (2 * Math.max(1, nPos));
  const wNeg = n / (2 * nNeg);

  for (let epoch = 0; epoch < epochs; epoch++) {
    const lr = eta0 / (1 + 0.04 * epoch);
    const gradW = weights.map((w) => lambda * w);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      const ySigned = yBinary[i] === 1 ? 1 : -1;
      const cw = yBinary[i] === 1 ? wPos : wNeg;
      let score = bias;
      for (let j = 0; j < d; j++) score += weights[j] * X[i][j];
      if (ySigned * score < 1) {
        for (let j = 0; j < d; j++) gradW[j] -= (cw * ySigned * X[i][j]) / n;
        gradB -= (cw * ySigned) / n;
      }
    }
    for (let j = 0; j < d; j++) weights[j] -= lr * gradW[j];
    bias -= lr * gradB;
  }
  return { weights, bias };
}

function trainLinearSVR(
  X: number[][],
  y: number[],
  C = 1.0,
  epsilon = 0.05,
  epochs = 260
): { weights: number[]; bias: number } {
  const n = X.length;
  const d = X[0]?.length || 1;
  const weights = new Array(d).fill(0);
  let bias = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const yScale = Math.max(
    1,
    Math.sqrt(y.reduce((s, v) => s + Math.pow(v - bias, 2), 0) / Math.max(1, n - 1))
  );
  const epsAbs = epsilon * yScale;
  const lambda = 1 / Math.max(0.01, C * n);

  for (let epoch = 0; epoch < epochs; epoch++) {
    const lr = 0.12 / (1 + 0.03 * epoch);
    const gradW = weights.map((w) => lambda * w);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      let pred = bias;
      for (let j = 0; j < d; j++) pred += weights[j] * X[i][j];
      const err = pred - y[i];
      if (Math.abs(err) > epsAbs) {
        const sign = err > 0 ? 1 : -1;
        for (let j = 0; j < d; j++) gradW[j] += (sign * X[i][j]) / n;
        gradB += sign / n;
      }
    }
    for (let j = 0; j < d; j++) weights[j] -= lr * gradW[j];
    bias -= lr * gradB;
  }
  return { weights, bias };
}

function predictKNNSingle(
  xNorm: number[],
  trainX: number[][],
  trainY: number[],
  k: number,
  isClassification: boolean,
  numClasses = 2
): { prediction: number; posProb: number; classProbs: number[] } {
  const n = trainX.length;
  if (n === 0) return { prediction: 0, posProb: 0.5, classProbs: new Array(numClasses).fill(1 / Math.max(1, numClasses)) };
  const effK = Math.max(1, Math.min(k, n));
  const dists = new Array<{ dist: number; y: number }>(n);
  const d = xNorm.length;

  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) {
      const diff = xNorm[j] - (trainX[i][j] ?? 0);
      s += diff * diff;
    }
    dists[i] = { dist: Math.sqrt(s), y: trainY[i] };
  }
  dists.sort((a, b) => a.dist - b.dist);
  const top = dists.slice(0, effK);

  if (!isClassification) {
    let wSum = 0;
    let ySum = 0;
    for (const item of top) {
      const w = 1 / (item.dist + 1e-4);
      wSum += w;
      ySum += w * item.y;
    }
    return { prediction: wSum > 0 ? ySum / wSum : top[0].y, posProb: 0, classProbs: [] };
  }

  const votes = new Array<number>(numClasses).fill(0);
  let wSum = 0;
  for (const item of top) {
    const w = 1 / (item.dist + 1e-4);
    const c = Math.max(0, Math.min(numClasses - 1, Math.round(item.y)));
    votes[c] += w;
    wSum += w;
  }
  const classProbs = votes.map((v) => (wSum > 0 ? v / wSum : 1 / Math.max(1, numClasses)));
  let bestC = 0;
  for (let c = 1; c < numClasses; c++) {
    if (classProbs[c] > classProbs[bestC]) bestC = c;
  }
  return {
    prediction: bestC,
    posProb: numClasses === 2 ? classProbs[1] : classProbs[bestC],
    classProbs,
  };
}

function parseNumericFeatureOrThrow(val: any): number | null {
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  if (typeof val === 'boolean' || val === null || val === undefined) return null;
  const s = String(val).trim();
  if (!s) return null;
  const cleaned = /^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][+-]?\d+)?$/.test(s) ? s.replace(/,/g, '') : s;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

function fitFeaturesStrictOnTrain(
  trainRows: Record<string, any>[],
  allRows: Record<string, any>[],
  features: string[]
): {
  encodedTrain: number[][];
  encodedAll: number[][];
  categoricalMappings: Record<string, Record<string, number>>;
  numericMedians: number[];
} {
  const categoricalMappings: Record<string, Record<string, number>> = {};
  const numericMedians: number[] = new Array(features.length).fill(0);

  for (let j = 0; j < features.length; j++) {
    const f = features[j];
    const numVals: number[] = [];
    let nonEmpty = 0;
    for (const r of trainRows) {
      const v = r[f];
      if (v !== null && v !== undefined && String(v).trim() !== '') {
        nonEmpty++;
        const n = parseNumericFeatureOrThrow(v);
        if (n !== null) numVals.push(n);
      }
    }
    if (nonEmpty > 0 && numVals.length >= nonEmpty * 0.7) {
      const sorted = [...numVals].sort((a, b) => a - b);
      numericMedians[j] = sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)] : 0;
    } else {
      const uniq = Array.from(
        new Set(
          trainRows
            .map((r) => r[f])
            .filter((v) => v !== null && v !== undefined && String(v).trim() !== '')
            .map((v) => String(v).trim())
        )
      ).sort();
      const map: Record<string, number> = {};
      uniq.forEach((lbl, idx) => (map[lbl] = idx));
      categoricalMappings[f] = map;
      numericMedians[j] = 0;
    }
  }

  const encodeRow = (r: Record<string, any>): number[] =>
    features.map((f, j) => {
      if (categoricalMappings[f]) {
        const raw = r[f];
        const key = raw === null || raw === undefined ? '' : String(raw).trim();
        return key in categoricalMappings[f] ? categoricalMappings[f][key] : -1;
      }
      const n = parseNumericFeatureOrThrow(r[f]);
      return n !== null ? n : numericMedians[j];
    });

  return {
    encodedTrain: trainRows.map(encodeRow),
    encodedAll: allRows.map(encodeRow),
    categoricalMappings,
    numericMedians,
  };
}

// --------------------------------------------------------------------------
// 9. COMPLETE LEAKAGE-FREE TRAIN MODEL PIPELINE & CORE EVALUATOR
// --------------------------------------------------------------------------
function fitAndEvaluateOnSplit(
  trainRows: Record<string, any>[],
  testRows: Record<string, any>[],
  taskType: MLTaskType,
  algorithm: MLAlgorithm,
  features: string[],
  targetColumn: string | undefined,
  uniqueTargets: (string | number)[],
  hyperparameters: Record<string, any> = {}
): MLTrainResult {
  const seed = hyperparameters.seed ?? 42;
  const { encodedTrain, encodedAll: encodedTest, categoricalMappings, numericMedians } = fitFeaturesStrictOnTrain(
    trainRows,
    testRows,
    features
  );

  // Fit scaler STRICTLY on training split
  const scaler = new StandardScaler();
  scaler.fit(encodedTrain);

  const X_train = scaler.transform(encodedTrain);
  const X_test = scaler.transform(encodedTest);

  const metrics: MLMetrics = {};
  const artifact: MLModelArtifact = {
    algorithm,
    taskType,
    features,
    targetColumn,
    categoricalMappings,
    numericMedians,
    scaler: { means: scaler.means, stds: scaler.stds },
    randomSeed: seed,
  };

  let featureImportance: FeatureImportance[] = [];

  if (taskType === 'classification') {
    const K = uniqueTargets.length;
    artifact.classes = uniqueTargets;
    const targetMap: Record<string, number> = {};
    uniqueTargets.forEach((t, i) => (targetMap[String(t)] = i));

    const y_train = trainRows.map((r) => targetMap[String(r[targetColumn!])] ?? 0);
    const y_test = testRows.map((r) => targetMap[String(r[targetColumn!])] ?? 0);

    let predictions: number[] = [];
    let probabilities: number[] = [];
    let classProbMatrix: number[][] = [];

    if (algorithm === 'logistic_regression') {
      if (K <= 2) {
        const lr = trainLogisticRegression(X_train, y_train.map((v) => (v === 1 ? 1 : 0)));
        artifact.weights = lr.weights;
        artifact.bias = lr.bias;

        predictions = X_test.map((x) => {
          let z = lr.bias;
          for (let j = 0; j < features.length; j++) z += lr.weights[j] * x[j];
          const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
          probabilities.push(p);
          classProbMatrix.push([1 - p, p]);
          return p >= 0.5 ? 1 : 0;
        });

        featureImportance = normalizeImportanceVector(lr.weights, features);
      } else {
        const models = uniqueTargets.map((_, cIdx) =>
          trainLogisticRegression(X_train, y_train.map((v) => (v === cIdx ? 1 : 0)))
        );
        artifact.multiclassModels = models;
        predictions = X_test.map((x) => {
          const rawScores = models.map((m) => {
            let z = m.bias;
            for (let j = 0; j < features.length; j++) z += m.weights[j] * x[j];
            return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
          });
          const sSum = rawScores.reduce((a, b) => a + b, 0) || 1;
          const probs = rawScores.map((s) => s / sSum);
          classProbMatrix.push(probs);
          let best = 0;
          for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
          probabilities.push(probs[best]);
          return best;
        });
        const impAccum = new Array(features.length).fill(0);
        models.forEach((m) => m.weights.forEach((w, j) => (impAccum[j] += Math.abs(w))));
        featureImportance = normalizeImportanceVector(impAccum, features);
      }
    } else if (algorithm === 'svm') {
      const C = Number(hyperparameters.C || 1.0);
      if (K <= 2) {
        const svm = trainLinearSVMClassifier(X_train, y_train.map((v) => (v === 1 ? 1 : 0)), C);
        artifact.weights = svm.weights;
        artifact.bias = svm.bias;
        predictions = X_test.map((x) => {
          let margin = svm.bias;
          for (let j = 0; j < features.length; j++) margin += svm.weights[j] * x[j];
          const p = 1 / (1 + Math.exp(-Math.max(-18, Math.min(18, margin * 1.5))));
          probabilities.push(p);
          classProbMatrix.push([1 - p, p]);
          return margin >= 0 ? 1 : 0;
        });
        featureImportance = normalizeImportanceVector(svm.weights, features);
      } else {
        const models = uniqueTargets.map((_, cIdx) =>
          trainLinearSVMClassifier(X_train, y_train.map((v) => (v === cIdx ? 1 : 0)), C)
        );
        artifact.multiclassModels = models;
        predictions = X_test.map((x) => {
          const exps = models.map((m) => {
            let margin = m.bias;
            for (let j = 0; j < features.length; j++) margin += m.weights[j] * x[j];
            return Math.exp(Math.max(-15, Math.min(15, margin)));
          });
          const s = exps.reduce((a, b) => a + b, 0) || 1;
          const probs = exps.map((e) => e / s);
          classProbMatrix.push(probs);
          let best = 0;
          for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
          probabilities.push(probs[best]);
          return best;
        });
        const impAccum = new Array(features.length).fill(0);
        models.forEach((m) => m.weights.forEach((w, j) => (impAccum[j] += Math.abs(w))));
        featureImportance = normalizeImportanceVector(impAccum, features);
      }
    } else if (algorithm === 'knn') {
      const k = Math.max(1, Math.min(Number(hyperparameters.n_neighbors || 5), X_train.length));
      const maxProto = 600;
      const stride = Math.max(1, Math.floor(X_train.length / maxProto));
      const protoX: number[][] = [];
      const protoY: number[] = [];
      for (let i = 0; i < X_train.length; i += stride) {
        protoX.push(X_train[i].map((v) => Math.round(v * 10000) / 10000));
        protoY.push(y_train[i]);
      }
      artifact.knnTrainX = protoX;
      artifact.knnTrainY = protoY;
      artifact.knnK = k;

      predictions = X_test.map((x) => {
        const out = predictKNNSingle(x, X_train, y_train, k, true, K);
        probabilities.push(out.posProb);
        classProbMatrix.push(out.classProbs);
        return out.prediction;
      });

      const impScores = new Array(features.length).fill(0);
      for (let fIdx = 0; fIdx < features.length; fIdx++) {
        const classMeans: number[] = [];
        for (let c = 0; c < K; c++) {
          const vals = X_train.filter((_, i) => y_train[i] === c).map((r) => r[fIdx]);
          if (vals.length > 0) classMeans.push(vals.reduce((a, b) => a + b, 0) / vals.length);
        }
        const mAvg = classMeans.reduce((a, b) => a + b, 0) / Math.max(1, classMeans.length);
        impScores[fIdx] = classMeans.reduce((s, m) => s + Math.abs(m - mAvg), 0);
      }
      featureImportance = normalizeImportanceVector(impScores, features);
    } else if (algorithm === 'random_forest') {
      const forest = trainRandomForest(X_train, y_train, 15, 5, true, seed);
      artifact.forestTrees = forest;

      predictions = X_test.map((x) => {
        const voteProbs = new Array(K).fill(0);
        const leaves = forest.map((t) => predictTreeLeaf(t, x));
        leaves.forEach((leaf) => {
          const cls = Number(leaf.prediction);
          if (leaf.classProbs) {
            for (let c = 0; c < K; c++) voteProbs[c] += (leaf.classProbs[String(c)] ?? 0) / forest.length;
          } else if (cls >= 0 && cls < K) {
            voteProbs[cls] += 1 / forest.length;
          }
        });
        let winner = 0;
        for (let c = 1; c < K; c++) if (voteProbs[c] > voteProbs[winner]) winner = c;
        classProbMatrix.push(voteProbs);
        probabilities.push(K === 2 ? voteProbs[1] : voteProbs[winner]);
        return winner;
      });

      const impAcc = new Array(features.length).fill(0);
      forest.forEach((t) => accumulateTreeImportance(t, impAcc));
      featureImportance = normalizeImportanceVector(impAcc, features);
    } else if (algorithm === 'naive_bayes') {
      const nb = trainGaussianNaiveBayes(X_train, y_train);
      artifact.classPriors = nb.classPriors;
      artifact.classMeans = nb.classMeans;
      artifact.classVars = nb.classVars;

      predictions = X_test.map((x) => {
        const res = predictGaussianNaiveBayes(x, nb);
        const probs = new Array(K).fill(0);
        if (K === 2) {
          probs[1] = res.posProba;
          probs[0] = 1 - res.posProba;
        } else {
          probs[res.pred] = res.proba;
          const rem = (1 - res.proba) / Math.max(1, K - 1);
          for (let c = 0; c < K; c++) if (c !== res.pred) probs[c] = rem;
        }
        classProbMatrix.push(probs);
        probabilities.push(res.posProba);
        return res.pred;
      });

      const impScores = new Array(features.length).fill(0);
      for (let fIdx = 0; fIdx < features.length; fIdx++) {
        const means = nb.classes.map((c) => nb.classMeans[String(c)]?.[fIdx] ?? 0);
        const meanAvg = means.reduce((a, b) => a + b, 0) / Math.max(1, means.length);
        impScores[fIdx] = means.reduce((s, m) => s + Math.abs(m - meanAvg), 0);
      }
      featureImportance = normalizeImportanceVector(impScores, features);
    } else {
      // Decision Tree CART
      const tree = buildDecisionTree(X_train, y_train, 0, 5, 3, true);
      artifact.treeRoot = tree;

      predictions = X_test.map((x) => {
        const leaf = predictTreeLeaf(tree, x);
        const p = Number(leaf.prediction);
        const probs = new Array(K).fill(0);
        for (let c = 0; c < K; c++) {
          probs[c] = leaf.classProbs?.[String(c)] ?? (c === p ? 0.9 : 0.1 / Math.max(1, K - 1));
        }
        const s = probs.reduce((a, b) => a + b, 0) || 1;
        const normProbs = probs.map((v) => v / s);
        classProbMatrix.push(normProbs);
        probabilities.push(K === 2 ? normProbs[1] : normProbs[p]);
        return p;
      });

      const impAcc = new Array(features.length).fill(0);
      accumulateTreeImportance(tree, impAcc);
      featureImportance = normalizeImportanceVector(impAcc, features);
    }

    let correct = 0;
    const labels = uniqueTargets.map(String);
    const cm: number[][] = Array.from({ length: labels.length }, () =>
      new Array(labels.length).fill(0)
    );

    for (let i = 0; i < y_test.length; i++) {
      const act = y_test[i];
      const pred = predictions[i] ?? 0;
      if (act >= 0 && act < labels.length && pred >= 0 && pred < labels.length) {
        cm[act][pred]++;
      }
      if (act === pred) correct++;
    }

    const totalTest = y_test.length;
    const accuracy = totalTest > 0 ? correct / totalTest : 0;

    let precision = 0;
    let recall = 0;
    let specificity = 0;
    let f1Score = 0;
    let balancedAccuracy = 0;
    let tp: number | undefined;
    let tn: number | undefined;
    let fp: number | undefined;
    let fn: number | undefined;

    if (labels.length === 2) {
      tp = cm[1]?.[1] ?? 0;
      fp = cm[0]?.[1] ?? 0;
      fn = cm[1]?.[0] ?? 0;
      tn = cm[0]?.[0] ?? 0;
      precision = tp + fp > 0 ? tp / (tp + fp) : 0;
      recall = tp + fn > 0 ? tp / (tp + fn) : 0;
      specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
      f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
      balancedAccuracy = (recall + specificity) / 2;
    } else {
      let pSum = 0;
      let rSum = 0;
      let spSum = 0;
      let f1Sum = 0;
      let activeClasses = 0;
      for (let c = 0; c < labels.length; c++) {
        const cTp = cm[c][c];
        let cFp = 0;
        let cFn = 0;
        let cTn = 0;
        for (let rIdx = 0; rIdx < labels.length; rIdx++) {
          for (let cIdx = 0; cIdx < labels.length; cIdx++) {
            if (rIdx !== c && cIdx === c) cFp += cm[rIdx][cIdx];
            else if (rIdx === c && cIdx !== c) cFn += cm[rIdx][cIdx];
            else if (rIdx !== c && cIdx !== c) cTn += cm[rIdx][cIdx];
          }
        }
        if (cTp + cFn === 0 && cTp + cFp === 0) continue;
        activeClasses++;
        const prC = cTp + cFp > 0 ? cTp / (cTp + cFp) : 0;
        const rcC = cTp + cFn > 0 ? cTp / (cTp + cFn) : 0;
        const spC = cTn + cFp > 0 ? cTn / (cTn + cFp) : 0;
        const f1C = prC + rcC > 0 ? (2 * prC * rcC) / (prC + rcC) : 0;
        pSum += prC;
        rSum += rcC;
        spSum += spC;
        f1Sum += f1C;
      }
      const denomC = Math.max(1, activeClasses);
      precision = pSum / denomC;
      recall = rSum / denomC;
      specificity = spSum / denomC;
      f1Score = f1Sum / denomC;
      balancedAccuracy = recall;
    }

    let logLossSum = 0;
    if (classProbMatrix.length === y_test.length && y_test.length > 0) {
      for (let i = 0; i < y_test.length; i++) {
        const act = y_test[i];
        const pAct = Math.max(1e-7, Math.min(1 - 1e-7, classProbMatrix[i]?.[act] ?? 0.5));
        logLossSum -= Math.log(pAct);
      }
      metrics.logLoss = Math.round((logLossSum / y_test.length) * 1000) / 1000;
    }

    const computeBinaryRoc = (probsArr: number[], yBin: number[]) => {
      const posCount = yBin.filter((v) => v === 1).length;
      const negCount = yBin.length - posCount;
      const pts: { fpr: number; tpr: number; threshold: number }[] = [];
      if (posCount === 0 || negCount === 0) return { auc: 0.5, pts };
      const paired = probsArr.map((p, i) => ({ p, y: yBin[i] })).sort((a, b) => b.p - a.p);
      const distinctThresholds = Array.from(new Set(paired.map((item) => item.p))).sort((a, b) => b - a);
      pts.push({ fpr: 0, tpr: 0, threshold: Math.min(1.0, (distinctThresholds[0] ?? 0.5) + 0.05) });
      let aucSum = 0;
      let prevFpr = 0;
      let prevTpr = 0;
      for (const thresh of distinctThresholds) {
        let tpC = 0;
        let fpC = 0;
        for (const item of paired) {
          if (item.p >= thresh) {
            if (item.y === 1) tpC++;
            else fpC++;
          }
        }
        const currentFpr = fpC / negCount;
        const currentTpr = tpC / posCount;
        pts.push({
          fpr: Math.round(currentFpr * 1000) / 1000,
          tpr: Math.round(currentTpr * 1000) / 1000,
          threshold: Math.round(thresh * 1000) / 1000,
        });
        aucSum += ((currentFpr - prevFpr) * (currentTpr + prevTpr)) / 2;
        prevFpr = currentFpr;
        prevTpr = currentTpr;
      }
      if (prevFpr < 1 || prevTpr < 1) {
        aucSum += ((1 - prevFpr) * (1 + prevTpr)) / 2;
        pts.push({ fpr: 1, tpr: 1, threshold: 0 });
      }
      return { auc: Math.max(0.0, Math.min(1.0, aucSum)), pts };
    };

    let rocAuc = 0.5;
    let rocPoints: { fpr: number; tpr: number; threshold: number }[] = [];

    if (labels.length === 2 && probabilities.length === y_test.length) {
      const binRes = computeBinaryRoc(probabilities, y_test.map((v) => (v === 1 ? 1 : 0)));
      rocAuc = binRes.auc;
      rocPoints = binRes.pts;
    } else if (labels.length > 2 && classProbMatrix.length === y_test.length) {
      let aucTotal = 0;
      let aucCnt = 0;
      for (let c = 0; c < labels.length; c++) {
        const yBinC = y_test.map((v) => (v === c ? 1 : 0));
        if (!yBinC.includes(1) || !yBinC.includes(0)) continue;
        const resC = computeBinaryRoc(classProbMatrix.map((row) => row[c] ?? 0), yBinC);
        aucTotal += resC.auc;
        aucCnt++;
        if (c === 0) rocPoints = resC.pts;
      }
      if (aucCnt > 0) rocAuc = aucTotal / aucCnt;
    }

    if (rocPoints.length === 0) {
      rocPoints.push({ fpr: 0, tpr: 0, threshold: 1 });
      rocPoints.push({ fpr: 1, tpr: 1, threshold: 0 });
    }

    const testPredictions = testRows.map((_, i) => ({
      actual: labels[y_test[i]] ?? String(y_test[i]),
      predicted: labels[predictions[i]] ?? String(predictions[i]),
      probability: probabilities[i] !== undefined ? Math.round(probabilities[i] * 1000) / 1000 : undefined,
    }));

    metrics.accuracy = Math.round(accuracy * 1000) / 1000;
    metrics.precision = Math.round(precision * 1000) / 1000;
    metrics.recall = Math.round(recall * 1000) / 1000;
    metrics.specificity = Math.round(specificity * 1000) / 1000;
    metrics.f1Score = Math.round(f1Score * 1000) / 1000;
    metrics.balancedAccuracy = Math.round(balancedAccuracy * 1000) / 1000;
    metrics.rocAuc = Math.round(rocAuc * 1000) / 1000;
    metrics.confusionMatrix = {
      labels,
      matrix: cm,
      tp,
      tn,
      fp,
      fn,
      total: totalTest,
    };
    metrics.rocCurve = rocPoints;
    metrics.testPredictions = testPredictions;
  } else {
    // Regression
    const y_train = trainRows.map((r) => parseNumericFeatureOrThrow(r[targetColumn!]) ?? 0);
    const y_test = testRows.map((r) => parseNumericFeatureOrThrow(r[targetColumn!]) ?? 0);

    let predictions: number[] = [];

    if (algorithm === 'ridge_regression' || algorithm === 'linear_regression') {
      const alpha = algorithm === 'ridge_regression' ? (hyperparameters.alpha || 1.0) : 0.001;
      const model = trainRidgeRegression(X_train, y_train, alpha);
      artifact.weights = model.weights;
      artifact.bias = model.bias;

      predictions = X_test.map((x) => {
        let val = model.bias;
        for (let j = 0; j < features.length; j++) val += model.weights[j] * x[j];
        return val;
      });
      featureImportance = normalizeImportanceVector(model.weights, features);
    } else if (algorithm === 'svm') {
      const C = Number(hyperparameters.C || 1.0);
      const svr = trainLinearSVR(X_train, y_train, C);
      artifact.weights = svr.weights;
      artifact.bias = svr.bias;
      predictions = X_test.map((x) => {
        let val = svr.bias;
        for (let j = 0; j < features.length; j++) val += svr.weights[j] * x[j];
        return val;
      });
      featureImportance = normalizeImportanceVector(svr.weights, features);
    } else if (algorithm === 'knn') {
      const k = Math.max(1, Math.min(Number(hyperparameters.n_neighbors || 5), X_train.length));
      const maxProto = 600;
      const stride = Math.max(1, Math.floor(X_train.length / maxProto));
      const protoX: number[][] = [];
      const protoY: number[] = [];
      for (let i = 0; i < X_train.length; i += stride) {
        protoX.push(X_train[i].map((v) => Math.round(v * 10000) / 10000));
        protoY.push(y_train[i]);
      }
      artifact.knnTrainX = protoX;
      artifact.knnTrainY = protoY;
      artifact.knnK = k;

      predictions = X_test.map((x) => predictKNNSingle(x, X_train, y_train, k, false).prediction);
      const meanY = y_train.reduce((a, b) => a + b, 0) / Math.max(1, y_train.length);
      const impScores = features.map((_, j) => {
        let sxy = 0;
        let sxx = 0;
        for (let i = 0; i < X_train.length; i++) {
          sxy += X_train[i][j] * (y_train[i] - meanY);
          sxx += X_train[i][j] * X_train[i][j];
        }
        return sxx > 0 ? Math.abs(sxy / sxx) : 0;
      });
      featureImportance = normalizeImportanceVector(impScores, features);
    } else if (algorithm === 'random_forest') {
      const forest = trainRandomForest(X_train, y_train, 15, 5, false, seed);
      artifact.forestTrees = forest;

      predictions = X_test.map((x) => {
        const preds = forest.map((t) => Number(predictTree(t, x)));
        return preds.reduce((a, b) => a + b, 0) / forest.length;
      });

      const impAcc = new Array(features.length).fill(0);
      forest.forEach((t) => accumulateTreeImportance(t, impAcc));
      featureImportance = normalizeImportanceVector(impAcc, features);
    } else {
      const tree = buildDecisionTree(X_train, y_train, 0, 5, 4, false);
      artifact.treeRoot = tree;

      predictions = X_test.map((x) => Number(predictTree(tree, x)));
      const impAcc = new Array(features.length).fill(0);
      accumulateTreeImportance(tree, impAcc);
      featureImportance = normalizeImportanceVector(impAcc, features);
    }

    let sumSqErr = 0;
    let sumAbsErr = 0;
    const meanActual = y_test.reduce((a, b) => a + b, 0) / (y_test.length || 1);
    let totalVar = 0;

    for (let i = 0; i < y_test.length; i++) {
      const diff = predictions[i] - y_test[i];
      sumAbsErr += Math.abs(diff);
      sumSqErr += diff * diff;
      totalVar += Math.pow(y_test[i] - meanActual, 2);
    }

    const mse = y_test.length > 0 ? sumSqErr / y_test.length : 0;
    const mae = y_test.length > 0 ? sumAbsErr / y_test.length : 0;
    const rmse = Math.sqrt(mse);
    const r2 = totalVar > 0 ? 1 - sumSqErr / totalVar : 0;

    metrics.mse = Math.round(mse * 1000) / 1000;
    metrics.rmse = Math.round(rmse * 1000) / 1000;
    metrics.mae = Math.round(mae * 1000) / 1000;
    metrics.r2 = Math.round(r2 * 1000) / 1000;
  }

  return {
    algorithm,
    taskType,
    features,
    targetColumn,
    metrics,
    featureImportance,
    trainSize: X_train.length,
    testSize: X_test.length,
    artifact,
  };
}

export function trainModel(
  data: Record<string, any>[],
  taskType: MLTaskType,
  algorithm: MLAlgorithm,
  features: string[],
  targetColumn?: string,
  hyperparameters: Record<string, any> = {}
): MLTrainResult {
  const seed = hyperparameters.seed ?? 42;
  const testRatio = hyperparameters.testRatio ?? 0.25;

  const neededCols = targetColumn ? [...features, targetColumn] : features;
  const cleanRows = data.filter((row) =>
    neededCols.every((col) => row[col] !== null && row[col] !== undefined && String(row[col]).trim() !== '') &&
    (taskType !== 'regression' || !targetColumn || parseNumericFeatureOrThrow(row[targetColumn]) !== null)
  );

  if (cleanRows.length < 8) {
    throw new Error(`Insufficient complete rows for ML (${cleanRows.length} found, minimum 8 required).`);
  }

  if (taskType === 'clustering') {
    const { encodedTrain } = fitFeaturesStrictOnTrain(cleanRows, cleanRows, features);
    const scaler = new StandardScaler();
    const X_scaled = scaler.fitTransform(encodedTrain);
    const k = Math.max(2, Math.min(hyperparameters.k || 3, Math.max(2, cleanRows.length - 1)));
    const { centroids, labels, inertia } = trainKMeans(X_scaled, k, 50, seed);
    const sil = computeRealSilhouetteScore(X_scaled, labels);

    const counts: Record<string, number> = {};
    labels.forEach((l) => (counts[`Cluster ${l + 1}`] = (counts[`Cluster ${l + 1}`] || 0) + 1));

    const colStds = features.map((_, j) => {
      const col = X_scaled.map((r) => r[j]);
      const m = col.reduce((a, b) => a + b, 0) / Math.max(1, col.length);
      return Math.sqrt(col.reduce((s, v) => s + Math.pow(v - m, 2), 0) / Math.max(1, col.length - 1));
    });

    const artifact: MLModelArtifact = {
      algorithm,
      taskType,
      features,
      centroids,
      scaler: { means: scaler.means, stds: scaler.stds },
      randomSeed: seed,
    };

    return {
      algorithm,
      taskType,
      features,
      targetColumn: undefined,
      metrics: {
        inertia,
        silhouetteScore: sil,
        clusterCounts: counts,
      },
      featureImportance: normalizeImportanceVector(colStds, features),
      trainSize: X_scaled.length,
      testSize: 0,
      artifact,
    };
  }

  if (!targetColumn) {
    throw new Error(`Target column is required for supervised ${taskType}.`);
  }

  const rawTarget = cleanRows.map((r) => r[targetColumn]);
  const uniqueTargets = Array.from(new Set(rawTarget));
  if (taskType === 'classification' && uniqueTargets.length < 2) {
    throw new Error(`Classification requires at least 2 distinct target classes in "${targetColumn}".`);
  }

  let trainIndices: number[] = [];
  let testIndices: number[] = [];
  const rowIndices = Array.from({ length: cleanRows.length }, (_, i) => i);

  if (taskType === 'classification') {
    const split = stratifiedTrainTestSplit(rowIndices, (idx) => rawTarget[idx], testRatio, seed);
    trainIndices = split.train;
    testIndices = split.test;
  } else {
    const split = trainTestSplit(rowIndices, testRatio, seed);
    trainIndices = split.train;
    testIndices = split.test;
  }

  const trainRows = trainIndices.map((i) => cleanRows[i]);
  const testRows = testIndices.map((i) => cleanRows[i]);

  return fitAndEvaluateOnSplit(
    trainRows,
    testRows,
    taskType,
    algorithm,
    features,
    targetColumn,
    uniqueTargets,
    hyperparameters
  );
}

// --------------------------------------------------------------------------
// 10. STRICT DISJOINT K-FOLD CROSS-VALIDATION (ZERO LEAKAGE)
// --------------------------------------------------------------------------
export function crossValidateModel(
  data: Record<string, any>[],
  taskType: MLTaskType,
  algorithm: MLAlgorithm,
  features: string[],
  targetColumn?: string,
  kFolds = 5,
  seed = 42,
  primaryMetric?: string
): {
  kFolds: number;
  meanMetric: number;
  stdMetric: number;
  metricName: string;
  foldScores: number[];
} {
  const neededCols = targetColumn ? [...features, targetColumn] : features;
  const cleanRows = data.filter((row) =>
    neededCols.every((col) => row[col] !== null && row[col] !== undefined && String(row[col]).trim() !== '') &&
    (taskType !== 'regression' || !targetColumn || parseNumericFeatureOrThrow(row[targetColumn]) !== null)
  );

  const n = cleanRows.length;
  const effFolds = Math.max(2, Math.min(kFolds, Math.floor(n / 2)));
  const rawTarget = targetColumn ? cleanRows.map((r) => r[targetColumn]) : [];
  const uniqueTargets = Array.from(new Set(rawTarget));

  let s = seed;
  const rand = () => {
    s = (1103515245 * s + 12345) % 0x80000000;
    return s / (0x80000000 - 1);
  };

  const folds: number[][] = Array.from({ length: effFolds }, () => []);
  if (taskType === 'classification' && targetColumn) {
    const buckets: Record<string, number[]> = {};
    cleanRows.forEach((r, idx) => {
      const k = String(r[targetColumn]);
      if (!buckets[k]) buckets[k] = [];
      buckets[k].push(idx);
    });
    for (const key of Object.keys(buckets).sort()) {
      const idxs = [...buckets[key]];
      for (let i = idxs.length - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [idxs[i], idxs[j]] = [idxs[j], idxs[i]];
      }
      idxs.forEach((idx, pos) => {
        folds[pos % effFolds].push(idx);
      });
    }
  } else {
    const allIdx = Array.from({ length: n }, (_, i) => i);
    for (let i = allIdx.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [allIdx[i], allIdx[j]] = [allIdx[j], allIdx[i]];
    }
    allIdx.forEach((idx, pos) => {
      folds[pos % effFolds].push(idx);
    });
  }

  const foldScores: number[] = [];
  for (let k = 0; k < effFolds; k++) {
    const testSet = new Set(folds[k]);
    const trainRows = cleanRows.filter((_, i) => !testSet.has(i));
    const testRows = cleanRows.filter((_, i) => testSet.has(i));
    if (trainRows.length < 3 || testRows.length === 0) continue;

    const evaluated = fitAndEvaluateOnSplit(
      trainRows,
      testRows,
      taskType,
      algorithm,
      features,
      targetColumn,
      uniqueTargets,
      { seed: seed + k }
    );

    let score = 0;
    if (taskType === 'classification') {
      if (primaryMetric === 'accuracy') score = evaluated.metrics.accuracy ?? 0;
      else if (primaryMetric === 'roc_auc') score = evaluated.metrics.rocAuc ?? 0.5;
      else if (primaryMetric === 'balanced_accuracy') score = evaluated.metrics.balancedAccuracy ?? 0;
      else if (primaryMetric === 'log_loss') score = evaluated.metrics.logLoss ?? 0;
      else score = evaluated.metrics.f1Score ?? evaluated.metrics.accuracy ?? 0;
    } else {
      if (primaryMetric === 'rmse') score = evaluated.metrics.rmse ?? 0;
      else if (primaryMetric === 'mae') score = evaluated.metrics.mae ?? 0;
      else if (primaryMetric === 'mse') score = evaluated.metrics.mse ?? 0;
      else score = evaluated.metrics.r2 ?? 0;
    }
    foldScores.push(score);
  }

  const mean = foldScores.length > 0 ? foldScores.reduce((a, b) => a + b, 0) / foldScores.length : 0;
  const variance =
    foldScores.length > 1
      ? foldScores.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / (foldScores.length - 1)
      : 0;
  const std = Math.sqrt(variance);

  return {
    kFolds: effFolds,
    meanMetric: Math.round(mean * 1000) / 1000,
    stdMetric: Math.round(std * 1000) / 1000,
    metricName: primaryMetric || (taskType === 'classification' ? 'F1-Score' : 'R-Squared'),
    foldScores: foldScores.map((s) => Math.round(s * 1000) / 1000),
  };
}

// --------------------------------------------------------------------------
// 11. MODEL COMPARISON LEADERBOARD BENCHMARK
// --------------------------------------------------------------------------
export function runModelComparison(
  data: Record<string, any>[],
  taskType: MLTaskType,
  features: string[],
  targetColumn?: string,
  seed = 42
): ModelComparisonLeaderboardItem[] {
  const algorithms: { id: MLAlgorithm; name: string }[] =
    taskType === 'classification'
      ? [
          { id: 'logistic_regression', name: 'Logistic Regression' },
          { id: 'random_forest', name: 'Random Forest' },
          { id: 'decision_tree', name: 'Decision Tree (CART)' },
          { id: 'naive_bayes', name: 'Gaussian Naive Bayes' },
          { id: 'knn', name: 'K-Nearest Neighbors' },
          { id: 'svm', name: 'Support Vector Machine' },
        ]
      : [
          { id: 'linear_regression', name: 'Linear Regression (OLS)' },
          { id: 'ridge_regression', name: 'Ridge Regression (L2)' },
          { id: 'random_forest', name: 'Random Forest Regressor' },
          { id: 'decision_tree', name: 'Decision Tree Regressor' },
          { id: 'knn', name: 'KNN Regressor' },
          { id: 'svm', name: 'Support Vector Regressor' },
        ];

  const results: ModelComparisonLeaderboardItem[] = [];

  for (const algo of algorithms) {
    const t0 = Date.now();
    try {
      const trainRes = trainModel(data, taskType, algo.id, features, targetColumn, { seed });
      const trainTimeMs = Date.now() - t0;
      const primaryMetric = taskType === 'classification' ? 'Accuracy' : 'R²';
      const primaryScore =
        taskType === 'classification'
          ? (trainRes.metrics.accuracy ?? 0)
          : (trainRes.metrics.r2 ?? 0);

      results.push({
        algorithm: algo.id,
        name: algo.name,
        taskType,
        primaryMetric,
        primaryScore,
        metrics: trainRes.metrics,
        trainTimeMs,
      });
    } catch (e) {
      console.error(`Comparison error for ${algo.id}:`, e);
    }
  }

  results.sort((a, b) => b.primaryScore - a.primaryScore);
  return results;
}

// --------------------------------------------------------------------------
// 12. LIVE MODEL INFERENCE
// --------------------------------------------------------------------------
export function predictSample(
  artifact: MLModelArtifact,
  inputValues: Record<string, any>
): { prediction: any; confidence?: number; explanation?: string } {
  const { features, scaler, algorithm, taskType, categoricalMappings, numericMedians } = artifact;

  const normX = features.map((f, i) => {
    const rawVal = inputValues?.[f];
    let encodedVal: number;
    if (categoricalMappings?.[f]) {
      const key = rawVal === null || rawVal === undefined ? '' : String(rawVal).trim();
      encodedVal = key in categoricalMappings[f] ? categoricalMappings[f][key] : -1;
    } else {
      const parsed = parseNumericFeatureOrThrow(rawVal);
      encodedVal = parsed !== null ? parsed : (numericMedians?.[i] ?? 0);
    }
    const mean = scaler?.means?.[i] ?? 0;
    const std = scaler?.stds?.[i] || 1;
    return (encodedVal - mean) / std;
  });

  if (taskType === 'clustering' && artifact.centroids) {
    let minDist = Infinity;
    let best = 0;
    artifact.centroids.forEach((c, idx) => {
      let d = 0;
      for (let f = 0; f < c.length; f++) d += Math.pow(normX[f] - c[f], 2);
      if (d < minDist) {
        minDist = d;
        best = idx;
      }
    });
    return {
      prediction: `Cluster ${best + 1}`,
      confidence: Math.round((1 / (1 + minDist)) * 100) / 100,
      explanation: `Assigned to Cluster ${best + 1} with centroid Euclidean distance ${minDist.toFixed(3)}.`,
    };
  }

  if (taskType === 'classification') {
    const K = artifact.classes?.length || 2;
    if ((algorithm === 'logistic_regression' || algorithm === 'svm') && artifact.multiclassModels?.length) {
      const scores = artifact.multiclassModels.map((m) => {
        let z = m.bias;
        for (let i = 0; i < normX.length; i++) z += (m.weights[i] || 0) * normX[i];
        return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      });
      const sum = scores.reduce((a, b) => a + b, 0) || 1;
      const probs = scores.map((s) => s / sum);
      let bestIdx = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
      const classLabel = artifact.classes?.[bestIdx] ?? bestIdx;
      return {
        prediction: classLabel,
        confidence: Math.round(probs[bestIdx] * 100) / 100,
        explanation: `Multiclass linear margin evaluated ${K} one-vs-rest hyperplanes (${(probs[bestIdx] * 100).toFixed(1)}% probability).`,
      };
    }

    if (algorithm === 'logistic_regression' && artifact.weights && artifact.bias !== undefined) {
      let z = artifact.bias;
      for (let i = 0; i < normX.length; i++) z += artifact.weights[i] * normX[i];
      const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const predIdx = prob >= 0.5 ? 1 : 0;
      const classLabel = artifact.classes?.[predIdx] ?? (predIdx === 1 ? 'Positive' : 'Negative');
      return {
        prediction: classLabel,
        confidence: Math.round((predIdx === 1 ? prob : 1 - prob) * 100) / 100,
        explanation: `Calculated logistic logit z = ${z.toFixed(2)}, class probability = ${(prob * 100).toFixed(1)}%.`,
      };
    }

    if (algorithm === 'svm' && artifact.weights && artifact.bias !== undefined) {
      let z = artifact.bias;
      for (let i = 0; i < normX.length; i++) z += artifact.weights[i] * normX[i];
      const prob = 1 / (1 + Math.exp(-Math.max(-18, Math.min(18, z * 1.5))));
      const predIdx = z >= 0 ? 1 : 0;
      const classLabel = artifact.classes?.[predIdx] ?? (predIdx === 1 ? 'Positive' : 'Negative');
      return {
        prediction: classLabel,
        confidence: Math.round((predIdx === 1 ? prob : 1 - prob) * 100) / 100,
        explanation: `SVM decision boundary signed margin = ${z.toFixed(3)}.`,
      };
    }

    if (algorithm === 'knn' && artifact.knnTrainX && artifact.knnTrainY) {
      const out = predictKNNSingle(normX, artifact.knnTrainX, artifact.knnTrainY, artifact.knnK || 5, true, K);
      const classLabel = artifact.classes?.[out.prediction] ?? out.prediction;
      return {
        prediction: classLabel,
        confidence: Math.round((out.classProbs[out.prediction] || 0.5) * 100) / 100,
        explanation: `Distance-weighted ${artifact.knnK || 5}-NN local neighborhood vote assigned "${classLabel}".`,
      };
    }

    if (algorithm === 'random_forest' && artifact.forestTrees) {
      const voteProbs = new Array(K).fill(0);
      artifact.forestTrees.forEach((t) => {
        const leaf = predictTreeLeaf(t, normX);
        const cls = Number(leaf.prediction);
        if (leaf.classProbs) {
          for (let c = 0; c < K; c++) voteProbs[c] += (leaf.classProbs[String(c)] ?? 0) / artifact.forestTrees!.length;
        } else if (cls >= 0 && cls < K) {
          voteProbs[cls] += 1 / artifact.forestTrees!.length;
        }
      });
      let winnerIdx = 0;
      for (let c = 1; c < K; c++) if (voteProbs[c] > voteProbs[winnerIdx]) winnerIdx = c;
      const classLabel = artifact.classes?.[winnerIdx] ?? winnerIdx;
      return {
        prediction: classLabel,
        confidence: Math.round(voteProbs[winnerIdx] * 100) / 100,
        explanation: `Random Forest probability consensus across ${artifact.forestTrees.length} ensemble trees: ${(voteProbs[winnerIdx] * 100).toFixed(1)}% for ${classLabel}.`,
      };
    }

    if (algorithm === 'naive_bayes' && artifact.classPriors && artifact.classMeans && artifact.classVars) {
      const nb = {
        classPriors: artifact.classPriors,
        classMeans: artifact.classMeans,
        classVars: artifact.classVars,
        classes: (artifact.classes || [0, 1]).map((_, i) => i),
      };
      const res = predictGaussianNaiveBayes(normX, nb);
      const classLabel = artifact.classes?.[res.pred] ?? res.pred;
      return {
        prediction: classLabel,
        confidence: Math.round(res.proba * 100) / 100,
        explanation: `Gaussian Naive Bayes calculated posterior likelihood with probability ${(res.proba * 100).toFixed(1)}%.`,
      };
    }

    if (artifact.treeRoot) {
      const leaf = predictTreeLeaf(artifact.treeRoot, normX);
      const pred = leaf.prediction;
      const classLabel = artifact.classes?.[Number(pred)] ?? pred;
      const conf = leaf.classProbs?.[String(pred)] ?? 0.5;
      return {
        prediction: classLabel,
        confidence: Math.round(conf * 100) / 100,
        explanation: `Traversed decision tree to leaf node (empirical leaf confidence ${(conf * 100).toFixed(1)}%).`,
      };
    }
  }

  if (taskType === 'regression') {
    if (algorithm === 'knn' && artifact.knnTrainX && artifact.knnTrainY) {
      const out = predictKNNSingle(normX, artifact.knnTrainX, artifact.knnTrainY, artifact.knnK || 5, false);
      return {
        prediction: Math.round(out.prediction * 1000) / 1000,
        explanation: `Distance-weighted ${artifact.knnK || 5}-NN local regression interpolation: y = ${out.prediction.toFixed(3)}.`,
      };
    }
    if (algorithm === 'random_forest' && artifact.forestTrees && artifact.forestTrees.length > 0) {
      const preds = artifact.forestTrees.map((t) => Number(predictTree(t, normX)));
      const avg = preds.reduce((a, b) => a + b, 0) / preds.length;
      return {
        prediction: Math.round(avg * 1000) / 1000,
        explanation: `Random Forest regression ensemble mean across ${artifact.forestTrees.length} decision trees: y = ${avg.toFixed(3)}.`,
      };
    }
    if (artifact.weights && artifact.bias !== undefined) {
      let val = artifact.bias;
      for (let i = 0; i < normX.length; i++) val += artifact.weights[i] * normX[i];
      return {
        prediction: Math.round(val * 1000) / 1000,
        explanation: `Evaluated linear model function: f(X) = ${val.toFixed(3)}.`,
      };
    }
    if (artifact.treeRoot) {
      const pred = predictTree(artifact.treeRoot, normX);
      return {
        prediction: Math.round(Number(pred) * 1000) / 1000,
        explanation: `Traversed regression tree to leaf prediction.`,
      };
    }
  }

  return { prediction: 'N/A', explanation: 'Model artifact not initialized.' };
}
