/**
 * Shared canonical target column selection & scoring utility.
 * Ensures dataset profiling, AutoML target detection, figure generation,
 * and report generation agree on the primary target variable without
 * matching accidental substrings like "outcome" inside "poutcome" or "y" inside "day_of_week".
 */

export const CANONICAL_EXACT_TARGET_HINTS = new Set([
  'y',
  'target',
  'label',
  'class',
  'diagnosis',
  'survived',
  'is_fraud',
  'fraud',
  'subscribed',
  'churn',
  'responder',
  'malignant',
  'medv',
  'species',
  'variety',
]);

export const SECONDARY_EXACT_TARGET_HINTS = new Set([
  'outcome',
  'status',
  'default',
  'price',
  'value',
  'magnitude',
  'mag',
  'temp',
  'temperature',
  'precipitation',
  'rain',
  'sales',
  'demand',
  'score',
  'disease',
  'risk',
]);

const ID_EXCLUSION_RE = /^(id|uuid|index|row_id|record_id|patient_id|sample_id|unnamed:\s*0)$/i;

export interface TargetCandidateInput {
  name: string;
  type?: string;
  inferredType?: string;
  uniqueCount?: number;
  missingPct?: number;
  missingPercent?: number;
  isConstant?: boolean;
}

export function scoreTargetColumnCandidate(
  col: TargetCandidateInput,
  index: number,
  totalCols: number,
  preferredTargetName?: string | null
): { score: number; reasons: string[] } {
  const lower = col.name.toLowerCase().trim();
  const cType = (col.inferredType || col.type || '').toLowerCase();
  const uniqueCount = typeof col.uniqueCount === 'number' ? col.uniqueCount : undefined;
  const missingPct =
    typeof col.missingPct === 'number'
      ? col.missingPct
      : typeof col.missingPercent === 'number'
        ? col.missingPercent
        : 0;

  if (col.isConstant || (uniqueCount !== undefined && uniqueCount < 2)) {
    return { score: -999, reasons: ['Constant column'] };
  }
  if (preferredTargetName && lower === preferredTargetName.toLowerCase().trim()) {
    return { score: 250, reasons: ['Matches saved model or user-confirmed target column'] };
  }
  if (ID_EXCLUSION_RE.test(lower) || cType === 'identifier' || cType === 'datetime' || cType === 'text') {
    return { score: -500, reasons: ['Identifier, datetime, or free-text column'] };
  }

  let score = 30;
  const reasons: string[] = [];
  const tokens = lower.split(/[_\-.\s]+/).filter((t) => t.length > 1);

  if (CANONICAL_EXACT_TARGET_HINTS.has(lower)) {
    score += 70;
    reasons.push('Matches canonical target variable name');
  } else if (SECONDARY_EXACT_TARGET_HINTS.has(lower)) {
    score += 38;
    reasons.push('Matches domain outcome naming convention');
  } else if (tokens.some((t) => CANONICAL_EXACT_TARGET_HINTS.has(t) || SECONDARY_EXACT_TARGET_HINTS.has(t))) {
    score += 22;
    reasons.push('Matches tokenized target naming pattern');
  }

  if (totalCols > 1 && index === totalCols - 1) {
    score += 22;
    reasons.push('Located in final table column (conventional target position)');
  }

  if (cType === 'binary' || uniqueCount === 2) {
    score += 14;
    reasons.push('Binary outcome column (2 classes)');
  } else if (cType === 'categorical' && (uniqueCount === undefined || (uniqueCount >= 2 && uniqueCount <= 12))) {
    score += 8;
    reasons.push(uniqueCount ? `${uniqueCount} outcome classes` : 'Low-cardinality categorical outcome');
  }

  if (missingPct < 5) {
    score += 6;
  } else {
    score -= Math.min(25, missingPct * 0.5);
  }

  return { score, reasons };
}

export function pickBestTargetColumn<T extends TargetCandidateInput>(
  cols: T[],
  options?: {
    preferredTarget?: string | null;
    allowedTypes?: string[];
    maxUniqueForCategorical?: number;
  }
): T | null {
  if (!Array.isArray(cols) || cols.length === 0) return null;
  const allowed = options?.allowedTypes ? new Set(options.allowedTypes.map((t) => t.toLowerCase())) : null;
  const maxUniq = options?.maxUniqueForCategorical ?? 20;

  let best: T | null = null;
  let bestScore = -Infinity;

  cols.forEach((col, idx) => {
    const cType = (col.inferredType || col.type || '').toLowerCase();
    if (allowed && !allowed.has(cType)) return;
    if ((cType === 'categorical' || cType === 'binary') && typeof col.uniqueCount === 'number' && col.uniqueCount > maxUniq) {
      return;
    }
    const { score } = scoreTargetColumnCandidate(col, idx, cols.length, options?.preferredTarget);
    if (score > bestScore) {
      bestScore = score;
      best = col;
    }
  });

  return bestScore > -100 ? best : null;
}
