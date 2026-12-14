import { NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import { readDatasetFileWithMeta } from '@/lib/local-storage';
import {
  isMissingCell,
  parseStrictNumber,
  runDistributionAnalysis,
  runIndependentTTest,
  runPairedTTest,
  runOneWayANOVA,
  runRepeatedMeasuresANOVA,
  runMannWhitneyUTest,
  runWilcoxonSignedRank,
  runKruskalWallis,
  runChiSquareTest,
  runFisherExactTest,
  runCorrelation,
  runCorrelationMatrix,
  runLinearRegression,
  runMultipleLinearRegression,
  runLogisticRegressionStats,
} from '@/lib/stats-engine';

function extractNumericVector(rows: Record<string, any>[], col: string) {
  const values: number[] = [];
  let missingCount = 0;
  for (const r of rows) {
    const n = parseStrictNumber(r[col]);
    if (n !== null) {
      values.push(n);
    } else {
      missingCount++;
    }
  }
  return { values, missingCount };
}

function extractPairedNumeric(rows: Record<string, any>[], colA: string, colB: string) {
  const x: number[] = [];
  const y: number[] = [];
  let excludedCount = 0;
  for (const r of rows) {
    const a = parseStrictNumber(r[colA]);
    const b = parseStrictNumber(r[colB]);
    if (a !== null && b !== null) {
      x.push(a);
      y.push(b);
    } else {
      excludedCount++;
    }
  }
  return { x, y, excludedCount };
}

function extractGroups(rows: Record<string, any>[], valueCol: string, groupCol: string) {
  const groupObj: Record<string, number[]> = {};
  let excludedCount = 0;
  for (const r of rows) {
    if (isMissingCell(r[groupCol])) {
      excludedCount++;
      continue;
    }
    const val = parseStrictNumber(r[valueCol]);
    if (val === null) {
      excludedCount++;
      continue;
    }
    const g = String(r[groupCol]).trim();
    if (!groupObj[g]) groupObj[g] = [];
    groupObj[g].push(val);
  }
  const groupNames = Object.keys(groupObj).filter((k) => groupObj[k].length > 0).sort();
  return { groupObj, groupNames, excludedCount };
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      projectId,
      datasetId,
      analysisType,
      columns = [],
      groupColumn,
      parameters = { alpha: 0.05, postHocMethod: 'tukey', equalVarAssumed: false },
      title,
      save = true,
    } = body;

    if (!datasetId || typeof datasetId !== 'string') {
      return NextResponse.json({ error: 'datasetId is required' }, { status: 400 });
    }

    const meta = readDatasetFileWithMeta(datasetId, 50000, 2500000);
    const rows = meta.rows;
    if (!rows || rows.length === 0) {
      return NextResponse.json({ error: 'Dataset is empty or file not found on disk' }, { status: 400 });
    }

    const rawAlpha = Number(parameters?.alpha);
    const alpha = Number.isFinite(rawAlpha) && rawAlpha > 0 && rawAlpha < 1 ? rawAlpha : 0.05;
    let results: any = {};
    let interpretation = '';

    const runComputation = (): { results: any; interpretation: string } | NextResponse => {
      switch (analysisType) {
        // 1. Descriptive Statistics & Distribution Analysis
        case 'descriptive':
        case 'distribution':
        case 'frequency': {
          const col = columns[0];
          if (!col) {
            return NextResponse.json({ error: 'Select a variable column for descriptive analysis.' }, { status: 400 });
          }
          const { values, missingCount } = extractNumericVector(rows, col);
          if (values.length > 0 && values.length >= rows.length * 0.3) {
            const dist = runDistributionAnalysis(values, missingCount, col);
            return {
              results: {
                ...dist.descriptive,
                variableName: col,
                normalityTest: dist.normalityTest,
                histogram: dist.histogram,
                kde: dist.kde,
                boxPlot: dist.boxPlot,
                pValue: dist.pValue,
                significant: dist.significant,
                clinicalSignificance: dist.clinicalSignificance,
                apaString: dist.apaString,
                missingExcluded: missingCount,
              },
              interpretation: dist.apaString,
            };
          }
          // Categorical frequency summary fallback
          const freqMap: Record<string, number> = {};
          let catMissing = 0;
          for (const r of rows) {
            if (isMissingCell(r[col])) {
              catMissing++;
              continue;
            }
            const k = String(r[col]).trim();
            freqMap[k] = (freqMap[k] || 0) + 1;
          }
          const entries = Object.entries(freqMap).sort((a, b) => b[1] - a[1]);
          const validN = rows.length - catMissing;
          if (validN === 0) {
            return NextResponse.json({ error: `Column "${col}" contains no non-missing values.` }, { status: 400 });
          }
          const top = entries[0];
          const interp = `Categorical frequency profile for ${col} (N = ${validN}, ${entries.length} unique categories${catMissing > 0 ? `, ${catMissing} missing` : ''}): Modal category "${top[0]}" (n = ${top[1]}, ${((top[1] / validN) * 100).toFixed(1)}%).`;
          return {
            results: {
              variableName: col,
              count: validN,
              missingCount: catMissing,
              uniqueCount: entries.length,
              frequencies: entries.map(([category, count]) => ({
                category,
                count,
                percentage: Math.round((count / validN) * 1000) / 10,
              })),
              apaString: interp,
            },
            interpretation: interp,
          };
        }

        // 2. Student's t-test (Equal Variance Assumed) & Welch's t-test
        case 'student_ttest':
        case 'welch_ttest':
        case 'ttest_ind': {
          const valueCol = columns[0];
          if (!valueCol) {
            return NextResponse.json({ error: 'Numeric outcome column is required for independent t-test.' }, { status: 400 });
          }
          if (!groupColumn) {
            return NextResponse.json({ error: 'Grouping column is required for independent t-test.' }, { status: 400 });
          }
          const { groupObj, groupNames, excludedCount } = extractGroups(rows, valueCol, groupColumn);
          if (groupNames.length !== 2) {
            return NextResponse.json(
              {
                error: `Independent t-test requires exactly 2 cohorts in "${groupColumn}" (found ${groupNames.length}: ${groupNames.slice(0, 5).join(', ')}). Use One-Way ANOVA or Kruskal–Wallis for 3+ groups.`,
              },
              { status: 400 }
            );
          }
          const equalVar = analysisType === 'student_ttest' ? true : analysisType === 'ttest_ind' ? Boolean(parameters?.equalVarAssumed) : false;
          const res = runIndependentTTest(groupObj[groupNames[0]], groupObj[groupNames[1]], equalVar, alpha);
          return {
            results: { ...res, group1Name: groupNames[0], group2Name: groupNames[1], excludedCount },
            interpretation: res.apaString,
          };
        }

        // 3. Paired Samples t-test
        case 'ttest_paired': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two numerical columns are required for paired t-test (Var 1 & Var 2).' }, { status: 400 });
          }
          const { x: before, y: after, excludedCount } = extractPairedNumeric(rows, columns[0], columns[1]);
          const res = runPairedTTest(before, after, alpha);
          return {
            results: { ...res, var1Name: columns[0], var2Name: columns[1], excludedCount },
            interpretation: res.apaString,
          };
        }

        // 4. One-Way ANOVA with Post-Hoc
        case 'anova_oneway': {
          const valueCol = columns[0];
          if (!valueCol) {
            return NextResponse.json({ error: 'Numeric outcome column is required for One-Way ANOVA.' }, { status: 400 });
          }
          if (!groupColumn) {
            return NextResponse.json({ error: 'Grouping factor column is required for ANOVA.' }, { status: 400 });
          }
          const { groupObj, groupNames, excludedCount } = extractGroups(rows, valueCol, groupColumn);
          if (groupNames.length < 2) {
            return NextResponse.json(
              { error: `One-Way ANOVA requires at least 2 distinct cohorts in "${groupColumn}" (found ${groupNames.length}).` },
              { status: 400 }
            );
          }
          const filteredGroups: Record<string, number[]> = {};
          for (const g of groupNames) filteredGroups[g] = groupObj[g];
          const postHocMethod = parameters?.postHocMethod || parameters?.correction || 'tukey';
          const res = runOneWayANOVA(filteredGroups, alpha, postHocMethod);
          return {
            results: { ...res, excludedCount },
            interpretation: res.apaString,
          };
        }

        // 5. Repeated-Measures ANOVA (supports both UI & API aliases)
        case 'anova_rm':
        case 'repeated_measures_anova': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'At least two repeated measurement numeric columns are required.' }, { status: 400 });
          }
          const matrix: number[][] = [];
          let excludedCount = 0;
          for (const r of rows) {
            const parsed = columns.map((col: string) => parseStrictNumber(r[col]));
            if (parsed.every((v: number | null): v is number => v !== null)) {
              matrix.push(parsed);
            } else {
              excludedCount++;
            }
          }
          const res = runRepeatedMeasuresANOVA(matrix, columns, alpha);
          return {
            results: { ...res, excludedCount },
            interpretation: res.apaString,
          };
        }

        // 6. Mann-Whitney U Test
        case 'mann_whitney': {
          const valueCol = columns[0];
          if (!valueCol || !groupColumn) {
            return NextResponse.json({ error: 'Outcome column and grouping column are required for Mann-Whitney U.' }, { status: 400 });
          }
          const { groupObj, groupNames, excludedCount } = extractGroups(rows, valueCol, groupColumn);
          if (groupNames.length !== 2) {
            return NextResponse.json(
              {
                error: `Mann-Whitney U test requires exactly 2 cohorts in "${groupColumn}" (found ${groupNames.length}). Use Kruskal–Wallis H for 3+ cohorts.`,
              },
              { status: 400 }
            );
          }
          const res = runMannWhitneyUTest(groupObj[groupNames[0]], groupObj[groupNames[1]], alpha);
          return {
            results: { ...res, group1Name: groupNames[0], group2Name: groupNames[1], excludedCount },
            interpretation: res.apaString,
          };
        }

        // 7. Wilcoxon Signed-Rank Test (supports both UI & API aliases)
        case 'wilcoxon_signed':
        case 'wilcoxon_signed_rank': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two numerical columns are required for Wilcoxon signed-rank test.' }, { status: 400 });
          }
          const { x: before, y: after, excludedCount } = extractPairedNumeric(rows, columns[0], columns[1]);
          const res = runWilcoxonSignedRank(before, after, alpha);
          return {
            results: { ...res, var1Name: columns[0], var2Name: columns[1], excludedCount },
            interpretation: res.apaString,
          };
        }

        // 8. Kruskal-Wallis H Test
        case 'kruskal_wallis': {
          const valueCol = columns[0];
          if (!valueCol || !groupColumn) {
            return NextResponse.json({ error: 'Outcome column and grouping column are required for Kruskal-Wallis H.' }, { status: 400 });
          }
          const { groupObj, groupNames, excludedCount } = extractGroups(rows, valueCol, groupColumn);
          if (groupNames.length < 2) {
            return NextResponse.json(
              { error: `Kruskal-Wallis test requires at least 2 cohorts in "${groupColumn}" (found ${groupNames.length}).` },
              { status: 400 }
            );
          }
          const filteredGroups: Record<string, number[]> = {};
          for (const g of groupNames) filteredGroups[g] = groupObj[g];
          const res = runKruskalWallis(filteredGroups, alpha);
          return {
            results: { ...res, excludedCount },
            interpretation: res.apaString,
          };
        }

        // 9. Chi-Square Test of Independence
        case 'chi_square': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two categorical columns are required for Chi-Square test.' }, { status: 400 });
          }
          const colA: string[] = [];
          const colB: string[] = [];
          let excludedCount = 0;
          for (const r of rows) {
            if (isMissingCell(r[columns[0]]) || isMissingCell(r[columns[1]])) {
              excludedCount++;
              continue;
            }
            colA.push(String(r[columns[0]]).trim());
            colB.push(String(r[columns[1]]).trim());
          }
          const res = runChiSquareTest(colA, colB, alpha);
          return {
            results: { ...res, rowVariable: columns[0], colVariable: columns[1], excludedCount },
            interpretation: res.apaString,
          };
        }

        // 10. Fisher's Exact Test (strictly 2x2 Contingency)
        case 'fisher_exact': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two binary categorical columns are required for Fisher’s exact test.' }, { status: 400 });
          }
          const pairs: [string, string][] = [];
          let excludedCount = 0;
          for (const r of rows) {
            if (isMissingCell(r[columns[0]]) || isMissingCell(r[columns[1]])) {
              excludedCount++;
              continue;
            }
            pairs.push([String(r[columns[0]]).trim(), String(r[columns[1]]).trim()]);
          }
          const rLabels = Array.from(new Set(pairs.map((p) => p[0]))).sort();
          const cLabels = Array.from(new Set(pairs.map((p) => p[1]))).sort();
          if (rLabels.length !== 2 || cLabels.length !== 2) {
            return NextResponse.json(
              {
                error: `Fisher's exact test requires a strictly 2×2 contingency table (found ${rLabels.length} × ${cLabels.length}). Use Chi-square test of independence for larger tables.`,
              },
              { status: 400 }
            );
          }
          let a = 0, b = 0, c = 0, d = 0;
          for (const [rv, cv] of pairs) {
            if (rv === rLabels[0] && cv === cLabels[0]) a++;
            else if (rv === rLabels[0] && cv === cLabels[1]) b++;
            else if (rv === rLabels[1] && cv === cLabels[0]) c++;
            else if (rv === rLabels[1] && cv === cLabels[1]) d++;
          }
          const res = runFisherExactTest(a, b, c, d, alpha);
          return {
            results: { ...res, labels: { rows: rLabels, cols: cLabels }, excludedCount },
            interpretation: res.apaString,
          };
        }

        // 11. Pearson & Spearman Correlation (Pairwise)
        case 'pearson_corr':
        case 'spearman_corr': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two numerical columns are required for correlation.' }, { status: 400 });
          }
          const { x, y, excludedCount } = extractPairedNumeric(rows, columns[0], columns[1]);
          const method = analysisType === 'spearman_corr' ? 'spearman' : 'pearson';
          const res = runCorrelation(x, y, method, alpha);
          const regPreview = x.length >= 3 && new Set(x).size > 1 ? runLinearRegression(x, y, alpha) : null;
          const stepSample = Math.max(1, Math.floor(x.length / 250));
          const scatterPoints = [];
          for (let i = 0; i < x.length; i += stepSample) {
            scatterPoints.push({ x: x[i], y: y[i] });
          }
          return {
            results: {
              ...res,
              xVariable: columns[0],
              yVariable: columns[1],
              scatterPoints,
              slope: regPreview?.slope,
              intercept: regPreview?.intercept,
              equation: regPreview?.equation,
              excludedCount,
            },
            interpretation: res.apaString,
          };
        }

        // 12. Multi-Variable Correlation Matrix
        case 'correlation_matrix': {
          const allKeys = Object.keys(rows[0] || {});
          const candidateCols =
            Array.isArray(columns) && columns.length >= 2
              ? columns
              : allKeys.slice(0, 15);
          const method = parameters?.correlationMethod === 'spearman' ? 'spearman' : 'pearson';
          const corrMethod = parameters?.correction || parameters?.postHocMethod || 'fdr_bh';
          const res = runCorrelationMatrix(rows, candidateCols, method, alpha, corrMethod);
          return {
            results: res,
            interpretation: res.apaString,
          };
        }

        // 13. Simple Linear Regression (OLS)
        case 'linear_regression': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'Two numerical columns (X predictor and Y outcome) are required.' }, { status: 400 });
          }
          const { x, y, excludedCount } = extractPairedNumeric(rows, columns[0], columns[1]);
          const res = runLinearRegression(x, y, alpha);
          const stepSample = Math.max(1, Math.floor(res.residuals.length / 300));
          const sampledResiduals = res.residuals.filter((_, idx) => idx % stepSample === 0);
          return {
            results: {
              ...res,
              residuals: sampledResiduals,
              totalPoints: res.residuals.length,
              predictor: columns[0],
              outcome: columns[1],
              excludedCount,
            },
            interpretation: res.apaString,
          };
        }

        // 14. Multiple Linear Regression (OLS)
        case 'multiple_linear_regression': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'At least one predictor column and one numerical dependent outcome column are required.' }, { status: 400 });
          }
          const targetCol = columns[columns.length - 1];
          const predCols = columns.slice(0, columns.length - 1);

          const cleanX: number[][] = [];
          const cleanY: number[] = [];
          let excludedCount = 0;

          for (const r of rows) {
            const py = parseStrictNumber(r[targetCol]);
            const px = predCols.map((c: string) => parseStrictNumber(r[c]));
            if (py !== null && px.every((v: number | null): v is number => v !== null)) {
              cleanX.push(px);
              cleanY.push(py);
            } else {
              excludedCount++;
            }
          }

          const res = runMultipleLinearRegression(cleanX, cleanY, predCols, alpha);
          return {
            results: { ...res, targetVariable: targetCol, predictors: predCols, excludedCount },
            interpretation: res.apaString,
          };
        }

        // 15. Logistic Regression Stats
        case 'logistic_regression': {
          if (columns.length < 2) {
            return NextResponse.json({ error: 'At least one numeric predictor and one binary outcome column are required.' }, { status: 400 });
          }
          const targetCol = columns[columns.length - 1];
          const predCols = columns.slice(0, columns.length - 1);

          const cleanRows: { px: number[]; targetRaw: string }[] = [];
          let excludedCount = 0;
          for (const r of rows) {
            if (isMissingCell(r[targetCol])) {
              excludedCount++;
              continue;
            }
            const px = predCols.map((c: string) => parseStrictNumber(r[c]));
            if (px.every((v: number | null): v is number => v !== null)) {
              cleanRows.push({ px, targetRaw: String(r[targetCol]).trim() });
            } else {
              excludedCount++;
            }
          }

          const targetVals = Array.from(new Set(cleanRows.map((cr) => cr.targetRaw))).sort();
          if (targetVals.length !== 2) {
            return NextResponse.json(
              { error: `Binary outcome required for logistic regression. Found ${targetVals.length} classes in "${targetCol}": ${targetVals.join(', ')}` },
              { status: 400 }
            );
          }

          const X = cleanRows.map((cr) => cr.px);
          const y = cleanRows.map((cr) => (cr.targetRaw === targetVals[1] ? 1 : 0));

          const res = runLogisticRegressionStats(X, y, predCols, alpha);
          return {
            results: {
              ...res,
              targetVariable: targetCol,
              positiveClass: targetVals[1],
              negativeClass: targetVals[0],
              classes: targetVals,
              excludedCount,
            },
            interpretation: res.apaString,
          };
        }

        default:
          return NextResponse.json({ error: `Unsupported analysis type: ${analysisType}` }, { status: 400 });
      }
    };

    const computed = runComputation();
    if (computed instanceof NextResponse) {
      return computed;
    }

    results = computed.results;
    interpretation = computed.interpretation;
    if (meta.truncated) {
      results.truncatedWarning = `Dataset exceeds in-memory statistical cap (${meta.rows.length} of ${meta.totalRows} rows analyzed).`;
    }

    let savedRecord = null;
    if (save && projectId) {
      const projectCheck = await ensureProjectExists(projectId);
      if (!projectCheck.exists) {
        return NextResponse.json({ error: 'Project not found' }, { status: 404 });
      }
      const dsExists = await prisma.dataset.findUnique({ where: { id: datasetId }, select: { id: true } });
      savedRecord = await prisma.statisticalAnalysis.create({
        data: {
          projectId,
          datasetId: dsExists ? datasetId : null,
          title: title || `${analysisType.toUpperCase().replace(/_/g, ' ')} on ${columns.join(', ')}`,
          analysisType,
          selectedColumns: JSON.stringify(columns),
          groupColumn: groupColumn || null,
          parameters: JSON.stringify(parameters),
          results: JSON.stringify(results),
          interpretation,
        },
      });
    }

    return NextResponse.json({
      success: true,
      analysis: savedRecord,
      analysisType,
      results,
      interpretation,
    });
  } catch (error: any) {
    console.error('Error running statistical analysis:', error);
    const msg = error?.message || 'Statistical computation failed';
    const isClientError =
      /requires|insufficient|zero variance|singular|binary|collinear|at least|empty|cannot/i.test(msg);
    return NextResponse.json({ error: msg }, { status: isClientError ? 400 : 500 });
  }
}
