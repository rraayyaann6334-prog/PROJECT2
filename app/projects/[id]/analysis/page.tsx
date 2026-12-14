'use client';

import React, { useEffect, useState } from 'react';
import { useParams } from 'next/navigation';
import Link from 'next/link';
import {
  Calculator,
  Sparkles,
  AlertCircle,
  AlertTriangle,
  Copy,
  Check,
  BookOpen,
  ArrowRight,
  Trash2,
} from 'lucide-react';
import { recommendStatisticalAnalysis } from '@/lib/stats-engine';
import { ColumnMetadata } from '@/lib/data-processor';

function fmtP(val: unknown): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return 'N/A';
  if (val < 0.0001) return val === 0 ? '< .0001' : val.toExponential(2);
  return val.toFixed(4);
}

function fmtNum(val: unknown): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return 'N/A';
  return String(val);
}

function DistributionCharts({ results }: { results: any }) {
  const bins: { label: string; count: number; density: number; binStart: number; binEnd: number }[] =
    Array.isArray(results?.histogram) ? results.histogram : [];
  const kde: { x: number; y: number }[] = Array.isArray(results?.kde) ? results.kde : [];
  const box = results?.boxPlot;

  if (bins.length === 0 && !box) return null;

  const width = 560;
  const height = 210;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));

  const minX = bins.length > 0 ? bins[0].binStart : 0;
  const maxX = bins.length > 0 ? bins[bins.length - 1].binEnd : 1;
  const spanX = maxX - minX || 1;
  const maxKdeY = Math.max(1e-9, ...kde.map((p) => p.y));

  const kdePath =
    kde.length > 1 && maxX > minX
      ? kde
          .map((pt, idx) => {
            const xPx = padL + ((pt.x - minX) / spanX) * plotW;
            const yPx = padT + plotH - (pt.y / maxKdeY) * (plotH * 0.9);
            return `${idx === 0 ? 'M' : 'L'} ${Math.max(padL, Math.min(width - padR, xPx)).toFixed(1)} ${yPx.toFixed(1)}`;
          })
          .join(' ')
      : '';

  return (
    <div className="space-y-4">
      {bins.length > 0 && (
        <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
          <div className="flex items-center justify-between text-[10px] font-mono font-semibold text-neutral-600 uppercase">
            <span>DISTRIBUTION HISTOGRAM &amp; GAUSSIAN KDE DENSITY</span>
            <span>{results.variableName || 'Variable'} (N = {results.count})</span>
          </div>
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto bg-white rounded-lg border border-neutral-200">
            {[0, 0.5, 1].map((frac, idx) => {
              const y = padT + plotH * (1 - frac);
              return (
                <g key={idx}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E5E5E5" strokeDasharray="3 3" />
                  <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9" fill="#737373" fontFamily="monospace">
                    {Math.round(maxCount * frac)}
                  </text>
                </g>
              );
            })}
            {bins.map((b, i) => {
              const barW = plotW / bins.length;
              const barH = (b.count / maxCount) * plotH;
              const x = padL + i * barW + 1;
              const y = padT + plotH - barH;
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={y}
                    width={Math.max(2, barW - 2)}
                    height={Math.max(1, barH)}
                    fill="#D4D4D4"
                    stroke="#0A0A0A"
                    strokeWidth="0.75"
                  >
                    <title>{`${b.label}: ${b.count} obs`}</title>
                  </rect>
                </g>
              );
            })}
            {kdePath && (
              <path d={kdePath} fill="none" stroke="#0A0A0A" strokeWidth="2" />
            )}
            <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#0A0A0A" strokeWidth="1" />
            <text x={padL} y={height - 10} fontSize="9" fill="#525252" fontFamily="monospace">
              {fmtNum(minX)}
            </text>
            <text x={padL + plotW / 2} y={height - 10} textAnchor="middle" fontSize="9" fill="#525252" fontFamily="monospace">
              {results.variableName || 'Value'}
            </text>
            <text x={width - padR} y={height - 10} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
              {fmtNum(maxX)}
            </text>
          </svg>
        </div>
      )}

      {box && (
        <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
          <div className="flex items-center justify-between text-[10px] font-mono font-semibold text-neutral-600 uppercase">
            <span>FIVE-NUMBER BOX PLOT &amp; IQR OUTLIER FENCES</span>
            <span>Median: {fmtNum(box.median)} • IQR: {fmtNum(results.iqr)}</span>
          </div>
          {(() => {
            const bW = 560;
            const bH = 88;
            const bPadL = 36;
            const bPadR = 24;
            const bSpan = box.max - box.min || 1;
            const scaleX = (v: number) => bPadL + ((v - box.min) / bSpan) * (bW - bPadL - bPadR);
            const yMid = 36;
            return (
              <svg viewBox={`0 0 ${bW} ${bH}`} className="w-full h-auto bg-white rounded-lg border border-neutral-200">
                <line x1={scaleX(box.whiskerLow)} y1={yMid} x2={scaleX(box.q25)} y2={yMid} stroke="#0A0A0A" strokeWidth="1.5" />
                <line x1={scaleX(box.q75)} y1={yMid} x2={scaleX(box.whiskerHigh)} y2={yMid} stroke="#0A0A0A" strokeWidth="1.5" />
                <line x1={scaleX(box.whiskerLow)} y1={yMid - 10} x2={scaleX(box.whiskerLow)} y2={yMid + 10} stroke="#0A0A0A" strokeWidth="1.5" />
                <line x1={scaleX(box.whiskerHigh)} y1={yMid - 10} x2={scaleX(box.whiskerHigh)} y2={yMid + 10} stroke="#0A0A0A" strokeWidth="1.5" />
                <rect
                  x={scaleX(box.q25)}
                  y={yMid - 14}
                  width={Math.max(2, scaleX(box.q75) - scaleX(box.q25))}
                  height={28}
                  fill="#E5E5E5"
                  stroke="#0A0A0A"
                  strokeWidth="1.5"
                />
                <line x1={scaleX(box.median)} y1={yMid - 14} x2={scaleX(box.median)} y2={yMid + 14} stroke="#0A0A0A" strokeWidth="2.5" />
                {Array.isArray(box.outliers) &&
                  box.outliers.map((out: number, idx: number) => (
                    <circle key={idx} cx={scaleX(out)} cy={yMid} r="3" fill="#0A0A0A">
                      <title>{`Outlier: ${out}`}</title>
                    </circle>
                  ))}
                <text x={scaleX(box.min)} y={bH - 12} textAnchor="middle" fontSize="9" fill="#525252" fontFamily="monospace">
                  Min {fmtNum(box.min)}
                </text>
                <text x={scaleX(box.median)} y={14} textAnchor="middle" fontSize="9" fontWeight="bold" fill="#0A0A0A" fontFamily="monospace">
                  Mdn {fmtNum(box.median)}
                </text>
                <text x={scaleX(box.max)} y={bH - 12} textAnchor="middle" fontSize="9" fill="#525252" fontFamily="monospace">
                  Max {fmtNum(box.max)}
                </text>
              </svg>
            );
          })()}
        </div>
      )}
    </div>
  );
}

function RegressionCharts({ results, titleLabel }: { results: any; titleLabel?: string }) {
  const residuals: any[] = Array.isArray(results?.residuals) ? results.residuals : [];
  const scatter: any[] = Array.isArray(results?.scatterPoints)
    ? results.scatterPoints
    : residuals.map((r) => ({ x: r.x ?? r.predicted ?? 0, y: r.y ?? r.actual ?? 0 }));

  if (scatter.length < 2) return null;

  const w = 540;
  const h = 210;
  const pL = 48;
  const pR = 16;
  const pT = 18;
  const pB = 34;
  const pw = w - pL - pR;
  const ph = h - pT - pB;

  const xs = scatter.map((pt) => Number(pt.x)).filter(Number.isFinite);
  const ys = scatter.map((pt) => Number(pt.y)).filter(Number.isFinite);
  if (xs.length < 2 || ys.length < 2) return null;

  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const sx = (v: number) => pL + ((v - minX) / spanX) * pw;
  const sy = (v: number) => pT + ph - ((v - minY) / spanY) * ph;

  const hasLine = typeof results?.slope === 'number' && typeof results?.intercept === 'number';
  const lineY1 = hasLine ? results.slope * minX + results.intercept : 0;
  const lineY2 = hasLine ? results.slope * maxX + results.intercept : 0;

  return (
    <div className="space-y-4">
      <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono font-semibold text-neutral-600 uppercase">
          <span>{titleLabel || 'BIVARIATE SCATTER & OLS REGRESSION FIT'}</span>
          {results.equation && <span className="text-[#0A0A0A]">{results.equation}</span>}
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto bg-white rounded-lg border border-neutral-200">
          <line x1={pL} y1={pT} x2={pL} y2={pT + ph} stroke="#0A0A0A" strokeWidth="1" />
          <line x1={pL} y1={pT + ph} x2={w - pR} y2={pT + ph} stroke="#0A0A0A" strokeWidth="1" />
          {scatter.slice(0, 300).map((pt, i) => (
            <circle key={i} cx={sx(pt.x)} cy={sy(pt.y)} r="2.6" fill="#525252" fillOpacity="0.65">
              <title>{`(${pt.x}, ${pt.y})`}</title>
            </circle>
          ))}
          {hasLine && (
            <line
              x1={sx(minX)}
              y1={Math.max(pT, Math.min(pT + ph, sy(lineY1)))}
              x2={sx(maxX)}
              y2={Math.max(pT, Math.min(pT + ph, sy(lineY2)))}
              stroke="#0A0A0A"
              strokeWidth="2"
            />
          )}
          <text x={pL - 6} y={pT + 8} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
            {fmtNum(maxY)}
          </text>
          <text x={pL - 6} y={pT + ph} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
            {fmtNum(minY)}
          </text>
          <text x={pL} y={h - 10} fontSize="9" fill="#525252" fontFamily="monospace">
            {results.predictor || results.xVariable || 'Predicted'}: {fmtNum(minX)}
          </text>
          <text x={w - pR} y={h - 10} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
            {fmtNum(maxX)}
          </text>
        </svg>
      </div>

      {residuals.length > 2 && residuals[0]?.residual !== undefined && (
        <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
          <div className="text-[10px] font-mono font-semibold text-neutral-600 uppercase">
            RESIDUAL DIAGNOSTICS (RESIDUALS VS FITTED VALUES)
          </div>
          {(() => {
            const preds = residuals.map((r) => Number(r.predicted));
            const resVals = residuals.map((r) => Number(r.residual));
            const minP = Math.min(...preds);
            const maxP = Math.max(...preds);
            const maxAbsR = Math.max(1e-6, ...resVals.map((v) => Math.abs(v)));
            const spanP = maxP - minP || 1;
            const rx = (v: number) => pL + ((v - minP) / spanP) * pw;
            const ry = (v: number) => pT + ph / 2 - (v / maxAbsR) * (ph / 2) * 0.9;
            return (
              <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto bg-white rounded-lg border border-neutral-200">
                <line x1={pL} y1={pT + ph / 2} x2={w - pR} y2={pT + ph / 2} stroke="#0A0A0A" strokeDasharray="4 4" strokeWidth="1" />
                <line x1={pL} y1={pT} x2={pL} y2={pT + ph} stroke="#0A0A0A" strokeWidth="1" />
                {residuals.slice(0, 300).map((r, idx) => (
                  <circle key={idx} cx={rx(r.predicted)} cy={ry(r.residual)} r="2.5" fill="#0A0A0A" fillOpacity="0.55">
                    <title>{`Fitted: ${r.predicted}, Residual: ${r.residual}`}</title>
                  </circle>
                ))}
                <text x={pL - 6} y={pT + 10} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
                  +{fmtNum(Math.round(maxAbsR * 1000) / 1000)}
                </text>
                <text x={pL - 6} y={pT + ph / 2 + 3} textAnchor="end" fontSize="9" fill="#0A0A0A" fontFamily="monospace">
                  0
                </text>
                <text x={pL - 6} y={pT + ph} textAnchor="end" fontSize="9" fill="#525252" fontFamily="monospace">
                  -{fmtNum(Math.round(maxAbsR * 1000) / 1000)}
                </text>
              </svg>
            );
          })()}
        </div>
      )}
    </div>
  );
}

export default function StatisticalAnalysisPage() {
  const params = useParams();
  const projectId = params?.id as string;

  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [columns, setColumns] = useState<ColumnMetadata[]>([]);
  const [pastAnalyses, setPastAnalyses] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [copied, setCopied] = useState(false);

  // Form selections
  const [var1, setVar1] = useState('');
  const [var2, setVar2] = useState('');
  const [groupCol, setGroupCol] = useState('');
  const [multiCols, setMultiCols] = useState<string[]>([]);
  const [testType, setTestType] = useState('welch_ttest');
  const [alpha, setAlpha] = useState(0.05);
  const [correction, setCorrection] = useState('tukey');
  const [matrixMethod, setMatrixMethod] = useState<'pearson' | 'spearman'>('pearson');
  const [analysisTitle, setAnalysisTitle] = useState('');

  // Active Result
  const [activeResult, setActiveResult] = useState<any>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const applyColumnDefaults = (cols: ColumnMetadata[]) => {
    setColumns(cols);
    if (cols.length === 0) {
      setVar1('');
      setVar2('');
      setGroupCol('');
      setMultiCols([]);
      return;
    }
    const numCols = cols.filter((c) => c.type === 'numerical');
    const catCols = cols.filter((c) => c.type === 'categorical' || c.type === 'binary');
    const primaryCol = numCols[0]?.name || cols[0].name;
    const secondaryCol =
      catCols[0]?.name || numCols.find((c) => c.name !== primaryCol)?.name || cols[1]?.name || '';
    setVar1(primaryCol);
    setVar2(secondaryCol);
    setGroupCol(catCols[0]?.name || secondaryCol);
    setMultiCols(numCols.slice(0, 5).map((c) => c.name));
  };

  // Load project datasets and past analyses
  useEffect(() => {
    if (!projectId) return;
    setLoading(true);
    const urlParams =
      typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
    const queryDatasetId = urlParams?.get('datasetId') || '';

    Promise.all([
      fetch(`/api/datasets?projectId=${projectId}`).then((r) => r.json()),
      fetch(`/api/projects/${projectId}`).then((r) => r.json()),
    ])
      .then(([datasetsData, projectData]) => {
        if (Array.isArray(datasetsData) && datasetsData.length > 0) {
          setDatasets(datasetsData);
          const initialDs =
            datasetsData.find((d: any) => d.id === queryDatasetId) || datasetsData[0];
          setSelectedDatasetId(initialDs.id);
          try {
            const cols = JSON.parse(initialDs.columnsMetadata || '[]');
            applyColumnDefaults(cols);
          } catch {}
        }
        if (projectData?.analyses) {
          setPastAnalyses(projectData.analyses);
          if (projectData.analyses.length > 0) {
            try {
              const latest = projectData.analyses[0];
              setActiveResult({
                results: JSON.parse(latest.results),
                interpretation: latest.interpretation,
                analysisType: latest.analysisType,
                title: latest.title,
                parameters: latest.parameters ? JSON.parse(latest.parameters) : undefined,
              });
            } catch {}
          }
        }
      })
      .catch((err) => console.error(err))
      .finally(() => setLoading(false));
  }, [projectId]);

  const handleDatasetChange = (dsId: string) => {
    setSelectedDatasetId(dsId);
    setAnalysisError(null);
    setActiveResult(null);
    const ds = datasets.find((d) => d.id === dsId);
    if (ds) {
      try {
        const cols = JSON.parse(ds.columnsMetadata || '[]');
        applyColumnDefaults(cols);
      } catch {}
    }
  };

  const recommendation = React.useMemo(() => {
    if (!var1) return null;
    const col1 = columns.find((c) => c.name === var1);
    const col2 = columns.find((c) => c.name === var2);
    if (!col1) return null;

    return recommendStatisticalAnalysis(
      col1.type,
      col2?.type,
      col1.uniqueCount,
      col2?.uniqueCount
    );
  }, [var1, var2, columns]);

  const needsMultiCols =
    testType === 'correlation_matrix' ||
    testType === 'multiple_linear_regression' ||
    testType === 'logistic_regression' ||
    testType === 'anova_rm';

  const isMultiRegression =
    testType === 'multiple_linear_regression' || testType === 'logistic_regression';

  const toggleMultiCol = (colName: string) => {
    setMultiCols((prev) =>
      prev.includes(colName) ? prev.filter((c) => c !== colName) : [...prev, colName]
    );
  };

  const handleRunTest = async () => {
    if (!selectedDatasetId) {
      setAnalysisError('Upload or select a dataset first before running statistical analysis.');
      return;
    }
    setRunning(true);
    setAnalysisError(null);
    try {
      let selectedCols: string[];
      if (testType === 'descriptive' || testType === 'distribution') {
        selectedCols = [var1].filter(Boolean);
      } else if (testType === 'correlation_matrix' || testType === 'anova_rm') {
        selectedCols =
          multiCols.length >= 2
            ? multiCols
            : columns.filter((c) => c.type === 'numerical').slice(0, 8).map((c) => c.name);
      } else if (isMultiRegression) {
        const predictors = multiCols.filter((c) => c !== var1);
        const target = var1;
        selectedCols = [...predictors, target].filter(Boolean);
      } else {
        selectedCols = [var1, var2].filter(Boolean);
      }

      const postHocMethod =
        correction === 'none' || !correction ? 'tukey' : correction;

      const res = await fetch('/api/stats/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          datasetId: selectedDatasetId,
          analysisType: testType,
          columns: selectedCols,
          groupColumn: groupCol || var2 || undefined,
          parameters: {
            alpha,
            correction: correction === 'none' ? 'fdr_bh' : correction,
            postHocMethod,
            correlationMethod: matrixMethod,
          },
          title: analysisTitle || `${testType.toUpperCase().replace(/_/g, ' ')} on ${selectedCols.join(', ')}`,
          save: true,
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Statistical computation failed');

      setActiveResult({ ...data, parameters: { alpha, correction, postHocMethod } });
      if (data.analysis) {
        setPastAnalyses((prev) => [data.analysis, ...prev]);
      }
    } catch (err: any) {
      setAnalysisError(err.message || 'Error running statistical test');
    } finally {
      setRunning(false);
    }
  };

  const handleDeleteSaved = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    try {
      const res = await fetch(`/api/stats/${id}`, { method: 'DELETE' });
      if (res.ok) {
        setPastAnalyses((prev) => prev.filter((a) => a.id !== id));
      }
    } catch {}
  };

  const copyApaString = () => {
    const text = activeResult?.results?.apaString || activeResult?.interpretation || '';
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const activeAlpha = activeResult?.parameters?.alpha ?? alpha;
  const r = activeResult?.results;
  const assumptionWarnings: string[] = Array.isArray(r?.assumptions)
    ? r.assumptions
        .filter((a: any) => !a.passed || a.warning)
        .map((a: any) => `${a.name}: ${a.warning || a.details}`)
    : [];

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Top Header */}
      <div className="border-b border-neutral-200 pb-5">
        <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
          HYPOTHESIS TESTING &amp; INFERENCE SUITE
        </div>
        <h1 className="text-3xl font-extrabold text-[#0A0A0A] tracking-tight">
          Statistical Analysis Workspace
        </h1>
        <p className="text-xs text-neutral-500 font-mono mt-1">
          Descriptive &amp; distribution profiling, correlation matrices, parametric/non-parametric tests, OLS/logistic regression, and APA statements.
        </p>
      </div>

      {analysisError && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-4 flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{analysisError}</span>
          </div>
          <button onClick={() => setAnalysisError(null)} className="px-3.5 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0">
            Dismiss
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 sm:gap-8">
        {/* Left Column: Test Configuration Form */}
        <div className="lg:col-span-5 space-y-5 min-w-0">
          <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
            <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pb-3 border-b border-neutral-200">
              CONFIGURE STATISTICAL TEST
            </div>

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                TARGET DATASET:
              </label>
              <select
                value={selectedDatasetId}
                onChange={(e) => handleDatasetChange(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                {datasets.length === 0 && <option value="">No datasets uploaded yet</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.rowCount} rows)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                {isMultiRegression
                  ? 'TARGET DEPENDENT OUTCOME COLUMN (Y):'
                  : 'PRIMARY VARIABLE / DEPENDENT METRIC:'}
              </label>
              <select
                value={var1}
                onChange={(e) => setVar1(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.type})
                  </option>
                ))}
              </select>
            </div>

            {!needsMultiCols && testType !== 'descriptive' && testType !== 'distribution' && (
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  SECONDARY VARIABLE / GROUPING FACTOR:
                </label>
                <select
                  value={var2}
                  onChange={(e) => {
                    setVar2(e.target.value);
                    setGroupCol(e.target.value);
                  }}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="">-- None (Single Variable) --</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.type})
                    </option>
                  ))}
                </select>
              </div>
            )}

            {needsMultiCols && (
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1.5">
                  {testType === 'correlation_matrix'
                    ? 'COLUMNS IN CORRELATION MATRIX:'
                    : testType === 'anova_rm'
                    ? 'REPEATED CONDITION COLUMNS (SELECT ≥ 2):'
                    : 'NUMERIC PREDICTOR COLUMNS (X):'}
                </label>
                <div className="max-h-36 overflow-y-auto p-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 flex flex-wrap gap-1.5">
                  {columns
                    .filter((c) => c.type === 'numerical' && (!isMultiRegression || c.name !== var1))
                    .map((c) => {
                      const active = multiCols.includes(c.name);
                      return (
                        <button
                          key={c.name}
                          type="button"
                          onClick={() => toggleMultiCol(c.name)}
                          className={`px-2.5 py-1 rounded-full text-[10px] font-mono border transition-colors ${
                            active
                              ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] font-semibold'
                              : 'bg-white text-neutral-700 border-neutral-300 hover:border-[#0A0A0A]'
                          }`}
                        >
                          {c.name}
                        </button>
                      );
                    })}
                </div>
              </div>
            )}

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                STATISTICAL TEST:
              </label>
              <select
                value={testType}
                onChange={(e) => setTestType(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <optgroup label="Descriptive &amp; Distribution Analysis">
                  <option value="distribution">Distribution Analysis (Histogram, KDE, Box Plot, Outliers, Normality)</option>
                  <option value="descriptive">Descriptive Statistics (Mean, Median, Mode, SD, Var, Percentiles)</option>
                </optgroup>
                <optgroup label="Correlation Analysis">
                  <option value="correlation_matrix">Full Correlation Matrix &amp; Heatmap (Pearson / Spearman)</option>
                  <option value="pearson_corr">Pearson Linear Correlation (r &amp; 95% CI)</option>
                  <option value="spearman_corr">Spearman Rank Correlation (ρ Non-Parametric)</option>
                </optgroup>
                <optgroup label="Parametric Hypothesis Tests">
                  <option value="welch_ttest">Welch&apos;s Independent t-test (Unequal Variance)</option>
                  <option value="student_ttest">Student&apos;s Independent t-test (Equal Variance)</option>
                  <option value="ttest_paired">Paired Samples t-test (Before vs After)</option>
                  <option value="anova_oneway">One-Way ANOVA (with Post-Hoc Comparisons)</option>
                  <option value="anova_rm">Repeated-Measures ANOVA (Within-Subjects)</option>
                </optgroup>
                <optgroup label="Non-Parametric Hypothesis Tests">
                  <option value="mann_whitney">Mann-Whitney U Test (Wilcoxon Rank-Sum)</option>
                  <option value="wilcoxon_signed">Wilcoxon Signed-Rank Test (Paired Non-Parametric)</option>
                  <option value="kruskal_wallis">Kruskal-Wallis H Test (Non-Parametric ANOVA)</option>
                </optgroup>
                <optgroup label="Categorical &amp; Contingency Tests">
                  <option value="chi_square">Chi-Square Test of Independence (with Yates Correction)</option>
                  <option value="fisher_exact">Fisher&apos;s Exact Test (Hypergeometric 2×2)</option>
                </optgroup>
                <optgroup label="Regression Modeling">
                  <option value="linear_regression">Simple Linear Regression (OLS + Residuals)</option>
                  <option value="multiple_linear_regression">Multiple Linear Regression (Multi-Predictor OLS)</option>
                  <option value="logistic_regression">Binary Logistic Regression (Odds Ratios, Wald z)</option>
                </optgroup>
              </select>
            </div>

            {testType === 'correlation_matrix' && (
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  MATRIX CORRELATION METHOD:
                </label>
                <div className="flex gap-2 font-mono text-xs">
                  {(['pearson', 'spearman'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMatrixMethod(m)}
                      className={`flex-1 py-1.5 px-3 rounded-full border uppercase ${
                        matrixMethod === m
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] font-semibold'
                          : 'bg-white text-neutral-700 border-neutral-300'
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                POST-HOC / MULTIPLE-TESTING CORRECTION:
              </label>
              <select
                value={correction}
                onChange={(e) => setCorrection(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="tukey">Tukey HSD (Studentized Range — ANOVA Default)</option>
                <option value="bonferroni">Bonferroni (Strict FWER Control)</option>
                <option value="holm">Holm-Bonferroni (Step-Down FWER)</option>
                <option value="fdr_bh">Benjamini-Hochberg (FDR False Discovery Rate)</option>
              </select>
            </div>

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                SIGNIFICANCE LEVEL (α):
              </label>
              <div className="flex flex-wrap gap-2 font-mono text-xs">
                {[0.05, 0.01, 0.001].map((val) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setAlpha(val)}
                    className={`flex-1 min-w-[82px] min-h-[38px] py-1.5 px-2 rounded-full border transition-colors ${
                      alpha === val
                        ? 'bg-[#0A0A0A] text-white font-semibold border-[#0A0A0A]'
                        : 'bg-white text-neutral-700 border-neutral-300 hover:border-[#0A0A0A]'
                    }`}
                  >
                    α = {val}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                CUSTOM TITLE:
              </label>
              <input
                type="text"
                value={analysisTitle}
                onChange={(e) => setAnalysisTitle(e.target.value)}
                placeholder="e.g. Primary Endpoint: Treatment vs Control"
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            </div>

            <button
              onClick={handleRunTest}
              disabled={running || loading}
              className="w-full py-2.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all disabled:opacity-50 flex items-center justify-center gap-2 shadow-xs"
            >
              <Calculator className="w-4 h-4 text-white" />
              <span>{running ? 'Calculating Inferences...' : 'Compute Test Statistic'}</span>
            </button>
          </div>

          {recommendation && (
            <div className="bg-white border border-neutral-200 border-l-4 border-l-[#0A0A0A] rounded-2xl p-5 shadow-xs space-y-2.5">
              <div className="flex items-center gap-1.5 text-xs font-bold text-[#0A0A0A] uppercase">
                <Sparkles className="w-4 h-4 text-[#0A0A0A]" />
                <span>Recommended by Inference Engine</span>
              </div>
              <h4 className="font-bold text-sm text-[#0A0A0A]">
                {recommendation.testName}
              </h4>
              <p className="text-xs text-neutral-600 leading-relaxed">
                {recommendation.reason}
              </p>
              {recommendation.testType !== testType && (
                <button
                  onClick={() => setTestType(recommendation.testType)}
                  className="mt-1 px-4 py-1.5 rounded-full bg-[#0A0A0A] text-white text-[11px] font-semibold hover:bg-neutral-800 transition-colors"
                >
                  Apply Recommended Test →
                </button>
              )}
            </div>
          )}
        </div>

        {/* Right Column: Active Results Output Card */}
        <div className="lg:col-span-7 space-y-6 min-w-0">
          {activeResult && r ? (
            <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3.5 border-b border-neutral-200 gap-2">
                <div>
                  <span className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-widest">
                    STATISTICAL OUTCOME • {activeResult.analysisType?.replace(/_/g, ' ')}
                  </span>
                  <h3 className="font-bold text-base text-[#0A0A0A]">
                    {activeResult.title || 'Analysis Result'}
                  </h3>
                </div>

                <div className="flex items-center gap-2">
                  {typeof r.significant === 'boolean' && (
                    <span
                      className={`px-3 py-1 rounded-full font-semibold text-[10px] font-mono border uppercase ${
                        r.significant
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                          : 'bg-neutral-100 text-neutral-600 border-neutral-300'
                      }`}
                    >
                      {r.significant
                        ? `STATISTICALLY SIGNIFICANT (p < ${activeAlpha})`
                        : `NON-SIGNIFICANT (p ≥ ${activeAlpha})`}
                    </span>
                  )}
                </div>
              </div>

              {/* Exact Numerical Values Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-center">
                {r.tStatistic !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">t-STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.tStatistic)}</div>
                  </div>
                )}
                {r.fStatistic !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">F-STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.fStatistic)}</div>
                  </div>
                )}
                {r.uStatistic !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">U-STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.uStatistic)}</div>
                  </div>
                )}
                {r.wStatistic !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">W-STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.wStatistic)}</div>
                  </div>
                )}
                {r.hStatistic !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">H-STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.hStatistic)}</div>
                  </div>
                )}
                {r.chiSquare !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">χ² STATISTIC</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.chiSquare)}</div>
                  </div>
                )}
                {r.coefficient !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">CORRELATION (r / ρ)</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.coefficient)}</div>
                  </div>
                )}
                {r.rSquared !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">R² / ADJ R²</div>
                    <div className="text-sm font-extrabold text-[#0A0A0A]">
                      {fmtNum(r.rSquared)}{r.adjustedRSquared !== undefined ? ` / ${fmtNum(r.adjustedRSquared)}` : ''}
                    </div>
                  </div>
                )}
                {r.mcfaddenPseudoR2 !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">PSEUDO-R² / AIC</div>
                    <div className="text-sm font-extrabold text-[#0A0A0A]">
                      {fmtNum(r.mcfaddenPseudoR2)} / {fmtNum(r.aic)}
                    </div>
                  </div>
                )}
                {r.degreesOfFreedom !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">DEGREES OF FREEDOM</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">
                      {Array.isArray(r.degreesOfFreedom) ? r.degreesOfFreedom.join(', ') : fmtNum(r.degreesOfFreedom)}
                    </div>
                  </div>
                )}
                {typeof r.pValue === 'number' && Number.isFinite(r.pValue) && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">p-VALUE</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtP(r.pValue)}</div>
                  </div>
                )}
                {r.cohensD !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">COHEN&apos;S d / g</div>
                    <div className="text-sm font-extrabold text-[#0A0A0A]">
                      {fmtNum(r.cohensD)}{r.hedgesG !== undefined ? ` / ${fmtNum(r.hedgesG)}` : ''}
                    </div>
                  </div>
                )}
                {r.etaSquared !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">η² / ω²</div>
                    <div className="text-sm font-extrabold text-[#0A0A0A]">
                      {fmtNum(r.etaSquared)} / {fmtNum(r.omegaSquared)}
                    </div>
                  </div>
                )}
                {r.oddsRatio !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">ODDS RATIO</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.oddsRatio)}</div>
                  </div>
                )}
                {r.cramersV !== undefined && (
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">CRAMÉR&apos;S V</div>
                    <div className="text-lg font-extrabold text-[#0A0A0A]">{fmtNum(r.cramersV)}</div>
                  </div>
                )}
                {r.mean !== undefined && r.std !== undefined && (
                  <>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">MEAN ± SD</div>
                      <div className="text-sm font-extrabold text-[#0A0A0A]">{fmtNum(r.mean)} ± {fmtNum(r.std)}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">MEDIAN (IQR)</div>
                      <div className="text-sm font-extrabold text-[#0A0A0A]">{fmtNum(r.median)} ({fmtNum(r.iqr)})</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">N (MISSING)</div>
                      <div className="text-sm font-extrabold text-[#0A0A0A]">{r.count} ({r.missingCount ?? 0})</div>
                    </div>
                  </>
                )}
              </div>

              {/* Extended Descriptive Table */}
              {r.mean !== undefined && (
                <div className="overflow-x-auto rounded-xl border border-neutral-200">
                  <table className="w-full text-[11px] font-mono border-collapse">
                    <thead>
                      <tr className="bg-[#FAFAFA] border-b border-neutral-200 text-neutral-600">
                        <th className="p-2 text-left">Metric</th>
                        <th className="p-2 text-right">Value</th>
                        <th className="p-2 text-left">Metric</th>
                        <th className="p-2 text-right">Value</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-neutral-200">
                      <tr>
                        <td className="p-2 font-semibold">Min / Max (Range)</td>
                        <td className="p-2 text-right">{fmtNum(r.min)} / {fmtNum(r.max)} ({fmtNum(r.range ?? r.max - r.min)})</td>
                        <td className="p-2 font-semibold">Variance / SEM</td>
                        <td className="p-2 text-right">{fmtNum(r.variance)} / {fmtNum(r.sem)}</td>
                      </tr>
                      <tr>
                        <td className="p-2 font-semibold">Quartiles (Q25 – Q75)</td>
                        <td className="p-2 text-right">{fmtNum(r.q25)} – {fmtNum(r.q75)}</td>
                        <td className="p-2 font-semibold">95% Mean CI</td>
                        <td className="p-2 text-right">[{fmtNum(r.ci95Lower)}, {fmtNum(r.ci95Upper)}]</td>
                      </tr>
                      <tr>
                        <td className="p-2 font-semibold">Skewness / Kurtosis</td>
                        <td className="p-2 text-right">{fmtNum(r.skewness)} / {fmtNum(r.kurtosis)}</td>
                        <td className="p-2 font-semibold">Mode / Outliers</td>
                        <td className="p-2 text-right">{r.mode !== undefined ? fmtNum(r.mode) : 'N/A'} / {r.outliers?.iqrCount ?? 0} IQR</td>
                      </tr>
                      {r.percentiles && (
                        <tr>
                          <td className="p-2 font-semibold">Percentiles (P5 / P10 / P90 / P95)</td>
                          <td className="p-2 text-right" colSpan={3}>
                            {fmtNum(r.percentiles.p5)} / {fmtNum(r.percentiles.p10)} / {fmtNum(r.percentiles.p90)} / {fmtNum(r.percentiles.p95)}
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Cohort Group Descriptive Table (t-tests / ANOVA / Non-parametric) */}
              {(r.groupStats || (r.group1Stats && r.group2Stats) || r.groupMedians || r.conditionMeans) && (
                <div className="space-y-2">
                  <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                    COHORT / CONDITION SUMMARY
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-neutral-200">
                    <table className="w-full text-[11px] font-mono border-collapse">
                      <thead>
                        <tr className="bg-[#FAFAFA] border-b border-neutral-200 text-neutral-600">
                          <th className="p-2 text-left">Cohort / Condition</th>
                          {r.groupStats || r.group1Stats ? (
                            <>
                              <th className="p-2 text-right">N</th>
                              <th className="p-2 text-right">Mean ± SD</th>
                              <th className="p-2 text-right">Median (IQR)</th>
                              <th className="p-2 text-right">95% CI</th>
                            </>
                          ) : (
                            <th className="p-2 text-right">{r.groupMedians ? 'Median' : 'Mean'}</th>
                          )}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-neutral-200">
                        {r.group1Stats && r.group2Stats && (
                          [
                            [r.group1Name || r.var1Name || 'Group 1', r.group1Stats],
                            [r.group2Name || r.var2Name || 'Group 2', r.group2Stats],
                          ].map(([label, st]: any) => (
                            <tr key={label}>
                              <td className="p-2 font-bold">{label}</td>
                              <td className="p-2 text-right">{st.count}</td>
                              <td className="p-2 text-right">{fmtNum(st.mean)} ± {fmtNum(st.std)}</td>
                              <td className="p-2 text-right">{fmtNum(st.median)} ({fmtNum(st.iqr)})</td>
                              <td className="p-2 text-right">[{fmtNum(st.ci95Lower)}, {fmtNum(st.ci95Upper)}]</td>
                            </tr>
                          ))
                        )}
                        {r.groupStats &&
                          Object.entries(r.groupStats).map(([gName, st]: [string, any]) => (
                            <tr key={gName}>
                              <td className="p-2 font-bold">{gName}</td>
                              <td className="p-2 text-right">{st.count}</td>
                              <td className="p-2 text-right">{fmtNum(st.mean)} ± {fmtNum(st.std)}</td>
                              <td className="p-2 text-right">{fmtNum(st.median)} ({fmtNum(st.iqr)})</td>
                              <td className="p-2 text-right">[{fmtNum(st.ci95Lower)}, {fmtNum(st.ci95Upper)}]</td>
                            </tr>
                          ))}
                        {!r.groupStats && r.groupMedians &&
                          Object.entries(r.groupMedians).map(([gName, val]: [string, any]) => (
                            <tr key={gName}>
                              <td className="p-2 font-bold">{gName}</td>
                              <td className="p-2 text-right">{fmtNum(val)}</td>
                            </tr>
                          ))}
                        {!r.groupStats && r.conditionMeans &&
                          Object.entries(r.conditionMeans).map(([cName, val]: [string, any]) => (
                            <tr key={cName}>
                              <td className="p-2 font-bold">{cName}</td>
                              <td className="p-2 text-right">{fmtNum(val)}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Distribution Histogram + KDE + Box Plot */}
              <DistributionCharts results={r} />

              {/* Regression / Bivariate Plots */}
              <RegressionCharts results={r} />

              {/* Full Correlation Matrix Heatmap */}
              {Array.isArray(r.matrix) && Array.isArray(r.columns) && (
                <div className="space-y-4">
                  <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                    CORRELATION MATRIX HEATMAP ({r.method?.toUpperCase()} • {r.correctionMethod})
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-neutral-200">
                    <table className="w-full text-[10px] font-mono border-collapse text-center">
                      <thead>
                        <tr className="bg-[#FAFAFA] border-b border-neutral-200">
                          <th className="p-2 text-left">Feature</th>
                          {r.columns.map((c: string) => (
                            <th key={c} className="p-2 font-bold truncate max-w-[90px]" title={c}>{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {r.columns.map((rowName: string, i: number) => (
                          <tr key={rowName} className="border-b border-neutral-100">
                            <td className="p-2 text-left font-bold bg-[#FAFAFA] truncate max-w-[110px]" title={rowName}>{rowName}</td>
                            {r.matrix[i].map((val: number, j: number) => {
                              const abs = Math.min(1, Math.abs(val));
                              const dark = abs >= 0.55;
                              const shade = Math.round(255 - abs * 225);
                              const adjP = r.adjustedPValues?.[i]?.[j];
                              const star = i !== j && typeof adjP === 'number' && adjP < activeAlpha ? '*' : '';
                              return (
                                <td
                                  key={j}
                                  title={`${rowName} vs ${r.columns[j]}: r=${val}, p_adj=${fmtP(adjP)}, n=${r.sampleCounts?.[i]?.[j]}`}
                                  style={{
                                    backgroundColor: `rgb(${shade}, ${shade}, ${shade})`,
                                    color: dark ? '#FFFFFF' : '#0A0A0A',
                                  }}
                                  className="p-2 font-semibold border border-white/40"
                                >
                                  {val.toFixed(2)}{star}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {Array.isArray(r.skippedColumns) && r.skippedColumns.length > 0 && (
                    <div className="text-[11px] font-mono text-neutral-600">
                      Excluded non-numeric/constant columns: {r.skippedColumns.map((s: any) => `${s.name} (${s.reason})`).join('; ')}
                    </div>
                  )}
                </div>
              )}

              {/* Contingency Table if Chi-Square */}
              {r.contingencyTable?.rowLabels && (
                <div className="space-y-2">
                  <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                    CONTINGENCY TABLE (OBSERVED / EXPECTED COUNTS)
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-neutral-200">
                    <table className="w-full text-xs font-mono border-collapse">
                      <thead>
                        <tr className="bg-[#FAFAFA] border-b border-neutral-200">
                          <th className="p-2 text-left">{r.rowVariable || 'Row'} \ {r.colVariable || 'Col'}</th>
                          {r.contingencyTable.colLabels.map((cl: string) => (
                            <th key={cl} className="p-2 text-right">{cl}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-neutral-200">
                        {r.contingencyTable.rowLabels.map((rl: string, i: number) => (
                          <tr key={rl}>
                            <td className="p-2 font-bold">{rl}</td>
                            {r.contingencyTable.observed[i].map((obs: number, j: number) => (
                              <td key={j} className="p-2 text-right">
                                <span className="font-bold text-[#0A0A0A]">{obs}</span>
                                <span className="text-neutral-400 text-[10px]"> ({r.contingencyTable.expected[i][j]})</span>
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Multiple / Logistic Regression Coefficients */}
              {Array.isArray(r.coefficients) && r.coefficients.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                    MODEL COEFFICIENTS (INTERCEPT = {fmtNum(r.intercept)})
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-neutral-200">
                    <table className="w-full text-xs font-mono border-collapse">
                      <thead>
                        <tr className="bg-[#FAFAFA] border-b border-neutral-200">
                          <th className="p-2 text-left">Predictor</th>
                          <th className="p-2 text-right">β (Coef)</th>
                          <th className="p-2 text-right">SE</th>
                          <th className="p-2 text-right">t / z</th>
                          {r.coefficients[0]?.oddsRatio !== undefined && <th className="p-2 text-right">Odds Ratio</th>}
                          <th className="p-2 text-right">95% CI</th>
                          <th className="p-2 text-right">p-Value</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-neutral-200">
                        {r.coefficients.map((c: any) => (
                          <tr key={c.feature}>
                            <td className="p-2 font-bold">{c.feature}</td>
                            <td className="p-2 text-right">{fmtNum(c.coefficient)}</td>
                            <td className="p-2 text-right">{fmtNum(c.stdError)}</td>
                            <td className="p-2 text-right">{fmtNum(c.tStatistic ?? c.zScore)}</td>
                            {c.oddsRatio !== undefined && <td className="p-2 text-right font-bold">{fmtNum(c.oddsRatio)}</td>}
                            <td className="p-2 text-right">[{fmtNum(c.ci95Lower)}, {fmtNum(c.ci95Upper)}]</td>
                            <td className="p-2 text-right font-bold">{fmtP(c.pValue)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Clinical / Practical Significance */}
              {r.clinicalSignificance && (
                <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono text-neutral-700">
                  <span className="font-bold text-[#0A0A0A] uppercase mr-2">INTERPRETATION:</span>
                  {r.clinicalSignificance}
                </div>
              )}

              {/* Truncation or Assumption Diagnostics */}
              {(r.truncatedWarning || assumptionWarnings.length > 0) && (
                <div className="p-4 rounded-xl bg-neutral-100 border border-[#0A0A0A] space-y-1 font-mono text-xs">
                  <div className="font-bold text-[#0A0A0A] uppercase flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
                    <span>Statistical Assumption &amp; Data Diagnostics</span>
                  </div>
                  {r.truncatedWarning && (
                    <div className="text-neutral-700 text-[11px]">• {r.truncatedWarning}</div>
                  )}
                  {assumptionWarnings.map((w: string, i: number) => (
                    <div key={i} className="text-neutral-700 text-[11px] break-words">• {w}</div>
                  ))}
                </div>
              )}

              {/* Formal APA Manuscript Statement Card */}
              <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-neutral-700">
                  <span className="flex items-center gap-1.5 min-w-0">
                    <BookOpen className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0" />
                    <span>APA PUBLICATION STATEMENT</span>
                  </span>
                  <button
                    onClick={copyApaString}
                    className="min-h-[34px] flex items-center gap-1 px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[10px] shrink-0"
                  >
                    {copied ? <Check className="w-3 h-3 text-[#0A0A0A]" /> : <Copy className="w-3 h-3" />}
                    <span>{copied ? 'COPIED' : 'COPY'}</span>
                  </button>
                </div>
                <blockquote className="font-serif italic text-sm text-[#0A0A0A] bg-white p-3.5 rounded-xl border border-neutral-200 leading-relaxed select-text">
                  &ldquo;{r.apaString || activeResult.interpretation}&rdquo;
                </blockquote>
              </div>

              {/* Group Comparisons if ANOVA */}
              {Array.isArray(r.postHocComparisons) && r.postHocComparisons.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                    POST-HOC PAIRWISE COMPARISONS ({r.postHocComparisons[0]?.correctionMethod || 'ADJUSTED'})
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs font-mono border-collapse">
                      <thead>
                        <tr className="border-b border-neutral-300 bg-[#FAFAFA]">
                          <th className="p-2 text-left">COMPARISON</th>
                          <th className="p-2 text-right">MEAN DIFF</th>
                          <th className="p-2 text-right">ADJ p-VALUE</th>
                          <th className="p-2 text-right">SIGNIFICANCE</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-neutral-200">
                        {r.postHocComparisons.map((c: any, idx: number) => (
                          <tr key={idx}>
                            <td className="p-2 font-bold">
                              {c.groupA} vs {c.groupB}
                            </td>
                            <td className="p-2 text-right">{fmtNum(c.diff)}</td>
                            <td className="p-2 text-right">{fmtP(c.adjustedPValue ?? c.pValue)}</td>
                            <td className="p-2 text-right">
                              {c.significant ? (
                                <span className="text-[#0A0A0A] font-bold">p &lt; {activeAlpha} *</span>
                              ) : (
                                <span className="text-neutral-400">ns</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="pt-2 flex justify-end">
                <Link
                  href={`/projects/${projectId}/figures`}
                  className="flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all"
                >
                  <span>Generate Scientific Figure for This Test</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </div>
            </div>
          ) : (
            <div className="bg-white border border-neutral-200 rounded-2xl p-12 text-center text-xs font-mono text-neutral-500 shadow-xs">
              Select variables on the left and click &ldquo;Compute Test Statistic&rdquo; to execute analysis.
            </div>
          )}

          {pastAnalyses.length > 0 && (
            <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs">
              <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] pb-3 mb-2 border-b border-neutral-200">
                SAVED EXPERIMENTAL ANALYSES ({pastAnalyses.length})
              </div>
              <div className="divide-y divide-neutral-200 text-xs font-mono">
                {pastAnalyses.map((a) => (
                  <div
                    key={a.id}
                    onClick={() => {
                      try {
                        setActiveResult({
                          results: JSON.parse(a.results),
                          interpretation: a.interpretation,
                          analysisType: a.analysisType,
                          title: a.title,
                          parameters: a.parameters ? JSON.parse(a.parameters) : undefined,
                        });
                      } catch {}
                    }}
                    className="py-3 flex flex-wrap items-center justify-between gap-2 hover:bg-[#FAFAFA] px-2.5 rounded-lg cursor-pointer transition-colors"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-bold text-[#0A0A0A] break-words">{a.title}</div>
                      <div className="text-[10px] text-neutral-500 uppercase">
                        {a.analysisType} • {new Date(a.createdAt).toLocaleDateString()}
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="text-xs text-neutral-500 hover:text-[#0A0A0A] whitespace-nowrap">
                        Load →
                      </span>
                      <button
                        type="button"
                        onClick={(e) => handleDeleteSaved(e, a.id)}
                        title="Delete analysis"
                        className="p-1.5 rounded-full text-neutral-400 hover:text-[#0A0A0A] hover:bg-neutral-200 transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

