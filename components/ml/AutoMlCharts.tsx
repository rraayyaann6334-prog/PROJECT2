'use client';

import React from 'react';
import ConfusionMatrixView from '@/components/ml/ConfusionMatrixView';
import ROCCurveView from '@/components/ml/ROCCurveView';

interface AutoMlChartsProps {
  taskType: string;
  model: any;
  leaderboard: any[];
  primaryMetric: string;
}

function SvgScatterPlot({
  title,
  subtitle,
  xLabel,
  yLabel,
  points,
  drawIdentityLine = false,
  drawZeroYLine = false,
}: {
  title: string;
  subtitle?: string;
  xLabel: string;
  yLabel: string;
  points: { x: number; y: number; group?: number; highlight?: boolean }[];
  drawIdentityLine?: boolean;
  drawZeroYLine?: boolean;
}) {
  if (!points || points.length === 0) return null;

  const w = 380;
  const h = 240;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  let minX = Math.min(...xs);
  let maxX = Math.max(...xs);
  let minY = Math.min(...ys);
  let maxY = Math.max(...ys);

  if (drawIdentityLine) {
    const overallMin = Math.min(minX, minY);
    const overallMax = Math.max(maxX, maxY);
    minX = minY = overallMin;
    maxX = maxY = overallMax;
  }
  if (drawZeroYLine) {
    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0);
  }

  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const toX = (v: number) => padL + ((v - minX) / spanX) * pw;
  const toY = (v: number) => padT + (1 - (v - minY) / spanY) * ph;

  const clusterShades = ['#0A0A0A', '#737373', '#D4D4D4', '#404040', '#A3A3A3', '#171717'];

  return (
    <div className="bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
          {title}
        </span>
        {subtitle && <span className="text-[10px] font-mono text-neutral-500">{subtitle}</span>}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto max-h-[260px] font-mono text-[9px]">
        <line x1={padL} y1={padT + ph} x2={padL + pw} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />
        <line x1={padL} y1={padT} x2={padL} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />

        {drawIdentityLine && (
          <line
            x1={toX(minX)}
            y1={toY(minX)}
            x2={toX(maxX)}
            y2={toY(maxX)}
            stroke="#737373"
            strokeWidth={1.1}
            strokeDasharray="4 3"
          />
        )}
        {drawZeroYLine && (
          <line
            x1={padL}
            y1={toY(0)}
            x2={padL + pw}
            y2={toY(0)}
            stroke="#737373"
            strokeWidth={1.1}
            strokeDasharray="4 3"
          />
        )}

        {points.map((pt, i) => {
          const fill = pt.highlight
            ? '#0A0A0A'
            : pt.group !== undefined
            ? pt.group === -1
              ? '#FFFFFF'
              : clusterShades[Math.abs(pt.group) % clusterShades.length]
            : '#262626';
          return (
            <circle
              key={i}
              cx={toX(pt.x)}
              cy={toY(pt.y)}
              r={pt.highlight ? 3.8 : 2.8}
              fill={fill}
              fillOpacity={pt.highlight ? 0.95 : 0.72}
              stroke="#0A0A0A"
              strokeWidth={pt.group === -1 || pt.highlight ? 1 : 0.6}
            />
          );
        })}

        <text x={padL + pw / 2} y={h - 6} textAnchor="middle" fill="#171717" fontWeight="bold">
          {xLabel}
        </text>
        <text
          x={-(padT + ph / 2)}
          y={12}
          transform="rotate(-90)"
          textAnchor="middle"
          fill="#171717"
          fontWeight="bold"
        >
          {yLabel}
        </text>
        <text x={padL} y={h - 19} fill="#737373">
          {minX.toFixed(2)}
        </text>
        <text x={padL + pw} y={h - 19} textAnchor="end" fill="#737373">
          {maxX.toFixed(2)}
        </text>
      </svg>
    </div>
  );
}

function SvgPRCurve({ prCurve, prAuc }: { prCurve?: any[]; prAuc?: number | null }) {
  if (!prCurve || prCurve.length === 0) return null;
  const size = 260;
  const pad = 35;
  const pw = size - 2 * pad;
  const toX = (r: number) => pad + r * pw;
  const toY = (p: number) => pad + (1 - p) * pw;
  const pathD = prCurve.map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(pt.recall)} ${toY(pt.precision)}`).join(' ');

  return (
    <div className="bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 min-w-0">
      <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] mb-2 flex flex-wrap items-center justify-between gap-2">
        <span>PRECISION–RECALL CURVE</span>
        <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono text-[10px] shrink-0">
          PR-AUC = {prAuc !== undefined && prAuc !== null ? prAuc.toFixed(3) : '—'}
        </span>
      </div>
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[260px] h-auto mx-auto overflow-visible font-mono text-[9px]">
        <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(0)} stroke="#0A0A0A" strokeWidth={1.2} />
        <line x1={toX(0)} y1={toY(0)} x2={toX(0)} y2={toY(1)} stroke="#0A0A0A" strokeWidth={1.2} />
        <path d={pathD} fill="none" stroke="#0A0A0A" strokeWidth={2} />
        <text x={size / 2} y={size - 8} textAnchor="middle" fill="#111111" fontWeight="bold">
          Recall
        </text>
        <text x={-size / 2} y={12} transform="rotate(-90)" textAnchor="middle" fill="#111111" fontWeight="bold">
          Precision
        </text>
      </svg>
    </div>
  );
}

function SvgLearningCurve({ points }: { points?: { trainSamples: number; trainScore: number; valScore: number }[] }) {
  if (!points || points.length < 2) return null;
  const w = 380;
  const h = 210;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const xs = points.map((p) => p.trainSamples);
  const ys = points.flatMap((p) => [p.trainScore, p.valScore]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys) * 0.95;
  const maxY = Math.max(...ys) * 1.05 || 1;
  const toX = (v: number) => padL + ((v - minX) / (maxX - minX || 1)) * pw;
  const toY = (v: number) => padT + (1 - (v - minY) / (maxY - minY || 1)) * ph;

  const trainPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.trainSamples)} ${toY(p.trainScore)}`).join(' ');
  const valPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.trainSamples)} ${toY(p.valScore)}`).join(' ');

  return (
    <div className="bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
          LEARNING CURVE (TRAIN VS CV VALIDATION)
        </span>
        <div className="flex items-center gap-3 text-[10px] font-mono text-neutral-600 shrink-0">
          <span>── Val Score</span>
          <span>- - Train Score</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto max-h-[240px] font-mono text-[9px]">
        <line x1={padL} y1={padT + ph} x2={padL + pw} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />
        <line x1={padL} y1={padT} x2={padL} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />
        <path d={trainPath} fill="none" stroke="#737373" strokeWidth={1.6} strokeDasharray="4 3" />
        <path d={valPath} fill="none" stroke="#0A0A0A" strokeWidth={2.2} />
        {points.map((p, i) => (
          <circle key={i} cx={toX(p.trainSamples)} cy={toY(p.valScore)} r={3} fill="#0A0A0A" />
        ))}
        <text x={padL + pw / 2} y={h - 6} textAnchor="middle" fill="#171717" fontWeight="bold">
          Training Samples
        </text>
        <text x={-(padT + ph / 2)} y={12} transform="rotate(-90)" textAnchor="middle" fill="#171717" fontWeight="bold">
          Score
        </text>
      </svg>
    </div>
  );
}

function SvgForecastChart({ forecastData }: { forecastData?: { history: any[]; forecast: any[] } }) {
  if (!forecastData || !forecastData.forecast || forecastData.forecast.length === 0) return null;
  const hist = forecastData.history || [];
  const fc = forecastData.forecast || [];
  const allPts = [
    ...hist.map((h, i) => ({ idx: i, actual: h.actual })),
    ...fc.map((f, i) => ({
      idx: hist.length + i,
      actual: f.actual,
      predicted: f.predicted,
      lower: f.lower,
      upper: f.upper,
    })),
  ];

  const w = 680;
  const h = 250;
  const padL = 50;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const yVals = allPts.flatMap((p: any) =>
    [p.actual, p.predicted, p.lower, p.upper].filter((v) => typeof v === 'number' && !Number.isNaN(v))
  );
  const minY = Math.min(...yVals);
  const maxY = Math.max(...yVals);
  const spanY = maxY - minY || 1;
  const totalN = Math.max(2, allPts.length - 1);

  const toX = (i: number) => padL + (i / totalN) * pw;
  const toY = (v: number) => padT + (1 - (v - minY) / spanY) * ph;

  const actualPath = allPts.map((p: any, i: number) => `${i === 0 ? 'M' : 'L'} ${toX(i)} ${toY(p.actual)}`).join(' ');
  const predPath = fc.map((f: any, i: number) => `${i === 0 ? 'M' : 'L'} ${toX(hist.length + i)} ${toY(f.predicted)}`).join(' ');

  const hasCi = fc.every((f: any) => typeof f.lower === 'number' && typeof f.upper === 'number');
  let ciArea = '';
  if (hasCi) {
    const upperPts = fc.map((f: any, i: number) => `${toX(hist.length + i)},${toY(f.upper)}`).join(' L ');
    const lowerPts = [...fc]
      .reverse()
      .map((f: any, i: number) => `${toX(hist.length + fc.length - 1 - i)},${toY(f.lower)}`)
      .join(' L ');
    ciArea = `M ${upperPts} L ${lowerPts} Z`;
  }

  return (
    <div className="bg-white border border-neutral-200 rounded-xl p-4 col-span-full">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
          CHRONOLOGICAL HOLD-OUT FORECAST VS ACTUALS
        </span>
        <div className="flex flex-wrap items-center gap-4 text-[10px] font-mono text-neutral-600">
          <span>── Observed Actual</span>
          <span>- - Forecasted Mean</span>
          {hasCi && <span>■ 95% Interval</span>}
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto max-h-[260px] font-mono text-[9px]">
        <line x1={padL} y1={padT + ph} x2={padL + pw} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />
        <line x1={padL} y1={padT} x2={padL} y2={padT + ph} stroke="#0A0A0A" strokeWidth={1.1} />
        {hist.length > 0 && (
          <line
            x1={toX(hist.length)}
            y1={padT}
            x2={toX(hist.length)}
            y2={padT + ph}
            stroke="#A3A3A3"
            strokeDasharray="3 3"
          />
        )}
        {hasCi && <path d={ciArea} fill="rgba(10,10,10,0.09)" />}
        <path d={actualPath} fill="none" stroke="#525252" strokeWidth={1.7} />
        <path d={predPath} fill="none" stroke="#0A0A0A" strokeWidth={2.2} strokeDasharray="5 3" />
        <text x={padL + pw / 2} y={h - 8} textAnchor="middle" fill="#171717" fontWeight="bold">
          Chronological Observation Index (Dashed vertical line marks untouched horizon)
        </text>
      </svg>
    </div>
  );
}

export default function AutoMlCharts({ taskType, model, leaderboard, primaryMetric }: AutoMlChartsProps) {
  if (!model) return null;
  const charts = model.charts || {};
  const metrics = model.metrics || {};

  // Model Comparison Bar Chart (Score & Duration)
  const validScores = leaderboard.map((m) => Number(m.testScore ?? m.validationScore ?? 0));
  const maxBarScore = Math.max(...validScores.map((s) => Math.abs(s)), 1e-6);

  return (
    <div className="space-y-5">
      {/* Multi-Model Monochrome Comparison Bar Chart */}
      {leaderboard.length > 1 && (
        <div className="bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 space-y-3 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-100 pb-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
              MODEL PERFORMANCE & LATENCY COMPARISON ({primaryMetric.toUpperCase()})
            </span>
            <span className="text-[10px] font-mono text-neutral-500 shrink-0">
              {leaderboard.length} Trained Candidates
            </span>
          </div>
          <div className="space-y-2.5 font-mono text-xs">
            {leaderboard.map((item) => {
              const sc = Number(item.testScore ?? item.validationScore ?? 0);
              const pct = Math.min(100, Math.max(6, (Math.abs(sc) / maxBarScore) * 100));
              const isSelected = item.algorithm === model.algorithm;
              return (
                <div key={item.algorithm} className="space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className={`min-w-0 break-words ${isSelected ? 'font-bold text-[#0A0A0A]' : 'text-neutral-600'}`}>
                      #{item.rank} {item.algorithmLabel} {item.isRecommended ? '• RECOMMENDED' : ''}
                    </span>
                    <span className="font-bold text-[#0A0A0A] shrink-0">
                      {sc.toFixed(4)} <span className="text-neutral-400 font-normal">({item.trainingDurationMs} ms)</span>
                    </span>
                  </div>
                  <div className="w-full h-2.5 bg-neutral-100 rounded-full overflow-hidden border border-neutral-200">
                    <div
                      className={`h-full rounded-full ${item.isRecommended ? 'bg-[#0A0A0A]' : 'bg-neutral-500'}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Task-specific charts */}
      {(taskType === 'classification' || (taskType === 'anomaly_detection' && metrics.hasGroundTruth)) && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {charts.confusionMatrix && (
            <ConfusionMatrixView
              matrix={charts.confusionMatrix.matrix}
              labels={charts.confusionMatrix.labels}
            />
          )}
          {charts.rocCurve && charts.rocCurve.length > 0 && (
            <ROCCurveView rocCurve={charts.rocCurve} rocAuc={metrics.rocAuc} />
          )}
          {charts.prCurve && charts.prCurve.length > 0 && (
            <SvgPRCurve prCurve={charts.prCurve} prAuc={metrics.prAuc} />
          )}
          {charts.learningCurve && charts.learningCurve.length > 1 && (
            <SvgLearningCurve points={charts.learningCurve} />
          )}
        </div>
      )}

      {taskType === 'regression' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {charts.actualVsPredicted && (
            <SvgScatterPlot
              title="ACTUAL VS PREDICTED (HOLDOUT)"
              subtitle={`R² = ${metrics.r2?.toFixed(3) ?? '—'}`}
              xLabel="Actual Value"
              yLabel="Predicted Value"
              points={charts.actualVsPredicted.map((p: any) => ({ x: p.actual, y: p.predicted }))}
              drawIdentityLine
            />
          )}
          {charts.residualPlot && (
            <SvgScatterPlot
              title="RESIDUAL DIAGNOSTIC PLOT"
              subtitle={`RMSE = ${metrics.rmse?.toFixed(3) ?? '—'}`}
              xLabel="Predicted Value"
              yLabel="Residual (Actual - Pred)"
              points={charts.residualPlot.map((p: any) => ({ x: p.predicted, y: p.residual }))}
              drawZeroYLine
            />
          )}
          {charts.learningCurve && charts.learningCurve.length > 1 && (
            <SvgLearningCurve points={charts.learningCurve} />
          )}
        </div>
      )}

      {taskType === 'clustering' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {charts.clusterScatter2D && (
            <SvgScatterPlot
              title="2D PCA CLUSTER PROJECTION"
              subtitle={`${metrics.nClusters ?? '—'} Clusters`}
              xLabel="PC1"
              yLabel="PC2"
              points={charts.clusterScatter2D.map((p: any) => ({ x: p.x, y: p.y, group: p.cluster }))}
            />
          )}
          {charts.kSweep && charts.kSweep.length > 0 && (
            <div className="bg-white border border-neutral-200 rounded-xl p-4 space-y-2">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
                AUTO-K SILHOUETTE SWEEP
              </div>
              <div className="space-y-1.5 font-mono text-xs pt-1">
                {charts.kSweep.map((row: any) => (
                  <div key={row.k} className="flex items-center gap-2">
                    <span className="w-10 text-neutral-600">k={row.k}</span>
                    <div className="flex-1 h-2 bg-neutral-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-[#0A0A0A] rounded-full"
                        style={{ width: `${Math.max(5, Math.min(100, row.silhouette * 100))}%` }}
                      />
                    </div>
                    <span className="w-14 text-right font-bold">{row.silhouette.toFixed(3)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {taskType === 'anomaly_detection' && charts.anomalyScatter2D && (
        <SvgScatterPlot
          title="2D PCA ANOMALY SEPARATION MAP (BLACK = FLAGGED ANOMALY)"
          subtitle={`${metrics.anomalyCount ?? 0} Flagged (${((metrics.anomalyRate ?? 0) * 100).toFixed(2)}%)`}
          xLabel="PC1"
          yLabel="PC2"
          points={charts.anomalyScatter2D.map((p: any) => ({
            x: p.x,
            y: p.y,
            highlight: p.anomaly === 1,
          }))}
        />
      )}

      {taskType === 'time_series' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {charts.forecastPlot && <SvgForecastChart forecastData={charts.forecastPlot} />}
          {charts.residualPlot && (
            <SvgScatterPlot
              title="FORECAST RESIDUALS"
              subtitle={`MAE = ${metrics.mae?.toFixed(3) ?? '—'}`}
              xLabel="Predicted Value"
              yLabel="Forecast Error"
              points={charts.residualPlot.map((p: any) => ({ x: p.predicted, y: p.residual }))}
              drawZeroYLine
            />
          )}
        </div>
      )}

      {taskType === 'dimensionality_reduction' && charts.embedding2D && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <SvgScatterPlot
            title={`${model.algorithm?.toUpperCase()} 2D MANIFOLD EMBEDDING`}
            subtitle={`Trustworthiness = ${metrics.trustworthiness?.toFixed(3) ?? '—'}`}
            xLabel="Component 1"
            yLabel="Component 2"
            points={charts.embedding2D.map((p: any) => ({
              x: p.x,
              y: p.y,
              group: p.label ? p.label.length : 0,
            }))}
          />
          {Array.isArray(metrics.explainedVariancePerComponent) && (
            <div className="bg-white border border-neutral-200 rounded-xl p-4 space-y-2">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A]">
                EXPLAINED VARIANCE RATIO BY COMPONENT
              </div>
              <div className="space-y-2 font-mono text-xs pt-2">
                {metrics.explainedVariancePerComponent.map((ev: number, idx: number) => (
                  <div key={idx} className="flex items-center gap-2">
                    <span className="w-12 text-neutral-600">PC{idx + 1}</span>
                    <div className="flex-1 h-2.5 bg-neutral-100 rounded-full overflow-hidden">
                      <div className="h-full bg-[#0A0A0A]" style={{ width: `${Math.min(100, ev * 100)}%` }} />
                    </div>
                    <span className="w-14 text-right font-bold">{(ev * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {taskType === 'association_rule_mining' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {charts.rulesScatter && charts.rulesScatter.length > 0 && (
            <SvgScatterPlot
              title="ASSOCIATION RULES: SUPPORT VS CONFIDENCE"
              subtitle={`${metrics.ruleCount ?? charts.rulesScatter.length} Rules • Mean Lift = ${metrics.meanLift ?? '—'}`}
              xLabel="Support"
              yLabel="Confidence"
              points={charts.rulesScatter.map((r: any) => ({
                x: r.x,
                y: r.y,
                highlight: Number(r.lift || 1) >= (metrics.meanLift || 1.2),
              }))}
            />
          )}
          {Array.isArray(charts.topRules) && charts.topRules.length > 0 && (
            <div className="bg-white border border-neutral-200 rounded-xl p-4 overflow-x-auto">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#0A0A0A] mb-2">
                TOP DISCOVERED ASSOCIATION RULES (BY LIFT)
              </div>
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="bg-[#0A0A0A] text-white">
                  <tr>
                    <th className="p-2">Rule (Antecedent → Consequent)</th>
                    <th className="p-2">Support</th>
                    <th className="p-2">Conf</th>
                    <th className="p-2">Lift</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-200">
                  {charts.topRules.slice(0, 10).map((r: any, i: number) => (
                    <tr key={i}>
                      <td className="p-2 text-[#0A0A0A] font-medium">{r.ruleLabel}</td>
                      <td className="p-2">{(Number(r.support) * 100).toFixed(1)}%</td>
                      <td className="p-2">{(Number(r.confidence) * 100).toFixed(1)}%</td>
                      <td className="p-2 font-bold">{Number(r.lift).toFixed(2)}×</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
