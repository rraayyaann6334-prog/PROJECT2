'use client';

import React from 'react';
import { Eye, Scale } from 'lucide-react';
import AutoMlCharts from '@/components/ml/AutoMlCharts';

const TASK_LABELS: Record<string, string> = {
  classification: 'Classification',
  regression: 'Regression',
  clustering: 'Clustering',
  time_series: 'Time-Series Forecasting',
  anomaly_detection: 'Anomaly Detection',
  dimensionality_reduction: 'Dimensionality Reduction',
  association_rule_mining: 'Association Rule Mining',
};

interface ComparisonResultsTabProps {
  jobResults: any;
  inspectedModel: any;
  onSelectModel: (m: any) => void;
  onOpenExplainability: () => void;
  onOpenHistory: () => void;
}

export default function ComparisonResultsTab({
  jobResults,
  inspectedModel,
  onSelectModel,
  onOpenExplainability,
  onOpenHistory,
}: ComparisonResultsTabProps) {
  const bestRec = jobResults?.bestRecommendation;
  const leaderboard: any[] = jobResults?.leaderboard || [];
  const activeTask = jobResults?.taskType || 'classification';

  if (!jobResults || !bestRec || leaderboard.length === 0) {
    return (
      <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
        No trained experiment results loaded yet. Launch training or reload an experiment from History.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Intelligent Best Model Recommendation Banner */}
      <div className="bg-white border-2 border-[#0A0A0A] rounded-2xl p-6 shadow-[0_14px_40px_-16px_rgba(0,0,0,0.12)] space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-4 border-b border-neutral-200">
          <div>
            <span className="text-[10px] font-mono font-bold text-neutral-500 uppercase tracking-widest">
              INTELLIGENT BEST MODEL RECOMMENDATION • {TASK_LABELS[activeTask] || activeTask}
            </span>
            <h2 className="text-2xl font-extrabold text-[#0A0A0A] mt-0.5">
              {bestRec.recommendedLabel}
            </h2>
          </div>
          <div className="flex flex-wrap gap-2 font-mono text-xs">
            <span className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white font-semibold">
              {bestRec.primaryMetric?.toUpperCase()}: {bestRec.testScore ?? bestRec.validationScore}
            </span>
            <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-semibold text-[#0A0A0A]">
              {bestRec.stabilityLabel}
            </span>
            <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 text-neutral-700">
              {bestRec.trainingDurationMs} ms
            </span>
          </div>
        </div>

        <p className="text-xs font-mono text-[#0A0A0A] leading-relaxed bg-[#FAFAFA] p-4 rounded-xl border border-neutral-200">
          {bestRec.reason}
        </p>

        {/* Close-Contest Trade-off Box */}
        {bestRec.closeContest && bestRec.tradeoffSummary && (
          <div className="p-4 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs font-mono space-y-1.5">
            <div className="font-bold uppercase text-[10px] text-[#0A0A0A] flex items-center gap-1.5">
              <Scale className="w-3.5 h-3.5" />
              <span>MULTI-MODEL TRADE-OFF ADVISORY (CLOSE STATISTICAL MARGIN)</span>
            </div>
            <p className="text-neutral-800">{bestRec.tradeoffSummary}</p>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
            <div className="font-bold text-[#0A0A0A] uppercase text-[10px]">KEY ADVANTAGES</div>
            {(bestRec.advantages || []).map((a: string, i: number) => (
              <div key={i} className="text-neutral-700">• {a}</div>
            ))}
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
            <div className="font-bold text-[#0A0A0A] uppercase text-[10px]">LIMITATIONS &amp; CAVEATS</div>
            {(bestRec.limitations || []).map((l: string, i: number) => (
              <div key={i} className="text-neutral-700">• {l}</div>
            ))}
            <div className="text-[10px] text-neutral-500 pt-1">{bestRec.disclaimer}</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
            <div className="font-bold text-[#0A0A0A] uppercase text-[10px]">VALIDATION &amp; HYPERPARAMETERS</div>
            <div className="text-neutral-700">Split: {jobResults.splitMeta?.splitStrategy}</div>
            <div className="text-neutral-700">
              CV: {bestRec.cvMean !== null && bestRec.cvMean !== undefined ? `${bestRec.cvMean} ± ${bestRec.cvStd}` : jobResults.splitMeta?.cvStrategy}
            </div>
            <div className="text-[10px] text-neutral-500 break-all pt-1">
              Params: {JSON.stringify(bestRec.hyperparameters || {})}
            </div>
          </div>
        </div>
      </div>

      {/* Model Comparison Leaderboard */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
          <div>
            <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
              MULTI-MODEL BENCHMARK LEADERBOARD (CLICK ANY ROW TO INSPECT)
            </span>
            <h3 className="font-bold text-sm text-[#0A0A0A] uppercase">
              Evaluated Candidate Models ({leaderboard.length})
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {jobResults.splitMeta?.flamlBenchmark && (
              <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] text-neutral-700">
                FLAML Ref: {jobResults.splitMeta.flamlBenchmark.bestEstimator} (loss={jobResults.splitMeta.flamlBenchmark.bestLoss})
              </span>
            )}
            <button
              type="button"
              onClick={onOpenExplainability}
              className="min-h-[36px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[10px] font-mono font-semibold"
            >
              <Eye className="w-3 h-3" />
              <span>Inspect XAI →</span>
            </button>
            <button
              type="button"
              onClick={onOpenHistory}
              className="min-h-[36px] px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-[10px] font-mono font-semibold"
            >
              Downloads &amp; Deployment →
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-[#0A0A0A] text-white">
              <tr>
                <th className="p-2.5">Rank</th>
                <th className="p-2.5">Algorithm</th>
                <th className="p-2.5">CV / Val</th>
                <th className="p-2.5">Test ({jobResults.primaryMetric})</th>
                {activeTask === 'classification' && (
                  <>
                    <th className="p-2.5">Acc</th>
                    <th className="p-2.5">F1</th>
                    <th className="p-2.5">ROC-AUC</th>
                    <th className="p-2.5">LogLoss</th>
                  </>
                )}
                {activeTask === 'regression' && (
                  <>
                    <th className="p-2.5">R²</th>
                    <th className="p-2.5">RMSE</th>
                    <th className="p-2.5">MAE</th>
                  </>
                )}
                {activeTask === 'time_series' && (
                  <>
                    <th className="p-2.5">RMSE</th>
                    <th className="p-2.5">MAE</th>
                    <th className="p-2.5">MAPE / sMAPE</th>
                  </>
                )}
                {activeTask === 'clustering' && (
                  <>
                    <th className="p-2.5">Silhouette</th>
                    <th className="p-2.5">DB Index</th>
                    <th className="p-2.5">CH Score</th>
                    <th className="p-2.5">Clusters</th>
                  </>
                )}
                {activeTask === 'anomaly_detection' && (
                  <>
                    <th className="p-2.5">Flagged</th>
                    <th className="p-2.5">PR-AUC / Contrast</th>
                    <th className="p-2.5">F1</th>
                  </>
                )}
                {activeTask === 'dimensionality_reduction' && (
                  <>
                    <th className="p-2.5">Trustworthiness</th>
                    <th className="p-2.5">Variance</th>
                  </>
                )}
                {activeTask === 'association_rule_mining' && (
                  <>
                    <th className="p-2.5">Rules</th>
                    <th className="p-2.5">Mean Support</th>
                    <th className="p-2.5">Mean Conf</th>
                    <th className="p-2.5">Mean Lift</th>
                  </>
                )}
                <th className="p-2.5">Duration</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-200">
              {leaderboard.map((item) => {
                const isInspected = inspectedModel?.algorithm === item.algorithm;
                const m = item.metrics || {};
                return (
                  <tr
                    key={item.algorithm}
                    onClick={() => onSelectModel(item)}
                    className={`cursor-pointer transition-colors ${
                      isInspected
                        ? 'bg-neutral-200/70 font-bold'
                        : item.isRecommended
                        ? 'bg-neutral-50 hover:bg-neutral-100'
                        : 'hover:bg-[#FAFAFA]'
                    }`}
                  >
                    <td className="p-2.5">#{item.rank} {item.isRecommended ? '★' : ''}</td>
                    <td className="p-2.5 text-[#0A0A0A]">{item.algorithmLabel}</td>
                    <td className="p-2.5">
                      {item.cvMean !== null && item.cvMean !== undefined
                        ? `${item.cvMean} ± ${item.cvStd}`
                        : item.validationScore ?? '—'}
                    </td>
                    <td className="p-2.5 font-extrabold text-[#0A0A0A]">{item.testScore ?? '—'}</td>
                    {activeTask === 'classification' && (
                      <>
                        <td className="p-2.5">{typeof m.accuracy === 'number' ? `${(m.accuracy * 100).toFixed(1)}%` : '—'}</td>
                        <td className="p-2.5">{typeof m.f1Score === 'number' ? m.f1Score.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.rocAuc === 'number' ? m.rocAuc.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.logLoss === 'number' ? m.logLoss.toFixed(3) : '—'}</td>
                      </>
                    )}
                    {activeTask === 'regression' && (
                      <>
                        <td className="p-2.5">{typeof m.r2 === 'number' ? m.r2.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.rmse === 'number' ? m.rmse.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.mae === 'number' ? m.mae.toFixed(3) : '—'}</td>
                      </>
                    )}
                    {activeTask === 'time_series' && (
                      <>
                        <td className="p-2.5">{typeof m.rmse === 'number' ? m.rmse.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.mae === 'number' ? m.mae.toFixed(3) : '—'}</td>
                        <td className="p-2.5">
                          {typeof m.mape === 'number'
                            ? `${m.mape.toFixed(1)}%`
                            : typeof m.smape === 'number'
                            ? `${m.smape.toFixed(1)}%`
                            : '—'}
                        </td>
                      </>
                    )}
                    {activeTask === 'clustering' && (
                      <>
                        <td className="p-2.5">{typeof m.silhouetteScore === 'number' ? m.silhouetteScore.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.daviesBouldinIndex === 'number' ? m.daviesBouldinIndex.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.calinskiHarabaszScore === 'number' ? m.calinskiHarabaszScore.toFixed(1) : '—'}</td>
                        <td className="p-2.5">{m.nClusters ?? '—'}</td>
                      </>
                    )}
                    {activeTask === 'anomaly_detection' && (
                      <>
                        <td className="p-2.5">{m.anomalyCount ?? 0} ({((m.anomalyRate || 0) * 100).toFixed(1)}%)</td>
                        <td className="p-2.5">{typeof m.prAuc === 'number' ? m.prAuc.toFixed(3) : typeof m.scoreContrast === 'number' ? m.scoreContrast.toFixed(2) : '—'}</td>
                        <td className="p-2.5">{typeof m.f1Score === 'number' ? m.f1Score.toFixed(3) : '—'}</td>
                      </>
                    )}
                    {activeTask === 'dimensionality_reduction' && (
                      <>
                        <td className="p-2.5">{typeof m.trustworthiness === 'number' ? m.trustworthiness.toFixed(3) : '—'}</td>
                        <td className="p-2.5">{typeof m.explainedVariance === 'number' ? `${(m.explainedVariance * 100).toFixed(1)}%` : 'Manifold'}</td>
                      </>
                    )}
                    {activeTask === 'association_rule_mining' && (
                      <>
                        <td className="p-2.5">{m.ruleCount ?? 0}</td>
                        <td className="p-2.5">{typeof m.meanSupport === 'number' ? `${(m.meanSupport * 100).toFixed(1)}%` : '—'}</td>
                        <td className="p-2.5">{typeof m.meanConfidence === 'number' ? `${(m.meanConfidence * 100).toFixed(1)}%` : '—'}</td>
                        <td className="p-2.5 font-bold">{typeof m.meanLift === 'number' ? `${m.meanLift.toFixed(2)}×` : '—'}</td>
                      </>
                    )}
                    <td className="p-2.5 text-neutral-500">{item.trainingDurationMs} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Diagnostic Visualizations for Inspected Model */}
      {inspectedModel && (
        <AutoMlCharts
          taskType={activeTask}
          model={inspectedModel}
          leaderboard={leaderboard}
          primaryMetric={jobResults.primaryMetric || ''}
        />
      )}
    </div>
  );
}
