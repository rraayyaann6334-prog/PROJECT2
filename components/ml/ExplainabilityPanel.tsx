'use client';

import React, { useState } from 'react';
import { Eye, Sparkles } from 'lucide-react';

interface ExplainabilityPanelProps {
  model: any;
}

export default function ExplainabilityPanel({ model }: ExplainabilityPanelProps) {
  const [selectedPredIdx, setSelectedPredIdx] = useState(0);

  if (!model) return null;
  const explain = model.explainability || {};
  const globalShap: any[] = explain.globalShap || [];
  const permImportance: any[] = explain.permutationImportance || model.featureImportance || [];
  const beeswarm: any[] = explain.beeswarmSample || [];
  const localExps: any[] = explain.individualExplanations || [];

  const activeLocal = localExps[selectedPredIdx] || localExps[0];
  const topFeaturesForBeeswarm = globalShap.slice(0, 6).map((g) => g.feature);
  const maxAbsBeeswarm = Math.max(
    0.001,
    ...beeswarm.map((b) => Math.abs(Number(b.shapValue || 0)))
  );

  return (
    <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-5 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.06)]">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-neutral-200">
        <div>
          <span className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-widest">
            EXPLAINABLE ARTIFICIAL INTELLIGENCE (XAI)
          </span>
          <h3 className="font-bold text-sm text-[#0A0A0A] uppercase flex items-center gap-2">
            <Eye className="w-4 h-4 text-[#0A0A0A]" />
            <span>Global &amp; Individual Prediction Explanations</span>
          </h3>
        </div>
        <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] font-semibold text-[#0A0A0A] self-start">
          {explain.method || 'Feature Attribution'}
        </span>
      </div>

      {explain.supported === false && (
        <div className="p-3 rounded-xl bg-neutral-100 border border-neutral-300 text-[11px] font-mono text-neutral-700">
          SHAP / LIME surrogate attributions are automatically disabled for this model family ({explain.method || 'Unsupervised/Manifold'}); only mathematically supported structural attributions are shown.
        </div>
      )}

      {explain.narrative && (
        <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono text-neutral-700 leading-relaxed flex items-start gap-2.5">
          <Sparkles className="w-4 h-4 text-[#0A0A0A] shrink-0 mt-0.5" />
          <span>{explain.narrative}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Global SHAP Importance OR Permutation Importance */}
        {globalShap.length > 0 && (
          <div className="space-y-2.5">
            <div className="text-[11px] font-bold uppercase text-[#0A0A0A]">
              SHAP GLOBAL FEATURE IMPACT (MEAN |SHAP|)
            </div>
            <div className="space-y-2 font-mono text-xs">
              {globalShap.slice(0, 10).map((item) => (
                <div key={item.feature} className="flex items-center gap-2.5">
                  <span className="w-32 truncate text-neutral-700" title={item.feature}>
                    {item.feature}
                  </span>
                  <div className="flex-1 bg-neutral-200 h-2.5 rounded-full overflow-hidden">
                    <div
                      className="bg-[#0A0A0A] h-full rounded-full"
                      style={{ width: `${Math.max(4, Math.min(100, item.normalizedImportance * 100))}%` }}
                    />
                  </div>
                  <span className="w-14 text-right font-bold text-[#0A0A0A]">
                    {(item.normalizedImportance * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {permImportance.length > 0 && (
          <div className="space-y-2.5">
            <div className="text-[11px] font-bold uppercase text-[#0A0A0A]">
              {globalShap.length > 0
                ? 'PERMUTATION IMPORTANCE (HOLDOUT VERIFICATION)'
                : 'FEATURE ATTRIBUTION RANKING'}
            </div>
            <div className="space-y-2 font-mono text-xs">
              {permImportance.slice(0, 10).map((item) => (
                <div key={item.feature} className="flex items-center gap-2.5">
                  <span className="w-32 truncate text-neutral-700" title={item.feature}>
                    {item.feature}
                  </span>
                  <div className="flex-1 bg-neutral-200 h-2.5 rounded-full overflow-hidden">
                    <div
                      className="bg-neutral-700 h-full rounded-full"
                      style={{ width: `${Math.max(4, Math.min(100, item.importance * 100))}%` }}
                    />
                  </div>
                  <span className="w-14 text-right font-bold text-[#0A0A0A]">
                    {(item.importance * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* SHAP Summary Dot/Beeswarm Strip Plot */}
      {topFeaturesForBeeswarm.length > 0 && beeswarm.length > 0 && (
        <div className="pt-2 border-t border-neutral-100 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase text-[#0A0A0A]">
              SHAP SUMMARY DISTRIBUTION (LIGHT = LOW FEATURE VALUE • BLACK = HIGH FEATURE VALUE)
            </span>
          </div>
          <div className="space-y-2 bg-[#FAFAFA] border border-neutral-200 rounded-xl p-3 sm:p-4 font-mono text-[10px]">
            {topFeaturesForBeeswarm.map((fname) => {
              const pts = beeswarm.filter((b) => b.feature === fname);
              return (
                <div key={fname} className="flex items-center gap-2 sm:gap-3 min-w-0">
                  <span className="w-24 sm:w-32 shrink-0 truncate font-semibold text-[#0A0A0A]" title={fname}>
                    {fname}
                  </span>
                  <div className="relative flex-1 min-w-0 h-5 bg-white border border-neutral-200 rounded">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-neutral-300" />
                    {pts.map((pt, idx) => {
                      const normPos = 50 + (Number(pt.shapValue) / maxAbsBeeswarm) * 44;
                      const gray = Math.round(215 - Number(pt.normalizedValue || 0) * 205);
                      return (
                        <span
                          key={idx}
                          title={`${fname}=${pt.featureValue} | SHAP=${pt.shapValue}`}
                          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2 h-2 rounded-full border border-[#0A0A0A]"
                          style={{
                            left: `${Math.max(4, Math.min(96, normPos))}%`,
                            backgroundColor: `rgb(${gray},${gray},${gray})`,
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
            <div className="flex flex-wrap justify-between gap-2 text-[9px] text-neutral-500 pl-26 sm:pl-35">
              <span>← Lower</span>
              <span>Baseline (0)</span>
              <span>Higher →</span>
            </div>
          </div>
        </div>
      )}

      {/* Individual Prediction Local Explanations */}
      {localExps.length > 0 && activeLocal && (
        <div className="pt-2 border-t border-neutral-100 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase text-[#0A0A0A]">
              INDIVIDUAL PREDICTION FEATURE CONTRIBUTION BREAKDOWN
            </span>
            <div className="flex flex-wrap gap-1.5">
              {localExps.map((exp, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setSelectedPredIdx(idx)}
                  className={`min-h-[34px] px-3 py-1 rounded-full text-[10px] font-mono border transition-colors ${
                    selectedPredIdx === idx
                      ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                      : 'bg-white text-neutral-600 border-neutral-300 hover:border-[#0A0A0A]'
                  }`}
                >
                  Holdout Case #{idx + 1} (Pred: {String(exp.predictedOutput)})
                </button>
              ))}
            </div>
          </div>

          <div className="p-3 sm:p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-3">
            <div className="text-xs font-mono text-[#0A0A0A] font-medium">
              {activeLocal.explanation}
            </div>
            <div className="space-y-2 font-mono text-xs">
              {(activeLocal.topContributions || []).slice(0, 6).map((c: any) => {
                const maxC = Math.max(
                  0.001,
                  ...(activeLocal.topContributions || []).map((t: any) => Math.abs(t.shapContribution || 0))
                );
                const widthPct = Math.min(100, (Math.abs(c.shapContribution) / maxC) * 100);
                const isPos = c.direction === 'positive';
                return (
                  <div key={c.feature} className="flex flex-col min-[420px]:flex-row min-[420px]:items-center gap-1 min-[420px]:gap-2.5 text-[11px]">
                    <div className="flex items-center justify-between gap-2 min-[420px]:w-36 shrink-0">
                      <span className="truncate text-neutral-700" title={`${c.feature} = ${c.value}`}>
                        {c.feature} ({c.value})
                      </span>
                      <span className="min-[420px]:hidden font-bold text-[#0A0A0A] shrink-0">
                        {isPos ? '+' : ''}{c.shapContribution}
                      </span>
                    </div>
                    <div className="flex-1 bg-neutral-200 h-2 rounded-full overflow-hidden min-w-[60px]">
                      <div
                        className={`h-full rounded-full ${isPos ? 'bg-[#0A0A0A]' : 'bg-neutral-500'}`}
                        style={{ width: `${Math.max(4, widthPct)}%` }}
                      />
                    </div>
                    <span className="hidden min-[420px]:inline-block w-18 text-right font-bold text-[#0A0A0A] shrink-0">
                      {isPos ? '+' : ''}{c.shapContribution}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
