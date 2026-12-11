'use client';

import React, { useState } from 'react';
import { Award, Cpu, Layers, ShieldAlert, Sparkles } from 'lucide-react';

interface RecommendationsTabProps {
  algoRec: any;
  taskDetection: any;
  onTrainRecommendations: (algoIds: string[], mode: 'auto' | 'manual') => void;
}

function RecommendationGroupCard({
  title,
  badge,
  subtitle,
  items,
  onSelectManual,
}: {
  title: string;
  badge: string;
  subtitle: string;
  items: any[];
  onSelectManual: (id: string) => void;
}) {
  if (!items || items.length === 0) return null;

  return (
    <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-neutral-200">
        <div>
          <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
            {badge}
          </span>
          <h3 className="text-sm font-bold text-[#0A0A0A] uppercase">{title}</h3>
          <p className="text-[11px] font-mono text-neutral-500 mt-0.5">{subtitle}</p>
        </div>
        <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] font-semibold text-[#0A0A0A] self-start">
          {items.length} Candidate{items.length === 1 ? '' : 's'}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {items.map((algo: any) => (
          <div
            key={algo.id}
            className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2.5 flex flex-col justify-between"
          >
            <div className="space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="font-bold text-sm text-[#0A0A0A]">{algo.name}</div>
                  <div className="text-[10px] font-mono text-neutral-500">
                    {algo.category || algo.family} • {algo.library} • Complexity: {algo.complexity?.level || 'Moderate'}
                  </div>
                </div>
                <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono text-[10px] font-semibold shrink-0">
                  {algo.compatibilityLevel || `Fit ${algo.suitabilityScore}`}
                </span>
              </div>

              <div className="text-xs font-mono text-[#0A0A0A] bg-white p-2.5 rounded-lg border border-neutral-200">
                <strong className="uppercase text-[10px] text-neutral-500 block mb-0.5">WHY RECOMMENDED:</strong>
                {algo.whyRecommended || (algo.reasons || []).join(' ')}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] font-mono">
                <div className="p-2 rounded-lg bg-white border border-neutral-200">
                  <div className="font-bold text-[10px] uppercase text-[#0A0A0A]">EXPECTED STRENGTHS</div>
                  {(algo.advantages || []).slice(0, 2).map((s: string, i: number) => (
                    <div key={i} className="text-neutral-700 mt-0.5">• {s}</div>
                  ))}
                </div>
                <div className="p-2 rounded-lg bg-white border border-neutral-200">
                  <div className="font-bold text-[10px] uppercase text-[#0A0A0A]">LIMITATIONS</div>
                  {(algo.limitations || []).slice(0, 2).map((l: string, i: number) => (
                    <div key={i} className="text-neutral-600 mt-0.5">• {l}</div>
                  ))}
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-neutral-200 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono">
              <span className="text-neutral-500">
                Train: {algo.complexity?.train || 'Polynomial'} • Compatibility Score: {algo.suitabilityScore}/100
              </span>
              <button
                type="button"
                onClick={() => onSelectManual(algo.id)}
                className="min-h-[34px] px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] font-semibold text-[#0A0A0A] shrink-0"
              >
                Configure in Manual →
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function RecommendationsTab({
  algoRec,
  taskDetection,
  onTrainRecommendations,
}: RecommendationsTabProps) {
  const [showSkipped, setShowSkipped] = useState(false);

  if (!algoRec || !taskDetection) {
    return (
      <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
        Analyze a dataset first to inspect 3-tier model suitability recommendations.
      </div>
    );
  }

  const bestRecs: any[] = algoRec.bestRecommendations || (algoRec.recommended || []).slice(0, 4);
  const altRecs: any[] = algoRec.alternativeRecommendations || (algoRec.allSuitable || []).slice(4, 10);
  const advRecs: any[] = algoRec.advancedRecommendations || [];
  const skipped: any[] = algoRec.skipped || (algoRec.catalog || []).filter((c: any) => !c.suitable);

  return (
    <div className="space-y-6">
      <div className="bg-white border-2 border-[#0A0A0A] rounded-2xl p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="text-[10px] font-mono font-bold text-neutral-500 uppercase tracking-widest flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-[#0A0A0A]" />
            <span>PRE-TRAINING INTELLIGENT RECOMMENDATION ENGINE • NO SYNTHETIC ACCURACY GUESSES</span>
          </div>
          <h2 className="text-lg font-extrabold text-[#0A0A0A]">
            Task: {taskDetection.detectedTask?.replace(/_/g, ' ').toUpperCase()} — {algoRec.allSuitable?.length || 0} Compatible Algorithms Shortlisted ({skipped.length} Excluded)
          </h2>
          <p className="text-xs font-mono text-neutral-600">
            Algorithms are scored purely on sample count, dimensionality, class balance, collinearity, missingness, and computational feasibility. Actual validation &amp; test metrics are measured during training.
          </p>
        </div>

        <div className="flex flex-wrap gap-2 shrink-0">
          <button
            type="button"
            onClick={() => onTrainRecommendations((algoRec.recommended || bestRecs).map((a: any) => a.id), 'auto')}
            className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 inline-flex items-center gap-1.5"
          >
            <Award className="w-3.5 h-3.5" />
            <span>Train Top Shortlist ({(algoRec.recommended || bestRecs).length})</span>
          </button>
          {advRecs.length > 0 && (
            <button
              type="button"
              onClick={() =>
                onTrainRecommendations(
                  [...bestRecs.slice(0, 3), ...advRecs.slice(0, 2)].map((a: any) => a.id),
                  'manual'
                )
              }
              className="px-4 py-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold text-[#0A0A0A] inline-flex items-center gap-1.5"
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Benchmark Best + Advanced</span>
            </button>
          )}
        </div>
      </div>

      <RecommendationGroupCard
        title="A. Best Recommendations"
        badge="TIER A • PRIMARY CANDIDATES"
        subtitle="Highest dataset suitability combining predictive power, stability, and problem alignment."
        items={bestRecs}
        onSelectManual={(id) => onTrainRecommendations([id], 'manual')}
      />

      <RecommendationGroupCard
        title="B. Alternative Recommendations"
        badge="TIER B • COMPLEMENTARY BASELINES"
        subtitle="Compatible estimators from distinct algorithmic families worthwhile to compare against Tier A."
        items={altRecs}
        onSelectManual={(id) => onTrainRecommendations([id], 'manual')}
      />

      <RecommendationGroupCard
        title="C. Advanced Recommendations"
        badge="TIER C • DEEP LEARNING & HIGH-CAPACITY ARCHITECTURES"
        subtitle="PyTorch neural networks, self-attention transformers, out-of-fold stacking, and spectral learners justified by dataset scale."
        items={advRecs}
        onSelectManual={(id) => onTrainRecommendations([id], 'manual')}
      />

      {skipped.length > 0 && (
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-bold uppercase text-[#0A0A0A]">
              <ShieldAlert className="w-4 h-4 shrink-0" />
              <span>Filtered-Out / Incompatible Algorithms ({skipped.length})</span>
            </div>
            <button
              type="button"
              onClick={() => setShowSkipped((v) => !v)}
              className="min-h-[34px] px-3 py-1 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-[10px] font-mono font-semibold shrink-0"
            >
              {showSkipped ? 'Hide Excluded Reasons' : `Inspect Excluded (${skipped.length})`}
            </button>
          </div>
          {showSkipped && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs font-mono pt-2">
              {skipped.map((s: any) => (
                <div key={s.id} className="p-3 rounded-xl bg-neutral-50 border border-neutral-200">
                  <div className="font-bold text-[#0A0A0A]">
                    {s.name} <span className="text-neutral-500 font-normal">({s.library})</span>
                  </div>
                  <div className="text-[11px] text-neutral-600 mt-0.5">Excluded: {s.skipReason}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
