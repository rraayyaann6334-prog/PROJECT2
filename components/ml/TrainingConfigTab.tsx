'use client';

import React, { useState } from 'react';
import {
  BrainCircuit,
  CheckCircle2,
  Cpu,
  Loader2,
  Settings2,
  ShieldCheck,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { getCatalogAlgorithmById } from '@/lib/automl-catalog';

const TASK_LABELS: Record<string, string> = {
  classification: 'Classification',
  regression: 'Regression',
  clustering: 'Clustering',
  time_series: 'Time-Series Forecasting',
  anomaly_detection: 'Anomaly Detection',
  dimensionality_reduction: 'Dimensionality Reduction',
  association_rule_mining: 'Association Rule Mining',
};

interface TrainingConfigTabProps {
  profile: any;
  taskDetection: any;
  algoRec: any;
  analyzing: boolean;
  trainingMode: 'auto' | 'manual';
  setTrainingMode: (m: 'auto' | 'manual') => void;
  taskOverride: string;
  setTaskOverride: (v: string) => void;
  targetOverride: string;
  setTargetOverride: (v: string) => void;
  timeColumn: string;
  setTimeColumn: (v: string) => void;
  groupColumn: string;
  setGroupColumn: (v: string) => void;
  primaryMetric: string;
  setPrimaryMetric: (v: string) => void;
  validationStrategy: string;
  setValidationStrategy: (v: string) => void;
  computeBudget: 'fast' | 'balanced' | 'thorough';
  setComputeBudget: (v: 'fast' | 'balanced' | 'thorough') => void;
  selectedAlgorithms: string[];
  toggleAlgorithm: (id: string) => void;
  selectedFeatures: string[];
  toggleFeature: (colName: string) => void;
  manualHyperparams: Record<string, Record<string, any>>;
  setManualHyperparam: (algoId: string, hpName: string, value: any) => void;
  handleDuplicates: boolean;
  setHandleDuplicates: (v: boolean) => void;
  handleOutliers: boolean;
  setHandleOutliers: (v: boolean) => void;
  enableFeatureSelection: boolean;
  setEnableFeatureSelection: (v: boolean) => void;
  enableSmote: boolean;
  setEnableSmote: (v: boolean) => void;
  kFolds: number;
  setKFolds: (v: number) => void;
  optunaTrials: number;
  setOptunaTrials: (v: number) => void;
  jobProgress: any;
  onRunAnalysis: (opts?: { objective?: string; task?: string; target?: string; budget?: 'fast' | 'balanced' | 'thorough' }) => void;
  onLaunchTraining: () => void;
}

export default function TrainingConfigTab({
  profile,
  taskDetection,
  algoRec,
  analyzing,
  trainingMode,
  setTrainingMode,
  taskOverride,
  setTaskOverride,
  targetOverride,
  setTargetOverride,
  timeColumn,
  setTimeColumn,
  groupColumn,
  setGroupColumn,
  primaryMetric,
  setPrimaryMetric,
  validationStrategy,
  setValidationStrategy,
  computeBudget,
  setComputeBudget,
  selectedAlgorithms,
  toggleAlgorithm,
  selectedFeatures,
  toggleFeature,
  manualHyperparams,
  setManualHyperparam,
  handleDuplicates,
  setHandleDuplicates,
  handleOutliers,
  setHandleOutliers,
  enableFeatureSelection,
  setEnableFeatureSelection,
  enableSmote,
  setEnableSmote,
  kFolds,
  setKFolds,
  optunaTrials,
  setOptunaTrials,
  jobProgress,
  onRunAnalysis,
  onLaunchTraining,
}: TrainingConfigTabProps) {
  const [showFullCatalog, setShowFullCatalog] = useState(false);

  if (!taskDetection || !algoRec) {
    return (
      <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
        Analyze a dataset first to configure Automatic or Manual AutoML training.
      </div>
    );
  }

  const hideTarget = ['clustering', 'dimensionality_reduction', 'association_rule_mining'].includes(taskOverride);
  const configurableSelected =
    trainingMode === 'manual'
      ? selectedAlgorithms.filter((id) => (getCatalogAlgorithmById(id)?.hyperparameters.length || 0) > 0)
      : [];

  return (
    <div className="space-y-6">
      {/* Operating Mode Switcher: Automatic vs Manual */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-neutral-200">
          <div>
            <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
              OPERATING PARADIGM • AUTOMATIC VS MANUAL CONTROL
            </span>
            <h2 className="text-base font-bold text-[#0A0A0A] uppercase flex items-center gap-2">
              <Settings2 className="w-4 h-4" />
              <span>Model Selection, Validation &amp; Hyperparameter Orchestrator</span>
            </h2>
          </div>

          <div className="inline-flex flex-wrap bg-[#FAFAFA] border border-neutral-300 p-1 rounded-2xl sm:rounded-full font-mono text-xs self-start max-w-full">
            <button
              type="button"
              onClick={() => setTrainingMode('auto')}
              className={`min-h-[36px] px-4 py-1.5 rounded-full font-semibold transition-colors ${
                trainingMode === 'auto' ? 'bg-[#0A0A0A] text-white' : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              Automatic Mode
            </button>
            <button
              type="button"
              onClick={() => setTrainingMode('manual')}
              className={`min-h-[36px] px-4 py-1.5 rounded-full font-semibold transition-colors ${
                trainingMode === 'manual' ? 'bg-[#0A0A0A] text-white' : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              Manual Mode
            </button>
          </div>
        </div>

        <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono text-neutral-700 flex items-start gap-2.5">
          <Sparkles className="w-4 h-4 shrink-0 mt-0.5 text-[#0A0A0A]" />
          <span>
            {trainingMode === 'auto'
              ? 'Automatic Mode uses detected task characteristics, selects Tier A/B algorithms, tunes hyperparameters via Optuna TPE inside leakage-free CV folds, and ranks candidates automatically.'
              : 'Manual Mode puts full control in your hands: override ML task, validation split strategy, exact candidate algorithms across 13 categories, and custom hyperparameter configurations.'}
          </span>
        </div>

        {/* Core Configuration Controls */}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 font-mono">
          <div className="min-w-0">
            <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
              ML PARADIGM:
            </label>
            <select
              value={taskOverride}
              onChange={(e) => {
                const nextTask = e.target.value;
                setTaskOverride(nextTask);
                onRunAnalysis({ task: nextTask });
              }}
              className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
            >
              {Object.entries(TASK_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>
                  {lbl}
                </option>
              ))}
            </select>
          </div>

          {!hideTarget && (
            <div className="min-w-0">
              <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                {taskOverride === 'anomaly_detection' ? 'OPTIONAL GROUND-TRUTH LABEL:' : 'TARGET COLUMN (Y):'}
              </label>
              <select
                value={targetOverride}
                onChange={(e) => {
                  const nextTgt = e.target.value;
                  setTargetOverride(nextTgt);
                  onRunAnalysis({ task: taskOverride, target: nextTgt });
                }}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                {taskOverride === 'anomaly_detection' && <option value="">Unsupervised (No Labels)</option>}
                {(profile?.columns || []).map((c: any) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.inferredType})
                  </option>
                ))}
              </select>
            </div>
          )}

          {taskOverride === 'time_series' && (
            <div className="min-w-0">
              <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                DATETIME INDEX COLUMN:
              </label>
              <select
                value={timeColumn}
                onChange={(e) => setTimeColumn(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                {(profile?.columns || []).map((c: any) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.inferredType})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="min-w-0">
            <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
              PRIMARY EVALUATION METRIC:
            </label>
            <select
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
            >
              {(taskDetection.availablePrimaryMetrics || []).map((m: any) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          {trainingMode === 'auto' ? (
            <div className="min-w-0">
              <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                COMPUTE &amp; TUNING BUDGET:
              </label>
              <select
                value={computeBudget}
                onChange={(e) => {
                  const b = e.target.value as 'fast' | 'balanced' | 'thorough';
                  setComputeBudget(b);
                  setOptunaTrials(b === 'fast' ? 3 : b === 'balanced' ? 6 : 12);
                  onRunAnalysis({ budget: b });
                }}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="fast">Fast Exploration (Top 3 • 3 Trials)</option>
                <option value="balanced">Balanced AutoML (Top 6 • 6 Trials)</option>
                <option value="thorough">Thorough Search (All Tiers • 12 Trials)</option>
              </select>
            </div>
          ) : (
            <div className="min-w-0">
              <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                VALIDATION STRATEGY:
              </label>
              <select
                value={validationStrategy}
                onChange={(e) => setValidationStrategy(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="auto">Automatic Leak-Free Strategy</option>
                <option value="stratified">Stratified K-Fold Split</option>
                <option value="kfold">Standard K-Fold Split</option>
                <option value="group">Group-Isolated Split (Requires Group Col)</option>
                <option value="time_series">Chronological Time-Series Split</option>
              </select>
            </div>
          )}

          {trainingMode === 'manual' && (
            <>
              <div className="min-w-0">
                <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                  CV FOLDS:
                </label>
                <select
                  value={kFolds}
                  onChange={(e) => setKFolds(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  {[2, 3, 5, 10].map((k) => (
                    <option key={k} value={k}>
                      {k}-Fold Cross-Validation
                    </option>
                  ))}
                </select>
              </div>
              {validationStrategy === 'group' && (
                <div className="min-w-0">
                  <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                    SUBJECT / GROUP COLUMN:
                  </label>
                  <select
                    value={groupColumn}
                    onChange={(e) => setGroupColumn(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                  >
                    <option value="">-- Select Group ID --</option>
                    {(profile?.columns || []).map((c: any) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </>
          )}
        </div>

        {/* Reviewable Preprocessing Controls */}
        <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-bold text-[#0A0A0A] uppercase">
              <ShieldCheck className="w-4 h-4" />
              <span>Leakage-Free Preprocessing Pipeline</span>
            </div>
            <span className="text-[10px] font-mono text-neutral-500">
              Fit strictly on training folds inside cross-validation
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
            <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
              <input
                type="checkbox"
                checked={handleDuplicates}
                onChange={(e) => setHandleDuplicates(e.target.checked)}
                className="accent-[#0A0A0A]"
              />
              <span>Deduplicate ({profile?.duplicateRows || 0})</span>
            </label>
            <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
              <input
                type="checkbox"
                checked={handleOutliers}
                onChange={(e) => setHandleOutliers(e.target.checked)}
                className="accent-[#0A0A0A]"
              />
              <span>Robust / Outlier Clipping</span>
            </label>
            <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
              <input
                type="checkbox"
                checked={enableFeatureSelection}
                onChange={(e) => setEnableFeatureSelection(e.target.checked)}
                className="accent-[#0A0A0A]"
              />
              <span>SelectKBest Pruning</span>
            </label>
            {taskOverride === 'classification' && (
              <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(enableSmote)}
                  onChange={(e) => setEnableSmote(e.target.checked)}
                  className="accent-[#0A0A0A]"
                />
                <span>Fold-Safe SMOTE &amp; Weights</span>
              </label>
            )}
          </div>

          {Array.isArray(profile?.columns) && profile.columns.length > 0 && (
            <div className="pt-2 border-t border-neutral-200 space-y-2">
              <div className="flex items-center justify-between text-[10px] font-mono text-neutral-600 uppercase">
                <span>ACTIVE PREDICTOR FEATURES ({selectedFeatures.length > 0 ? selectedFeatures.length : 'Auto-Detected'})</span>
                <span className="text-neutral-400">Click columns to include or exclude from modeling</span>
              </div>
              <div className="max-h-28 overflow-y-auto flex flex-wrap gap-1.5">
                {(profile.columns as any[])
                  .filter((c) => c.name !== targetOverride && c.name !== timeColumn)
                  .map((c) => {
                    const active = selectedFeatures.includes(c.name);
                    return (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => toggleFeature(c.name)}
                        className={`px-2.5 py-1 rounded-full text-[10px] font-mono border transition-colors ${
                          active
                            ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] font-semibold'
                            : 'bg-white text-neutral-600 border-neutral-300 hover:border-[#0A0A0A]'
                        }`}
                      >
                        {c.name}
                      </button>
                    );
                  })}
              </div>
            </div>
          )}
        </div>

        {/* Algorithm Selection Grid */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                {trainingMode === 'auto'
                  ? `Queued Estimators (${selectedAlgorithms.length} of ${algoRec.allSuitable?.length || 0} Suitable)`
                  : `Manual Estimator Selection (${selectedAlgorithms.length} Selected)`}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setShowFullCatalog((v) => !v)}
              className="px-3.5 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[11px] font-mono font-semibold"
            >
              {showFullCatalog ? 'Show Suitable Only' : `Inspect Full Task Catalog (${algoRec.catalog?.length || 0})`}
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {(showFullCatalog ? algoRec.catalog : algoRec.allSuitable || []).map((algo: any) => {
              const isChecked = selectedAlgorithms.includes(algo.id);
              const isRec = (algoRec.bestRecommendations || algoRec.recommended || []).some((r: any) => r.id === algo.id);
              return (
                <div
                  key={algo.id}
                  onClick={() => algo.available && toggleAlgorithm(algo.id)}
                  className={`p-3.5 rounded-xl border transition-all cursor-pointer ${
                    !algo.suitable
                      ? 'bg-neutral-50 border-neutral-200 opacity-65'
                      : isChecked
                      ? 'bg-[#FAFAFA] border-[#0A0A0A] shadow-xs'
                      : 'bg-white border-neutral-200 hover:border-neutral-400'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={isChecked}
                        disabled={!algo.available}
                        onClick={(e) => e.stopPropagation()}
                        onChange={() => algo.available && toggleAlgorithm(algo.id)}
                        className="accent-[#0A0A0A]"
                      />
                      <span className="text-xs font-bold text-[#0A0A0A]">{algo.name}</span>
                    </div>
                    {algo.suitable && (
                      <span
                        className={`px-2 py-0.5 rounded-full text-[9px] font-mono font-semibold ${
                          isRec ? 'bg-[#0A0A0A] text-white' : 'bg-neutral-200 text-neutral-700'
                        }`}
                      >
                        {isRec ? 'BEST FIT' : `${algo.suitabilityScore}`}
                      </span>
                    )}
                  </div>
                  <div className="text-[10px] font-mono text-neutral-500 mt-1">
                    {algo.suitable ? algo.whyRecommended || (algo.reasons || []).slice(0, 1).join(' ') : `SKIPPED: ${algo.skipReason}`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Manual Mode Per-Algorithm Hyperparameter Configuration */}
        {trainingMode === 'manual' && configurableSelected.length > 0 && (
          <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-300 space-y-4">
            <div className="flex items-center gap-2 text-xs font-bold uppercase text-[#0A0A0A]">
              <Sliders className="w-4 h-4" />
              <span>Manual Hyperparameter Configuration ({configurableSelected.length} Models)</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {configurableSelected.map((aid) => {
                const meta = getCatalogAlgorithmById(aid);
                if (!meta || meta.hyperparameters.length === 0) return null;
                const current = manualHyperparams[aid] || {};
                return (
                  <div key={aid} className="p-3.5 rounded-xl bg-white border border-neutral-200 space-y-2.5 font-mono text-xs">
                    <div className="font-bold text-[#0A0A0A] border-b border-neutral-100 pb-1.5">
                      {meta.name}
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {meta.hyperparameters.map((hp) => {
                        const val = current[hp.name] ?? hp.default;
                        return (
                          <div key={hp.name}>
                            <label className="block text-[10px] text-neutral-600 mb-1" title={hp.description}>
                              {hp.label}
                            </label>
                            {hp.type === 'select' && hp.options ? (
                              <select
                                value={String(val)}
                                onChange={(e) => setManualHyperparam(aid, hp.name, e.target.value)}
                                className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs"
                              >
                                {hp.options.map((opt) => (
                                  <option key={opt} value={opt}>
                                    {opt}
                                  </option>
                                ))}
                              </select>
                            ) : hp.type === 'boolean' ? (
                              <select
                                value={String(Boolean(val))}
                                onChange={(e) => setManualHyperparam(aid, hp.name, e.target.value === 'true')}
                                className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs"
                              >
                                <option value="true">True</option>
                                <option value="false">False</option>
                              </select>
                            ) : (
                              <input
                                type="number"
                                value={
                                  val === '' || val === undefined || val === null || Number.isNaN(Number(val))
                                    ? Number(hp.default ?? 0)
                                    : hp.type === 'integer'
                                      ? Math.round(Number(val))
                                      : Number(Number(val).toFixed(6))
                                }
                                min={hp.min}
                                max={hp.max}
                                step={hp.type === 'integer' ? 1 : 'any'}
                                onChange={(e) => {
                                  const parsed = hp.type === 'integer' ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
                                  setManualHyperparam(
                                    aid,
                                    hp.name,
                                    Number.isFinite(parsed) ? parsed : Number(hp.default)
                                  );
                                }}
                                className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs"
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Execute Pipeline Action Row */}
        <div className="pt-3 flex flex-col sm:flex-row items-center justify-between gap-4 border-t border-neutral-200">
          <div className="text-[11px] font-mono text-neutral-600 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-[#0A0A0A]" />
            <span>
              Mode: {trainingMode.toUpperCase()} • {kFolds}-Fold CV • {trainingMode === 'auto' ? `${optunaTrials} Optuna Trials/Model` : 'Manual Hyperparameters Active'}
            </span>
          </div>
          <button
            type="button"
            onClick={onLaunchTraining}
            disabled={jobProgress?.status === 'running' || analyzing || selectedAlgorithms.length === 0}
            className="w-full sm:w-auto px-7 py-3 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all disabled:opacity-50 inline-flex items-center justify-center gap-2"
          >
            {jobProgress?.status === 'running' ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <BrainCircuit className="w-4 h-4" />
            )}
            <span>
              {jobProgress?.status === 'running'
                ? 'Training Pipeline Running...'
                : trainingMode === 'auto'
                ? 'Launch Automated ML Pipeline'
                : `Run Manual Experiment (${selectedAlgorithms.length} Models)`}
            </span>
          </button>
        </div>
      </div>

      {/* Live Progress */}
      {jobProgress && (jobProgress.status === 'running' || jobProgress.status === 'queued') && (
        <div className="bg-white border border-[#0A0A0A] rounded-2xl p-6 space-y-3">
          <div className="flex items-center justify-between font-mono text-xs">
            <div className="flex items-center gap-2 font-bold text-[#0A0A0A]">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>LIVE AUTOML TRAINING PIPELINE</span>
            </div>
            <span className="font-extrabold text-[#0A0A0A]">{jobProgress.progressPct}%</span>
          </div>
          <div className="w-full h-3 bg-neutral-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-[#0A0A0A] transition-all duration-300"
              style={{ width: `${Math.max(4, Math.min(100, jobProgress.progressPct))}%` }}
            />
          </div>
          <div className="text-xs font-mono text-neutral-600 flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#0A0A0A]" />
            <span>Stage: <strong className="text-[#0A0A0A]">{jobProgress.currentStage}</strong></span>
          </div>
        </div>
      )}
    </div>
  );
}
