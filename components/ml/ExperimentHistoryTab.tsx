'use client';

import React, { useState } from 'react';
import { Columns, History, Play } from 'lucide-react';
import DeploymentDownloadsPanel from '@/components/ml/DeploymentDownloadsPanel';
import LivePredictionBench from '@/components/ml/LivePredictionBench';
import ConfusionMatrixView from '@/components/ml/ConfusionMatrixView';
import ROCCurveView from '@/components/ml/ROCCurveView';
import { parseJsonResponse } from '@/lib/http-response';

interface ExperimentHistoryTabProps {
  recentJobs: any[];
  artifacts: any[];
  savedModels: any[];
  datasets: any[];
  activeJobId: string | null;
  selectedDatasetName: string;
  inspectedModel: any;
  jobResults: any;
  onLoadJob: (jobId: string) => void;
  onModelPinned: (mlModel: any) => void;
}

export default function ExperimentHistoryTab({
  recentJobs,
  artifacts,
  savedModels,
  datasets,
  activeJobId,
  selectedDatasetName,
  inspectedModel,
  jobResults,
  onLoadJob,
  onModelPinned,
}: ExperimentHistoryTabProps) {
  const [selectedLegacyModel, setSelectedLegacyModel] = useState<any>(savedModels[0] || null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [reuseArtifactId, setReuseArtifactId] = useState<string>(
    inspectedModel?.dbArtifactId || artifacts[0]?.id || ''
  );
  const [reuseDatasetId, setReuseDatasetId] = useState<string>(datasets[0]?.id || '');
  const [scoringDataset, setScoringDataset] = useState(false);
  const [reuseResult, setReuseResult] = useState<any>(null);
  const [reuseError, setReuseError] = useState<string | null>(null);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 5 ? [...prev, id] : prev));
  };

  const handleScoreExistingDataset = async () => {
    if (!reuseArtifactId || !reuseDatasetId) return;
    setScoringDataset(true);
    setReuseError(null);
    setReuseResult(null);
    try {
      const res = await fetch(`/api/automl/models/${reuseArtifactId}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId: reuseDatasetId }),
      });
      const data = await parseJsonResponse(res, 'Failed to run model on selected dataset');
      setReuseResult(data);
    } catch (err: any) {
      setReuseError(err.message || 'Dataset prediction failed');
    } finally {
      setScoringDataset(false);
    }
  };

  const downloadCsv = (csvText: string, filename: string) => {
    const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const comparedArtifacts = artifacts.filter((a) => compareIds.includes(a.id));

  return (
    <div className="space-y-6">
      {/* Deployment & Downloads for Active Inspected Model */}
      {inspectedModel && (
        <DeploymentDownloadsPanel
          jobId={activeJobId || ''}
          datasetName={selectedDatasetName}
          model={inspectedModel}
          report={jobResults?.report}
          onModelPinned={onModelPinned}
        />
      )}

      {/* Reuse Any Versioned Saved Artifact on Any Existing Project Dataset */}
      {artifacts.length > 0 && datasets.length > 0 && (
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
          <div className="border-b border-neutral-200 pb-3">
            <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
              MODEL REUSE ACROSS DATASETS
            </span>
            <h3 className="font-bold text-sm text-[#0A0A0A] uppercase flex items-center gap-2">
              <Play className="w-4 h-4" />
              <span>Apply Saved Model Artifact to Any Workspace Dataset</span>
            </h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 font-mono text-xs items-end">
            <div className="md:col-span-5 min-w-0">
              <label className="block text-[10px] text-neutral-600 uppercase mb-1">SAVED VERSIONED ARTIFACT:</label>
              <select
                value={reuseArtifactId}
                onChange={(e) => setReuseArtifactId(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 font-semibold"
              >
                {artifacts.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name} (v{a.version} • {a.primaryMetric}={a.testScore ?? a.validationScore ?? 'N/A'})
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-4 min-w-0">
              <label className="block text-[10px] text-neutral-600 uppercase mb-1">TARGET DATASET TO SCORE:</label>
              <select
                value={reuseDatasetId}
                onChange={(e) => setReuseDatasetId(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 font-semibold"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.rowCount} × {d.columnCount})
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-3 min-w-0">
              <button
                type="button"
                onClick={handleScoreExistingDataset}
                disabled={scoringDataset || !reuseArtifactId || !reuseDatasetId}
                className="w-full min-h-[40px] px-4 py-2 rounded-xl bg-[#0A0A0A] text-white font-semibold hover:bg-neutral-800 disabled:opacity-50"
              >
                {scoringDataset ? 'Scoring Rows...' : 'Score Dataset →'}
              </button>
            </div>
          </div>

          {reuseError && (
            <div className="p-3 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs font-mono">
              {reuseError}
            </div>
          )}

          {reuseResult && (
            <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2.5 text-xs font-mono">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-bold text-[#0A0A0A]">
                  Scored {reuseResult.rowCount || reuseResult.predictions?.length || 0} Rows
                </span>
                {reuseResult.csvContent && (
                  <button
                    type="button"
                    onClick={() => downloadCsv(reuseResult.csvContent, `automl_reuse_predictions.csv`)}
                    className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white text-[10px] font-semibold"
                  >
                    Download Scored CSV
                  </button>
                )}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {(reuseResult.predictions || []).slice(0, 6).map((p: any, i: number) => (
                  <div key={i} className="p-2 rounded-lg bg-white border border-neutral-200">
                    <span className="text-neutral-500">Row {p.rowIndex ?? p.row ?? i + 1}:</span>{' '}
                    <strong className="text-[#0A0A0A]">{String(p.prediction)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Multi-Artifact Saved Model Comparator */}
      {artifacts.length > 0 && (
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-neutral-200 pb-3">
            <div className="flex items-center gap-2 font-bold text-xs uppercase text-[#0A0A0A]">
              <Columns className="w-4 h-4" />
              <span>Versioned Model Artifacts Registry ({artifacts.length}) — Check 2+ to Compare</span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#0A0A0A] text-white">
                <tr>
                  <th className="p-2.5">Compare</th>
                  <th className="p-2.5">Versioned Model</th>
                  <th className="p-2.5">Task</th>
                  <th className="p-2.5">Metric</th>
                  <th className="p-2.5">Val Score</th>
                  <th className="p-2.5">Test Score</th>
                  <th className="p-2.5">Duration</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200">
                {artifacts.slice(0, 15).map((art) => (
                  <tr key={art.id} className="hover:bg-[#FAFAFA]">
                    <td className="p-2.5">
                      <input
                        type="checkbox"
                        checked={compareIds.includes(art.id)}
                        onChange={() => toggleCompare(art.id)}
                        className="accent-[#0A0A0A]"
                      />
                    </td>
                    <td className="p-2.5 font-bold text-[#0A0A0A]">{art.name}</td>
                    <td className="p-2.5 uppercase">{art.taskType}</td>
                    <td className="p-2.5">{art.primaryMetric}</td>
                    <td className="p-2.5">{art.validationScore ?? '—'}</td>
                    <td className="p-2.5 font-bold">{art.testScore ?? '—'}</td>
                    <td className="p-2.5 text-neutral-500">{art.trainingDurationMs} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {comparedArtifacts.length >= 2 && (
            <div className="p-4 rounded-xl bg-[#FAFAFA] border-2 border-[#0A0A0A] space-y-2">
              <div className="font-bold text-xs uppercase text-[#0A0A0A]">
                SIDE-BY-SIDE SAVED ARTIFACT COMPARISON ({comparedArtifacts.length})
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 font-mono text-xs">
                {comparedArtifacts.map((ca) => {
                  let parsedM: any = {};
                  try {
                    parsedM = JSON.parse(ca.metricsJson || '{}');
                  } catch {}
                  return (
                    <div key={ca.id} className="p-3 rounded-xl bg-white border border-neutral-200 space-y-1">
                      <div className="font-bold text-[#0A0A0A]">{ca.name}</div>
                      <div className="text-[10px] text-neutral-500 uppercase">{ca.taskType} • {ca.primaryMetric}</div>
                      <div>Validation: <strong>{ca.validationScore ?? '—'}</strong></div>
                      <div>Holdout Test: <strong>{ca.testScore ?? '—'}</strong></div>
                      {parsedM.accuracy !== undefined && <div>Accuracy: {(parsedM.accuracy * 100).toFixed(1)}%</div>}
                      {parsedM.rocAuc !== undefined && <div>ROC-AUC: {Number(parsedM.rocAuc).toFixed(3)}</div>}
                      {parsedM.r2 !== undefined && <div>R²: {Number(parsedM.r2).toFixed(3)}</div>}
                      {parsedM.rmse !== undefined && <div>RMSE: {Number(parsedM.rmse).toFixed(3)}</div>}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Past Jobs & Saved Project Workspace Models */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-4 sm:p-5 space-y-4 min-w-0">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#0A0A0A] pb-2 border-b border-neutral-200">
            <History className="w-4 h-4" />
            <span>Recent AutoML Experiments ({recentJobs.length})</span>
          </div>
          {recentJobs.length === 0 ? (
            <p className="text-xs font-mono text-neutral-500 py-4 text-center">No AutoML experiments run in this project yet.</p>
          ) : (
            <div className="space-y-2">
              {recentJobs.map((j) => (
                <button
                  key={j.id}
                  type="button"
                  onClick={() => onLoadJob(j.id)}
                  className={`w-full text-left p-3 rounded-xl border text-xs font-mono flex items-center justify-between gap-2 transition-colors ${
                    j.id === activeJobId
                      ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                      : 'bg-[#FAFAFA] border-neutral-200 hover:border-[#0A0A0A]'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="font-bold truncate">{j.taskType?.replace(/_/g, ' ').toUpperCase() || 'AUTOML'}</div>
                    <div className={`text-[10px] truncate ${j.id === activeJobId ? 'text-neutral-300' : 'text-neutral-500'}`}>
                      {j.targetColumn || 'Unsupervised'} • {j.status}
                    </div>
                  </div>
                  <span className="font-semibold shrink-0 whitespace-nowrap">Load →</span>
                </button>
              ))}
            </div>
          )}

          <div className="pt-3 border-t border-neutral-200 space-y-2">
            <div className="text-[10px] font-mono font-bold text-neutral-500 uppercase">
              PINNED WORKSPACE MODELS ({savedModels.length})
            </div>
            {savedModels.map((m) => (
              <div
                key={m.id}
                onClick={() => setSelectedLegacyModel(m)}
                className={`py-2.5 px-3 rounded-xl cursor-pointer text-xs font-mono transition-colors ${
                  selectedLegacyModel?.id === m.id ? 'bg-neutral-200 font-bold' : 'hover:bg-[#FAFAFA]'
                }`}
              >
                <div className="text-[#0A0A0A] break-words">{m.name}</div>
                <div className="text-[10px] text-neutral-500 uppercase">{m.algorithm} • {m.taskType}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-7 space-y-6 min-w-0">
          {selectedLegacyModel ? (
            <>
              <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-3">
                  <div className="min-w-0">
                    <div className="text-[10px] font-mono text-neutral-500 uppercase">WORKSPACE MODEL</div>
                    <h3 className="font-bold text-base text-[#0A0A0A] break-words">{selectedLegacyModel.name}</h3>
                  </div>
                  <span className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white font-mono text-xs font-semibold shrink-0">
                    {selectedLegacyModel.algorithm.toUpperCase()}
                  </span>
                </div>
                {(() => {
                  let parsedM: any = {};
                  let parsedF: any[] = [];
                  try {
                    parsedM = JSON.parse(selectedLegacyModel.metrics || '{}');
                    parsedF = JSON.parse(selectedLegacyModel.featureImportance || '[]');
                  } catch {}
                  return (
                    <div className="space-y-4">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono text-xs text-center">
                        {parsedM.accuracy !== undefined && (
                          <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                            <div className="text-[9px] text-neutral-500">ACCURACY</div>
                            <div className="font-extrabold text-sm">{(parsedM.accuracy * 100).toFixed(1)}%</div>
                          </div>
                        )}
                        {parsedM.f1Score !== undefined && (
                          <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                            <div className="text-[9px] text-neutral-500">F1</div>
                            <div className="font-extrabold text-sm">{Number(parsedM.f1Score).toFixed(3)}</div>
                          </div>
                        )}
                        {parsedM.r2 !== undefined && (
                          <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                            <div className="text-[9px] text-neutral-500">R²</div>
                            <div className="font-extrabold text-sm">{Number(parsedM.r2).toFixed(3)}</div>
                          </div>
                        )}
                        {parsedM.rmse !== undefined && (
                          <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                            <div className="text-[9px] text-neutral-500">RMSE</div>
                            <div className="font-extrabold text-sm">{Number(parsedM.rmse).toFixed(3)}</div>
                          </div>
                        )}
                      </div>
                      {parsedM.confusionMatrix && (
                        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                          <ConfusionMatrixView
                            matrix={parsedM.confusionMatrix.matrix}
                            labels={parsedM.confusionMatrix.labels}
                          />
                          {parsedM.rocCurve && (
                            <ROCCurveView rocCurve={parsedM.rocCurve} rocAuc={parsedM.rocAuc} />
                          )}
                        </div>
                      )}
                      {parsedF.length > 0 && (
                        <div className="space-y-1.5 font-mono text-xs">
                          <div className="font-bold text-[#0A0A0A] text-[10px] uppercase">TOP FEATURES</div>
                          {parsedF.slice(0, 6).map((f: any) => (
                            <div key={f.feature} className="flex items-center gap-2">
                              <span className="w-28 truncate text-neutral-600">{f.feature}</span>
                              <div className="flex-1 bg-neutral-200 h-2 rounded-full overflow-hidden">
                                <div className="bg-[#0A0A0A] h-full" style={{ width: `${Math.min(100, f.importance * 100)}%` }} />
                              </div>
                              <span className="w-10 text-right font-bold">{(f.importance * 100).toFixed(0)}%</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })()}
              </div>

              <LivePredictionBench
                modelId={selectedLegacyModel.id}
                modelName={selectedLegacyModel.name}
                algorithm={selectedLegacyModel.algorithm}
                taskType={selectedLegacyModel.taskType}
                features={JSON.parse(selectedLegacyModel.features || '[]')}
              />
            </>
          ) : (
            <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
              Select a pinned workspace model on the left to inspect its diagnostics and live prediction bench.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
