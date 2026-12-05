'use client';

import React, { useEffect, useState, useRef } from 'react';
import Link from 'next/link';
import {
  BrainCircuit,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Cpu,
  ShieldCheck,
  Loader2,
  Database,
  Activity,
  Upload,
} from 'lucide-react';
import AutoMlCharts from '@/components/ml/AutoMlCharts';
import ExplainabilityPanel from '@/components/ml/ExplainabilityPanel';
import DeploymentDownloadsPanel from '@/components/ml/DeploymentDownloadsPanel';
import LivePredictionBench from '@/components/ml/LivePredictionBench';
import ConfusionMatrixView from '@/components/ml/ConfusionMatrixView';
import ROCCurveView from '@/components/ml/ROCCurveView';
import { parseJsonResponse } from '@/lib/http-response';

const TASK_LABELS: Record<string, string> = {
  classification: 'Classification',
  regression: 'Regression',
  clustering: 'Clustering',
  time_series: 'Time-Series Forecasting',
  anomaly_detection: 'Anomaly Detection',
  dimensionality_reduction: 'Dimensionality Reduction',
};

interface AutoMlStudioViewProps {
  initialProjectId?: string;
}

export default function AutoMlStudioView({ initialProjectId }: AutoMlStudioViewProps) {
  const isStandalone = !initialProjectId;

  // Global project / dataset workspace state
  const [projects, setProjects] = useState<any[]>([]);
  const [projectId, setProjectId] = useState<string>(initialProjectId || '');
  const [activeTab, setActiveTab] = useState<'automl' | 'saved'>('automl');
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [savedModels, setSavedModels] = useState<any[]>([]);
  const [recentJobs, setRecentJobs] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploadingDataset, setUploadingDataset] = useState(false);
  const [mlError, setMlError] = useState<string | null>(null);

  // AutoML Profiling & Configuration state
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisData, setAnalysisData] = useState<any>(null);
  const [researchObjective, setResearchObjective] = useState('');
  const [taskOverride, setTaskOverride] = useState<string>('');
  const [targetOverride, setTargetOverride] = useState<string>('');
  const [timeColumn, setTimeColumn] = useState<string>('');
  const [groupColumn] = useState<string>('');
  const [primaryMetric, setPrimaryMetric] = useState<string>('');
  const [computeBudget, setComputeBudget] = useState<'fast' | 'balanced' | 'thorough'>('balanced');
  const [selectedAlgorithms, setSelectedAlgorithms] = useState<string[]>([]);
  const [showFullCatalog, setShowFullCatalog] = useState(false);
  const [showColumnProfile, setShowColumnProfile] = useState(false);

  // Preprocessing review controls
  const [handleDuplicates, setHandleDuplicates] = useState(true);
  const [handleOutliers, setHandleOutliers] = useState(true);
  const [enableFeatureSelection, setEnableFeatureSelection] = useState(false);
  const [enableSmote, setEnableSmote] = useState<boolean | null>(null);
  const [kFolds] = useState(5);
  const [optunaTrials, setOptunaTrials] = useState(6);

  // Background Training Job & Results state
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<{
    status: string;
    progressPct: number;
    currentStage: string;
    errorMessage?: string;
  } | null>(null);
  const [jobResults, setJobResults] = useState<any>(null);
  const [inspectedModel, setInspectedModel] = useState<any>(null);
  const [legacySelectedModel, setLegacySelectedModel] = useState<any>(null);

  const pollTimerRef = useRef<NodeJS.Timeout | null>(null);

  // Load projects list when mounted standalone on /automl
  useEffect(() => {
    if (initialProjectId) {
      setProjectId(initialProjectId);
      return;
    }
    fetch('/api/projects')
      .then((r) => parseJsonResponse(r, 'Failed to load projects'))
      .then((list) => {
        if (Array.isArray(list) && list.length > 0) {
          setProjects(list);
          // Prefer a project that already has datasets
          const withData = list.find((p) => (p._count?.datasets || 0) > 0) || list[0];
          setProjectId(withData.id);
        } else {
          setLoading(false);
        }
      })
      .catch(() => setLoading(false));
  }, [initialProjectId]);

  const fetchWorkspaceData = async (targetPid: string) => {
    if (!targetPid) {
      setLoading(false);
      return;
    }
    try {
      setLoading(true);
      const [dsRes, projRes, autoRes] = await Promise.all([
        fetch(`/api/datasets?projectId=${targetPid}`).then((r) => parseJsonResponse(r, 'Failed to load datasets')),
        fetch(`/api/projects/${targetPid}`).then((r) => parseJsonResponse(r, 'Failed to load project')),
        fetch(`/api/automl/jobs?projectId=${targetPid}`).then((r) => parseJsonResponse(r, 'Failed to load AutoML jobs')),
      ]);
      if (Array.isArray(dsRes)) {
        setDatasets(dsRes);
        if (dsRes.length > 0) {
          setSelectedDatasetId(dsRes[0].id);
        } else {
          setSelectedDatasetId('');
          setAnalysisData(null);
        }
      }
      if (projRes?.mlModels) {
        setSavedModels(projRes.mlModels);
        if (projRes.mlModels.length > 0) {
          setLegacySelectedModel(projRes.mlModels[0]);
        } else {
          setLegacySelectedModel(null);
        }
      }
      if (autoRes?.jobs) {
        setRecentJobs(autoRes.jobs);
        const latestDone = autoRes.jobs.find((j: any) => j.status === 'completed');
        if (latestDone) {
          fetchJobDetails(latestDone.id, targetPid);
        } else {
          setJobResults(null);
          setInspectedModel(null);
        }
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (projectId) {
      fetchWorkspaceData(projectId);
    }
    return () => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, [projectId]);

  const runDatasetAnalysis = async (
    dsId: string,
    opts?: {
      objective?: string;
      task?: string;
      target?: string;
      budget?: 'fast' | 'balanced' | 'thorough';
    }
  ) => {
    if (!dsId) return;
    setAnalyzing(true);
    setMlError(null);
    try {
      const res = await fetch('/api/automl/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetId: dsId,
          researchObjective: opts?.objective ?? researchObjective,
          taskOverride: opts?.task !== undefined ? opts.task || null : taskOverride || null,
          targetOverride: opts?.target !== undefined ? opts.target || null : targetOverride || null,
          computeBudget: opts?.budget ?? computeBudget,
        }),
      });
      const data = await parseJsonResponse(res, 'Dataset analysis failed');

      setAnalysisData(data);
      const td = data.taskDetection;
      const recAlgos = (data.algorithmRecommendation?.recommended || []).map((a: any) => a.id);
      setTaskOverride(td?.detectedTask || '');
      setTargetOverride(td?.recommendedTarget || '');
      setTimeColumn(td?.recommendedTimeColumn || '');
      setPrimaryMetric(td?.recommendedPrimaryMetric || '');
      setSelectedAlgorithms(recAlgos);
      setEnableSmote(Boolean(data.profile?.imbalance?.isImbalanced));
    } catch (err: any) {
      setMlError(err.message || 'Failed to profile dataset');
    } finally {
      setAnalyzing(false);
    }
  };

  // Trigger analysis automatically whenever selectedDatasetId changes
  useEffect(() => {
    if (selectedDatasetId) {
      runDatasetAnalysis(selectedDatasetId, { task: '', target: '' });
    }
  }, [selectedDatasetId]);

  const handleDirectDatasetUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingDataset(true);
    setMlError(null);

    try {
      let targetPid = projectId;
      const baseName = file.name.replace(/\.[^.]+$/, '');

      // Create an AutoML workspace project on the fly if none selected yet
      if (!targetPid) {
        const projRes = await fetch('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            title: `AutoML Studio — ${baseName}`,
            description: `Automated machine learning & model recommendation workspace for ${file.name}.`,
            fieldOfStudy: 'Automated Machine Learning',
          }),
        });
        const createdProj = await parseJsonResponse(projRes, 'Failed to initialize AutoML workspace');
        targetPid = createdProj.id;
        setProjects((prev) => [createdProj, ...prev]);
        setProjectId(targetPid);
      }

      const fd = new FormData();
      fd.append('projectId', targetPid);
      fd.append('name', baseName);
      fd.append('file', file);

      const dsRes = await fetch('/api/datasets', { method: 'POST', body: fd });
      const uploadedDs = await parseJsonResponse(dsRes, 'Dataset upload failed');

      setDatasets((prev) => [uploadedDs, ...prev]);
      setSelectedDatasetId(uploadedDs.id);
      setJobResults(null);
      setInspectedModel(null);
      setJobProgress(null);
    } catch (err: any) {
      setMlError(err.message || 'Upload failed');
    } finally {
      setUploadingDataset(false);
      e.target.value = '';
    }
  };

  const fetchJobDetails = async (jobId: string, pidOverride?: string) => {
    const activePid = pidOverride || projectId;
    try {
      const res = await fetch(`/api/automl/jobs/${jobId}`);
      const data = await parseJsonResponse(res, 'Failed to read AutoML job');

      if (data.status === 'completed' && data.results) {
        setActiveJobId(jobId);
        setJobProgress({
          status: 'completed',
          progressPct: 100,
          currentStage: data.currentStage || 'Completed',
        });
        setJobResults(data.results);
        const lb = data.results.leaderboard || [];
        const rec = lb.find((m: any) => m.isRecommended) || lb[0] || null;
        setInspectedModel(rec);
        if (pollTimerRef.current) {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
        }
        if (activePid) {
          fetch(`/api/projects/${activePid}`)
            .then((r) => parseJsonResponse(r, 'Failed to refresh workspace models'))
            .then((p) => p?.mlModels && setSavedModels(p.mlModels))
            .catch(() => {});
        }
      } else if (data.status === 'failed') {
        setJobProgress({
          status: 'failed',
          progressPct: 100,
          currentStage: 'Failed',
          errorMessage: data.errorMessage || 'AutoML execution failed',
        });
        setMlError(data.errorMessage || 'AutoML execution failed');
        if (pollTimerRef.current) {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
        }
      } else {
        setJobProgress({
          status: data.status || 'running',
          progressPct: Number(data.progressPct || 10),
          currentStage: data.currentStage || 'Running pipeline',
        });
      }
    } catch (err: any) {
      console.error(err);
    }
  };

  const handleLaunchAutoML = async () => {
    if (!selectedDatasetId || !projectId) return;
    setMlError(null);
    setJobResults(null);
    setInspectedModel(null);
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);

    setJobProgress({
      status: 'running',
      progressPct: 3,
      currentStage: 'Submitting Automated Machine Learning job',
    });

    try {
      const res = await fetch('/api/automl/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          datasetId: selectedDatasetId,
          researchObjective,
          taskOverride: taskOverride || null,
          targetOverride: ['clustering', 'dimensionality_reduction'].includes(taskOverride)
            ? null
            : targetOverride || null,
          timeColumn: taskOverride === 'time_series' ? timeColumn || null : null,
          groupColumn: groupColumn || null,
          primaryMetric,
          computeBudget,
          selectedAlgorithms: selectedAlgorithms.length > 0 ? selectedAlgorithms : null,
          preprocessingOptions: {
            handleDuplicates,
            handleOutliers,
            featureSelection: enableFeatureSelection,
            enableSmote,
            kFolds,
            optunaTrials,
          },
        }),
      });
      const data = await parseJsonResponse(res, 'Failed to start AutoML training');

      const newJobId = data.jobId;
      setActiveJobId(newJobId);
      if (data.status === 'completed') {
        setJobProgress(null);
        await fetchJobDetails(newJobId);
        return;
      }

      setJobProgress({
        status: 'running',
        progressPct: data.progressPct || 5,
        currentStage: data.currentStage || 'Starting AutoML workers',
      });

      pollTimerRef.current = setInterval(() => {
        fetchJobDetails(newJobId);
      }, 1200);
    } catch (err: any) {
      setJobProgress(null);
      setMlError(err.message || 'AutoML launch error');
    }
  };

  const toggleAlgorithm = (algoId: string) => {
    setSelectedAlgorithms((prev) =>
      prev.includes(algoId) ? prev.filter((id) => id !== algoId) : [...prev, algoId]
    );
  };

  if (loading) {
    return (
      <div className="py-16 text-center text-xs font-mono text-neutral-500">
        Initializing ResearchMate AutoML Engine...
      </div>
    );
  }

  const selectedDataset = datasets.find((d) => d.id === selectedDatasetId);
  const profile = analysisData?.profile;
  const taskDetection = analysisData?.taskDetection;
  const algoRec = analysisData?.algorithmRecommendation;
  const bestRec = jobResults?.bestRecommendation;
  const leaderboard: any[] = jobResults?.leaderboard || [];
  const activeTask = jobResults?.taskType || taskOverride || taskDetection?.detectedTask || 'classification';

  return (
    <div className="max-w-7xl mx-auto space-y-8 pb-16">
      {/* Top Studio Header */}
      <div className="border-b border-neutral-200 pb-5 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
            INTELLIGENT AUTOMATED MACHINE LEARNING &amp; MODEL RECOMMENDATION ENGINE
          </div>
          <h1 className="text-3xl font-extrabold text-[#0A0A0A] tracking-tight">
            ResearchMate AutoML Studio
          </h1>
          <p className="text-xs text-neutral-500 font-mono mt-1">
            Automated profiling, task inference, Optuna hyperparameter tuning, leakage-free CV, SHAP explainability &amp; deployment.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 self-start lg:self-auto">
          {isStandalone && projects.length > 0 && (
            <select
              value={projectId}
              onChange={(e) => {
                setProjectId(e.target.value);
                setAnalysisData(null);
                setJobResults(null);
              }}
              className="px-3.5 py-2 rounded-full bg-white border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A] focus:outline-none focus:border-[#0A0A0A]"
              aria-label="Select Workspace Project"
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  Project: {p.title}
                </option>
              ))}
            </select>
          )}

          <label className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 cursor-pointer">
            {uploadingDataset ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
            <span>{uploadingDataset ? 'Uploading CSV...' : 'Upload CSV / Excel'}</span>
            <input
              type="file"
              accept=".csv,.tsv,.xlsx,.xls"
              onChange={handleDirectDatasetUpload}
              disabled={uploadingDataset}
              className="hidden"
            />
          </label>

          <div className="flex items-center gap-1 bg-white border border-neutral-200 p-1 rounded-full">
            <button
              type="button"
              onClick={() => setActiveTab('automl')}
              className={`px-3.5 py-1 rounded-full text-xs font-mono font-semibold transition-colors ${
                activeTab === 'automl'
                  ? 'bg-[#0A0A0A] text-white'
                  : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              AutoML Studio
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('saved')}
              className={`px-3.5 py-1 rounded-full text-xs font-mono font-semibold transition-colors ${
                activeTab === 'saved'
                  ? 'bg-[#0A0A0A] text-white'
                  : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              Saved ({savedModels.length})
            </button>
          </div>
        </div>
      </div>

      {mlError && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-4 flex items-center justify-between text-xs font-mono font-semibold text-[#0A0A0A]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{mlError}</span>
          </div>
          <button
            onClick={() => setMlError(null)}
            className="px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A]"
          >
            Dismiss
          </button>
        </div>
      )}

      {datasets.length === 0 && (
        <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center space-y-4">
          <Database className="w-8 h-8 mx-auto text-neutral-400" />
          <h3 className="text-sm font-bold text-[#0A0A0A]">Upload a Dataset to Start AutoML Recommendation</h3>
          <p className="text-xs font-mono text-neutral-500 max-w-lg mx-auto">
            Upload any CSV, TSV, or Excel dataset to automatically profile data quality, detect the right ML task, inspect recommended algorithms, and benchmark models.
          </p>
          <div className="flex flex-wrap justify-center gap-3">
            <label className="inline-flex items-center gap-2 px-6 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold cursor-pointer hover:bg-neutral-800">
              {uploadingDataset ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
              <span>{uploadingDataset ? 'Uploading...' : 'Upload CSV / Excel Dataset'}</span>
              <input
                type="file"
                accept=".csv,.tsv,.xlsx,.xls"
                onChange={handleDirectDatasetUpload}
                disabled={uploadingDataset}
                className="hidden"
              />
            </label>
            {projectId && (
              <Link
                href={`/projects/${projectId}/datasets`}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-xs font-semibold text-[#0A0A0A]"
              >
                Open Dataset Explorer →
              </Link>
            )}
          </div>
        </div>
      )}

      {activeTab === 'automl' && datasets.length > 0 && (
        <div className="space-y-8">
          {/* SECTION 1: AUTOML OVERVIEW & AUTOMATIC DATASET ANALYSIS */}
          <section className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.06)] space-y-6">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-neutral-200">
              <div>
                <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                  SECTION 01 • DATA PROFILING &amp; RESEARCH OBJECTIVE
                </span>
                <h2 className="text-base font-bold text-[#0A0A0A] uppercase">
                  Dataset Scientific Diagnostics &amp; Leakage Audit
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <select
                  value={selectedDatasetId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setSelectedDatasetId(nextId);
                    setTaskOverride('');
                    setTargetOverride('');
                  }}
                  className="px-3.5 py-2 rounded-full bg-[#FAFAFA] border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A] focus:outline-none focus:border-[#0A0A0A]"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.rowCount} × {d.columnCount})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => runDatasetAnalysis(selectedDatasetId)}
                  disabled={analyzing}
                  className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 disabled:opacity-50 inline-flex items-center gap-1.5"
                >
                  {analyzing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
                  <span>{analyzing ? 'Profiling...' : 'Re-Analyze Dataset'}</span>
                </button>
              </div>
            </div>

            {/* Research Objective Prompt */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
              <div className="lg:col-span-9">
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 uppercase mb-1.5">
                  RESEARCH OBJECTIVE (OPTIONAL — GUIDES TASK DETECTION &amp; ALGORITHM PRIORITIZATION):
                </label>
                <input
                  type="text"
                  value={researchObjective}
                  onChange={(e) => setResearchObjective(e.target.value)}
                  placeholder="e.g. Predict house price with interpretable features / Detect rare fraud anomalies / Forecast daily temperatures"
                  className="w-full px-4 py-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
              <div className="lg:col-span-3">
                <button
                  type="button"
                  onClick={() => runDatasetAnalysis(selectedDatasetId, { objective: researchObjective, task: '', target: '' })}
                  disabled={analyzing}
                  className="w-full py-2.5 px-4 rounded-xl bg-white border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold text-[#0A0A0A]"
                >
                  Apply Objective →
                </button>
              </div>
            </div>

            {/* Dataset Profile Summary Strip */}
            {profile && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono text-center">
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">DIMENSIONS</div>
                    <div className="text-base font-extrabold text-[#0A0A0A]">
                      {profile.rowCount} × {profile.columnCount}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-[#0A0A0A] text-white">
                    <div className="text-[9px] text-neutral-300">QUALITY SCORE</div>
                    <div className="text-base font-extrabold">
                      {profile.qualityScore}/100
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">MISSING / DUP</div>
                    <div className="text-base font-extrabold text-[#0A0A0A]">
                      {profile.overallMissingPct}% / {profile.duplicatePct}%
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">NUMERICAL</div>
                    <div className="text-base font-extrabold text-[#0A0A0A]">
                      {profile.featureCounts?.numerical || 0}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">CAT / BINARY</div>
                    <div className="text-base font-extrabold text-[#0A0A0A]">
                      {(profile.featureCounts?.categorical || 0) + (profile.featureCounts?.binary || 0)}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                    <div className="text-[9px] text-neutral-500">DATETIME / ID</div>
                    <div className="text-base font-extrabold text-[#0A0A0A]">
                      {profile.featureCounts?.datetime || 0} / {profile.featureCounts?.identifier || 0}
                    </div>
                  </div>
                </div>

                {/* Warnings & Leakage Diagnostics */}
                {Array.isArray(profile.warnings) && profile.warnings.length > 0 && (
                  <div className="space-y-2">
                    {profile.warnings.map((w: any, idx: number) => (
                      <div
                        key={idx}
                        className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-mono flex items-start gap-2.5 text-[#0A0A0A]"
                      >
                        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#0A0A0A]" />
                        <div>
                          <span className="font-bold uppercase mr-2">[{w.code}]</span>
                          <span className="text-neutral-700">{w.message}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* Expandable Column Statistical Profile */}
                <div>
                  <button
                    type="button"
                    onClick={() => setShowColumnProfile((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-[#0A0A0A] hover:underline"
                  >
                    {showColumnProfile ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                    <span>
                      {showColumnProfile ? 'Hide' : 'Inspect'} Per-Column Statistical Profile &amp; Outlier Audit ({profile.columns?.length || 0} Columns)
                    </span>
                  </button>

                  {showColumnProfile && (
                    <div className="mt-3 overflow-x-auto border border-neutral-200 rounded-xl">
                      <table className="w-full text-left text-[11px] font-mono">
                        <thead className="bg-[#0A0A0A] text-white">
                          <tr>
                            <th className="p-2.5">Column</th>
                            <th className="p-2.5">Inferred Role</th>
                            <th className="p-2.5">Missing</th>
                            <th className="p-2.5">Unique</th>
                            <th className="p-2.5">Distribution / Range</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-neutral-200 bg-white">
                          {(profile.columns || []).map((c: any) => (
                            <tr key={c.name}>
                              <td className="p-2.5 font-bold text-[#0A0A0A]">{c.name}</td>
                              <td className="p-2.5 uppercase text-neutral-600">{c.inferredType}</td>
                              <td className="p-2.5">{c.missingPct}%</td>
                              <td className="p-2.5">{c.uniqueCount}</td>
                              <td className="p-2.5 text-neutral-600">
                                {c.numericSummary
                                  ? `med=${c.numericSummary.median.toFixed(2)} [${c.numericSummary.min.toFixed(2)}, ${c.numericSummary.max.toFixed(2)}] • outliers=${c.numericSummary.iqrOutlierPct}%`
                                  : c.dateSummary
                                  ? `${c.dateSummary.min?.slice(0, 10)} → ${c.dateSummary.max?.slice(0, 10)}`
                                  : (c.topCategories || [])
                                      .slice(0, 3)
                                      .map((t: any) => `${t.value} (${t.pct}%)`)
                                      .join(', ') || '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* SECTION 2: TASK DETECTION, CLARIFICATION, PREPROCESSING PLAN & INTELLIGENT ALGORITHM SELECTION */}
          {taskDetection && algoRec && (
            <section className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.06)] space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-neutral-200">
                <div>
                  <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                    SECTION 02 • TASK DETECTION, PREPROCESSING REVIEW &amp; ALGORITHM ENGINE
                  </span>
                  <h2 className="text-base font-bold text-[#0A0A0A] uppercase">
                    Intelligent Pipeline Configuration
                  </h2>
                </div>
                <span className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white font-mono text-[10px] font-semibold">
                  DETECTED: {TASK_LABELS[taskDetection.detectedTask] || taskDetection.detectedTask}
                </span>
              </div>

              {/* Ambiguity / Multiple Plausible Tasks Clarification Banner */}
              {taskDetection.clarifyingPrompts && taskDetection.clarifyingPrompts.length >= 2 && (
                <div className="p-4 rounded-xl bg-[#FAFAFA] border border-[#0A0A0A] space-y-3">
                  <div className="flex items-center gap-2 text-xs font-mono font-bold text-[#0A0A0A]">
                    <Sparkles className="w-4 h-4 shrink-0" />
                    <span>
                      {taskDetection.ambiguous
                        ? 'MULTIPLE RESEARCH PARADIGMS ARE PLAUSIBLE — CONFIRM OR SWITCH YOUR OBJECTIVE:'
                        : 'ALTERNATIVE SUPPORTED ML PARADIGMS FOR THIS DATASET:'}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                    {taskDetection.clarifyingPrompts.map((cp: any) => {
                      const active = taskOverride === cp.task;
                      return (
                        <button
                          key={cp.task}
                          type="button"
                          onClick={() => {
                            setTaskOverride(cp.task);
                            runDatasetAnalysis(selectedDatasetId, {
                              task: cp.task,
                              target: cp.suggestedTarget !== 'Unlabeled / Multivariate' ? cp.suggestedTarget : '',
                            });
                          }}
                          className={`text-left p-3 rounded-xl border transition-all text-xs ${
                            active
                              ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                              : 'bg-white text-[#0A0A0A] border-neutral-300 hover:border-[#0A0A0A]'
                          }`}
                        >
                          <div className="font-bold">{cp.label}</div>
                          <div className={`text-[10px] font-mono mt-1 ${active ? 'text-neutral-300' : 'text-neutral-600'}`}>
                            {cp.questionPrompt}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Task, Target, Metric & Compute Budget Controls */}
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 font-mono">
                <div>
                  <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                    ML PARADIGM:
                  </label>
                  <select
                    value={taskOverride}
                    onChange={(e) => {
                      const nextTask = e.target.value;
                      setTaskOverride(nextTask);
                      runDatasetAnalysis(selectedDatasetId, { task: nextTask });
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

                {!['clustering', 'dimensionality_reduction'].includes(taskOverride) && (
                  <div>
                    <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                      {taskOverride === 'anomaly_detection' ? 'OPTIONAL GROUND-TRUTH LABEL:' : 'TARGET COLUMN (Y):'}
                    </label>
                    <select
                      value={targetOverride}
                      onChange={(e) => {
                        const nextTgt = e.target.value;
                        setTargetOverride(nextTgt);
                        runDatasetAnalysis(selectedDatasetId, { task: taskOverride, target: nextTgt });
                      }}
                      className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                    >
                      {taskOverride === 'anomaly_detection' && <option value="">Unsupervised (No Ground Truth Labels)</option>}
                      {(profile?.columns || []).map((c: any) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.inferredType})
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {taskOverride === 'time_series' && (
                  <div>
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

                <div>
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

                <div>
                  <label className="block text-[10px] font-semibold text-neutral-600 uppercase mb-1">
                    COMPUTE &amp; TUNING BUDGET:
                  </label>
                  <select
                    value={computeBudget}
                    onChange={(e) => {
                      const b = e.target.value as 'fast' | 'balanced' | 'thorough';
                      setComputeBudget(b);
                      setOptunaTrials(b === 'fast' ? 3 : b === 'balanced' ? 6 : 12);
                      runDatasetAnalysis(selectedDatasetId, { budget: b });
                    }}
                    className="w-full px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                  >
                    <option value="fast">Fast Exploration (Top 3 • 3 Optuna Trials)</option>
                    <option value="balanced">Balanced AutoML (Top 6 • 6 Optuna Trials)</option>
                    <option value="thorough">Exhaustive Search (All Suitable • 12 Trials)</option>
                  </select>
                </div>
              </div>

              {/* Preprocessing Actions Review Panel */}
              <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-bold text-[#0A0A0A] uppercase">
                    <ShieldCheck className="w-4 h-4" />
                    <span>Automated Leakage-Free Preprocessing Plan (Reviewable)</span>
                  </div>
                  <span className="text-[10px] font-mono text-neutral-500">
                    Scikit-Learn ColumnTransformer fitted strictly inside CV folds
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
                    <span>Deduplicate ({profile?.duplicateRows || 0} rows)</span>
                  </label>
                  <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={handleOutliers}
                      onChange={(e) => setHandleOutliers(e.target.checked)}
                      className="accent-[#0A0A0A]"
                    />
                    <span>Robust Scaling / IQR Clipping</span>
                  </label>
                  <label className="flex items-center gap-2 bg-white p-2.5 rounded-lg border border-neutral-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={enableFeatureSelection}
                      onChange={(e) => setEnableFeatureSelection(e.target.checked)}
                      className="accent-[#0A0A0A]"
                    />
                    <span>SelectKBest Feature Pruning</span>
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

                {profile?.preprocessingRecommendations?.length > 0 && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px] font-mono text-neutral-600">
                    {profile.preprocessingRecommendations.map((rec: any, i: number) => (
                      <div key={i} className="flex items-start gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0 mt-0.5" />
                        <span>
                          <strong className="text-[#0A0A0A]">{rec.title}:</strong> {rec.detail}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Intelligent Algorithm Recommendation Selection Grid */}
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold uppercase text-[#0A0A0A]">
                      Intelligent Algorithm Selection ({selectedAlgorithms.length} Selected of {algoRec.allSuitable?.length || 0} Suitable)
                    </div>
                    <p className="text-[11px] font-mono text-neutral-500">
                      Only estimators suited for your sample count, dimensionality, missingness, and objective are queued.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowFullCatalog((v) => !v)}
                    className="px-3.5 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[11px] font-mono font-semibold"
                  >
                    {showFullCatalog ? 'Hide Excluded Algorithms' : `Inspect Skipped / Full Catalog (${algoRec.catalog?.length || 0})`}
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                  {(showFullCatalog ? algoRec.catalog : algoRec.allSuitable || []).map((algo: any) => {
                    const isChecked = selectedAlgorithms.includes(algo.id);
                    const isRec = (algoRec.recommended || []).some((r: any) => r.id === algo.id);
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
                              {isRec ? 'TOP FIT' : `${algo.suitabilityScore}`}
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] font-mono text-neutral-500 mt-1.5">
                          {algo.suitable
                            ? (algo.reasons || []).slice(0, 1).join(' ')
                            : `SKIPPED: ${algo.skipReason}`}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Execute AutoML Button */}
              <div className="pt-2 flex flex-col sm:flex-row items-center justify-between gap-4 border-t border-neutral-200">
                <div className="text-[11px] font-mono text-neutral-600 flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-[#0A0A0A]" />
                  <span>
                    CV: {kFolds}-Fold • Optuna Trials: {optunaTrials}/Model • FLAML Benchmark Ready
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleLaunchAutoML}
                  disabled={jobProgress?.status === 'running' || analyzing}
                  className="w-full sm:w-auto px-7 py-3 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all disabled:opacity-50 inline-flex items-center justify-center gap-2"
                >
                  {jobProgress?.status === 'running' ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <BrainCircuit className="w-4 h-4" />
                  )}
                  <span>
                    {jobProgress?.status === 'running'
                      ? 'AutoML Pipeline Running...'
                      : 'Launch Automated ML Pipeline'}
                  </span>
                </button>
              </div>
            </section>
          )}

          {/* SECTION 3: LIVE BACKGROUND TRAINING PROGRESS */}
          {jobProgress && (jobProgress.status === 'running' || jobProgress.status === 'queued') && (
            <section className="bg-white border border-[#0A0A0A] rounded-2xl p-6 space-y-3 shadow-xs">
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
              <div className="text-xs font-mono text-neutral-600">
                Stage: <strong className="text-[#0A0A0A]">{jobProgress.currentStage}</strong>
              </div>
            </section>
          )}

          {/* SECTION 4: RESULTS, LEADERBOARD, RECOMMENDATION, CHARTS, XAI & DOWNLOADS */}
          {jobResults && bestRec && leaderboard.length > 0 && (
            <section className="space-y-6">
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
                    <div className="text-neutral-700">
                      Split: {jobResults.splitMeta?.splitStrategy}
                    </div>
                    <div className="text-neutral-700">
                      CV: {bestRec.cvMean !== null && bestRec.cvMean !== undefined ? `${bestRec.cvMean} ± ${bestRec.cvStd}` : jobResults.splitMeta?.cvStrategy}
                    </div>
                    <div className="text-[10px] text-neutral-500 break-all pt-1">
                      Params: {JSON.stringify(bestRec.hyperparameters || {})}
                    </div>
                  </div>
                </div>
              </div>

              {/* Model Comparison Leaderboard Table */}
              <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
                <div className="flex items-center justify-between pb-3 border-b border-neutral-200">
                  <div>
                    <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                      MULTI-MODEL BENCHMARK LEADERBOARD (CLICK ANY ROW TO INSPECT)
                    </span>
                    <h3 className="font-bold text-sm text-[#0A0A0A] uppercase">
                      Evaluated Candidate Models ({leaderboard.length})
                    </h3>
                  </div>
                  {jobResults.splitMeta?.flamlBenchmark && (
                    <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] text-neutral-700">
                      FLAML Ref: {jobResults.splitMeta.flamlBenchmark.bestEstimator} (loss={jobResults.splitMeta.flamlBenchmark.bestLoss})
                    </span>
                  )}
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
                            <th className="p-2.5">sMAPE</th>
                          </>
                        )}
                        {activeTask === 'clustering' && (
                          <>
                            <th className="p-2.5">Silhouette</th>
                            <th className="p-2.5">DB Index</th>
                            <th className="p-2.5">Clusters</th>
                          </>
                        )}
                        {activeTask === 'anomaly_detection' && (
                          <>
                            <th className="p-2.5">Flagged</th>
                            <th className="p-2.5">PR-AUC / Contrast</th>
                          </>
                        )}
                        {activeTask === 'dimensionality_reduction' && (
                          <>
                            <th className="p-2.5">Trustworthiness</th>
                            <th className="p-2.5">Variance</th>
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
                            onClick={() => setInspectedModel(item)}
                            className={`cursor-pointer transition-colors ${
                              isInspected
                                ? 'bg-neutral-200/70 font-bold'
                                : item.isRecommended
                                ? 'bg-neutral-50 hover:bg-neutral-100'
                                : 'hover:bg-[#FAFAFA]'
                            }`}
                          >
                            <td className="p-2.5">
                              #{item.rank} {item.isRecommended ? '★' : ''}
                            </td>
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
                                <td className="p-2.5">{m.rmse?.toFixed(3) ?? '—'}</td>
                                <td className="p-2.5">{m.mae?.toFixed(3) ?? '—'}</td>
                                <td className="p-2.5">{m.smape !== undefined && m.smape !== null ? `${m.smape.toFixed(1)}%` : '—'}</td>
                              </>
                            )}
                            {activeTask === 'clustering' && (
                              <>
                                <td className="p-2.5">{m.silhouetteScore?.toFixed(3) ?? '—'}</td>
                                <td className="p-2.5">{m.daviesBouldinIndex?.toFixed(3) ?? '—'}</td>
                                <td className="p-2.5">{m.nClusters ?? '—'}</td>
                              </>
                            )}
                            {activeTask === 'anomaly_detection' && (
                              <>
                                <td className="p-2.5">{m.anomalyCount ?? 0} ({((m.anomalyRate || 0) * 100).toFixed(1)}%)</td>
                                <td className="p-2.5">{m.prAuc !== undefined && m.prAuc !== null ? m.prAuc.toFixed(3) : m.scoreContrast?.toFixed(2) ?? '—'}</td>
                              </>
                            )}
                            {activeTask === 'dimensionality_reduction' && (
                              <>
                                <td className="p-2.5">{m.trustworthiness?.toFixed(3) ?? '—'}</td>
                                <td className="p-2.5">{m.explainedVariance !== undefined && m.explainedVariance !== null ? `${(m.explainedVariance * 100).toFixed(1)}%` : 'Manifold'}</td>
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

              {/* Inspected Model Charts, XAI & Downloads */}
              {inspectedModel && (
                <div className="space-y-6">
                  <AutoMlCharts
                    taskType={activeTask}
                    model={inspectedModel}
                    leaderboard={leaderboard}
                    primaryMetric={jobResults.primaryMetric || primaryMetric}
                  />

                  <ExplainabilityPanel model={inspectedModel} />

                  <DeploymentDownloadsPanel
                    jobId={activeJobId || ''}
                    datasetName={selectedDataset?.name || 'Dataset'}
                    model={inspectedModel}
                    report={jobResults.report}
                    onModelPinned={(mlModel) => setSavedModels((prev) => [mlModel, ...prev])}
                  />
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* SAVED WORKSPACE MODELS TAB */}
      {activeTab === 'saved' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-5 space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] pb-2 border-b border-neutral-200">
              SAVED WORKSPACE MODELS ({savedModels.length})
            </div>
            {savedModels.length === 0 ? (
              <p className="text-xs font-mono text-neutral-500 py-6 text-center">
                No models saved in workspace yet. Run AutoML to auto-register winning pipelines.
              </p>
            ) : (
              <div className="divide-y divide-neutral-200 text-xs font-mono">
                {savedModels.map((m) => (
                  <div
                    key={m.id}
                    onClick={() => setLegacySelectedModel(m)}
                    className={`py-3 px-3 rounded-xl cursor-pointer transition-colors ${
                      legacySelectedModel?.id === m.id ? 'bg-neutral-100 font-bold' : 'hover:bg-[#FAFAFA]'
                    }`}
                  >
                    <div className="text-[#0A0A0A]">{m.name}</div>
                    <div className="text-[10px] text-neutral-500 uppercase mt-0.5">
                      {m.algorithm} • {m.taskType}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {recentJobs.length > 0 && (
              <div className="pt-4 border-t border-neutral-200 space-y-2">
                <div className="text-[10px] font-mono font-bold text-neutral-500 uppercase">
                  RECENT AUTOML EXPERIMENTS
                </div>
                {recentJobs.slice(0, 6).map((j) => (
                  <button
                    key={j.id}
                    type="button"
                    onClick={() => {
                      setActiveTab('automl');
                      fetchJobDetails(j.id);
                    }}
                    className="w-full text-left p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] text-[11px] font-mono flex items-center justify-between"
                  >
                    <span>{j.taskType || 'AutoML'} • {j.status}</span>
                    <span className="text-neutral-500">Load →</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="lg:col-span-7 space-y-6">
            {legacySelectedModel ? (
              <>
                <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
                  <div className="flex items-center justify-between border-b border-neutral-200 pb-3">
                    <div>
                      <div className="text-[10px] font-mono text-neutral-500 uppercase">WORKSPACE MODEL</div>
                      <h3 className="font-bold text-base text-[#0A0A0A]">{legacySelectedModel.name}</h3>
                    </div>
                    <span className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white font-mono text-xs font-semibold">
                      {legacySelectedModel.algorithm.toUpperCase()}
                    </span>
                  </div>
                  {(() => {
                    let parsedM: any = {};
                    let parsedF: any[] = [];
                    try {
                      parsedM = JSON.parse(legacySelectedModel.metrics || '{}');
                      parsedF = JSON.parse(legacySelectedModel.featureImportance || '[]');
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
                              <div className="font-extrabold text-sm">{parsedM.f1Score.toFixed(3)}</div>
                            </div>
                          )}
                          {parsedM.r2 !== undefined && (
                            <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                              <div className="text-[9px] text-neutral-500">R²</div>
                              <div className="font-extrabold text-sm">{parsedM.r2.toFixed(3)}</div>
                            </div>
                          )}
                          {parsedM.rmse !== undefined && (
                            <div className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                              <div className="text-[9px] text-neutral-500">RMSE</div>
                              <div className="font-extrabold text-sm">{parsedM.rmse.toFixed(3)}</div>
                            </div>
                          )}
                        </div>
                        {parsedM.confusionMatrix && (
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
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
                  modelId={legacySelectedModel.id}
                  modelName={legacySelectedModel.name}
                  algorithm={legacySelectedModel.algorithm}
                  taskType={legacySelectedModel.taskType}
                  features={JSON.parse(legacySelectedModel.features || '[]')}
                />
              </>
            ) : (
              <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
                Select a saved model on the left to inspect its diagnostics and live prediction bench.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
