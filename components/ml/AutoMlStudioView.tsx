'use client';

import React, { useEffect, useState, useRef } from 'react';
import Link from 'next/link';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  Eye,
  History,
  Layers,
  Loader2,
  Sliders,
  Sparkles,
  Upload,
} from 'lucide-react';
import ExplainabilityPanel from '@/components/ml/ExplainabilityPanel';
import AlgorithmLibraryTab from '@/components/ml/AlgorithmLibraryTab';
import RecommendationsTab from '@/components/ml/RecommendationsTab';
import TrainingConfigTab from '@/components/ml/TrainingConfigTab';
import ComparisonResultsTab from '@/components/ml/ComparisonResultsTab';
import ExperimentHistoryTab from '@/components/ml/ExperimentHistoryTab';
import { parseJsonResponse } from '@/lib/http-response';

type StudioTabId =
  | 'overview'
  | 'analysis'
  | 'library'
  | 'recommendations'
  | 'training'
  | 'comparison'
  | 'explainability'
  | 'history';

const STUDIO_TABS: { id: StudioTabId; label: string; icon: any }[] = [
  { id: 'overview', label: 'Overview', icon: Layers },
  { id: 'analysis', label: 'Dataset Analysis', icon: Database },
  { id: 'library', label: 'Algorithm Library', icon: BookOpen },
  { id: 'recommendations', label: 'Model Recommendations', icon: Sparkles },
  { id: 'training', label: 'Model Training', icon: Sliders },
  { id: 'comparison', label: 'Model Comparison', icon: BarChart3 },
  { id: 'explainability', label: 'Explainable AI', icon: Eye },
  { id: 'history', label: 'Experiment History', icon: History },
];

const TASK_LABELS: Record<string, string> = {
  classification: 'Classification',
  regression: 'Regression',
  clustering: 'Clustering',
  time_series: 'Time-Series Forecasting',
  anomaly_detection: 'Anomaly Detection',
  dimensionality_reduction: 'Dimensionality Reduction',
  association_rule_mining: 'Association Rule Mining',
};

interface AutoMlStudioViewProps {
  initialProjectId?: string;
}

export default function AutoMlStudioView({ initialProjectId }: AutoMlStudioViewProps) {
  const isStandalone = !initialProjectId;

  const [projects, setProjects] = useState<any[]>([]);
  const [projectId, setProjectId] = useState<string>(initialProjectId || '');
  const [activeTab, setActiveTab] = useState<StudioTabId>('overview');
  const [capabilities, setCapabilities] = useState<any>(null);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [savedModels, setSavedModels] = useState<any[]>([]);
  const [recentJobs, setRecentJobs] = useState<any[]>([]);
  const [artifacts, setArtifacts] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploadingDataset, setUploadingDataset] = useState(false);
  const [mlError, setMlError] = useState<string | null>(null);

  // Profiling & Config state
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisData, setAnalysisData] = useState<any>(null);
  const [researchObjective, setResearchObjective] = useState('');
  const [trainingMode, setTrainingMode] = useState<'auto' | 'manual'>('auto');
  const [taskOverride, setTaskOverride] = useState<string>('');
  const [targetOverride, setTargetOverride] = useState<string>('');
  const [timeColumn, setTimeColumn] = useState<string>('');
  const [groupColumn, setGroupColumn] = useState<string>('');
  const [primaryMetric, setPrimaryMetric] = useState<string>('');
  const [validationStrategy, setValidationStrategy] = useState<string>('auto');
  const [computeBudget, setComputeBudget] = useState<'fast' | 'balanced' | 'thorough'>('balanced');
  const [selectedAlgorithms, setSelectedAlgorithms] = useState<string[]>([]);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [manualHyperparams, setManualHyperparams] = useState<Record<string, Record<string, any>>>({});
  const [showColumnProfile, setShowColumnProfile] = useState(false);

  // Preprocessing toggles
  const [handleDuplicates, setHandleDuplicates] = useState(true);
  const [handleOutliers, setHandleOutliers] = useState(true);
  const [enableFeatureSelection, setEnableFeatureSelection] = useState(false);
  const [enableSmote, setEnableSmote] = useState<boolean | null>(null);
  const [kFolds, setKFolds] = useState(5);
  const [optunaTrials, setOptunaTrials] = useState(6);

  // Job & results state
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<{
    status: string;
    progressPct: number;
    currentStage: string;
    errorMessage?: string;
  } | null>(null);
  const [jobResults, setJobResults] = useState<any>(null);
  const [inspectedModel, setInspectedModel] = useState<any>(null);

  const pollTimerRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    fetch('/api/automl/capabilities')
      .then((r) => parseJsonResponse(r, 'Failed to probe ML runtime capabilities'))
      .then((caps) => setCapabilities(caps))
      .catch(() => {});
  }, []);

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
      }
      if (autoRes?.jobs) {
        setRecentJobs(autoRes.jobs);
        setArtifacts(autoRes.artifacts || []);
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
      if (data.capabilities) setCapabilities(data.capabilities);
      const td = data.taskDetection;
      const recAlgos = (data.algorithmRecommendation?.recommended || []).map((a: any) => a.id);
      setTaskOverride(td?.detectedTask || '');
      setTargetOverride(td?.recommendedTarget || '');
      setTimeColumn(td?.recommendedTimeColumn || '');
      setPrimaryMetric(td?.recommendedPrimaryMetric || '');
      setSelectedAlgorithms(recAlgos);
      const prof = data.profile;
      const autoFeats: string[] = Array.isArray(prof?.columns)
        ? prof.columns
            .map((c: any) => c.name)
            .filter(
              (n: string) =>
                n !== td?.recommendedTarget &&
                n !== td?.recommendedTimeColumn &&
                !(prof?.identifierColumns || []).includes(n) &&
                !(prof?.datetimeColumns || []).includes(n)
            )
        : [];
      setSelectedFeatures(autoFeats);
      setEnableSmote(Boolean(data.profile?.imbalance?.isImbalanced));
    } catch (err: any) {
      setMlError(err.message || 'Failed to profile dataset');
    } finally {
      setAnalyzing(false);
    }
  };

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
      setActiveTab('analysis');
    } catch (err: any) {
      setMlError(err.message || 'Upload failed');
    } finally {
      setUploadingDataset(false);
      e.target.value = '';
    }
  };

  const fetchJobDetails = async (jobId: string, pidOverride?: string, navigateOnDone = false) => {
    const activePid = pidOverride || projectId;
    try {
      const res = await fetch(`/api/automl/jobs/${jobId}`);
      const data = await parseJsonResponse(res, 'Failed to read AutoML job');

      if (data.status === 'completed' && data.results) {
        setActiveJobId(jobId);
        setJobProgress({ status: 'completed', progressPct: 100, currentStage: data.currentStage || 'Completed' });
        setJobResults(data.results);
        const lb = data.results.leaderboard || [];
        const rec = lb.find((m: any) => m.isRecommended) || lb[0] || null;
        setInspectedModel(rec);
        if (navigateOnDone) setActiveTab('comparison');
        if (pollTimerRef.current) {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
        }
        if (activePid) {
          Promise.all([
            fetch(`/api/projects/${activePid}`).then((r) => parseJsonResponse(r, 'Refresh project')).catch(() => null),
            fetch(`/api/automl/jobs?projectId=${activePid}`).then((r) => parseJsonResponse(r, 'Refresh jobs')).catch(() => null),
          ]).then(([p, autoRes]) => {
            if (p?.mlModels) setSavedModels(p.mlModels);
            if (autoRes?.jobs) {
              setRecentJobs(autoRes.jobs);
              setArtifacts(autoRes.artifacts || []);
            }
          });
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

  const launchAutoMlWithIds = async (algoIds?: string[], modeOverride?: 'auto' | 'manual') => {
    if (!selectedDatasetId || !projectId) return;
    const effMode = modeOverride || trainingMode;
    const effAlgos = algoIds || selectedAlgorithms;
    setActiveTab('training');
    setMlError(null);
    setJobResults(null);
    setInspectedModel(null);
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);

    setJobProgress({
      status: 'running',
      progressPct: 4,
      currentStage: 'Submitting Machine Learning Experiment',
    });

    try {
      const res = await fetch('/api/automl/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          datasetId: selectedDatasetId,
          researchObjective,
          trainingMode: effMode,
          validationStrategy: effMode === 'manual' ? validationStrategy : 'auto',
          taskOverride: taskOverride || null,
          targetOverride: ['clustering', 'dimensionality_reduction', 'association_rule_mining'].includes(taskOverride)
            ? null
            : targetOverride || null,
          timeColumn: taskOverride === 'time_series' ? timeColumn || null : null,
          groupColumn: groupColumn || null,
          primaryMetric,
          computeBudget,
          selectedAlgorithms: effAlgos.length > 0 ? effAlgos : null,
          selectedFeatures: selectedFeatures.length > 0 ? selectedFeatures : null,
          manualHyperparameters: effMode === 'manual' ? manualHyperparams : {},
          preprocessingOptions: {
            handleDuplicates,
            handleOutliers,
            featureSelection: enableFeatureSelection,
            enableSmote,
            kFolds,
            optunaTrials: effMode === 'manual' ? 1 : optunaTrials,
          },
        }),
      });
      const data = await parseJsonResponse(res, 'Failed to start AutoML training');

      const newJobId = data.jobId;
      setActiveJobId(newJobId);
      if (data.status === 'completed') {
        setJobProgress(null);
        await fetchJobDetails(newJobId, projectId, true);
        return;
      }

      setJobProgress({
        status: 'running',
        progressPct: data.progressPct || 5,
        currentStage: data.currentStage || 'Starting AutoML workers',
      });

      pollTimerRef.current = setInterval(() => {
        fetchJobDetails(newJobId, projectId, true);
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

  const setManualHyperparam = (algoId: string, hpName: string, value: any) => {
    setManualHyperparams((prev) => ({
      ...prev,
      [algoId]: { ...(prev[algoId] || {}), [hpName]: value },
    }));
  };

  if (loading) {
    return (
      <div className="py-16 text-center text-xs font-mono text-neutral-500">
        Initializing ResearchMate AutoML Studio...
      </div>
    );
  }

  const selectedDataset = datasets.find((d) => d.id === selectedDatasetId);
  const profile = analysisData?.profile;
  const taskDetection = analysisData?.taskDetection;
  const algoRec = analysisData?.algorithmRecommendation;
  const bestRec = jobResults?.bestRecommendation;
  const libEntries = Object.entries(capabilities?.libraries || {}) as [string, any][];

  return (
    <div className="max-w-7xl mx-auto space-y-6 pb-16">
      {/* Studio Header */}
      <div className="border-b border-neutral-200 pb-5 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
            COMPLETE AUTOML PLATFORM • 13 CATEGORIES • 7 PARADIGMS • XAI &amp; EXPERIMENT REGISTRY
          </div>
          <h1 className="text-3xl font-extrabold text-[#0A0A0A] tracking-tight">
            ResearchMate AutoML Studio
          </h1>
          <p className="text-xs text-neutral-500 font-mono mt-1">
            Automated profiling, 3-tier recommendations, Automatic &amp; Manual modes, Optuna tuning, SHAP explainability &amp; deployment.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 w-full lg:w-auto min-w-0">
          {isStandalone && projects.length > 0 && (
            <select
              value={projectId}
              onChange={(e) => {
                setProjectId(e.target.value);
                setAnalysisData(null);
                setJobResults(null);
              }}
              className="w-full sm:w-auto max-w-full min-w-0 px-3.5 py-2 rounded-full bg-white border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A] focus:outline-none focus:border-[#0A0A0A]"
              aria-label="Select Workspace Project"
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  Project: {p.title}
                </option>
              ))}
            </select>
          )}

          {datasets.length > 0 && (
            <select
              value={selectedDatasetId}
              onChange={(e) => {
                setSelectedDatasetId(e.target.value);
                setTaskOverride('');
                setTargetOverride('');
              }}
              className="w-full sm:w-auto max-w-full min-w-0 px-3.5 py-2 rounded-full bg-[#FAFAFA] border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A]"
              aria-label="Active Dataset"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.rowCount} × {d.columnCount})
                </option>
              ))}
            </select>
          )}

          <label className="w-full sm:w-auto min-h-[40px] inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 cursor-pointer shrink-0">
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
        </div>
      </div>

      {/* 8-Tab Navigation Bar */}
      <nav
        aria-label="AutoML Studio Sections"
        className="flex items-center sm:flex-wrap sm:justify-between gap-1.5 overflow-x-auto sm:overflow-visible no-scrollbar bg-white border border-neutral-200 p-1.5 rounded-2xl shadow-xs max-w-full"
      >
        {STUDIO_TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`min-h-[38px] flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-xl text-[11px] font-sans font-semibold whitespace-nowrap shrink-0 transition-all ${
                active
                  ? 'bg-[#0A0A0A] text-white shadow-xs'
                  : 'text-neutral-600 hover:text-[#0A0A0A] hover:bg-neutral-100'
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{t.label}</span>
              {t.id === 'history' && recentJobs.length > 0 && (
                <span className={`px-1.5 py-0.2 rounded-full text-[9px] ${active ? 'bg-neutral-700 text-white' : 'bg-neutral-200 text-neutral-700'}`}>
                  {recentJobs.length}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {mlError && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-4 flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="break-words">{mlError}</span>
          </div>
          <button
            onClick={() => setMlError(null)}
            className="px-3 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* TAB 1: OVERVIEW */}
      {activeTab === 'overview' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5 sm:gap-4 font-mono">
            <div className="p-5 rounded-2xl bg-white border border-neutral-200 space-y-1">
              <div className="text-[10px] text-neutral-500 uppercase">ACTIVE DATASET</div>
              <div className="text-base font-extrabold text-[#0A0A0A] truncate">
                {selectedDataset ? selectedDataset.name : 'No Dataset Loaded'}
              </div>
              <div className="text-[11px] text-neutral-500">
                {profile ? `${profile.rowCount} rows × ${profile.columnCount} cols • Quality ${profile.qualityScore}/100` : 'Upload CSV/Excel to start'}
              </div>
            </div>

            <div className="p-5 rounded-2xl bg-white border border-neutral-200 space-y-1">
              <div className="text-[10px] text-neutral-500 uppercase">DETECTED ML TASK</div>
              <div className="text-base font-extrabold text-[#0A0A0A]">
                {taskDetection ? TASK_LABELS[taskDetection.detectedTask] || taskDetection.detectedTask : 'Pending'}
              </div>
              <div className="text-[11px] text-neutral-500">
                Target: {taskDetection?.recommendedTarget || 'Unsupervised / Basket'}
              </div>
            </div>

            <div className="p-5 rounded-2xl bg-white border border-neutral-200 space-y-1">
              <div className="text-[10px] text-neutral-500 uppercase">COMPATIBLE ALGORITHMS</div>
              <div className="text-base font-extrabold text-[#0A0A0A]">
                {algoRec ? `${algoRec.allSuitable?.length || 0} Shortlisted` : '89 in Library'}
              </div>
              <div className="text-[11px] text-neutral-500">
                {algoRec ? `Best: ${algoRec.bestRecommendations?.length || 0} • Alt: ${algoRec.alternativeRecommendations?.length || 0} • Adv: ${algoRec.advancedRecommendations?.length || 0}` : '13 ML categories indexed'}
              </div>
            </div>

            <div className="p-5 rounded-2xl bg-[#0A0A0A] text-white space-y-1">
              <div className="text-[10px] text-neutral-400 uppercase">ACTIVE CHAMPION MODEL</div>
              <div className="text-base font-extrabold truncate">
                {bestRec ? bestRec.recommendedLabel : 'Not Trained Yet'}
              </div>
              <div className="text-[11px] text-neutral-300">
                {bestRec ? `${bestRec.primaryMetric?.toUpperCase()}: ${bestRec.testScore} • ${bestRec.trainingDurationMs} ms` : 'Launch Automatic or Manual Mode'}
              </div>
            </div>
          </div>

          {/* Workflow Launch Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <div className="bg-white border-2 border-[#0A0A0A] rounded-2xl p-6 space-y-3">
              <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                ONE-CLICK AUTOMATED WORKFLOW
              </span>
              <h2 className="text-lg font-extrabold text-[#0A0A0A]">Automatic Mode Pipeline</h2>
              <p className="text-xs font-mono text-neutral-600 leading-relaxed">
                Automatically profiles dataset distributions and leakage risk, infers the ML task, shortlists suitable estimators across 13 categories, tunes with Optuna CV, and ranks the best model with SHAP attributions.
              </p>
              <div className="flex flex-wrap gap-2 pt-2">
                {datasets.length > 0 ? (
                  <button
                    type="button"
                    onClick={() => launchAutoMlWithIds(undefined, 'auto')}
                    disabled={analyzing || jobProgress?.status === 'running'}
                    className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 inline-flex items-center gap-1.5"
                  >
                    <BrainCircuit className="w-3.5 h-3.5" />
                    <span>Launch Automatic AutoML →</span>
                  </button>
                ) : (
                  <label className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 cursor-pointer inline-flex items-center gap-1.5">
                    <Upload className="w-3.5 h-3.5" />
                    <span>Upload CSV / Excel Dataset</span>
                    <input type="file" accept=".csv,.tsv,.xlsx,.xls" onChange={handleDirectDatasetUpload} className="hidden" />
                  </label>
                )}
                <button
                  type="button"
                  onClick={() => setActiveTab('recommendations')}
                  className="px-4 py-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold"
                >
                  Review 3-Tier Recommendations
                </button>
              </div>
            </div>

            <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-3">
              <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                RESEARCHER CONTROL WORKFLOW
              </span>
              <h2 className="text-lg font-extrabold text-[#0A0A0A]">Manual Mode &amp; 13-Category Library</h2>
              <p className="text-xs font-mono text-neutral-600 leading-relaxed">
                Browse 89 algorithms organized across Linear, Tree, Ensemble, Boosting, Distance, SVM, Probabilistic, Clustering, Dim-Reduction, Anomaly, Time-Series, Deep Learning &amp; Association Rules, compare specs, and configure custom hyperparameters.
              </p>
              <div className="flex flex-wrap gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setActiveTab('library')}
                  className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 inline-flex items-center gap-1.5"
                >
                  <BookOpen className="w-3.5 h-3.5" />
                  <span>Open Algorithm Library →</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTrainingMode('manual');
                    setActiveTab('training');
                  }}
                  className="px-4 py-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold"
                >
                  Configure Manual Experiment
                </button>
              </div>
            </div>
          </div>

          {/* Genuine ML Framework & Runtime Ecosystem Audit */}
          <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-neutral-200">
              <div>
                <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                  MODULE 02 • LIVE RUNTIME DEPENDENCY AUDIT (NO FALSE CLAIMS)
                </span>
                <h3 className="font-bold text-sm text-[#0A0A0A] uppercase flex items-center gap-2">
                  <Cpu className="w-4 h-4" />
                  <span>Integrated ML Frameworks, Tuning &amp; Tracking Tools</span>
                </h3>
              </div>
              <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] font-semibold">
                Runtime: {capabilities?.pythonVersion ? `Python ${capabilities.pythonVersion} (${capabilities.accelerator?.toUpperCase()})` : capabilities?.runtime || 'Checking...'}
              </span>
            </div>

            <div className="grid grid-cols-1 min-[420px]:grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 font-mono text-[11px]">
              {libEntries.map(([name, info]) => {
                const ok = Boolean(info?.installed);
                return (
                  <div
                    key={name}
                    title={info?.fallbackReason || info?.role || name}
                    className={`p-2.5 rounded-xl border ${
                      ok ? 'bg-[#FAFAFA] border-[#0A0A0A]' : 'bg-neutral-50 border-neutral-200 opacity-65'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-bold text-[#0A0A0A] truncate">{name}</span>
                      <span className={`px-1.5 py-0.5 rounded text-[9px] font-semibold ${ok ? 'bg-[#0A0A0A] text-white' : 'bg-neutral-200 text-neutral-600'}`}>
                        {ok ? (info?.version && info.version !== 'installed' ? `v${info.version}` : 'READY') : 'ABSENT'}
                      </span>
                    </div>
                    <div className="text-[9px] text-neutral-500 truncate mt-1">
                      {info?.category || 'Library'}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: DATASET ANALYSIS */}
      {activeTab === 'analysis' && (
        datasets.length === 0 ? (
          <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center space-y-4">
            <Database className="w-8 h-8 mx-auto text-neutral-400" />
            <h3 className="text-sm font-bold text-[#0A0A0A]">Upload a Dataset to Run Automatic Scientific Profiling</h3>
            <label className="inline-flex items-center gap-2 px-6 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold cursor-pointer hover:bg-neutral-800">
              <Upload className="w-4 h-4" />
              <span>Upload CSV / Excel Dataset</span>
              <input type="file" accept=".csv,.tsv,.xlsx,.xls" onChange={handleDirectDatasetUpload} className="hidden" />
            </label>
          </div>
        ) : (
          <div className="space-y-6">
            <section className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-6">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-neutral-200">
                <div>
                  <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
                    AUTOMATIC DATA PROFILING &amp; LEAKAGE DIAGNOSTICS
                  </span>
                  <h2 className="text-base font-bold text-[#0A0A0A] uppercase">
                    Dataset Quality, Distributions, Imbalance &amp; Target Detection
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => runDatasetAnalysis(selectedDatasetId)}
                  disabled={analyzing}
                  className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 disabled:opacity-50 inline-flex items-center gap-1.5 self-start"
                >
                  {analyzing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
                  <span>{analyzing ? 'Profiling...' : 'Re-Analyze Dataset'}</span>
                </button>
              </div>

              {/* Objective Clarification Prompt */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
                <div className="lg:col-span-9">
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 uppercase mb-1.5">
                    RESEARCH OBJECTIVE (OPTIONAL — GUIDES TASK DETECTION &amp; ALGORITHM PRIORITIZATION):
                  </label>
                  <input
                    type="text"
                    value={researchObjective}
                    onChange={(e) => setResearchObjective(e.target.value)}
                    placeholder="e.g. Predict house price / Classify malignant lesions / Discover seismic clusters / Forecast daily temperature"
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

              {profile && (
                <div className="space-y-5">
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono text-center">
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">DIMENSIONS</div>
                      <div className="text-base font-extrabold text-[#0A0A0A]">{profile.rowCount} × {profile.columnCount}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#0A0A0A] text-white">
                      <div className="text-[9px] text-neutral-300">QUALITY SCORE</div>
                      <div className="text-base font-extrabold">{profile.qualityScore}/100</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">MISSING / DUP</div>
                      <div className="text-base font-extrabold text-[#0A0A0A]">{profile.overallMissingPct}% / {profile.duplicatePct}%</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">NUMERICAL</div>
                      <div className="text-base font-extrabold text-[#0A0A0A]">{profile.featureCounts?.numerical || 0}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">CAT / BINARY</div>
                      <div className="text-base font-extrabold text-[#0A0A0A]">{(profile.featureCounts?.categorical || 0) + (profile.featureCounts?.binary || 0)}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      <div className="text-[9px] text-neutral-500">DATETIME / ID</div>
                      <div className="text-base font-extrabold text-[#0A0A0A]">{profile.featureCounts?.datetime || 0} / {profile.featureCounts?.identifier || 0}</div>
                    </div>
                  </div>

                  {/* High Correlations & Imbalance */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                    <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                      <div className="font-bold uppercase text-[10px] text-[#0A0A0A]">CLASS IMBALANCE AUDIT</div>
                      <div className="text-neutral-700">
                        {profile.imbalance?.evaluatedColumn
                          ? `Target '${profile.imbalance.evaluatedColumn}': minority ${profile.imbalance.minorityPct}% (ratio ${profile.imbalance.imbalanceRatio}:1) — ${profile.imbalance.isSeverelyImbalanced ? 'Severely Imbalanced' : profile.imbalance.isImbalanced ? 'Moderately Imbalanced' : 'Balanced'}`
                          : 'Unsupervised or continuous target — class imbalance check N/A.'}
                      </div>
                    </div>
                    <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                      <div className="font-bold uppercase text-[10px] text-[#0A0A0A]">
                        HIGH FEATURE CORRELATIONS ({profile.highCorrelations?.length || 0})
                      </div>
                      <div className="text-neutral-700">
                        {(profile.highCorrelations || []).length > 0
                          ? profile.highCorrelations
                              .slice(0, 4)
                              .map((c: any) => `${c.featureA || c.col1 || c.colA}↔${c.featureB || c.col2 || c.colB} (r=${c.pearsonR ?? c.r})`)
                              .join(' • ')
                          : 'No strong collinear pairs |r| >= 0.75 detected.'}
                      </div>
                    </div>
                  </div>

                  {/* Warnings */}
                  {Array.isArray(profile.warnings) && profile.warnings.length > 0 && (
                    <div className="space-y-2">
                      {profile.warnings.map((w: any, idx: number) => (
                        <div key={idx} className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-mono flex items-start gap-2.5 text-[#0A0A0A]">
                          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#0A0A0A]" />
                          <div>
                            <span className="font-bold uppercase mr-2">[{w.code}]</span>
                            <span className="text-neutral-700">{w.message}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Multi-Paradigm Clarification Prompt */}
                  {taskDetection?.clarifyingPrompts && taskDetection.clarifyingPrompts.length >= 2 && (
                    <div className="p-4 rounded-xl bg-[#FAFAFA] border border-[#0A0A0A] space-y-3">
                      <div className="flex items-center gap-2 text-xs font-mono font-bold text-[#0A0A0A]">
                        <Sparkles className="w-4 h-4 shrink-0" />
                        <span>
                          {taskDetection.ambiguous
                            ? 'MULTIPLE RESEARCH PARADIGMS ARE PLAUSIBLE — CONFIRM OR SWITCH TASK:'
                            : 'ALTERNATIVE SUPPORTED ML PARADIGMS FOR THIS DATASET:'}
                        </span>
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2.5">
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
                                active ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]' : 'bg-white text-[#0A0A0A] border-neutral-300 hover:border-[#0A0A0A]'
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

                  {/* Preprocessing Summary & Column Details */}
                  {profile?.preprocessingRecommendations?.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px] font-mono text-neutral-600 p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200">
                      {profile.preprocessingRecommendations.map((rec: any, i: number) => (
                        <div key={i} className="flex items-start gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0 mt-0.5" />
                          <span><strong className="text-[#0A0A0A]">{rec.title}:</strong> {rec.detail}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div>
                    <button
                      type="button"
                      onClick={() => setShowColumnProfile((v) => !v)}
                      className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-[#0A0A0A] hover:underline"
                    >
                      {showColumnProfile ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                      <span>{showColumnProfile ? 'Hide' : 'Inspect'} Per-Column Statistical Profile &amp; Outlier Audit ({profile.columns?.length || 0} Columns)</span>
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
                                    : (c.topCategories || []).slice(0, 3).map((t: any) => `${t.value} (${t.pct}%)`).join(', ') || '—'}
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
          </div>
        )
      )}

      {/* TAB 3: ALGORITHM LIBRARY */}
      {activeTab === 'library' && (
        <AlgorithmLibraryTab
          capabilities={capabilities}
          selectedForManual={selectedAlgorithms}
          onToggleManualAlgorithm={toggleAlgorithm}
          onUseInManualMode={(algoId, preferredTask) => {
            setTrainingMode('manual');
            if (preferredTask && preferredTask !== taskOverride) {
              setTaskOverride(preferredTask);
              if (selectedDatasetId) runDatasetAnalysis(selectedDatasetId, { task: preferredTask });
            }
            setSelectedAlgorithms((prev) => (prev.includes(algoId) ? prev : [...prev, algoId]));
            setActiveTab('training');
          }}
        />
      )}

      {/* TAB 4: MODEL RECOMMENDATIONS */}
      {activeTab === 'recommendations' && (
        <RecommendationsTab
          algoRec={algoRec}
          taskDetection={taskDetection}
          onTrainRecommendations={(ids, mode) => {
            setSelectedAlgorithms(ids);
            setTrainingMode(mode);
            if (mode === 'auto') {
              launchAutoMlWithIds(ids, 'auto');
            } else {
              setActiveTab('training');
            }
          }}
        />
      )}

      {/* TAB 5: MODEL TRAINING (AUTOMATIC VS MANUAL MODE) */}
      {activeTab === 'training' && (
        <TrainingConfigTab
          profile={profile}
          taskDetection={taskDetection}
          algoRec={algoRec}
          analyzing={analyzing}
          trainingMode={trainingMode}
          setTrainingMode={setTrainingMode}
          taskOverride={taskOverride}
          setTaskOverride={setTaskOverride}
          targetOverride={targetOverride}
          setTargetOverride={setTargetOverride}
          timeColumn={timeColumn}
          setTimeColumn={setTimeColumn}
          groupColumn={groupColumn}
          setGroupColumn={setGroupColumn}
          primaryMetric={primaryMetric}
          setPrimaryMetric={setPrimaryMetric}
          validationStrategy={validationStrategy}
          setValidationStrategy={setValidationStrategy}
          computeBudget={computeBudget}
          setComputeBudget={setComputeBudget}
          selectedAlgorithms={selectedAlgorithms}
          toggleAlgorithm={toggleAlgorithm}
          selectedFeatures={selectedFeatures}
          toggleFeature={(colName) =>
            setSelectedFeatures((prev) =>
              prev.includes(colName) ? prev.filter((c) => c !== colName) : [...prev, colName]
            )
          }
          manualHyperparams={manualHyperparams}
          setManualHyperparam={setManualHyperparam}
          handleDuplicates={handleDuplicates}
          setHandleDuplicates={setHandleDuplicates}
          handleOutliers={handleOutliers}
          setHandleOutliers={setHandleOutliers}
          enableFeatureSelection={enableFeatureSelection}
          setEnableFeatureSelection={setEnableFeatureSelection}
          enableSmote={Boolean(enableSmote)}
          setEnableSmote={setEnableSmote}
          kFolds={kFolds}
          setKFolds={setKFolds}
          optunaTrials={optunaTrials}
          setOptunaTrials={setOptunaTrials}
          jobProgress={jobProgress}
          onRunAnalysis={(opts) => runDatasetAnalysis(selectedDatasetId, opts)}
          onLaunchTraining={() => launchAutoMlWithIds()}
        />
      )}

      {/* TAB 6: MODEL COMPARISON */}
      {activeTab === 'comparison' && (
        <ComparisonResultsTab
          jobResults={jobResults}
          inspectedModel={inspectedModel}
          onSelectModel={setInspectedModel}
          onOpenExplainability={() => setActiveTab('explainability')}
          onOpenHistory={() => setActiveTab('history')}
        />
      )}

      {/* TAB 7: EXPLAINABLE AI */}
      {activeTab === 'explainability' && (
        inspectedModel ? (
          <ExplainabilityPanel model={inspectedModel} />
        ) : (
          <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
            Train or select a model in Model Comparison to inspect SHAP, LIME, Permutation Importance &amp; Holdout Case explanations.
          </div>
        )
      )}

      {/* TAB 8: EXPERIMENT HISTORY */}
      {activeTab === 'history' && (
        <ExperimentHistoryTab
          recentJobs={recentJobs}
          artifacts={artifacts}
          savedModels={savedModels}
          datasets={datasets}
          activeJobId={activeJobId}
          selectedDatasetName={selectedDataset?.name || 'Dataset'}
          inspectedModel={inspectedModel}
          jobResults={jobResults}
          onLoadJob={(jobId) => fetchJobDetails(jobId, projectId, true)}
          onModelPinned={(mlModel) => setSavedModels((prev) => [mlModel, ...prev])}
        />
      )}
    </div>
  );
}
