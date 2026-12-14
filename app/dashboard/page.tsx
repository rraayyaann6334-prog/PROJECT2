'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import {
  FolderKanban,
  Database,
  BarChart3,
  HardDrive,
  Plus,
  ArrowRight,
  ShieldCheck,
  Cpu,
  Sparkles,
  FlaskConical,
  Clock,
  Layers,
  ChevronRight,
  RefreshCw,
  FileCheck,
  BrainCircuit,
  Image as ImageIcon,
} from 'lucide-react';

interface DashboardStats {
  counts: {
    projects: number;
    datasets: number;
    analyses: number;
    figures: number;
    mlModels: number;
    reports: number;
  };
  storage: {
    totalSizeBytes: number;
    databaseSizeBytes: number;
    datasetsSizeBytes: number;
  };
  projects: any[];
  recentAnalyses: any[];
}

export default function DashboardPage() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [seeding, setSeeding] = useState(false);
  const [seedError, setSeedError] = useState<string | null>(null);
  const [aiStatus, setAiStatus] = useState<any>(null);

  const loadDashboard = async () => {
    try {
      setLoading(true);
      const [storageRes, projectsRes, aiRes] = await Promise.all([
        fetch('/api/storage/stats').then((r) => r.json()),
        fetch('/api/projects').then((r) => r.json()),
        fetch('/api/ai/status').then((r) => r.json()),
      ]);

      setStats({
        counts: storageRes.counts || {
          projects: 0,
          datasets: 0,
          analyses: 0,
          figures: 0,
          mlModels: 0,
          reports: 0,
        },
        storage: {
          totalSizeBytes: storageRes.totalSizeBytes || 0,
          databaseSizeBytes: storageRes.databaseSizeBytes || 0,
          datasetsSizeBytes: storageRes.datasetsSizeBytes || 0,
        },
        projects: Array.isArray(projectsRes) ? projectsRes : [],
        recentAnalyses: [],
      });
      setAiStatus(aiRes);
    } catch (err) {
      console.error('Failed to load dashboard:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const handleSeedSampleProject = async (sampleId: string) => {
    setSeeding(true);
    try {
      // 1. Create a project
      const sampleNames: Record<string, { title: string; field: string; journal: string }> = {
        clinical_trial: {
          title: 'Kinase Inhibitor Efficacy & CRP Response Trial',
          field: 'Biomedical Sciences',
          journal: 'The Lancet',
        },
        gene_expression: {
          title: 'Oncogenic RNA-Seq Biomarker Expression Profile',
          field: 'Molecular Oncology',
          journal: 'Nature',
        },
        perovskite_solar: {
          title: 'Lead Halide Perovskite Photovoltaic Degradation',
          field: 'Materials Science',
          journal: 'Science',
        },
      };

      const meta = sampleNames[sampleId] || sampleNames.clinical_trial;

      const pRes = await fetch('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: meta.title,
          fieldOfStudy: meta.field,
          targetJournal: meta.journal,
          description: `Empirical research dataset and experimental benchmarks. Seeded via ResearchMate instant template.`,
          tags: ['sample-study', 'benchmark', meta.journal.toLowerCase()],
        }),
      });

      const project = await pRes.json();
      if (!pRes.ok) throw new Error(project.error || 'Failed to create project');

      // 2. Seed data
      await fetch(`/api/projects/${project.id}/sample-data`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sampleId }),
      });

      // Reload dashboard
      setSeedError(null);
      await loadDashboard();
    } catch (err: any) {
      setSeedError(err.message || 'Error seeding project');
    } finally {
      setSeeding(false);
    }
  };

  const formatBytes = (bytes: number) => {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`;
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-10 py-6 sm:py-10 space-y-6 sm:space-y-8 min-w-0">
      {/* Top Welcome & System Banner */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-neutral-200 pb-6">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2 mb-1.5">
            <span className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest">
              LOCAL SCIENTIFIC WORKSPACE
            </span>
            <span className="text-neutral-300">•</span>
            <span className="text-[10px] font-mono text-[#0A0A0A] font-semibold uppercase tracking-wider">
              OFFLINE VERIFIED
            </span>
          </div>
          <h1 className="text-2xl sm:text-4xl font-extrabold text-[#0A0A0A] tracking-tight">
            Research Dashboard
          </h1>
        </div>

        {seedError && (
          <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-3 flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
            <span className="min-w-0 break-words">{seedError}</span>
            <button onClick={() => setSeedError(null)} className="ml-auto px-2.5 py-1 text-neutral-600 hover:text-[#0A0A0A] shrink-0">✕</button>
          </div>
        )}

        {/* Action buttons */}
        <div className="flex flex-wrap items-center gap-2 sm:gap-2.5">
          <button
            onClick={loadDashboard}
            className="min-h-[42px] min-w-[42px] inline-flex items-center justify-center p-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] transition-colors shrink-0"
            title="Refresh metrics"
            aria-label="Refresh metrics"
          >
            <RefreshCw className={`w-4 h-4 text-[#0A0A0A] ${loading ? 'animate-spin' : ''}`} />
          </button>
          <Link
            href="/figures"
            className="min-h-[42px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] border border-neutral-300 hover:border-[#0A0A0A] font-semibold text-xs transition-all whitespace-nowrap"
          >
            <ImageIcon className="w-4 h-4 text-[#0A0A0A]" />
            <span>Figure Studio</span>
          </Link>
          <Link
            href="/automl"
            className="min-h-[42px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] border border-neutral-300 hover:border-[#0A0A0A] font-semibold text-xs transition-all whitespace-nowrap"
          >
            <BrainCircuit className="w-4 h-4 text-[#0A0A0A]" />
            <span>AutoML Studio</span>
          </Link>
          <Link
            href="/projects/new"
            className="min-h-[42px] flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 px-5 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-xs whitespace-nowrap"
          >
            <Plus className="w-4 h-4 text-white" />
            <span>Create Project</span>
          </Link>
        </div>
      </div>

      {/* Primary KPI Grid — stacks vertically on mobile */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5 sm:gap-4">
        {/* Total Projects */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] flex flex-col justify-between hover:border-[#0A0A0A] transition-colors">
          <div className="flex items-center justify-between text-neutral-500 text-[11px] font-mono uppercase tracking-wider">
            <span>Total Projects</span>
            <FolderKanban className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-3xl font-extrabold text-[#0A0A0A] mt-3">
            {stats?.counts.projects ?? 0}
          </div>
          <div className="mt-2 text-[11px] font-mono text-neutral-500">
            Active research workspaces
          </div>
        </div>

        {/* Total Datasets */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] flex flex-col justify-between hover:border-[#0A0A0A] transition-colors">
          <div className="flex items-center justify-between text-neutral-500 text-[11px] font-mono uppercase tracking-wider">
            <span>Total Datasets</span>
            <Database className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-3xl font-extrabold text-[#0A0A0A] mt-3">
            {stats?.counts.datasets ?? 0}
          </div>
          <div className="mt-2 text-[11px] font-mono text-neutral-500">
            CSVs &amp; Excel workbooks on disk
          </div>
        </div>

        {/* Statistical Analyses */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] flex flex-col justify-between hover:border-[#0A0A0A] transition-colors">
          <div className="flex items-center justify-between text-neutral-500 text-[11px] font-mono uppercase tracking-wider">
            <span>Statistical Tests</span>
            <BarChart3 className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-3xl font-extrabold text-[#0A0A0A] mt-3">
            {stats?.counts.analyses ?? 0}
          </div>
          <div className="mt-2 text-[11px] font-mono text-[#0A0A0A] font-semibold">
            {stats?.counts.figures ?? 0} Figures Generated
          </div>
        </div>

        {/* Local Storage Footprint */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] flex flex-col justify-between hover:border-[#0A0A0A] transition-colors">
          <div className="flex items-center justify-between text-neutral-500 text-[11px] font-mono uppercase tracking-wider">
            <span>Local Disk Usage</span>
            <HardDrive className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-3xl font-extrabold text-[#0A0A0A] mt-3">
            {stats ? formatBytes(stats.storage.totalSizeBytes) : '0 B'}
          </div>
          <div className="mt-2 text-[11px] font-mono text-neutral-500 truncate">
            SQLite + /data directory
          </div>
        </div>
      </div>

      {/* System Integrity & Hardware Status Panel */}
      <div className="bg-[#0A0A0A] text-white border border-neutral-800 rounded-2xl p-6 shadow-[0_20px_50px_-18px_rgba(0,0,0,0.28)]">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-4 mb-4 border-b border-neutral-800 gap-2">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-white" />
            <span className="font-semibold text-sm tracking-tight">
              Local Machine Health &amp; Isolation Status
            </span>
          </div>
          <span className="px-3 py-1 rounded-full bg-white text-[#0A0A0A] font-mono font-semibold text-[10px]">
            100% PRIVATE HOST
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs font-mono">
          <div className="p-4 rounded-xl bg-neutral-900 border border-neutral-800 space-y-1">
            <div className="text-neutral-400 text-[10px]">LOCAL DATABASE</div>
            <div className="text-white font-semibold flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-white" />
              SQLite 3 Embedded (Synced)
            </div>
            <div className="text-[10px] text-neutral-400">
              Size: {stats ? formatBytes(stats.storage.databaseSizeBytes) : '...'}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-neutral-900 border border-neutral-800 space-y-1">
            <div className="text-neutral-400 text-[10px]">AI SERVICE PROVIDER</div>
            <div className="text-white font-semibold flex items-center gap-2">
              <Cpu className="w-3.5 h-3.5 text-neutral-300" />
              {aiStatus?.ollama?.online
                ? `Local Ollama (${aiStatus.ollama.models?.[0] || aiStatus.ollama.defaultModel || 'active'})`
                : aiStatus?.active?.configured
                ? `${String(aiStatus.active.provider || aiStatus.primaryProvider).toUpperCase()} (${aiStatus.active.model})`
                : 'Offline Scientific Engine'}
            </div>
            <div className="text-[10px] text-neutral-400">
              {aiStatus?.ollama?.online
                ? 'Local Ollama streaming active'
                : aiStatus?.active?.configured
                ? `Cloud inference active (${aiStatus.active.maskedKey || 'configured'})`
                : 'Zero unverified calls'}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-neutral-900 border border-neutral-800 space-y-1">
            <div className="text-neutral-400 text-[10px]">AUTOML ENGINE</div>
            <Link
              href="/automl"
              className="text-white font-semibold flex items-center gap-2 hover:underline"
            >
              <BrainCircuit className="w-3.5 h-3.5 text-white" />
              <span>AutoML &amp; Model Recommendations →</span>
            </Link>
            <div className="text-[10px] text-neutral-400">
              {stats?.counts.mlModels ?? 0} trained models saved
            </div>
          </div>
        </div>
      </div>

      {/* Quick Start with Sample Studies */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)]">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-4 mb-5 border-b border-neutral-200 gap-2">
          <div>
            <h3 className="font-bold text-base text-[#0A0A0A] tracking-tight flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-[#0A0A0A]" />
              <span>Instant Scientific Starter Templates</span>
            </h3>
            <p className="text-xs text-neutral-500 mt-0.5">
              Load full datasets with pre-calculated statistical tests, machine learning models and publication figures with one click.
            </p>
          </div>
          {seeding && (
            <span className="text-[11px] font-mono font-semibold text-white bg-[#0A0A0A] px-3 py-1 rounded-full animate-pulse">
              INITIALIZING TEMPLATE...
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Template 1 */}
          <div className="p-5 rounded-xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] transition-colors flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[10px] font-mono text-neutral-500 mb-2">
                <span>BIOMEDICAL</span>
                <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-medium">THE LANCET</span>
              </div>
              <h4 className="font-bold text-sm text-[#0A0A0A] leading-snug">
                Clinical Drug Trial &amp; Biomarker Response
              </h4>
              <p className="text-xs text-neutral-600 mt-2 leading-relaxed">
                N = 30 cohort. Double-blind kinase inhibitor study evaluating CRP suppression, adverse events, and responder classification.
              </p>
            </div>
            <button
              onClick={() => handleSeedSampleProject('clinical_trial')}
              disabled={seeding}
              className="mt-4 w-full py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors disabled:opacity-50"
            >
              + Load Clinical Study
            </button>
          </div>

          {/* Template 2 */}
          <div className="p-5 rounded-xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] transition-colors flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[10px] font-mono text-neutral-500 mb-2">
                <span>GENOMICS</span>
                <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-medium">NATURE</span>
              </div>
              <h4 className="font-bold text-sm text-[#0A0A0A] leading-snug">
                Cancer Oncogene Expression Profile
              </h4>
              <p className="text-xs text-neutral-600 mt-2 leading-relaxed">
                N = 20 RNA-Seq profiles across histologic grades: TP53, EGFR, MYC, and Ki-67 proliferation index.
              </p>
            </div>
            <button
              onClick={() => handleSeedSampleProject('gene_expression')}
              disabled={seeding}
              className="mt-4 w-full py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors disabled:opacity-50"
            >
              + Load Genomic Study
            </button>
          </div>

          {/* Template 3 */}
          <div className="p-5 rounded-xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] transition-colors flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[10px] font-mono text-neutral-500 mb-2">
                <span>MATERIALS SCIENCE</span>
                <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-medium">SCIENCE</span>
              </div>
              <h4 className="font-bold text-sm text-[#0A0A0A] leading-snug">
                Perovskite Solar Cell Photovoltaics
              </h4>
              <p className="text-xs text-neutral-600 mt-2 leading-relaxed">
                N = 12 thin films. Power conversion efficiency, Voc, Jsc, and stability degradation analysis.
              </p>
            </div>
            <button
              onClick={() => handleSeedSampleProject('perovskite_solar')}
              disabled={seeding}
              className="mt-4 w-full py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors disabled:opacity-50"
            >
              + Load Solar Study
            </button>
          </div>
        </div>
      </div>

      {/* Recent Projects List */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)]">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-4 mb-4 border-b border-neutral-200">
          <h3 className="font-bold text-base text-[#0A0A0A] tracking-tight flex items-center gap-2">
            <FolderKanban className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span>Active Research Projects</span>
          </h3>
          <Link
            href="/projects"
            className="text-xs font-semibold text-neutral-600 hover:text-[#0A0A0A] flex items-center gap-1 transition-colors shrink-0"
          >
            <span>VIEW ALL ({stats?.projects.length || 0})</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {stats?.projects && stats.projects.length > 0 ? (
          <div className="divide-y divide-neutral-200">
            {stats.projects.slice(0, 5).map((project) => (
              <div
                key={project.id}
                className="py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 hover:bg-neutral-50 rounded-xl px-2 sm:px-3 transition-colors"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <Link
                      href={`/projects/${project.id}`}
                      className="font-bold text-sm text-[#0A0A0A] hover:underline break-words"
                    >
                      {project.title}
                    </Link>
                    <span className="px-2 py-0.5 rounded-full bg-neutral-100 text-[#0A0A0A] text-[10px] font-mono border border-neutral-200 uppercase shrink-0">
                      {project.targetJournal}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] font-mono text-neutral-500 mt-1">
                    <span>{project.fieldOfStudy}</span>
                    <span>•</span>
                    <span>{project._count?.datasets || 0} Datasets</span>
                    <span>•</span>
                    <span>{project._count?.analyses || 0} Analyses</span>
                    <span>•</span>
                    <span>{project._count?.figures || 0} Figures</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <Link
                    href={`/projects/${project.id}`}
                    className="w-full sm:w-auto min-h-[40px] inline-flex items-center justify-center px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors whitespace-nowrap"
                  >
                    Open Workspace →
                  </Link>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="py-12 text-center space-y-3">
            <div className="w-12 h-12 mx-auto rounded-2xl bg-[#FAFAFA] border border-neutral-200 flex items-center justify-center">
              <FolderKanban className="w-6 h-6 text-neutral-400" />
            </div>
            <p className="text-xs font-mono text-neutral-500">
              No research projects created yet.
            </p>
            <div className="flex justify-center gap-3">
              <Link
                href="/projects/new"
                className="px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold"
              >
                Create First Project
              </Link>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

