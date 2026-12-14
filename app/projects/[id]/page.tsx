'use client';

import React, { useEffect, useState } from 'react';
import { useParams } from 'next/navigation';
import Link from 'next/link';
import {
  Database,
  BarChart3,
  Image as ImageIcon,
  BrainCircuit,
  Bot,
  FileText,
  Plus,
  ArrowRight,
  ShieldCheck,
  CheckCircle2,
  Calendar,
  Layers,
  Sparkles,
  Download,
  Users,
  Edit3,
  AlertTriangle,
} from 'lucide-react';
import AuthorManagerSection from '@/components/projects/AuthorManagerSection';
import { useProjectContext } from '@/lib/project-context';
import { JOURNAL_PRESETS } from '@/lib/journal-presets';
import {
  AuthorInput,
  formatAuthorAffiliations,
  normalizeAuthorList,
  validateAuthors,
} from '@/lib/author-utils';

export default function ProjectOverviewPage() {
  const params = useParams();
  const id = params?.id as string;
  const projectCtx = useProjectContext();
  const [localProject, setLocalProject] = useState<any>(null);
  const project = projectCtx?.project ?? localProject;
  const setProject = projectCtx?.setProject ?? setLocalProject;
  const [loading, setLoading] = useState(!projectCtx?.project);
  const [editingProject, setEditingProject] = useState(false);
  const [projTitleDraft, setProjTitleDraft] = useState('');
  const [projFieldDraft, setProjFieldDraft] = useState('');
  const [projJournalDraft, setProjJournalDraft] = useState('');
  const [projDescDraft, setProjDescDraft] = useState('');
  const [savingProject, setSavingProject] = useState(false);
  const [projectSaveError, setProjectSaveError] = useState<string | null>(null);
  const [editingAuthors, setEditingAuthors] = useState(false);
  const [authorDraft, setAuthorDraft] = useState<AuthorInput[]>([]);
  const [showEmailDraft, setShowEmailDraft] = useState(true);
  const [showAuthorValidation, setShowAuthorValidation] = useState(false);
  const [savingAuthors, setSavingAuthors] = useState(false);
  const [authorSaveStatus, setAuthorSaveStatus] = useState<string | null>(null);
  const [authorSaveError, setAuthorSaveError] = useState<string | null>(null);

  const loadData = async () => {
    try {
      setLoading(true);
      const data = projectCtx?.refreshProject
        ? await projectCtx.refreshProject()
        : await fetch(`/api/projects/${id}`).then((r) => r.json());
      if (data && !data.error) {
        setProject(data);
        setAuthorDraft(normalizeAuthorList(data.authors || []));
        setShowEmailDraft(data.showAuthorEmail !== false);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (projectCtx?.project) {
      setAuthorDraft(normalizeAuthorList(projectCtx.project.authors || []));
      setShowEmailDraft(projectCtx.project.showAuthorEmail !== false);
      setLoading(false);
      return;
    }
    if (id) loadData();
  }, [id, projectCtx?.project]);

  const openEditProjectModal = () => {
    if (!project) return;
    setProjTitleDraft(project.title || '');
    setProjFieldDraft(project.fieldOfStudy || '');
    setProjJournalDraft(project.targetJournal || 'Nature Portfolio');
    setProjDescDraft(project.description || '');
    setProjectSaveError(null);
    setEditingProject(true);
  };

  const handleSaveProjectDetails = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projTitleDraft.trim()) {
      setProjectSaveError('Project title is required.');
      return;
    }
    setSavingProject(true);
    setProjectSaveError(null);
    try {
      const res = await fetch(`/api/projects/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: projTitleDraft.trim(),
          fieldOfStudy: projFieldDraft.trim() || 'Quantitative Science',
          targetJournal: projJournalDraft.trim() || 'Nature Portfolio',
          description: projDescDraft.trim(),
        }),
      });
      const updated = await res.json();
      if (!res.ok) throw new Error(updated.error || 'Failed to update project details');
      setProject((prev: any) => ({
        ...prev,
        title: updated.title,
        fieldOfStudy: updated.fieldOfStudy,
        targetJournal: updated.targetJournal,
        description: updated.description,
      }));
      setEditingProject(false);
    } catch (err: any) {
      setProjectSaveError(err.message || 'Update failed');
    } finally {
      setSavingProject(false);
    }
  };

  const savedAuthors = normalizeAuthorList(project?.authors || []);
  const formattedSavedAuthors = formatAuthorAffiliations(savedAuthors, {
    showEmail: project?.showAuthorEmail !== false,
  });
  const draftValidation = validateAuthors(authorDraft, { requireAtLeastOne: false });

  const handleSaveAuthors = async () => {
    setAuthorSaveStatus(null);
    setAuthorSaveError(null);
    const val = validateAuthors(authorDraft, { requireAtLeastOne: false });
    if (authorDraft.length > 0 && !val.valid) {
      setShowAuthorValidation(true);
      const firstFieldErr = Object.values(val.fieldErrors)
        .flatMap((fe) => Object.values(fe))
        .find(Boolean);
      setAuthorSaveError(firstFieldErr || val.globalErrors[0] || 'Fix author validation errors.');
      return;
    }

    setSavingAuthors(true);
    try {
      const res = await fetch(`/api/projects/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          authors: authorDraft,
          showAuthorEmail: showEmailDraft,
        }),
      });
      const updated = await res.json();
      if (!res.ok) throw new Error(updated.error || 'Failed to save author details');
      setProject((prev: any) => ({
        ...prev,
        authors: updated.authors || [],
        showAuthorEmail: updated.showAuthorEmail,
      }));
      setAuthorDraft(normalizeAuthorList(updated.authors || []));
      setShowAuthorValidation(false);
      setAuthorSaveStatus('Researcher & author information persisted to SQLite database.');
      setEditingAuthors(false);
    } catch (err: any) {
      setAuthorSaveError(err.message || 'Save failed');
    } finally {
      setSavingAuthors(false);
    }
  };

  if (loading) {
    return (
      <div className="py-12 text-center font-mono text-xs text-neutral-500">
        Loading project metrics...
      </div>
    );
  }

  if (!project) return null;

  return (
    <div className="max-w-6xl mx-auto space-y-6 sm:space-y-8 min-w-0">
      {/* Workspace Header */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)]">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-neutral-200">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2 mb-2 min-w-0">
              <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-[10px] uppercase tracking-wider shrink-0">
                {project.targetJournal} Compliant
              </span>
              <span className="text-neutral-300 hidden sm:inline">•</span>
              <span className="text-xs font-mono text-neutral-500 truncate">
                {project.fieldOfStudy}
              </span>
            </div>
            <h1 className="text-xl sm:text-3xl font-extrabold text-[#0A0A0A] tracking-tight break-words">
              {project.title}
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={openEditProjectModal}
              className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs border border-neutral-300 hover:border-[#0A0A0A] transition-colors whitespace-nowrap"
            >
              <Edit3 className="w-3.5 h-3.5" />
              <span>Edit Project</span>
            </button>
            <Link
              href={`/projects/${id}/datasets`}
              className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs border border-neutral-300 hover:border-[#0A0A0A] transition-colors whitespace-nowrap"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>Add Dataset</span>
            </Link>
            <Link
              href={`/projects/${id}/report?autoDownload=true`}
              className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] hover:-translate-y-0.5 transition-all whitespace-nowrap"
              title="Download all figures, tables, statistical tests, and report in a single PDF"
            >
              <Download className="w-3.5 h-3.5 text-white" />
              <span>Download PDF</span>
            </Link>
            <Link
              href={`/projects/${id}/report`}
              className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-xs whitespace-nowrap"
            >
              <FileText className="w-3.5 h-3.5 text-white" />
              <span>Report Studio</span>
            </Link>
          </div>
        </div>

        {project.description && (
          <p className="text-xs text-neutral-600 leading-relaxed pt-4 max-w-3xl">
            {project.description}
          </p>
        )}
      </div>

      {editingProject && (
        <div className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4">
          <div className="w-full max-w-lg bg-white border border-neutral-200 rounded-2xl p-6 shadow-2xl space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-neutral-200">
              <h2 className="text-base font-extrabold text-[#0A0A0A]">Edit Research Project Details</h2>
              <button
                type="button"
                onClick={() => setEditingProject(false)}
                className="text-xs font-mono text-neutral-500 hover:text-[#0A0A0A]"
              >
                Close
              </button>
            </div>
            <form onSubmit={handleSaveProjectDetails} className="space-y-3.5">
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  PROJECT TITLE *
                </label>
                <input
                  type="text"
                  required
                  value={projTitleDraft}
                  onChange={(e) => setProjTitleDraft(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                    FIELD OF STUDY
                  </label>
                  <input
                    type="text"
                    value={projFieldDraft}
                    onChange={(e) => setProjFieldDraft(e.target.value)}
                    className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                    TARGET JOURNAL FORMAT
                  </label>
                  <select
                    value={projJournalDraft}
                    onChange={(e) => setProjJournalDraft(e.target.value)}
                    className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  >
                    {Object.values(JOURNAL_PRESETS).map((preset) => (
                      <option key={preset.id} value={preset.name}>
                        {preset.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  DESCRIPTION / OBJECTIVES
                </label>
                <textarea
                  rows={3}
                  value={projDescDraft}
                  onChange={(e) => setProjDescDraft(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
              {projectSaveError && (
                <div className="p-2.5 rounded-lg bg-neutral-100 border border-[#0A0A0A] text-xs font-mono text-[#0A0A0A]">
                  {projectSaveError}
                </div>
              )}
              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setEditingProject(false)}
                  className="px-4 py-2 rounded-full bg-white text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A]"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={savingProject}
                  className="px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 disabled:opacity-50"
                >
                  {savingProject ? 'Saving...' : 'Save Changes'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Researcher & Author Information Section */}
      {editingAuthors ? (
        <div className="space-y-3">
          <AuthorManagerSection
            authors={authorDraft}
            onChange={(next) => {
              setAuthorDraft(next);
              setAuthorSaveError(null);
            }}
            showAuthorEmail={showEmailDraft}
            onToggleShowEmail={setShowEmailDraft}
            validation={draftValidation}
            showValidationErrors={showAuthorValidation}
            onSave={handleSaveAuthors}
            saving={savingAuthors}
            saveStatus={authorSaveStatus}
            saveError={authorSaveError}
            allowEmpty={true}
          />
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => {
                setAuthorDraft(savedAuthors);
                setShowEmailDraft(project.showAuthorEmail !== false);
                setEditingAuthors(false);
                setAuthorSaveError(null);
                setShowAuthorValidation(false);
              }}
              className="px-4 py-2 rounded-full bg-white text-xs font-mono font-semibold border border-neutral-300 hover:border-[#0A0A0A]"
            >
              Cancel Editing
            </button>
          </div>
        </div>
      ) : (
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-3">
            <h2 className="font-mono font-semibold text-xs uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
              <Users className="w-4 h-4 text-[#0A0A0A]" />
              <span>RESEARCHER &amp; AUTHOR INFORMATION</span>
            </h2>
            <button
              type="button"
              onClick={() => {
                setAuthorDraft(
                  savedAuthors.length > 0
                    ? savedAuthors
                    : [
                        {
                          fullName: '',
                          department: '',
                          institution: '',
                          academicDegree: '',
                          designation: '',
                          email: '',
                          affiliation: '',
                          country: '',
                          isCorresponding: false,
                        },
                      ]
                );
                setAuthorSaveStatus(null);
                setAuthorSaveError(null);
                setEditingAuthors(true);
              }}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors"
            >
              <Edit3 className="w-3.5 h-3.5" />
              <span>{savedAuthors.length > 0 ? 'Edit / Add Authors' : 'Add Researcher Information'}</span>
            </button>
          </div>

          {authorSaveStatus && (
            <div className="p-2.5 rounded-xl bg-neutral-50 border border-neutral-300 border-l-4 border-l-[#0A0A0A] text-xs font-mono font-semibold text-[#0A0A0A]">
              {authorSaveStatus}
            </div>
          )}

          {!formattedSavedAuthors.hasAuthors ? (
            <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 flex items-center gap-2 text-xs font-mono text-neutral-700">
              <AlertTriangle className="w-4 h-4 text-neutral-600 shrink-0" />
              <span>
                No researcher or author information saved for this project yet. Add researcher name and department for manuscript exports.
              </span>
            </div>
          ) : (
            <div className="space-y-3 text-xs">
              {formattedSavedAuthors.authorBlocks.map((block) => (
                <div key={block.index} className="space-y-0.5 leading-snug">
                  {block.lines.map((line) =>
                    line.key === 'fullName' ? (
                      <div key={line.key} className="font-bold text-sm text-[#0A0A0A]">
                        {block.fullName}
                        {block.isCorresponding && (
                          <span className="font-normal text-neutral-600 text-xs ml-1.5">
                            * (Corresponding Author)
                          </span>
                        )}
                      </div>
                    ) : line.key === 'email' ? (
                      <div key={line.key} className="text-[11px] font-mono text-neutral-600">
                        {line.value}
                      </div>
                    ) : (
                      <div key={line.key} className="text-xs text-neutral-600">
                        {line.value}
                      </div>
                    )
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* KPI 4-Card Overview */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5 sm:gap-4">
        <Link
          href={`/projects/${id}/datasets`}
          className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] hover:border-[#0A0A0A] hover:-translate-y-0.5 transition-all"
        >
          <div className="flex items-center justify-between text-[11px] font-mono font-medium text-neutral-500">
            <span>DATASETS</span>
            <Database className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {project.datasets?.length || 0}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1 flex items-center gap-1">
            <span>View &amp; Clean Tables</span>
            <ArrowRight className="w-3 h-3 text-[#0A0A0A]" />
          </div>
        </Link>

        <Link
          href={`/projects/${id}/analysis`}
          className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] hover:border-[#0A0A0A] hover:-translate-y-0.5 transition-all"
        >
          <div className="flex items-center justify-between text-[11px] font-mono font-medium text-neutral-500">
            <span>STATISTICAL TESTS</span>
            <BarChart3 className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {project.analyses?.length || 0}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1 flex items-center gap-1">
            <span>t-tests, ANOVA, OLS</span>
            <ArrowRight className="w-3 h-3 text-[#0A0A0A]" />
          </div>
        </Link>

        <Link
          href={`/projects/${id}/figures`}
          className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] hover:border-[#0A0A0A] hover:-translate-y-0.5 transition-all"
        >
          <div className="flex items-center justify-between text-[11px] font-mono font-medium text-neutral-500">
            <span>FIGURE STUDIO</span>
            <ImageIcon className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {project.figures?.length || 0}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1 flex items-center gap-1">
            <span>Vector SVG &amp; 300 DPI</span>
            <ArrowRight className="w-3 h-3 text-[#0A0A0A]" />
          </div>
        </Link>

        <Link
          href={`/projects/${id}/ml`}
          className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] hover:border-[#0A0A0A] hover:-translate-y-0.5 transition-all"
        >
          <div className="flex items-center justify-between text-[11px] font-mono font-medium text-neutral-500">
            <span>AUTOML STUDIO</span>
            <BrainCircuit className="w-4 h-4 text-[#0A0A0A]" />
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {project.mlModels?.length || 0}
          </div>
          <div className="text-[11px] font-mono text-neutral-500 mt-1 flex items-center gap-1">
            <span>Recommendations, SHAP, Optuna</span>
            <ArrowRight className="w-3 h-3 text-[#0A0A0A]" />
          </div>
        </Link>
      </div>

      {/* Datasets & Statistical Findings Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 min-w-0">
        {/* Datasets in Project */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 mb-4 border-b border-neutral-200">
            <h3 className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
              <Database className="w-4 h-4 text-[#0A0A0A] shrink-0" />
              <span>Project Datasets</span>
            </h3>
            <Link
              href={`/projects/${id}/datasets`}
              className="text-[11px] font-semibold text-neutral-600 hover:text-[#0A0A0A] shrink-0"
            >
              Explore All →
            </Link>
          </div>

          {project.datasets && project.datasets.length > 0 ? (
            <div className="space-y-3">
              {project.datasets.map((d: any) => (
                <div
                  key={d.id}
                  className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 flex flex-wrap items-center justify-between gap-3"
                >
                  <div className="min-w-0 flex-1">
                    <Link
                      href={`/projects/${id}/datasets/${d.id}`}
                      className="font-bold text-xs text-[#0A0A0A] hover:underline block truncate"
                    >
                      {d.name}
                    </Link>
                    <div className="text-[10px] font-mono text-neutral-500 mt-0.5 flex flex-wrap items-center gap-1.5">
                      <span>{d.rowCount} rows • {d.columnCount} columns • {d.fileType.toUpperCase()}</span>
                      {d.isCleaned && (
                        <span className="px-1.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold">CLEANED</span>
                      )}
                    </div>
                  </div>
                  <Link
                    href={`/projects/${id}/datasets/${d.id}`}
                    className="min-h-[38px] inline-flex items-center px-3.5 py-1.5 rounded-full bg-white text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-colors shrink-0 whitespace-nowrap"
                  >
                    Inspect
                  </Link>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-8 text-center text-xs font-mono text-neutral-500">
              No datasets uploaded yet. Upload a CSV or Excel file to begin.
            </div>
          )}
        </div>

        {/* Recent Statistical Tests */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 mb-4 border-b border-neutral-200">
            <h3 className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-[#0A0A0A] shrink-0" />
              <span>Statistical Findings</span>
            </h3>
            <Link
              href={`/projects/${id}/analysis`}
              className="text-[11px] font-semibold text-neutral-600 hover:text-[#0A0A0A] shrink-0"
            >
              Run Analysis →
            </Link>
          </div>

          {project.analyses && project.analyses.length > 0 ? (
            <div className="space-y-3">
              {project.analyses.map((a: any) => {
                let results = {};
                try {
                  results = JSON.parse(a.results);
                } catch {}
                return (
                  <div key={a.id} className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-bold text-xs text-[#0A0A0A] min-w-0 break-words">{a.title}</span>
                      <span className="text-[9px] font-mono uppercase bg-[#0A0A0A] text-white px-2 py-0.5 rounded-full shrink-0">
                        {a.analysisType}
                      </span>
                    </div>
                    {a.interpretation && (
                      <p className="text-[11px] font-serif italic text-neutral-700 bg-white p-2.5 rounded-lg border border-neutral-200">
                        {a.interpretation}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="py-8 text-center text-xs font-mono text-neutral-500">
              No statistical tests executed yet. Run Welch&apos;s t-test or ANOVA.
            </div>
          )}
        </div>
      </div>

      {/* Figure Studio Preview */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)]">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 mb-5 border-b border-neutral-200">
          <div className="min-w-0">
            <h3 className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
              <ImageIcon className="w-4 h-4 text-[#0A0A0A] shrink-0" />
              <span>Publication Figure Gallery</span>
            </h3>
            <p className="text-[11px] text-neutral-500 mt-0.5">
              Vector SVG and 300 DPI figures ready for direct submission to {project.targetJournal}.
            </p>
          </div>
          <Link
            href={`/projects/${id}/figures`}
            className="min-h-[40px] inline-flex items-center justify-center px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-colors shrink-0 whitespace-nowrap self-start sm:self-auto"
          >
            + Figure Studio
          </Link>
        </div>

        {project.figures && project.figures.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
            {project.figures.map((fig: any) => (
              <div key={fig.id} className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2.5 hover:border-[#0A0A0A] transition-colors">
                <div className="flex items-center justify-between text-[10px] font-mono text-neutral-500">
                  <span className="uppercase">{fig.chartType.replace('_', ' ')}</span>
                  <span className="font-semibold text-[#0A0A0A]">{fig.journalPreset.toUpperCase()}</span>
                </div>
                <h4 className="font-bold text-xs text-[#0A0A0A] truncate">{fig.title}</h4>
                <div className="pt-1">
                  <Link
                    href={`/projects/${id}/figures`}
                    className="block text-center w-full py-1.5 rounded-full bg-white text-xs font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
                  >
                    Open in Studio →
                  </Link>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="py-8 text-center text-xs font-mono text-neutral-500">
            No figures generated yet. Launch Figure Studio to compose scatter, box, or violin plots.
          </div>
        )}
      </div>
    </div>
  );
}

