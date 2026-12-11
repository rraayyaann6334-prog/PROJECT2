'use client';

import React, { useState } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';
import { ArrowLeft, Plus, Check, FlaskConical, Layers, AlertTriangle } from 'lucide-react';
import { JOURNAL_PRESETS } from '@/lib/journal-presets';
import AuthorManagerSection from '@/components/projects/AuthorManagerSection';
import {
  AuthorInput,
  createEmptyAuthor,
  validateAuthors,
} from '@/lib/author-utils';

export default function CreateProjectPage() {
  const router = useRouter();
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [fieldOfStudy, setFieldOfStudy] = useState('Biomedical Sciences');
  const [targetJournal, setTargetJournal] = useState('nature');
  const [seedSample, setSeedSample] = useState<'none' | 'clinical_trial' | 'gene_expression' | 'perovskite_solar'>('clinical_trial');
  const [authors, setAuthors] = useState<AuthorInput[]>([createEmptyAuthor()]);
  const [showAuthorEmail, setShowAuthorEmail] = useState(true);
  const [showValidationErrors, setShowValidationErrors] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const fields = [
    'Biomedical Sciences',
    'Molecular Oncology',
    'Neuroscience',
    'Materials Science',
    'Physics & Optics',
    'Chemical Engineering',
    'Machine Learning & AI',
    'Ecology & Climate',
    'Psychology & Social Sciences',
    'General Scientific Research',
  ];

  const authorValidation = validateAuthors(authors, { requireAtLeastOne: true });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);

    if (!title.trim()) {
      setFormError('Please enter a project title.');
      return;
    }

    const currentValidation = validateAuthors(authors, { requireAtLeastOne: true });
    if (!currentValidation.valid) {
      setShowValidationErrors(true);
      const firstFieldErr = Object.values(currentValidation.fieldErrors)
        .flatMap((fe) => Object.values(fe))
        .find(Boolean);
      setFormError(
        firstFieldErr ||
          currentValidation.globalErrors[0] ||
          'Please complete required researcher and author details.'
      );
      return;
    }

    setSubmitting(true);
    try {
      const selectedPreset = JOURNAL_PRESETS[targetJournal] || JOURNAL_PRESETS.nature;

      const res = await fetch('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title,
          description,
          fieldOfStudy,
          targetJournal: selectedPreset.name,
          tags: [fieldOfStudy.toLowerCase(), selectedPreset.id],
          authors,
          showAuthorEmail,
        }),
      });

      const project = await res.json();
      if (!res.ok) throw new Error(project.error || 'Failed to create project');

      // Seed initial sample if selected
      if (seedSample !== 'none') {
        await fetch(`/api/projects/${project.id}/sample-data`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sampleId: seedSample }),
        });
      }

      router.push(`/projects/${project.id}`);
    } catch (err: any) {
      setFormError(err.message || 'Creation error');
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-10 space-y-6 min-w-0">
      <Link
        href="/projects"
        className="inline-flex items-center gap-1.5 text-xs font-mono text-neutral-500 hover:text-[#0A0A0A] transition-colors"
      >
        <ArrowLeft className="w-3.5 h-3.5" />
        <span>BACK TO PROJECTS</span>
      </Link>

      <div className="border-b border-neutral-200 pb-5">
        <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
          NEW INVESTIGATION
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold text-[#0A0A0A] tracking-tight">
          Initialize Research Project
        </h1>
        <p className="text-xs text-neutral-500 font-mono mt-1.5">
          Sets up local SQLite records, file directories on your drive, and journal compliance rules.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Project Title */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <label className="block text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
            PROJECT TITLE *
          </label>
          <input
            type="text"
            required
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="e.g. Kinase Inhibitor Efficacy on Inflammatory Biomarkers..."
            className="w-full px-3.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-sm font-medium focus:outline-none focus:border-[#0A0A0A]"
          />

          <label className="block text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pt-2">
            RESEARCH FIELD OF STUDY
          </label>
          <select
            value={fieldOfStudy}
            onChange={(e) => setFieldOfStudy(e.target.value)}
            className="w-full px-3.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
          >
            {fields.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>

          <label className="block text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pt-2">
            ABSTRACT / PROBLEM STATEMENT
          </label>
          <textarea
            rows={3}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Outline research hypotheses, experimental cohort parameters, and target significance criteria..."
            className="w-full px-3.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
          />
        </div>

        {/* Researcher & Author Information */}
        <AuthorManagerSection
          authors={authors}
          onChange={(next) => {
            setAuthors(next);
            if (formError) setFormError(null);
          }}
          showAuthorEmail={showAuthorEmail}
          onToggleShowEmail={setShowAuthorEmail}
          validation={authorValidation}
          showValidationErrors={showValidationErrors}
          allowEmpty={false}
        />

        {/* Target Journal Preset Selection */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-3">
          <label className="block text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
            TARGET PUBLICATION PRESET
          </label>
          <p className="text-xs text-neutral-500">
            Automatically applies exact column widths (89mm/183mm), typography standards, and line weight rules to all generated figures and reports.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3 pt-2">
            {Object.values(JOURNAL_PRESETS).map((preset) => {
              const isSelected = targetJournal === preset.id;
              return (
                <div
                  key={preset.id}
                  onClick={() => setTargetJournal(preset.id)}
                  className={`p-3.5 rounded-xl border cursor-pointer transition-all ${
                    isSelected
                      ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] shadow-sm'
                      : 'bg-[#FAFAFA] text-neutral-800 border-neutral-200 hover:border-[#0A0A0A]'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-bold text-xs">{preset.name}</span>
                    {isSelected && <Check className="w-3.5 h-3.5 text-white" />}
                  </div>
                  <div className="text-[10px] font-mono text-neutral-400">
                    {preset.singleColWidthMm} mm (Single) / {preset.doubleColWidthMm} mm
                  </div>
                  <div className="text-[10px] text-neutral-400 mt-1 truncate">
                    {preset.publisher}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Instant Starter Dataset Pre-loading */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-3">
          <label className="block text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-[#0A0A0A]" />
            <span>INITIALIZE WITH SCIENTIFIC DATASET</span>
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label
              className={`p-3.5 rounded-xl border flex items-start gap-2.5 cursor-pointer transition-all ${
                seedSample === 'clinical_trial'
                  ? 'bg-[#FAFAFA] border-[#0A0A0A] shadow-xs'
                  : 'bg-white border-neutral-200 hover:border-neutral-400'
              }`}
            >
              <input
                type="radio"
                name="seed"
                checked={seedSample === 'clinical_trial'}
                onChange={() => setSeedSample('clinical_trial')}
                className="mt-0.5 accent-[#0A0A0A]"
              />
              <div>
                <div className="text-xs font-bold text-[#0A0A0A]">
                  Clinical Drug Efficacy (N = 80)
                </div>
                <div className="text-[11px] text-neutral-500 mt-0.5">
                  Pre-loads t-test, Box/Jitter figure, and Logistic Regression responder model.
                </div>
              </div>
            </label>

            <label
              className={`p-3.5 rounded-xl border flex items-start gap-2.5 cursor-pointer transition-all ${
                seedSample === 'gene_expression'
                  ? 'bg-[#FAFAFA] border-[#0A0A0A] shadow-xs'
                  : 'bg-white border-neutral-200 hover:border-neutral-400'
              }`}
            >
              <input
                type="radio"
                name="seed"
                checked={seedSample === 'gene_expression'}
                onChange={() => setSeedSample('gene_expression')}
                className="mt-0.5 accent-[#0A0A0A]"
              />
              <div>
                <div className="text-xs font-bold text-[#0A0A0A]">
                  Cancer Gene Expression (N = 60)
                </div>
                <div className="text-[11px] text-neutral-500 mt-0.5">
                  RNA-seq TP53, EGFR, MYC oncogenes across tumor stages.
                </div>
              </div>
            </label>

            <label
              className={`p-3.5 rounded-xl border flex items-start gap-2.5 cursor-pointer transition-all ${
                seedSample === 'perovskite_solar'
                  ? 'bg-[#FAFAFA] border-[#0A0A0A] shadow-xs'
                  : 'bg-white border-neutral-200 hover:border-neutral-400'
              }`}
            >
              <input
                type="radio"
                name="seed"
                checked={seedSample === 'perovskite_solar'}
                onChange={() => setSeedSample('perovskite_solar')}
                className="mt-0.5 accent-[#0A0A0A]"
              />
              <div>
                <div className="text-xs font-bold text-[#0A0A0A]">
                  Perovskite Solar Cells (N = 75)
                </div>
                <div className="text-[11px] text-neutral-500 mt-0.5">
                  Thin-film optoelectronics, bandgap vs efficiency analysis.
                </div>
              </div>
            </label>

            <label
              className={`p-3.5 rounded-xl border flex items-start gap-2.5 cursor-pointer transition-all ${
                seedSample === 'none'
                  ? 'bg-[#FAFAFA] border-[#0A0A0A] shadow-xs'
                  : 'bg-white border-neutral-200 hover:border-neutral-400'
              }`}
            >
              <input
                type="radio"
                name="seed"
                checked={seedSample === 'none'}
                onChange={() => setSeedSample('none')}
                className="mt-0.5 accent-[#0A0A0A]"
              />
              <div>
                <div className="text-xs font-bold text-[#0A0A0A]">
                  Empty Project (Upload Own CSV/Excel)
                </div>
                <div className="text-[11px] text-neutral-500 mt-0.5">
                  Start with a clean slate to upload your own laboratory data.
                </div>
              </div>
            </label>
          </div>
        </div>

        {formError && (
          <div className="p-3.5 bg-neutral-100 border border-[#0A0A0A] rounded-xl text-xs font-mono font-semibold text-[#0A0A0A] flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span>{formError}</span>
          </div>
        )}

        {/* Submit Button */}
        <div className="flex flex-col-reverse sm:flex-row items-stretch sm:items-center justify-end gap-3 pt-2">
          <Link
            href="/projects"
            className="w-full sm:w-auto min-h-[44px] inline-flex items-center justify-center px-5 py-2.5 rounded-full bg-white text-[#0A0A0A] text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-colors"
          >
            Cancel
          </Link>
          <button
            type="submit"
            disabled={submitting}
            className="w-full sm:w-auto min-h-[44px] inline-flex items-center justify-center px-7 py-3 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-xs disabled:opacity-50"
          >
            {submitting ? 'Initializing Project...' : 'Initialize Project →'}
          </button>
        </div>
      </form>
    </div>
  );
}

