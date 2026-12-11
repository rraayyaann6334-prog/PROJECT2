'use client';

import React from 'react';
import {
  UserPlus,
  Trash2,
  ArrowUp,
  ArrowDown,
  Mail,
  AlertTriangle,
  CheckCircle2,
  Save,
  Users,
  Award,
} from 'lucide-react';
import {
  AuthorInput,
  AuthorValidationResult,
  createEmptyAuthor,
  formatAuthorAffiliations,
} from '@/lib/author-utils';

interface AuthorManagerSectionProps {
  authors: AuthorInput[];
  onChange: (next: AuthorInput[]) => void;
  showAuthorEmail: boolean;
  onToggleShowEmail: (next: boolean) => void;
  validation?: AuthorValidationResult;
  showValidationErrors?: boolean;
  onSave?: () => void | Promise<unknown>;
  saving?: boolean;
  saveStatus?: string | null;
  saveError?: string | null;
  hasUnsavedChanges?: boolean;
  title?: string;
  subtitle?: string;
  allowEmpty?: boolean;
}

export default function AuthorManagerSection({
  authors,
  onChange,
  showAuthorEmail,
  onToggleShowEmail,
  validation,
  showValidationErrors = false,
  onSave,
  saving = false,
  saveStatus = null,
  saveError = null,
  hasUnsavedChanges = false,
  title = 'RESEARCHER & AUTHOR INFORMATION',
  subtitle = 'Saved per research project in SQLite and automatically integrated into report previews, PDF, DOCX, and HTML manuscripts.',
  allowEmpty = true,
}: AuthorManagerSectionProps) {
  const formattedPreview = formatAuthorAffiliations(authors, { showEmail: showAuthorEmail });

  const handleAddAuthor = () => {
    onChange([...authors, createEmptyAuthor()]);
  };

  const handleUpdateField = (
    idx: number,
    field: keyof AuthorInput,
    value: string | boolean
  ) => {
    const next = authors.map((a, i) => (i === idx ? { ...a, [field]: value } : a));
    onChange(next);
  };

  const handleSelectCorresponding = (idx: number) => {
    const currentlySelected = Boolean(authors[idx]?.isCorresponding);
    const next = authors.map((a, i) => ({
      ...a,
      isCorresponding: authors.length === 1 ? !currentlySelected : i === idx,
    }));
    onChange(next);
  };

  const handleMove = (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= authors.length) return;
    const copy = [...authors];
    const [moved] = copy.splice(idx, 1);
    copy.splice(target, 0, moved);
    onChange(copy.map((a, order) => ({ ...a, sortOrder: order })));
  };

  const handleRemove = (idx: number) => {
    if (!allowEmpty && authors.length <= 1) return;
    const next = authors
      .filter((_, i) => i !== idx)
      .map((a, order) => ({ ...a, sortOrder: order }));
    onChange(next);
  };

  return (
    <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-5">
      {/* Header Row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 pb-4">
        <div>
          <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider flex items-center gap-2">
            <Users className="w-4 h-4 text-[#0A0A0A]" />
            <span>{title}</span>
            {hasUnsavedChanges && (
              <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[9px] font-mono">
                UNSAVED CHANGES
              </span>
            )}
          </div>
          <p className="text-xs text-neutral-500 mt-1">{subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleAddAuthor}
            className="flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] hover:-translate-y-0.5 transition-all"
          >
            <UserPlus className="w-3.5 h-3.5" />
            <span>ADD AUTHOR</span>
          </button>

          {onSave && (
            <button
              type="button"
              onClick={onSave}
              disabled={saving}
              className="flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 disabled:opacity-50 transition-all shadow-xs"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? 'SAVING...' : 'SAVE AUTHORS'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Save Feedback */}
      {saveStatus && (
        <div className="p-3 bg-neutral-50 border border-neutral-300 border-l-4 border-l-[#0A0A0A] rounded-xl text-xs font-mono font-semibold text-[#0A0A0A] flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-[#0A0A0A]" />
          <span>{saveStatus}</span>
        </div>
      )}
      {saveError && (
        <div className="p-3 bg-neutral-100 border border-[#0A0A0A] rounded-xl text-xs font-mono font-semibold text-[#0A0A0A] flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-[#0A0A0A]" />
          <span>{saveError}</span>
        </div>
      )}

      {/* Global Validation Errors */}
      {showValidationErrors && validation && validation.globalErrors.length > 0 && (
        <div className="p-3.5 bg-neutral-100 border border-[#0A0A0A] rounded-xl text-xs font-mono text-[#0A0A0A] space-y-1">
          {validation.globalErrors.map((err, i) => (
            <div key={i} className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0" />
              <span>{err}</span>
            </div>
          ))}
        </div>
      )}

      {/* Missing Authors Notice */}
      {authors.length === 0 ? (
        <div className="p-5 bg-[#FAFAFA] border border-dashed border-neutral-300 rounded-xl flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="text-xs font-mono font-semibold text-[#0A0A0A] flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4 text-neutral-600" />
              <span>NO RESEARCHER OR AUTHOR INFORMATION CONFIGURED</span>
            </div>
            <p className="text-xs text-neutral-500">
              ResearchMate will never insert placeholder author names into manuscripts. Add at least one researcher and department below.
            </p>
          </div>
          <button
            type="button"
            onClick={handleAddAuthor}
            className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 whitespace-nowrap transition-all"
          >
            + Add Researcher Details
          </button>
        </div>
      ) : (
        <div className="space-y-4">
          {authors.map((author, idx) => {
            const errs = showValidationErrors ? validation?.fieldErrors?.[idx] || {} : {};
            const isFirst = idx === 0;
            const isLast = idx === authors.length - 1;
            return (
              <div
                key={author.id || `author-${idx}`}
                className="p-4 sm:p-5 bg-[#FAFAFA] border border-neutral-200 rounded-xl space-y-4"
              >
                {/* Card Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
                  <div className="flex items-center gap-2">
                    <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[10px] font-mono font-semibold">
                      AUTHOR #{idx + 1}
                    </span>
                    {isFirst && (
                      <span className="px-2.5 py-0.5 rounded-full bg-white text-[#0A0A0A] text-[10px] font-mono border border-neutral-300">
                        FIRST AUTHOR
                      </span>
                    )}
                    {author.isCorresponding && (
                      <span className="px-2.5 py-0.5 rounded-full bg-neutral-200 text-[#0A0A0A] text-[10px] font-mono font-semibold flex items-center gap-1">
                        <Award className="w-3 h-3" />
                        CORRESPONDING AUTHOR
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleSelectCorresponding(idx)}
                      className={`min-h-[38px] sm:min-h-[32px] px-3.5 py-1.5 rounded-full text-[11px] font-mono font-medium border transition-colors ${
                        author.isCorresponding
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                          : 'bg-white text-neutral-700 border-neutral-300 hover:border-[#0A0A0A]'
                      }`}
                    >
                      {author.isCorresponding ? '✓ Corresponding Author' : 'Set as Corresponding'}
                    </button>

                    <button
                      type="button"
                      onClick={() => handleMove(idx, -1)}
                      disabled={isFirst}
                      title="Move author up"
                      aria-label={`Move author ${idx + 1} up`}
                      className="min-h-[38px] min-w-[38px] sm:min-h-[32px] sm:min-w-[32px] inline-flex items-center justify-center rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] disabled:opacity-35 transition-colors"
                    >
                      <ArrowUp className="w-3.5 h-3.5" />
                    </button>

                    <button
                      type="button"
                      onClick={() => handleMove(idx, 1)}
                      disabled={isLast}
                      title="Move author down"
                      aria-label={`Move author ${idx + 1} down`}
                      className="min-h-[38px] min-w-[38px] sm:min-h-[32px] sm:min-w-[32px] inline-flex items-center justify-center rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] disabled:opacity-35 transition-colors"
                    >
                      <ArrowDown className="w-3.5 h-3.5" />
                    </button>

                    {(allowEmpty || authors.length > 1) && (
                      <button
                        type="button"
                        onClick={() => handleRemove(idx)}
                        title="Remove author"
                        aria-label={`Remove author ${idx + 1}`}
                        className="min-h-[38px] min-w-[38px] sm:min-h-[32px] sm:min-w-[32px] inline-flex items-center justify-center rounded-full bg-white text-neutral-600 border border-neutral-300 hover:border-[#0A0A0A] hover:text-[#0A0A0A] transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {/* Required + Optional Author Inputs */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  <div>
                    <label className="block text-[10px] font-mono font-semibold text-[#0A0A0A] uppercase mb-1">
                      RESEARCHER FULL NAME *
                    </label>
                    <input
                      type="text"
                      value={author.fullName}
                      onChange={(e) => handleUpdateField(idx, 'fullName', e.target.value)}
                      placeholder="e.g. John Smith"
                      className={`w-full px-3 py-2 rounded-lg bg-white border text-xs font-medium focus:outline-none focus:ring-1 focus:ring-[#0A0A0A] ${
                        errs.fullName ? 'border-[#0A0A0A] ring-1 ring-[#0A0A0A]' : 'border-neutral-300 focus:border-[#0A0A0A]'
                      }`}
                    />
                    {errs.fullName && (
                      <p className="text-[10px] font-mono text-[#0A0A0A] mt-1 font-semibold">{errs.fullName}</p>
                    )}
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-semibold text-[#0A0A0A] uppercase mb-1">
                      DEPARTMENT / RESEARCH DEPARTMENT *
                    </label>
                    <input
                      type="text"
                      value={author.department}
                      onChange={(e) => handleUpdateField(idx, 'department', e.target.value)}
                      placeholder="e.g. Department of Biomedical Sciences"
                      className={`w-full px-3 py-2 rounded-lg bg-white border text-xs focus:outline-none focus:ring-1 focus:ring-[#0A0A0A] ${
                        errs.department ? 'border-[#0A0A0A] ring-1 ring-[#0A0A0A]' : 'border-neutral-300 focus:border-[#0A0A0A]'
                      }`}
                    />
                    {errs.department && (
                      <p className="text-[10px] font-mono text-[#0A0A0A] mt-1 font-semibold">{errs.department}</p>
                    )}
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      INSTITUTION / UNIVERSITY (OPTIONAL)
                    </label>
                    <input
                      type="text"
                      value={author.institution || ''}
                      onChange={(e) => handleUpdateField(idx, 'institution', e.target.value)}
                      placeholder="e.g. University of Example"
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 focus:border-[#0A0A0A] text-xs focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      ACADEMIC DEGREE (OPTIONAL)
                    </label>
                    <input
                      type="text"
                      value={author.academicDegree || ''}
                      onChange={(e) => handleUpdateField(idx, 'academicDegree', e.target.value)}
                      placeholder="e.g. PhD, MSc, MD"
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 focus:border-[#0A0A0A] text-xs focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      DESIGNATION / ACADEMIC POSITION (OPTIONAL)
                    </label>
                    <input
                      type="text"
                      value={author.designation || ''}
                      onChange={(e) => handleUpdateField(idx, 'designation', e.target.value)}
                      placeholder="e.g. Research Scholar"
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 focus:border-[#0A0A0A] text-xs focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      RESEARCHER AFFILIATION (OPTIONAL)
                    </label>
                    <input
                      type="text"
                      value={author.affiliation || ''}
                      onChange={(e) => handleUpdateField(idx, 'affiliation', e.target.value)}
                      placeholder="e.g. Center for Translational Genomics"
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 focus:border-[#0A0A0A] text-xs focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      COUNTRY (OPTIONAL)
                    </label>
                    <input
                      type="text"
                      value={author.country || ''}
                      onChange={(e) => handleUpdateField(idx, 'country', e.target.value)}
                      placeholder="e.g. United States"
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 focus:border-[#0A0A0A] text-xs focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono font-medium text-neutral-600 uppercase mb-1">
                      RESEARCHER EMAIL (OPTIONAL)
                    </label>
                    <input
                      type="email"
                      value={author.email || ''}
                      onChange={(e) => handleUpdateField(idx, 'email', e.target.value)}
                      placeholder="e.g. john@example.edu"
                      className={`w-full px-3 py-2 rounded-lg bg-white border text-xs focus:outline-none ${
                        errs.email ? 'border-[#0A0A0A] ring-1 ring-[#0A0A0A]' : 'border-neutral-300 focus:border-[#0A0A0A]'
                      }`}
                    />
                    {errs.email && (
                      <p className="text-[10px] font-mono text-[#0A0A0A] mt-1 font-semibold">{errs.email}</p>
                    )}
                  </div>
                </div>
              </div>
            );
          })}

          {/* Email display preference + Live Manuscript Byline Preview */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2 border-t border-neutral-200">
            <label className="inline-flex items-start sm:items-center gap-2 text-xs font-mono text-neutral-700 cursor-pointer select-none min-w-0">
              <input
                type="checkbox"
                checked={showAuthorEmail}
                onChange={(e) => onToggleShowEmail(e.target.checked)}
                className="accent-[#0A0A0A] mt-0.5 sm:mt-0 shrink-0"
              />
              <Mail className="w-3.5 h-3.5 text-neutral-500 shrink-0 mt-0.5 sm:mt-0" />
              <span>Display researcher email addresses on manuscript cover & exports</span>
            </label>
          </div>

          {formattedPreview.hasAuthors && (
            <div className="p-4 bg-[#FAFAFA] border border-neutral-200 rounded-xl space-y-3 text-xs">
              <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-neutral-400">
                LIVE MANUSCRIPT HEADER PREVIEW
              </div>
              <div className="space-y-3">
                {formattedPreview.authorBlocks.map((block) => (
                  <div key={block.index} className="space-y-0.5 leading-snug">
                    {block.lines.map((line) =>
                      line.key === 'fullName' ? (
                        <div key={line.key} className="font-bold text-[#0A0A0A]">
                          {block.fullName}
                          {block.isCorresponding && (
                            <span className="font-normal text-neutral-600 ml-1">
                              * (Corresponding Author)
                            </span>
                          )}
                        </div>
                      ) : line.key === 'email' ? (
                        <div key={line.key} className="text-[11px] font-mono text-neutral-600 break-all min-w-0">
                          {line.value}
                        </div>
                      ) : (
                        <div key={line.key} className="text-[11px] text-neutral-700 break-words min-w-0">
                          {line.value}
                        </div>
                      )
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
