'use client';

import React, { useState } from 'react';
import {
  SlidersHorizontal,
  RotateCcw,
  Plus,
  Trash2,
  ArrowUp,
  ArrowDown,
  Bookmark,
  Wand2,
  X,
} from 'lucide-react';
import {
  REPORT_SECTIONS,
  CustomReportSection,
  ReportContentOptions,
} from '@/lib/report-engine';

export type PresetKey = 'full' | 'executive' | 'statistical' | 'ml_figures' | 'custom';

export const REPORT_PRESETS: {
  id: Exclude<PresetKey, 'custom'>;
  label: string;
  desc: string;
  sections: string[];
}[] = [
  {
    id: 'full',
    label: 'Full Manuscript',
    desc: 'All 16 chapters, tables, tests, ML & figures',
    sections: REPORT_SECTIONS.map((s) => s.id),
  },
  {
    id: 'executive',
    label: 'Executive & Figures Brief',
    desc: 'Title, abstract, figures, discussion & conclusion',
    sections: ['titlePage', 'abstract', 'keywords', 'figures', 'discussion', 'conclusion', 'references'],
  },
  {
    id: 'statistical',
    label: 'Data & Statistical Brief',
    desc: 'Methods, EDA tables, dictionary, hypothesis tests',
    sections: [
      'titlePage',
      'abstract',
      'materialsMethods',
      'sampleCharacteristics',
      'variableDictionary',
      'statisticalAnalysis',
      'discussion',
      'conclusion',
      'references',
    ],
  },
  {
    id: 'ml_figures',
    label: 'AutoML & Visual Portfolio',
    desc: 'Abstract, ML holdout models, figures & reproducibility',
    sections: [
      'titlePage',
      'abstract',
      'keywords',
      'materialsMethods',
      'mlDiagnostics',
      'figures',
      'conclusion',
      'appendices',
    ],
  },
];

interface ReportCustomizerDrawerProps {
  compact?: boolean;
  onClose?: () => void;
  enabledSections: Record<string, boolean>;
  setEnabledSections: React.Dispatch<React.SetStateAction<Record<string, boolean>>>;
  contentOptions: ReportContentOptions;
  setContentOptions: React.Dispatch<React.SetStateAction<ReportContentOptions>>;
  datasetScopedFigures: any[];
  selectedFigureIds: string[];
  setSelectedFigureIds: React.Dispatch<React.SetStateAction<string[]>>;
  figureOrder: string[];
  setFigureOrder: React.Dispatch<React.SetStateAction<string[]>>;
  datasetScopedAnalyses: any[];
  selectedAnalysisIds: string[];
  setSelectedAnalysisIds: React.Dispatch<React.SetStateAction<string[]>>;
  datasetScopedModels: any[];
  selectedModelIds: string[];
  setSelectedModelIds: React.Dispatch<React.SetStateAction<string[]>>;
  customSections: CustomReportSection[];
  setCustomSections: React.Dispatch<React.SetStateAction<CustomReportSection[]>>;
  onGenerateAllFigures?: () => void;
  autoGenerating?: boolean;
  onResetNarratives?: () => void;
  narratives?: {
    abstractText: string;
    setAbstractText: (v: string) => void;
    introText: string;
    setIntroText: (v: string) => void;
    problemStatementText?: string;
    setProblemStatementText?: (v: string) => void;
    researchAimText?: string;
    setResearchAimText?: (v: string) => void;
    researchQuestionsText?: string;
    setResearchQuestionsText?: (v: string) => void;
    litReviewText: string;
    setLitReviewText: (v: string) => void;
    researchGapText: string;
    setResearchGapText: (v: string) => void;
    objectivesText: string;
    setObjectivesText: (v: string) => void;
    hypothesesText: string;
    setHypothesesText: (v: string) => void;
    materialsMethodsText: string;
    setMaterialsMethodsText: (v: string) => void;
    edaNarrativeText?: string;
    setEdaNarrativeText?: (v: string) => void;
    mlNarrativeText?: string;
    setMlNarrativeText?: (v: string) => void;
    discussionText: string;
    setDiscussionText: (v: string) => void;
    limitationsText: string;
    setLimitationsText: (v: string) => void;
    conclusionText: string;
    setConclusionText: (v: string) => void;
    keywords: string[];
    setKeywords: React.Dispatch<React.SetStateAction<string[]>>;
  };
  writingMode?: 'concise_academic' | 'standard_academic' | 'detailed_research';
  setWritingMode?: (m: 'concise_academic' | 'standard_academic' | 'detailed_research') => void;
  manuallyEditedChapters?: string[];
  onMarkChapterEdited?: (chapterId: string) => void;
  savedConfigs?: any[];
  onSaveConfig?: (name: string) => Promise<void>;
  onLoadConfig?: (cfg: any) => void;
  onDeleteConfig?: (id: string) => Promise<void>;
}

const OPTION_LABELS: { key: keyof ReportContentOptions; label: string }[] = [
  { key: 'includeAuthorEmail', label: 'Show Researcher Emails' },
  { key: 'includeObjectivesAndHypotheses', label: 'Include Gap, Objectives & Hypotheses (Ch. 1.2–1.4)' },
  { key: 'includeDatasetQualityTable', label: 'Include Dataset Integrity Table (Table 3.1)' },
  { key: 'includeStatInterpretations', label: 'Include Statistical Interpretations (Ch. 5)' },
  { key: 'includeMlPlots', label: 'Include ML ROC & Confusion Matrices (Ch. 6)' },
  { key: 'includeMlFeatureImportance', label: 'Include Predictor Importance Weights (Table 6.3)' },
  { key: 'includeFigureCaptions', label: 'Include Auto-Generated Scientific Figure Captions' },
];

export default function ReportCustomizerDrawer({
  compact = false,
  onClose,
  enabledSections,
  setEnabledSections,
  contentOptions,
  setContentOptions,
  datasetScopedFigures,
  selectedFigureIds,
  setSelectedFigureIds,
  figureOrder,
  setFigureOrder,
  datasetScopedAnalyses,
  selectedAnalysisIds,
  setSelectedAnalysisIds,
  datasetScopedModels,
  selectedModelIds,
  setSelectedModelIds,
  customSections,
  setCustomSections,
  onGenerateAllFigures,
  autoGenerating,
  onResetNarratives,
  narratives,
  writingMode,
  setWritingMode,
  manuallyEditedChapters = [],
  onMarkChapterEdited,
  savedConfigs = [],
  onSaveConfig,
  onLoadConfig,
  onDeleteConfig,
}: ReportCustomizerDrawerProps) {
  const [newCustomTitle, setNewCustomTitle] = useState('');
  const [newCustomContent, setNewCustomContent] = useState('');
  const [newCustomPlacement, setNewCustomPlacement] = useState<'after_results' | 'before_references'>('before_references');
  const [activeNarrativeTab, setActiveNarrativeTab] = useState<string>('abstract');
  const [newKeyword, setNewKeyword] = useState('');
  const [configName, setConfigName] = useState('');
  const [savingConfig, setSavingConfig] = useState(false);

  const orderedFigures = [...datasetScopedFigures].sort((a, b) => {
    const ia = figureOrder.indexOf(a.id);
    const ib = figureOrder.indexOf(b.id);
    return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
  });

  const moveFigure = (figId: string, dir: -1 | 1) => {
    const base = orderedFigures.map((f) => f.id);
    const idx = base.indexOf(figId);
    const target = idx + dir;
    if (idx < 0 || target < 0 || target >= base.length) return;
    const copy = [...base];
    [copy[idx], copy[target]] = [copy[target], copy[idx]];
    setFigureOrder(copy);
  };

  const applyPreset = (presetId: Exclude<PresetKey, 'custom'>) => {
    const preset = REPORT_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    const next: Record<string, boolean> = {};
    REPORT_SECTIONS.forEach((s) => {
      next[s.id] = preset.sections.includes(s.id);
    });
    setEnabledSections(next);
  };

  const activePresetId: PresetKey = (() => {
    for (const p of REPORT_PRESETS) {
      const match = REPORT_SECTIONS.every((s) => (enabledSections[s.id] !== false) === p.sections.includes(s.id));
      if (match) return p.id;
    }
    return 'custom';
  })();

  const enabledCount = REPORT_SECTIONS.filter((s) => enabledSections[s.id] !== false).length;

  const categories: { id: string; label: string }[] = [
    { id: 'frontmatter', label: 'Front Matter' },
    { id: 'introduction', label: 'Introduction & Background' },
    { id: 'methods', label: 'Methods & Data Audit' },
    { id: 'results', label: 'Tests, ML & Figures' },
    { id: 'backmatter', label: 'Discussion & Back Matter' },
  ];

  const handleAddCustomSection = () => {
    if (!newCustomTitle.trim() && !newCustomContent.trim()) return;
    setCustomSections((prev) => [
      ...prev,
      {
        id: `custom-${Date.now()}`,
        title: newCustomTitle.trim() || 'Custom Section',
        content: newCustomContent.trim(),
        enabled: true,
        placement: newCustomPlacement,
      },
    ]);
    setNewCustomTitle('');
    setNewCustomContent('');
  };

  const handleSavePresetToDb = async () => {
    if (!onSaveConfig) return;
    setSavingConfig(true);
    try {
      await onSaveConfig(configName.trim() || `Custom Report (${enabledCount}/${REPORT_SECTIONS.length} sections)`);
      setConfigName('');
    } finally {
      setSavingConfig(false);
    }
  };

  const narrativeFields: { id: string; label: string; value: string; setter: (v: string) => void }[] = narratives
    ? [
        { id: 'abstract', label: 'Executive Abstract', value: narratives.abstractText, setter: narratives.setAbstractText },
        { id: 'introduction', label: 'Ch. 1 Introduction', value: narratives.introText, setter: narratives.setIntroText },
        ...(narratives.setProblemStatementText
          ? [{ id: 'problemStatement', label: 'Ch. 1.2 Problem Statement', value: narratives.problemStatementText || '', setter: narratives.setProblemStatementText }]
          : []),
        ...(narratives.setResearchAimText
          ? [{ id: 'researchAim', label: 'Ch. 1.3 Aim', value: narratives.researchAimText || '', setter: narratives.setResearchAimText }]
          : []),
        { id: 'researchGap', label: 'Ch. 1.4 Research Gap', value: narratives.researchGapText, setter: narratives.setResearchGapText },
        { id: 'objectives', label: 'Ch. 1.5 Objectives', value: narratives.objectivesText, setter: narratives.setObjectivesText },
        ...(narratives.setResearchQuestionsText
          ? [{ id: 'researchQuestions', label: 'Ch. 1.6 Research Questions', value: narratives.researchQuestionsText || '', setter: narratives.setResearchQuestionsText }]
          : []),
        { id: 'hypotheses', label: 'Ch. 1.7 Hypotheses', value: narratives.hypothesesText, setter: narratives.setHypothesesText },
        { id: 'literatureReview', label: 'Ch. 2 Literature Review', value: narratives.litReviewText, setter: narratives.setLitReviewText },
        { id: 'materialsMethods', label: 'Ch. 3 Methodology', value: narratives.materialsMethodsText, setter: narratives.setMaterialsMethodsText },
        ...(narratives.setEdaNarrativeText
          ? [{ id: 'edaNarrative', label: 'Ch. 4 EDA Interpretation', value: narratives.edaNarrativeText || '', setter: narratives.setEdaNarrativeText }]
          : []),
        ...(narratives.setMlNarrativeText
          ? [{ id: 'mlNarrative', label: 'Ch. 5 ML Interpretation', value: narratives.mlNarrativeText || '', setter: narratives.setMlNarrativeText }]
          : []),
        { id: 'discussion', label: 'Ch. 6 Discussion', value: narratives.discussionText, setter: narratives.setDiscussionText },
        { id: 'limitations', label: 'Ch. 6.2 Limitations', value: narratives.limitationsText, setter: narratives.setLimitationsText },
        { id: 'conclusion', label: 'Ch. 7 Conclusion', value: narratives.conclusionText, setter: narratives.setConclusionText },
      ]
    : [];

  const currentNarrative = narrativeFields.find((n) => n.id === activeNarrativeTab) || narrativeFields[0];

  return (
    <div className="bg-white border border-neutral-200 rounded-2xl p-5 sm:p-6 shadow-xs space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-3">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-[#0A0A0A]" />
          <div>
            <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
              Customize What Should Be in the Report ({enabledCount}/{REPORT_SECTIONS.length} Chapters)
            </h3>
            <p className="text-[11px] font-mono text-neutral-500">
              Applies instantaneously across Live Preview, PDF, DOCX, HTML, and Print exports.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => applyPreset('full')}
            className="px-3 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-300 hover:border-[#0A0A0A] text-[11px] font-mono font-semibold"
          >
            Select All Chapters
          </button>
          <button
            type="button"
            onClick={() => {
              const none: Record<string, boolean> = {};
              REPORT_SECTIONS.forEach((s) => {
                none[s.id] = s.id === 'titlePage';
              });
              setEnabledSections(none);
            }}
            className="px-3 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[11px] font-mono"
          >
            Minimal (Title Only)
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-[#0A0A0A]"
              title="Close quick customizer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Quick Report Presets */}
      <div className="space-y-2">
        <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-neutral-500">
          Report Scope Presets
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          {REPORT_PRESETS.map((p) => {
            const active = activePresetId === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => applyPreset(p.id)}
                className={`p-3 rounded-xl border text-left transition-all ${
                  active
                    ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] shadow-xs'
                    : 'bg-[#FAFAFA] border-neutral-200 hover:border-[#0A0A0A] text-[#0A0A0A]'
                }`}
              >
                <div className="text-xs font-bold">{p.label}</div>
                <div className={`text-[10px] font-mono mt-0.5 ${active ? 'text-neutral-300' : 'text-neutral-500'}`}>
                  {p.desc}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Chapters by Category */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 pt-2 border-t border-neutral-200">
        {categories.map((cat) => {
          const items = REPORT_SECTIONS.filter((s) => s.category === cat.id);
          return (
            <div key={cat.id} className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
              <div className="text-[10px] font-mono font-bold uppercase tracking-wider text-[#0A0A0A]">
                {cat.label}
              </div>
              <div className="space-y-1.5">
                {items.map((sec) => {
                  const checked = enabledSections[sec.id] !== false;
                  return (
                    <label
                      key={sec.id}
                      className={`flex items-start gap-2 text-xs p-2 rounded-lg border cursor-pointer transition-colors ${
                        checked
                          ? 'bg-white border-[#0A0A0A] text-[#0A0A0A] font-medium'
                          : 'bg-transparent border-transparent text-neutral-500 hover:bg-white hover:border-neutral-300'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setEnabledSections((prev) => ({
                            ...prev,
                            [sec.id]: !(prev[sec.id] !== false),
                          }))
                        }
                        className="mt-0.5 accent-[#0A0A0A] shrink-0"
                      />
                      <span className="leading-snug">{sec.label}</span>
                    </label>
                  );
                })}
              </div>
            </div>
          );
        })}

        {/* Granular Sub-Element Toggles */}
        <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
          <div className="text-[10px] font-mono font-bold uppercase tracking-wider text-[#0A0A0A]">
            Detailed Content Options
          </div>
          <div className="space-y-1.5">
            {OPTION_LABELS.map((opt) => (
              <label
                key={opt.key}
                className="flex items-start gap-2 text-xs p-2 rounded-lg bg-white border border-neutral-200 hover:border-[#0A0A0A] cursor-pointer"
              >
                <input
                  type="checkbox"
                  checked={contentOptions[opt.key]}
                  onChange={() =>
                    setContentOptions((prev) => ({ ...prev, [opt.key]: !prev[opt.key] }))
                  }
                  className="mt-0.5 accent-[#0A0A0A] shrink-0"
                />
                <span className="leading-snug text-[#0A0A0A]">{opt.label}</span>
              </label>
            ))}
          </div>
        </div>
      </div>

      {/* Figures Selection & Ordering + Stats & ML Selection */}
      <div className="space-y-4 pt-3 border-t border-neutral-200">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A]">
            Select &amp; Reorder Figures ({selectedFigureIds.length}/{datasetScopedFigures.length})
          </div>
          <div className="flex flex-wrap gap-2 text-[11px] font-mono">
            {onGenerateAllFigures && (
              <button
                type="button"
                onClick={onGenerateAllFigures}
                disabled={autoGenerating}
                className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] font-semibold"
              >
                <Wand2 className="w-3 h-3" />
                <span>{autoGenerating ? 'Generating...' : 'Auto-Generate Figures'}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setSelectedFigureIds(orderedFigures.map((f) => f.id))}
              className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white font-semibold"
            >
              Select All
            </button>
            <button
              type="button"
              onClick={() => setSelectedFigureIds([])}
              className="px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A]"
            >
              None
            </button>
          </div>
        </div>

        {orderedFigures.length === 0 ? (
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono text-neutral-600 flex flex-wrap items-center justify-between gap-2">
            <span>No saved figures yet for this dataset.</span>
            {onGenerateAllFigures && (
              <button
                type="button"
                onClick={onGenerateAllFigures}
                disabled={autoGenerating}
                className="px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white font-semibold"
              >
                {autoGenerating ? 'Generating...' : 'Auto-Generate Applicable Figures'}
              </button>
            )}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
            {orderedFigures.map((fig, idx) => {
              const checked = selectedFigureIds.includes(fig.id);
              return (
                <div
                  key={fig.id}
                  className={`p-2.5 rounded-xl border flex items-center gap-2 text-xs transition-colors ${
                    checked ? 'bg-neutral-100 border-[#0A0A0A]' : 'bg-[#FAFAFA] border-neutral-200'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() =>
                      setSelectedFigureIds((prev) =>
                        checked ? prev.filter((id) => id !== fig.id) : [...prev, fig.id]
                      )
                    }
                    className="accent-[#0A0A0A] shrink-0"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="font-semibold text-[#0A0A0A] truncate">{fig.title}</div>
                    <div className="text-[10px] font-mono text-neutral-500">
                      #{idx + 1} • {fig.chartType}
                    </div>
                  </div>
                  <div className="flex items-center gap-0.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => moveFigure(fig.id, -1)}
                      disabled={idx === 0}
                      className="p-1 rounded border border-neutral-300 bg-white hover:border-[#0A0A0A] disabled:opacity-30"
                      title="Move earlier"
                    >
                      <ArrowUp className="w-3 h-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => moveFigure(fig.id, 1)}
                      disabled={idx === orderedFigures.length - 1}
                      className="p-1 rounded border border-neutral-300 bg-white hover:border-[#0A0A0A] disabled:opacity-30"
                      title="Move later"
                    >
                      <ArrowDown className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
          <div className="space-y-2">
            <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A]">
              Saved Statistical Analyses ({selectedAnalysisIds.length}/{datasetScopedAnalyses.length})
            </div>
            {datasetScopedAnalyses.length === 0 ? (
              <p className="text-xs font-mono text-neutral-500">No statistical analyses saved for this dataset yet.</p>
            ) : (
              <div className="space-y-1.5">
                {datasetScopedAnalyses.map((a: any) => {
                  const checked = selectedAnalysisIds.includes(a.id);
                  return (
                    <label
                      key={a.id}
                      className="flex items-center gap-2 text-xs p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 cursor-pointer hover:border-[#0A0A0A]"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setSelectedAnalysisIds((prev) =>
                            checked ? prev.filter((id) => id !== a.id) : [...prev, a.id]
                          )
                        }
                        className="accent-[#0A0A0A] shrink-0"
                      />
                      <span className="font-semibold truncate min-w-0 flex-1">{a.title}</span>
                      <span className="ml-auto text-[10px] font-mono text-neutral-500 shrink-0">{a.analysisType}</span>
                    </label>
                  );
                })}
              </div>
            )}
          </div>

          <div className="space-y-2">
            <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A]">
              Saved ML Models ({selectedModelIds.length}/{datasetScopedModels.length})
            </div>
            {datasetScopedModels.length === 0 ? (
              <p className="text-xs font-mono text-neutral-500">No saved ML models on active dataset yet.</p>
            ) : (
              <div className="space-y-1.5">
                {datasetScopedModels.map((m: any) => {
                  const checked = selectedModelIds.includes(m.id);
                  return (
                    <label
                      key={m.id}
                      className="flex items-center gap-2 text-xs p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 cursor-pointer hover:border-[#0A0A0A]"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setSelectedModelIds((prev) =>
                            checked ? prev.filter((id) => id !== m.id) : [...prev, m.id]
                          )
                        }
                        className="accent-[#0A0A0A] shrink-0"
                      />
                      <span className="font-semibold truncate min-w-0 flex-1">{m.name}</span>
                      <span className="ml-auto text-[10px] font-mono text-neutral-600 shrink-0 max-w-[45%] truncate">
                        {m.algorithm} • {m.targetColumn || m.taskType}
                      </span>
                    </label>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Custom User-Defined Sections */}
      <div className="border-t border-neutral-200 pt-4 space-y-3">
        <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A]">
          Add Custom Report Sections ({customSections.length})
        </div>

        {customSections.length > 0 && (
          <div className="space-y-2">
            {customSections.map((cs) => (
              <div
                key={cs.id}
                className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200 flex flex-wrap items-start justify-between gap-2 text-xs"
              >
                <label className="flex items-start gap-2 cursor-pointer flex-1 min-w-0">
                  <input
                    type="checkbox"
                    checked={cs.enabled !== false}
                    onChange={() =>
                      setCustomSections((prev) =>
                        prev.map((item) => (item.id === cs.id ? { ...item, enabled: !(item.enabled !== false) } : item))
                      )
                    }
                    className="mt-0.5 accent-[#0A0A0A]"
                  />
                  <div>
                    <div className="font-bold text-[#0A0A0A]">{cs.title}</div>
                    <div className="text-[11px] text-neutral-600 line-clamp-2 mt-0.5">{cs.content}</div>
                    <div className="text-[10px] font-mono text-neutral-400 mt-0.5">
                      Placement: {cs.placement === 'before_references' ? 'Before References' : 'After Results'}
                    </div>
                  </div>
                </label>
                <button
                  type="button"
                  onClick={() => setCustomSections((prev) => prev.filter((item) => item.id !== cs.id))}
                  className="p-1 text-neutral-400 hover:text-[#0A0A0A]"
                  title="Remove custom section"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <input
              type="text"
              value={newCustomTitle}
              onChange={(e) => setNewCustomTitle(e.target.value)}
              placeholder="Custom Section Heading (e.g. Funding & Ethics)"
              className="sm:col-span-2 w-full min-w-0 px-3 py-2 rounded-lg bg-white border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
            />
            <select
              value={newCustomPlacement}
              onChange={(e) => setNewCustomPlacement(e.target.value as 'after_results' | 'before_references')}
              className="w-full min-w-0 px-3 py-2 rounded-lg bg-white border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
            >
              <option value="before_references">Place Before References</option>
              <option value="after_results">Place After Ch. 7 Results</option>
            </select>
          </div>
          <textarea
            rows={2}
            value={newCustomContent}
            onChange={(e) => setNewCustomContent(e.target.value)}
            placeholder="Custom paragraph text (e.g. Ethical approval numbers, acknowledgements, field notes...)"
            className="w-full p-2.5 rounded-lg bg-white border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
          />
          <button
            type="button"
            onClick={handleAddCustomSection}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add Custom Section to Report</span>
          </button>
        </div>
      </div>

      {/* Full Chapter Narrative & Keywords Editor */}
      {!compact && narratives && (
        <div className="border-t border-neutral-200 pt-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="text-xs font-mono font-semibold uppercase text-[#0A0A0A]">
                Edit Report Chapter Text &amp; Keywords
              </span>
              {manuallyEditedChapters.length > 0 && (
                <span className="ml-2 px-2 py-0.5 rounded-full bg-neutral-100 border border-[#0A0A0A] text-[10px] font-mono">
                  {manuallyEditedChapters.length} edited chapter(s) preserved on full AI refresh
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {writingMode && setWritingMode && (
                <select
                  value={writingMode}
                  onChange={(e) => setWritingMode(e.target.value as any)}
                  className="px-2.5 py-1 rounded-full bg-white border border-neutral-300 text-[11px] font-mono font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="concise_academic">Mode: Concise Academic</option>
                  <option value="standard_academic">Mode: Standard Humanized</option>
                  <option value="detailed_research">Mode: Detailed Humanized Research</option>
                </select>
              )}
              {onResetNarratives && (
                <button
                  type="button"
                  onClick={onResetNarratives}
                  className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[#FAFAFA] border border-neutral-300 hover:border-[#0A0A0A] text-[11px] font-mono font-semibold"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Reset to Template</span>
                </button>
              )}
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {narrativeFields.map((nf) => {
              const isEdited = manuallyEditedChapters.includes(nf.id);
              return (
                <button
                  key={nf.id}
                  type="button"
                  onClick={() => setActiveNarrativeTab(nf.id)}
                  className={`px-3 py-1 rounded-full text-[11px] font-mono font-semibold border transition-colors ${
                    activeNarrativeTab === nf.id
                      ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                      : 'bg-[#FAFAFA] text-neutral-700 border-neutral-200 hover:border-[#0A0A0A]'
                  }`}
                >
                  {nf.label}{isEdited ? ' • Edited' : ''}
                </button>
              );
            })}
          </div>

          {currentNarrative && (
            <textarea
              rows={6}
              value={currentNarrative.value}
              onChange={(e) => {
                currentNarrative.setter(e.target.value);
                onMarkChapterEdited?.(currentNarrative.id);
              }}
              className="w-full p-3 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs leading-relaxed font-sans focus:outline-none focus:border-[#0A0A0A]"
            />
          )}

          {/* Keywords Editor */}
          <div className="space-y-1.5">
            <div className="text-[10px] font-mono font-semibold text-neutral-600 uppercase">
              Keywords ({narratives.keywords.length})
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {narratives.keywords.map((kw, idx) => (
                <span
                  key={`${kw}-${idx}`}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FAFAFA] border border-neutral-200 text-[11px] font-mono"
                >
                  <span>{kw}</span>
                  <button
                    type="button"
                    onClick={() => narratives.setKeywords((prev) => prev.filter((_, i) => i !== idx))}
                    className="text-neutral-400 hover:text-[#0A0A0A]"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              ))}
              <div className="inline-flex flex-wrap items-center gap-1 max-w-full">
                <input
                  type="text"
                  value={newKeyword}
                  onChange={(e) => setNewKeyword(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && newKeyword.trim()) {
                      e.preventDefault();
                      narratives.setKeywords((prev) => [...prev, newKeyword.trim()]);
                      setNewKeyword('');
                    }
                  }}
                  placeholder="Add keyword..."
                  className="w-36 max-w-full min-w-0 px-2.5 py-1.5 rounded-full bg-white border border-neutral-300 text-[11px] font-mono focus:outline-none focus:border-[#0A0A0A]"
                />
                <button
                  type="button"
                  onClick={() => {
                    if (newKeyword.trim()) {
                      narratives.setKeywords((prev) => [...prev, newKeyword.trim()]);
                      setNewKeyword('');
                    }
                  }}
                  className="min-h-[34px] min-w-[34px] px-3 py-1 rounded-full bg-[#0A0A0A] text-white text-[11px] font-mono font-semibold"
                >
                  +
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Save & Load Custom Configurations to SQLite */}
      {onSaveConfig && (
        <div className="border-t border-neutral-200 pt-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A] flex items-center gap-1.5">
              <Bookmark className="w-3.5 h-3.5" />
              <span>Saved Report Configurations ({savedConfigs.length})</span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={configName}
                onChange={(e) => setConfigName(e.target.value)}
                placeholder="Config name (e.g. Nature Brief)"
                className="px-3 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
              <button
                type="button"
                onClick={handleSavePresetToDb}
                disabled={savingConfig}
                className="px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 disabled:opacity-50"
              >
                {savingConfig ? 'Saving...' : 'Save Configuration'}
              </button>
            </div>
          </div>

          {savedConfigs.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {savedConfigs.map((cfg) => (
                <div
                  key={cfg.id}
                  className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 flex items-center justify-between gap-2 text-xs"
                >
                  <button
                    type="button"
                    onClick={() => onLoadConfig?.(cfg)}
                    className="text-left min-w-0 flex-1 hover:underline"
                  >
                    <div className="font-semibold text-[#0A0A0A] truncate">{cfg.title}</div>
                    <div className="text-[10px] font-mono text-neutral-500 uppercase">
                      {cfg.targetJournal} • Click to load
                    </div>
                  </button>
                  {onDeleteConfig && (
                    <button
                      type="button"
                      onClick={() => onDeleteConfig(cfg.id)}
                      className="p-1 text-neutral-400 hover:text-[#0A0A0A]"
                      title="Delete saved configuration"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
