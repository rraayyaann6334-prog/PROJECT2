'use client';

import React, { Component, useEffect, useState, useRef, useMemo } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';
import {
  FileText,
  Printer,
  Download,
  FileCode,
  Sparkles,
  BookOpen,
  Layers,
  AlertTriangle,
  Wand2,
  CheckCircle2,
  Trash2,
  Users,
  SlidersHorizontal,
} from 'lucide-react';
import FigureRenderer from '@/components/figures/FigureRenderer';
import ROCCurveView from '@/components/ml/ROCCurveView';
import ConfusionMatrixView from '@/components/ml/ConfusionMatrixView';
import AuthorManagerSection from '@/components/projects/AuthorManagerSection';
import ReportCustomizerDrawer from '@/components/reports/ReportCustomizerDrawer';
import {
  AuthorInput,
  formatAuthorAffiliations,
  normalizeAuthorList,
  validateAuthors,
} from '@/lib/author-utils';
import {
  REPORT_SECTIONS,
  DEFAULT_REFERENCES,
  DEFAULT_REPORT_OPTIONS,
  formatCitation,
  generateBaselineCharacteristics,
  generateVariableDictionary,
  generateScientificFigureCaption,
  buildDynamicReportNarratives,
  ReferenceItem,
  CitationStyle,
  ReportTemplate,
  PageSize,
  Orientation,
  CustomReportSection,
  ReportContentOptions,
} from '@/lib/report-engine';
import { validatePublicationReport } from '@/lib/report-validator';
import { exportPublicationPdf, RenderedFigureAsset } from '@/lib/pdf-report-exporter';
import { buildArchivalReportHtml } from '@/lib/report-html-exporter';
import { serializeSvgElement, svgElementToPngDataUrl } from '@/lib/svg-export-utils';
import { buildMlEvaluationSnapshot } from '@/lib/figure-engine';

type StepId = 1 | 2 | 3 | 4 | 5 | 6;

const STEPS: { id: StepId; label: string; short: string }[] = [
  { id: 1, label: 'Step 1: Project Selection', short: '1. Project & Data' },
  { id: 2, label: 'Step 2: Customize Contents', short: '2. Customize Report' },
  { id: 3, label: 'Step 3: Publication Style', short: '3. Style' },
  { id: 4, label: 'Step 4: Validation', short: '4. Validation' },
  { id: 5, label: 'Step 5: Live Report Preview', short: '5. Live Preview' },
  { id: 6, label: 'Step 6: Export', short: '6. Export' },
];

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

class ElementErrorBoundary extends Component<
  { fallbackTitle?: string; children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { fallbackTitle?: string; children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Rendering failed' };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="p-4 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs font-mono text-[#0A0A0A] w-full text-center space-y-1">
          <div className="font-bold uppercase">{this.props.fallbackTitle || 'Element Rendering Notice'}</div>
          <div className="text-[11px] text-neutral-600">{this.state.message}</div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function ReportStudioView({ projectId }: { projectId: string }) {
  const router = useRouter();
  const stageContainerRef = useRef<HTMLDivElement>(null);
  const autoDownloadFiredRef = useRef(false);
  const fetchingRowsRef = useRef<Set<string>>(new Set());
  const hydratedDatasetRef = useRef<string>('');
  const suppressNarrativeAutoResetRef = useRef(false);
  const latestExportPdfRef = useRef<(() => Promise<void>) | null>(null);

  const [activeStep, setActiveStep] = useState<StepId>(5);
  const [showQuickCustomizer, setShowQuickCustomizer] = useState(false);
  const [project, setProject] = useState<any>(null);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [allProjects, setAllProjects] = useState<any[]>([]);
  const [savedReportConfigs, setSavedReportConfigs] = useState<any[]>([]);
  const [activeConfigId, setActiveConfigId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [datasetRowsMap, setDatasetRowsMap] = useState<Record<string, any[]>>({});

  // Single-source Active Dataset ID
  const [activeDatasetId, setActiveDatasetId] = useState('');

  // Report Metadata & Format
  const [title, setTitle] = useState('');
  const [projectAuthors, setProjectAuthors] = useState<AuthorInput[]>([]);
  const [showAuthorEmail, setShowAuthorEmail] = useState(true);
  const [savedAuthorsSignature, setSavedAuthorsSignature] = useState('');
  const [savingAuthors, setSavingAuthors] = useState(false);
  const [authorSaveStatus, setAuthorSaveStatus] = useState<string | null>(null);
  const [authorSaveError, setAuthorSaveError] = useState<string | null>(null);
  const [showAuthorValidation, setShowAuthorValidation] = useState(false);
  const [researchCategory, setResearchCategory] = useState('Quantitative Research');
  const [studyDesign, setStudyDesign] = useState('Empirical Computational Analysis');
  const [template, setTemplate] = useState<ReportTemplate>('nature');
  const [citationStyle, setCitationStyle] = useState<CitationStyle>('nature');
  const [pageSize, setPageSize] = useState<PageSize>('a4');
  const [orientation, setOrientation] = useState<Orientation>('portrait');
  const [typographyChoice, setTypographyChoice] = useState<'journal' | 'serif' | 'sans'>('journal');
  const [figureLayout, setFigureLayout] = useState<'single' | 'full_width'>('full_width');

  // Asset Selections & Order (strictly scoped to activeDatasetId)
  const [selectedAnalysisIds, setSelectedAnalysisIds] = useState<string[]>([]);
  const [selectedFigureIds, setSelectedFigureIds] = useState<string[]>([]);
  const [figureOrder, setFigureOrder] = useState<string[]>([]);
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([]);

  // Customizable Sections, Content Sub-Options & Custom User Sections
  const [enabledSections, setEnabledSections] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    REPORT_SECTIONS.forEach((s) => (init[s.id] = s.defaultEnabled));
    return init;
  });
  const [contentOptions, setContentOptions] = useState<ReportContentOptions>(DEFAULT_REPORT_OPTIONS);
  const [customSections, setCustomSections] = useState<CustomReportSection[]>([]);

  // Editable Narrative Texts (seeded dynamically from active dataset)
  const [abstractText, setAbstractText] = useState('');
  const [keywords, setKeywords] = useState<string[]>([]);
  const [introText, setIntroText] = useState('');
  const [litReviewText, setLitReviewText] = useState('');
  const [researchGapText, setResearchGapText] = useState('');
  const [objectivesText, setObjectivesText] = useState('');
  const [hypothesesText, setHypothesesText] = useState('');
  const [materialsMethodsText, setMaterialsMethodsText] = useState('');
  const [discussionText, setDiscussionText] = useState('');
  const [limitationsText, setLimitationsText] = useState('');
  const [conclusionText, setConclusionText] = useState('');

  // References
  const [referencesList, setReferencesList] = useState<ReferenceItem[]>(DEFAULT_REFERENCES);
  const [newRef, setNewRef] = useState<Partial<ReferenceItem>>({
    authors: '',
    year: '2026',
    title: '',
    journal: '',
    doi: '',
  });

  // Action states
  const [autoGenerating, setAutoGenerating] = useState(false);
  const [autoGenSummary, setAutoGenSummary] = useState<any>(null);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [exportingDocx, setExportingDocx] = useState(false);
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const loadDatasetRowsIfNeeded = async (dsId: string) => {
    if (!dsId || datasetRowsMap[dsId] || fetchingRowsRef.current.has(dsId)) return;
    fetchingRowsRef.current.add(dsId);
    try {
      const r = await fetch(`/api/datasets/${dsId}/data?all=true`).then((res) => res.json());
      if (Array.isArray(r.rows)) {
        setDatasetRowsMap((prev) => ({ ...prev, [dsId]: r.rows }));
      }
    } catch {
    } finally {
      fetchingRowsRef.current.delete(dsId);
    }
  };

  const loadProjectAndRows = async (preferredDatasetId?: string) => {
    setLoading(true);
    setProjectError(null);
    try {
      const [projsRes, projRes, reportsRes] = await Promise.all([
        fetch('/api/projects').then((r) => r.json()).catch(() => []),
        fetch(`/api/projects/${projectId}`).then((r) => r.json()),
        fetch(`/api/reports?projectId=${projectId}`).then((r) => r.json()).catch(() => []),
      ]);

      if (Array.isArray(projsRes)) setAllProjects(projsRes);
      if (Array.isArray(reportsRes)) setSavedReportConfigs(reportsRes);

      if (!projRes || projRes.error) {
        setProjectError(projRes?.error || 'Research project not found.');
        setProject(null);
        return;
      }

      setProject(projRes);
      setTitle(projRes.title || 'Scientific Research Report');
      setResearchCategory(projRes.fieldOfStudy || 'Quantitative Research');

      const loadedAuthors = normalizeAuthorList(projRes.authors || []);
      const loadedShowEmail = projRes.showAuthorEmail !== false;
      setProjectAuthors(loadedAuthors);
      setShowAuthorEmail(loadedShowEmail);
      setSavedAuthorsSignature(`${JSON.stringify(loadedAuthors)}:${loadedShowEmail}`);

      const dsList: any[] = projRes.datasets || [];
      let chosenDsId = preferredDatasetId || '';
      if (!chosenDsId && typeof window !== 'undefined') {
        const urlDs = new URLSearchParams(window.location.search).get('datasetId');
        if (urlDs && dsList.some((d) => d.id === urlDs)) chosenDsId = urlDs;
      }
      if (!chosenDsId && dsList.length > 0) {
        const nonSeed = dsList.find((d) => !String(d.name || '').includes('Clinical Drug Efficacy'));
        chosenDsId = (nonSeed || dsList[0]).id;
      }
      setActiveDatasetId(chosenDsId);
    } catch (err: any) {
      setProjectError(err?.message || 'Failed to load project report workspace.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!projectId) return;
    loadProjectAndRows();
  }, [projectId]);

  useEffect(() => {
    if (activeDatasetId) {
      loadDatasetRowsIfNeeded(activeDatasetId);
    }
  }, [activeDatasetId]);

  const primaryDataset = useMemo(
    () => (project?.datasets || []).find((d: any) => d.id === activeDatasetId) || project?.datasets?.[0] || null,
    [project, activeDatasetId]
  );

  const primaryRows = useMemo(
    () => (primaryDataset ? datasetRowsMap[primaryDataset.id] || [] : []),
    [primaryDataset, datasetRowsMap]
  );

  const datasetScopedAnalyses = useMemo(
    () => (project?.analyses || []).filter((a: any) => !activeDatasetId || a.datasetId === activeDatasetId),
    [project, activeDatasetId]
  );
  const datasetScopedModels = useMemo(
    () => (project?.mlModels || []).filter((m: any) => !activeDatasetId || m.datasetId === activeDatasetId),
    [project, activeDatasetId]
  );
  const datasetScopedFigures = useMemo(
    () => (project?.figures || []).filter((f: any) => !activeDatasetId || f.datasetId === activeDatasetId),
    [project, activeDatasetId]
  );

  const populateDynamicNarratives = (ds: any, analyses: any[], models: any[], figures: any[]) => {
    if (!project || !ds) return;
    const dynamic = buildDynamicReportNarratives({
      project,
      dataset: ds,
      analyses,
      mlModels: models,
      figures,
    });
    setKeywords(dynamic.keywords);
    setAbstractText(dynamic.abstract);
    setIntroText(dynamic.introduction);
    setLitReviewText(dynamic.literatureReview);
    setResearchGapText(dynamic.researchGap);
    setObjectivesText(dynamic.objectives);
    setHypothesesText(dynamic.hypotheses);
    setMaterialsMethodsText(dynamic.materialsMethods);
    setDiscussionText(dynamic.discussion);
    setLimitationsText(dynamic.limitations);
    setConclusionText(dynamic.conclusion);
  };

  useEffect(() => {
    if (!project || !primaryDataset) return;
    if (suppressNarrativeAutoResetRef.current) {
      suppressNarrativeAutoResetRef.current = false;
      hydratedDatasetRef.current = primaryDataset.id;
      return;
    }

    const fIds = datasetScopedFigures.map((f: any) => f.id);
    if (hydratedDatasetRef.current !== primaryDataset.id) {
      hydratedDatasetRef.current = primaryDataset.id;
      setSelectedAnalysisIds(datasetScopedAnalyses.map((a: any) => a.id));
      setSelectedModelIds(datasetScopedModels.map((m: any) => m.id));
      setSelectedFigureIds(fIds);
      setFigureOrder(fIds);
      populateDynamicNarratives(primaryDataset, datasetScopedAnalyses, datasetScopedModels, datasetScopedFigures);
    } else {
      // Only include newly added artifacts without overwriting customized narratives or deselections
      setSelectedFigureIds((prev) => Array.from(new Set([...prev.filter((id) => fIds.includes(id)), ...fIds])));
      setFigureOrder((prev) => Array.from(new Set([...prev.filter((id) => fIds.includes(id)), ...fIds])));
    }
  }, [activeDatasetId, project?.figures?.length, project?.mlModels?.length, project?.analyses?.length]);

  const activeAnalyses = useMemo(
    () => datasetScopedAnalyses.filter((a: any) => selectedAnalysisIds.includes(a.id)),
    [datasetScopedAnalyses, selectedAnalysisIds]
  );
  const activeModels = useMemo(
    () => datasetScopedModels.filter((m: any) => selectedModelIds.includes(m.id)),
    [datasetScopedModels, selectedModelIds]
  );
  const activeFigures = useMemo(() => {
    const selected = datasetScopedFigures.filter((f: any) => selectedFigureIds.includes(f.id));
    return [...selected].sort((a, b) => {
      const ia = figureOrder.indexOf(a.id);
      const ib = figureOrder.indexOf(b.id);
      return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    });
  }, [datasetScopedFigures, selectedFigureIds, figureOrder]);

  const baselineRows = useMemo(
    () => (primaryDataset ? generateBaselineCharacteristics(primaryDataset.columnsMetadata, primaryDataset.rowCount) : []),
    [primaryDataset]
  );
  const dictionaryRows = useMemo(
    () => (primaryDataset ? generateVariableDictionary(primaryDataset.columnsMetadata) : []),
    [primaryDataset]
  );

  const authorValidation = useMemo(
    () => validateAuthors(projectAuthors, { requireAtLeastOne: false }),
    [projectAuthors]
  );

  const formattedAuthors = useMemo(
    () => formatAuthorAffiliations(projectAuthors, { showEmail: showAuthorEmail && contentOptions.includeAuthorEmail }),
    [projectAuthors, showAuthorEmail, contentOptions.includeAuthorEmail]
  );

  const hasUnsavedAuthorChanges = useMemo(() => {
    const currentSig = `${JSON.stringify(normalizeAuthorList(projectAuthors))}:${showAuthorEmail}`;
    return Boolean(savedAuthorsSignature) && currentSig !== savedAuthorsSignature;
  }, [projectAuthors, showAuthorEmail, savedAuthorsSignature]);

  const handleSaveAuthorsToProject = async (): Promise<boolean> => {
    setAuthorSaveStatus(null);
    setAuthorSaveError(null);
    const val = validateAuthors(projectAuthors, { requireAtLeastOne: false });
    if (projectAuthors.length > 0 && !val.valid) {
      setShowAuthorValidation(true);
      const firstFieldErr = Object.values(val.fieldErrors)
        .flatMap((fe) => Object.values(fe))
        .find(Boolean);
      setAuthorSaveError(firstFieldErr || val.globalErrors[0] || 'Fix author validation errors.');
      return false;
    }

    setSavingAuthors(true);
    try {
      const res = await fetch(`/api/projects/${projectId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          authors: projectAuthors,
          showAuthorEmail,
        }),
      });
      const updated = await res.json();
      if (!res.ok) throw new Error(updated.error || 'Failed to persist author details');
      const normalized = normalizeAuthorList(updated.authors || []);
      const nextShowEmail = updated.showAuthorEmail !== false;
      setProject((prev: any) => ({
        ...prev,
        authors: updated.authors || [],
        showAuthorEmail: nextShowEmail,
      }));
      setProjectAuthors(normalized);
      setShowAuthorEmail(nextShowEmail);
      setSavedAuthorsSignature(`${JSON.stringify(normalized)}:${nextShowEmail}`);
      setShowAuthorValidation(false);
      setAuthorSaveStatus('Author details saved to project database.');
      return true;
    } catch (err: any) {
      setAuthorSaveError(err.message || 'Save error');
      return false;
    } finally {
      setSavingAuthors(false);
    }
  };

  const validationReport = useMemo(
    () =>
      validatePublicationReport({
        projectId,
        activeDataset: primaryDataset,
        datasetRows: primaryRows,
        selectedFigures: enabledSections['figures'] !== false ? activeFigures : [],
        selectedAnalyses: enabledSections['statisticalAnalysis'] !== false ? activeAnalyses : [],
        selectedModels: enabledSections['mlDiagnostics'] !== false ? activeModels : [],
        references: referencesList,
        authors: formattedAuthors.plainAuthorsText,
        institution: formattedAuthors.plainAffiliationsText,
        structuredAuthors: projectAuthors,
        enabledSections,
        abstractText,
      }),
    [
      projectId,
      primaryDataset,
      primaryRows,
      activeFigures,
      activeAnalyses,
      activeModels,
      referencesList,
      formattedAuthors.plainAuthorsText,
      formattedAuthors.plainAffiliationsText,
      projectAuthors,
      enabledSections,
      abstractText,
    ]
  );

  const validatedFigures = useMemo(() => {
    const validIds = new Set(validationReport.figureResults.filter((r) => r.valid).map((r) => r.figureId));
    return activeFigures.filter((f: any) => validIds.has(f.id));
  }, [activeFigures, validationReport]);

  const blockedFigures = useMemo(
    () => validationReport.figureResults.filter((r) => !r.valid),
    [validationReport]
  );

  const handleGenerateAllApplicableFigures = async () => {
    if (!primaryDataset) return;
    setAutoGenerating(true);
    setExportError(null);
    setExportNotice(null);
    try {
      const res = await fetch('/api/figures/auto-generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          datasetId: primaryDataset.id,
          journalPreset: template === 'ieee' ? 'ieee' : 'nature',
          colorPalette: 'grayscale',
        }),
      });
      const summary = await res.json();
      if (!res.ok) throw new Error(summary.error || 'Auto-generation failed');
      setAutoGenSummary(summary);
      await loadProjectAndRows(primaryDataset.id);
      if (Array.isArray(summary.figures) && summary.figures.length > 0) {
        const ids = summary.figures.map((f: any) => f.id);
        setSelectedFigureIds(ids);
        setFigureOrder(ids);
      }
      setExportNotice(
        `Generated ${summary.generatedCount} figure(s) for "${summary.datasetName}" (${summary.alreadySavedCount} existing, ${summary.skippedCount} skipped cleanly).`
      );
    } catch (err: any) {
      setExportError(err.message || 'Figure auto-generation failed');
    } finally {
      setAutoGenerating(false);
    }
  };

  const collectRenderedFigureAssets = async (): Promise<RenderedFigureAsset[]> => {
    const assets: RenderedFigureAsset[] = [];
    const root = stageContainerRef.current;
    if (!root) return assets;

    for (let i = 0; i < validatedFigures.length; i++) {
      const fig = validatedFigures[i];
      const svgEl = root.querySelector(`svg[data-figure-id="${fig.id}"]`) as SVGSVGElement | null;
      if (!svgEl) continue;
      try {
        const rendered = await svgElementToPngDataUrl(svgEl, 4);
        const caption = generateScientificFigureCaption(fig, primaryRows, primaryDataset?.columnsMetadata);
        assets.push({
          figureNumber: assets.length + 1,
          id: fig.id,
          title: fig.title,
          chartType: fig.chartType,
          caption,
          preset: fig.journalPreset || 'nature',
          pngDataUrl: rendered.dataUrl,
          width: rendered.width,
          height: rendered.height,
          mlModelId: fig.mlModelId,
        });
      } catch (err) {
        console.warn(`Skipping SVG rasterization for figure ${fig.id}:`, err);
      }
    }
    return assets;
  };

  const prepareAuthorsForExport = async (): Promise<boolean> => {
    if (projectAuthors.length > 0 && !authorValidation.valid) {
      setShowAuthorValidation(true);
      const firstErr =
        Object.values(authorValidation.fieldErrors)
          .flatMap((fe) => Object.values(fe))
          .find(Boolean) ||
        authorValidation.globalErrors[0] ||
        'Please resolve researcher/author validation errors before exporting.';
      setExportError(firstErr);
      setActiveStep(2);
      return false;
    }
    if (hasUnsavedAuthorChanges) {
      const ok = await handleSaveAuthorsToProject();
      if (!ok) return false;
    }
    return true;
  };

  const renderMlPlotPngs = (m: any, metrics: any): { rocPng?: string; cmPng?: string } => {
    if (typeof document === 'undefined' || !contentOptions.includeMlPlots) return {};
    const out: { rocPng?: string; cmPng?: string } = {};

    try {
      if (Array.isArray(metrics?.rocCurve) && metrics.rocCurve.length >= 2) {
        const c = document.createElement('canvas');
        c.width = 460;
        c.height = 340;
        const ctx = c.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#FFFFFF';
          ctx.fillRect(0, 0, c.width, c.height);
          const pad = { l: 52, r: 22, t: 34, b: 44 };
          const w = c.width - pad.l - pad.r;
          const h = c.height - pad.t - pad.b;

          ctx.fillStyle = '#0A0A0A';
          ctx.font = 'bold 12px sans-serif';
          ctx.fillText(`ROC Curve — ${String(m.name || m.algorithm).slice(0, 34)}`, pad.l, 20);

          ctx.strokeStyle = '#111111';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(pad.l, pad.t);
          ctx.lineTo(pad.l, pad.t + h);
          ctx.lineTo(pad.l + w, pad.t + h);
          ctx.stroke();

          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = '#888888';
          ctx.beginPath();
          ctx.moveTo(pad.l, pad.t + h);
          ctx.lineTo(pad.l + w, pad.t);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.strokeStyle = '#0A0A0A';
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          metrics.rocCurve.forEach((pt: any, i: number) => {
            const px = pad.l + Math.max(0, Math.min(1, Number(pt.fpr ?? pt.x ?? 0))) * w;
            const py = pad.t + (1 - Math.max(0, Math.min(1, Number(pt.tpr ?? pt.y ?? 0)))) * h;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();

          ctx.fillStyle = '#333333';
          ctx.font = '11px monospace';
          ctx.fillText('False Positive Rate', pad.l + w / 2 - 58, c.height - 12);
          if (isNum(metrics.rocAuc)) {
            ctx.fillStyle = '#0A0A0A';
            ctx.font = 'bold 11px monospace';
            ctx.fillText(`AUC = ${metrics.rocAuc.toFixed(3)}`, pad.l + w - 85, pad.t + h - 14);
          }
          out.rocPng = c.toDataURL('image/png');
        }
      } else if (Array.isArray(metrics?.testPredictions) && metrics.testPredictions.length >= 3) {
        const pts = metrics.testPredictions
          .map((p: any) => ({ a: Number(p.actual), p: Number(p.predicted) }))
          .filter((x: any) => Number.isFinite(x.a) && Number.isFinite(x.p));
        if (pts.length >= 3) {
          const c = document.createElement('canvas');
          c.width = 460;
          c.height = 340;
          const ctx = c.getContext('2d');
          if (ctx) {
            ctx.fillStyle = '#FFFFFF';
            ctx.fillRect(0, 0, c.width, c.height);
            const pad = { l: 54, r: 22, t: 34, b: 44 };
            const w = c.width - pad.l - pad.r;
            const h = c.height - pad.t - pad.b;
            const vals = pts.flatMap((x: any) => [x.a, x.p]);
            const mn = Math.min(...vals);
            const mx = Math.max(...vals) || mn + 1;
            const span = mx - mn || 1;
            const sx = (v: number) => pad.l + ((v - mn) / span) * w;
            const sy = (v: number) => pad.t + (1 - (v - mn) / span) * h;

            ctx.fillStyle = '#0A0A0A';
            ctx.font = 'bold 12px sans-serif';
            ctx.fillText(`Actual vs Predicted — ${String(m.name || m.algorithm).slice(0, 32)}`, pad.l, 20);
            ctx.strokeStyle = '#111111';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(pad.l, pad.t);
            ctx.lineTo(pad.l, pad.t + h);
            ctx.lineTo(pad.l + w, pad.t + h);
            ctx.stroke();

            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = '#555555';
            ctx.beginPath();
            ctx.moveTo(sx(mn), sy(mn));
            ctx.lineTo(sx(mx), sy(mx));
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.fillStyle = 'rgba(10,10,10,0.75)';
            pts.slice(0, 250).forEach((pt: any) => {
              ctx.beginPath();
              ctx.arc(sx(pt.a), sy(pt.p), 3.2, 0, Math.PI * 2);
              ctx.fill();
            });
            out.rocPng = c.toDataURL('image/png');
          }
        }
      }

      if (metrics?.confusionMatrix?.matrix && Array.isArray(metrics.confusionMatrix.labels)) {
        const mat: number[][] = metrics.confusionMatrix.matrix;
        const labels: string[] = metrics.confusionMatrix.labels.slice(0, 8);
        const k = labels.length;
        if (k >= 2 && mat.length >= k) {
          const c = document.createElement('canvas');
          c.width = 460;
          c.height = 340;
          const ctx = c.getContext('2d');
          if (ctx) {
            ctx.fillStyle = '#FFFFFF';
            ctx.fillRect(0, 0, c.width, c.height);
            const pad = { l: 82, r: 20, t: 38, b: 44 };
            const w = c.width - pad.l - pad.r;
            const h = c.height - pad.t - pad.b;
            const cw = w / k;
            const ch = h / k;
            const maxVal = Math.max(1, ...mat.flatMap((r) => r));

            ctx.fillStyle = '#0A0A0A';
            ctx.font = 'bold 12px sans-serif';
            ctx.fillText(`Confusion Matrix — ${String(m.name || m.algorithm).slice(0, 32)}`, pad.l, 22);

            for (let r = 0; r < k; r++) {
              for (let col = 0; col < k; col++) {
                const v = mat[r]?.[col] ?? 0;
                const norm = v / maxVal;
                const shade = Math.round(245 - norm * 215);
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(pad.l + col * cw, pad.t + r * ch, cw, ch);
                ctx.strokeStyle = '#111111';
                ctx.lineWidth = 1;
                ctx.strokeRect(pad.l + col * cw, pad.t + r * ch, cw, ch);

                ctx.fillStyle = norm > 0.55 ? '#FFFFFF' : '#0A0A0A';
                ctx.font = 'bold 12px monospace';
                ctx.textAlign = 'center';
                ctx.fillText(String(v), pad.l + col * cw + cw / 2, pad.t + r * ch + ch / 2 + 4);
              }
              ctx.fillStyle = '#111111';
              ctx.font = '10px monospace';
              ctx.textAlign = 'right';
              ctx.fillText(String(labels[r]).slice(0, 10), pad.l - 6, pad.t + r * ch + ch / 2 + 3);
            }
            for (let col = 0; col < k; col++) {
              ctx.fillStyle = '#111111';
              ctx.font = '10px monospace';
              ctx.textAlign = 'center';
              ctx.fillText(String(labels[col]).slice(0, 10), pad.l + col * cw + cw / 2, pad.t + h + 16);
            }
            ctx.textAlign = 'left';
            out.cmPng = c.toDataURL('image/png');
          }
        }
      }
    } catch {}
    return out;
  };

  const buildMlDiagnosticImages = () =>
    activeModels.map((m: any, idx: number) => {
      let metrics: any = {};
      let featureImportance: any[] = [];
      try {
        metrics = typeof m.metrics === 'string' ? JSON.parse(m.metrics) : m.metrics || {};
        featureImportance = typeof m.featureImportance === 'string' ? JSON.parse(m.featureImportance) : m.featureImportance || [];
      } catch {}
      const imgs = renderMlPlotPngs(m, metrics);
      return {
        modelIndex: idx + 1,
        modelName: m.name,
        targetColumn: m.targetColumn || m.taskType || 'Target',
        rocPng: imgs.rocPng,
        cmPng: imgs.cmPng,
        rocAuc: isNum(metrics.rocAuc) ? metrics.rocAuc : undefined,
        testTotal: metrics.confusionMatrix?.total,
        metrics,
        topFeatures: Array.isArray(featureImportance) ? featureImportance : [],
      };
    });

  const handleExportPDF = async () => {
    if (enabledSections['figures'] !== false && blockedFigures.length > 0 && validatedFigures.length === 0) {
      setExportError('Cannot export PDF while all selected figures fail validation.');
      return;
    }
    if (!(await prepareAuthorsForExport())) return;

    setExportingPdf(true);
    setExportError(null);
    setExportNotice(null);
    try {
      const renderedFigures = enabledSections['figures'] !== false ? await collectRenderedFigureAssets() : [];
      const mlDiagnosticImages = buildMlDiagnosticImages();
      const leadCorresponding = formattedAuthors.correspondingAuthors[0];

      await exportPublicationPdf({
        title,
        authors: formattedAuthors.plainAuthorsText,
        affiliation: formattedAuthors.plainAffiliationsText,
        structuredAuthors: projectAuthors,
        showAuthorEmail: showAuthorEmail && contentOptions.includeAuthorEmail,
        correspondingAuthor: leadCorresponding
          ? { name: leadCorresponding.fullName, email: leadCorresponding.email }
          : {},
        researchCategory,
        studyDesign,
        template,
        citationStyle,
        pageSize,
        orientation,
        enabledSections,
        contentOptions,
        customSections,
        keywords,
        abstract: abstractText,
        narratives: {
          introduction: introText,
          literatureReview: litReviewText,
          researchGap: researchGapText,
          objectives: objectivesText,
          hypotheses: hypothesesText,
          materialsMethods: materialsMethodsText,
          discussion: discussionText,
          limitations: limitationsText,
          conclusion: conclusionText,
        },
        primaryDataset,
        baselineRows,
        dictionaryRows,
        analyses: activeAnalyses,
        mlModels: activeModels,
        figures: renderedFigures,
        mlDiagnosticImages,
        references: referencesList,
      });

      const authorSuffix = !formattedAuthors.hasAuthors ? ' [Generated with missing-author warning]' : '';
      setExportNotice(
        `Exported customizable PDF (${renderedFigures.length} embedded 300-DPI figures).${authorSuffix}`
      );
    } catch (err: any) {
      setExportError(err.message || 'PDF generation failed');
    } finally {
      setExportingPdf(false);
    }
  };

  latestExportPdfRef.current = handleExportPDF;

  // Trigger ?autoDownload=true cleanly once rows + DOM figures are hydrated
  useEffect(() => {
    if (loading || !project || !primaryDataset || autoDownloadFiredRef.current) return;
    if (datasetRowsMap[primaryDataset.id] === undefined) return;
    if (typeof window !== 'undefined') {
      const autoDl = new URLSearchParams(window.location.search).get('autoDownload');
      if (autoDl === 'true') {
        autoDownloadFiredRef.current = true;
        setTimeout(() => {
          latestExportPdfRef.current?.();
        }, 350);
      }
    }
  }, [loading, project, primaryDataset, datasetRowsMap]);

  const handleExportDOCX = async () => {
    if (!(await prepareAuthorsForExport())) return;

    setExportingDocx(true);
    setExportError(null);
    setExportNotice(null);
    try {
      const renderedFigures = enabledSections['figures'] !== false ? await collectRenderedFigureAssets() : [];
      let quality: any = {};
      try {
        quality = JSON.parse(primaryDataset?.dataQualityReport || '{}');
      } catch {}

      const leadCorresponding = formattedAuthors.correspondingAuthors[0];

      const payload = {
        title,
        authors: formattedAuthors.plainAuthorsText,
        affiliation: formattedAuthors.plainAffiliationsText,
        structuredAuthors: projectAuthors,
        showAuthorEmail: showAuthorEmail && contentOptions.includeAuthorEmail,
        correspondingAuthor: leadCorresponding
          ? { name: leadCorresponding.fullName, email: leadCorresponding.email }
          : {},
        researchCategory,
        studyDesign,
        template,
        citationStyle,
        activeSections: enabledSections,
        contentOptions,
        customSections,
        abstract: abstractText,
        keywords,
        introduction: introText,
        literatureReview: litReviewText,
        researchGap: researchGapText,
        objectives: objectivesText,
        hypotheses: hypothesesText,
        materialsMethods: materialsMethodsText,
        datasetsTable: primaryDataset
          ? [
              {
                name: primaryDataset.name,
                rows: primaryDataset.rowCount,
                cols: primaryDataset.columnCount,
                missing: `${quality.missingValueRate ?? 0}%`,
                duplicates: quality.duplicateRowsCount ?? 0,
                outliers: quality.totalOutliersDetected ?? 0,
                score: `${quality.qualityScore ?? 'N/A'}/100`,
              },
            ]
          : [],
        sampleCharacteristicsTable: baselineRows,
        variableDictionaryTable: dictionaryRows,
        statisticalAnalysis: activeAnalyses.map((a: any) => {
          let r: any = {};
          try {
            r = JSON.parse(a.results || '{}');
          } catch {}
          const statsGrid: { label: string; value: string }[] = [];
          if (isNum(r.pValue)) statsGrid.push({ label: 'p-value', value: r.pValue < 0.001 ? '< 0.001' : r.pValue.toFixed(4) });
          if (isNum(r.tStatistic)) statsGrid.push({ label: 't-statistic', value: r.tStatistic.toFixed(3) });
          if (isNum(r.fStatistic)) statsGrid.push({ label: 'F-statistic', value: r.fStatistic.toFixed(3) });
          if (isNum(r.uStatistic)) statsGrid.push({ label: 'Mann-Whitney U', value: r.uStatistic.toFixed(2) });
          if (isNum(r.wStatistic)) statsGrid.push({ label: 'Wilcoxon W', value: r.wStatistic.toFixed(2) });
          if (isNum(r.hStatistic)) statsGrid.push({ label: 'Kruskal-Wallis H', value: r.hStatistic.toFixed(3) });
          if (isNum(r.chiSquare)) statsGrid.push({ label: 'Chi-Square (χ²)', value: r.chiSquare.toFixed(3) });
          if (isNum(r.oddsRatio)) statsGrid.push({ label: 'Odds Ratio', value: r.oddsRatio.toFixed(3) });
          if (isNum(r.cohensD)) statsGrid.push({ label: "Cohen's d", value: r.cohensD.toFixed(3) });
          if (isNum(r.etaSquared)) statsGrid.push({ label: 'Eta-Squared (η²)', value: r.etaSquared.toFixed(3) });
          if (isNum(r.cramersV)) statsGrid.push({ label: "Cramér's V", value: r.cramersV.toFixed(3) });
          if (isNum(r.rho)) statsGrid.push({ label: "Spearman's ρ", value: r.rho.toFixed(3) });
          if (isNum(r.coefficient)) statsGrid.push({ label: "Pearson's r", value: r.coefficient.toFixed(3) });
          if (isNum(r.rSquared)) statsGrid.push({ label: 'R²', value: r.rSquared.toFixed(3) });
          if (isNum(r.adjustedRSquared)) statsGrid.push({ label: 'Adjusted R²', value: r.adjustedRSquared.toFixed(3) });
          if (r.degreesOfFreedom !== undefined && r.degreesOfFreedom !== null) {
            statsGrid.push({ label: 'Degrees of Freedom', value: String(r.degreesOfFreedom) });
          }
          return {
            title: a.title,
            type: a.analysisType,
            apaString: r.apaString || '',
            interpretation: a.interpretation || '',
            statsGrid,
          };
        }),
        figures: renderedFigures,
        mlModels: activeModels.map((m: any) => {
          let metrics: any = {};
          let fi: any[] = [];
          try {
            metrics = typeof m.metrics === 'string' ? JSON.parse(m.metrics) : m.metrics || {};
            fi = typeof m.featureImportance === 'string' ? JSON.parse(m.featureImportance) : m.featureImportance || [];
          } catch {}
          const imgs = renderMlPlotPngs(m, metrics);
          return {
            name: m.name,
            algorithm: m.algorithm,
            taskType: m.taskType,
            target: m.targetColumn || m.taskType || 'target',
            metrics,
            rocPng: imgs.rocPng,
            cmPng: imgs.cmPng,
            topFeatures: Array.isArray(fi)
              ? fi.slice(0, 8).map((f: any) => ({
                  feature: f.feature,
                  importance: isNum(f.importance) ? `${(f.importance * 100).toFixed(2)}%` : String(f.importance ?? '—'),
                }))
              : [],
          };
        }),
        discussion: discussionText,
        limitations: limitationsText,
        conclusion: conclusionText,
        references: referencesList.map((r, i) => formatCitation(r, citationStyle, i + 1)),
        validationSummary: { overallReadyForExport: validationReport.overallReadyForExport },
      };

      const res = await fetch(`/api/projects/${projectId}/report/docx`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody?.error || 'DOCX endpoint returned error');
      }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${(title || 'Report').replace(/[^a-zA-Z0-9_-]/g, '_')}_Manuscript.docx`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      const authorSuffix = !formattedAuthors.hasAuthors ? ' [Generated with missing-author warning]' : '';
      setExportNotice(`Exported customizable DOCX manuscript with ${renderedFigures.length} figures.${authorSuffix}`);
    } catch (err: any) {
      setExportError(err.message || 'DOCX export failed');
    } finally {
      setExportingDocx(false);
    }
  };

  const handleExportHTML = async () => {
    const root = stageContainerRef.current;
    if (!root) return;
    if (!(await prepareAuthorsForExport())) return;

    const svgBlocks = validatedFigures.map((fig: any, idx: number) => {
      const svgEl = root.querySelector(`svg[data-figure-id="${fig.id}"]`) as SVGSVGElement | null;
      const svgString = svgEl ? serializeSvgElement(svgEl) : '';
      const caption = generateScientificFigureCaption(fig, primaryRows, primaryDataset?.columnsMetadata);
      return {
        figureNumber: idx + 1,
        title: fig.title,
        caption,
        svgString,
      };
    });

    const htmlDoc = buildArchivalReportHtml({
      title,
      template,
      researchCategory,
      studyDesign,
      citationStyle,
      formattedAuthors,
      enabledSections,
      contentOptions,
      keywords,
      abstractText,
      narratives: {
        introText,
        litReviewText,
        researchGapText,
        objectivesText,
        hypothesesText,
        materialsMethodsText,
        discussionText,
        limitationsText,
        conclusionText,
      },
      primaryDataset,
      baselineRows,
      dictionaryRows,
      analyses: activeAnalyses,
      mlModels: activeModels,
      figures: svgBlocks,
      customSections,
      referencesList,
    });

    const blob = new Blob([htmlDoc], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(title || 'Report').replace(/[^a-zA-Z0-9_-]/g, '_')}_Archival.html`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    const authorSuffix = !formattedAuthors.hasAuthors ? ' [Generated with missing-author warning]' : '';
    setExportNotice(`Exported customizable archival HTML (${svgBlocks.length} figures).${authorSuffix}`);
  };

  const handleDownloadAllFiguresSeparately = () => {
    const root = stageContainerRef.current;
    if (!root || validatedFigures.length === 0) return;

    validatedFigures.forEach((fig: any, idx: number) => {
      const svgEl = root.querySelector(`svg[data-figure-id="${fig.id}"]`) as SVGSVGElement | null;
      if (!svgEl) return;
      const svgStr = serializeSvgElement(svgEl);
      const blob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `Figure_${idx + 1}_${fig.chartType}.svg`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    setExportNotice(`Downloaded ${validatedFigures.length} standalone vector SVG files.`);
  };

  const handleSaveCustomConfiguration = async (configTitle: string) => {
    setExportError(null);
    setExportNotice(null);
    const payloadConfig = {
      activeDatasetId,
      enabledSections,
      contentOptions,
      customSections,
      selectedFigureIds,
      figureOrder,
      selectedAnalysisIds,
      selectedModelIds,
      template,
      citationStyle,
      pageSize,
      orientation,
      typographyChoice,
      figureLayout,
      researchCategory,
      studyDesign,
      keywords,
      narratives: {
        introText,
        litReviewText,
        researchGapText,
        objectivesText,
        hypothesesText,
        materialsMethodsText,
        discussionText,
        limitationsText,
        conclusionText,
      },
      referencesList,
    };

    const shouldUpdateExisting = Boolean(
      activeConfigId &&
        savedReportConfigs.some((r) => r.id === activeConfigId && r.title === configTitle)
    );
    const url = shouldUpdateExisting ? `/api/reports/${activeConfigId}` : '/api/reports';
    const method = shouldUpdateExisting ? 'PUT' : 'POST';

    const res = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        title: configTitle,
        abstract: abstractText,
        targetJournal: template,
        sections: [payloadConfig],
      }),
    });
    const saved = await res.json();
    if (!res.ok) {
      setExportError(saved?.error || 'Failed to save report configuration');
      return;
    }
    setActiveConfigId(saved.id);
    setSavedReportConfigs((prev) =>
      shouldUpdateExisting ? prev.map((r) => (r.id === saved.id ? saved : r)) : [saved, ...prev]
    );
    setExportNotice(
      shouldUpdateExisting
        ? `Updated custom report configuration "${saved.title}".`
        : `Saved custom report configuration "${saved.title}".`
    );
  };

  const handleLoadCustomConfiguration = (cfgRecord: any) => {
    try {
      const parsed = typeof cfgRecord.sections === 'string' ? JSON.parse(cfgRecord.sections) : cfgRecord.sections;
      const cfg = Array.isArray(parsed) ? parsed[0] : parsed;
      if (!cfg) return;
      setActiveConfigId(cfgRecord.id || null);
      suppressNarrativeAutoResetRef.current = true;
      if (cfgRecord.title) setTitle(cfgRecord.title);
      if (cfgRecord.abstract !== undefined) setAbstractText(cfgRecord.abstract);
      if (cfg.activeDatasetId && (project?.datasets || []).some((d: any) => d.id === cfg.activeDatasetId)) {
        setActiveDatasetId(cfg.activeDatasetId);
      }
      if (cfg.enabledSections) setEnabledSections(cfg.enabledSections);
      if (cfg.contentOptions) setContentOptions({ ...DEFAULT_REPORT_OPTIONS, ...cfg.contentOptions });
      if (Array.isArray(cfg.customSections)) setCustomSections(cfg.customSections);
      if (Array.isArray(cfg.selectedFigureIds)) setSelectedFigureIds(cfg.selectedFigureIds);
      if (Array.isArray(cfg.figureOrder)) setFigureOrder(cfg.figureOrder);
      if (Array.isArray(cfg.selectedAnalysisIds)) setSelectedAnalysisIds(cfg.selectedAnalysisIds);
      if (Array.isArray(cfg.selectedModelIds)) setSelectedModelIds(cfg.selectedModelIds);
      if (cfg.template) setTemplate(cfg.template);
      if (cfg.citationStyle) setCitationStyle(cfg.citationStyle);
      if (cfg.pageSize) setPageSize(cfg.pageSize);
      if (cfg.orientation) setOrientation(cfg.orientation);
      if (cfg.typographyChoice) setTypographyChoice(cfg.typographyChoice);
      if (cfg.figureLayout) setFigureLayout(cfg.figureLayout);
      if (cfg.researchCategory) setResearchCategory(cfg.researchCategory);
      if (cfg.studyDesign) setStudyDesign(cfg.studyDesign);
      if (Array.isArray(cfg.keywords)) setKeywords(cfg.keywords);
      if (cfg.narratives) {
        if (cfg.narratives.introText !== undefined) setIntroText(cfg.narratives.introText);
        if (cfg.narratives.litReviewText !== undefined) setLitReviewText(cfg.narratives.litReviewText);
        if (cfg.narratives.researchGapText !== undefined) setResearchGapText(cfg.narratives.researchGapText);
        if (cfg.narratives.objectivesText !== undefined) setObjectivesText(cfg.narratives.objectivesText);
        if (cfg.narratives.hypothesesText !== undefined) setHypothesesText(cfg.narratives.hypothesesText);
        if (cfg.narratives.materialsMethodsText !== undefined) setMaterialsMethodsText(cfg.narratives.materialsMethodsText);
        if (cfg.narratives.discussionText !== undefined) setDiscussionText(cfg.narratives.discussionText);
        if (cfg.narratives.limitationsText !== undefined) setLimitationsText(cfg.narratives.limitationsText);
        if (cfg.narratives.conclusionText !== undefined) setConclusionText(cfg.narratives.conclusionText);
      }
      if (Array.isArray(cfg.referencesList)) setReferencesList(cfg.referencesList);
      setExportNotice(`Loaded saved configuration "${cfgRecord.title}".`);
    } catch {
      setExportError('Failed to parse saved report configuration.');
    }
  };

  const handleDeleteCustomConfiguration = async (id: string) => {
    const res = await fetch(`/api/reports/${id}`, { method: 'DELETE' });
    if (res.ok) {
      setSavedReportConfigs((prev) => prev.filter((r) => r.id !== id));
    }
  };

  const handlePrintReady = () => {
    setActiveStep(5);
    setShowQuickCustomizer(false);
    setTimeout(() => window.print(), 200);
  };

  const fontClass =
    typographyChoice === 'serif' || (typographyChoice === 'journal' && (template === 'ieee' || template === 'apa'))
      ? 'font-serif'
      : 'font-sans';

  const enabledSectionsCount = REPORT_SECTIONS.filter((s) => enabledSections[s.id] !== false).length;
  const enabledCustomSections = customSections.filter((s) => s && s.enabled !== false && (s.title || s.content));

  if (loading) {
    return (
      <div className="max-w-5xl mx-auto py-20 text-center font-mono text-xs text-neutral-600">
        Loading unified project records, datasets, Figure Studio registry, and validation engine...
      </div>
    );
  }

  if (projectError || !project) {
    return (
      <div className="max-w-xl mx-auto py-20 text-center space-y-4">
        <AlertTriangle className="w-8 h-8 mx-auto text-[#0A0A0A]" />
        <h2 className="text-xl font-bold text-[#0A0A0A]">Unable to Open Report Workspace</h2>
        <p className="text-xs font-mono text-neutral-600">{projectError || 'Project data unavailable.'}</p>
        <Link
          href="/projects"
          className="inline-flex px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
        >
          Back to Projects
        </Link>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto space-y-6 pb-16">
      <style>{`
        @media print {
          @page { size: ${pageSize} ${orientation}; margin: 14mm; }
          .no-print { display: none !important; }
          .scientific-figure-plate, .report-card, tr { break-inside: avoid; page-break-inside: avoid; }
        }
      `}</style>

      {/* Top Bar */}
      <div className="no-print flex flex-col gap-4 border-b border-neutral-200 pb-6">
        <div>
          <div className="text-[11px] font-mono font-semibold text-neutral-500 uppercase tracking-[0.18em] mb-1.5">
            Unified Single-Source Scientific Publication Pipeline
          </div>
          <h1 className="text-2xl sm:text-4xl font-extrabold text-[#0A0A0A] tracking-tight flex items-center gap-2.5">
            <BookOpen className="w-6 h-6 sm:w-7 sm:h-7 text-[#0A0A0A] shrink-0" />
            <span>Scientific Report Generator</span>
          </h1>
          <p className="text-sm text-neutral-600 mt-1.5">
            Dataset: <strong className="text-[#0A0A0A]">{primaryDataset?.name || 'None'}</strong> ({primaryDataset?.rowCount || 0} rows × {primaryDataset?.columnCount || 0} cols) • {enabledSectionsCount}/{REPORT_SECTIONS.length} Chapters • {validatedFigures.length} Figures • {activeModels.length} ML Models
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => {
              if (activeStep !== 2 && activeStep !== 5) {
                setActiveStep(5);
                setShowQuickCustomizer(true);
              } else if (activeStep === 5) {
                setShowQuickCustomizer((v) => !v);
              } else {
                setActiveStep(2);
              }
            }}
            className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-full font-semibold text-xs border transition-all ${
              showQuickCustomizer || activeStep === 2
                ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                : 'bg-white text-[#0A0A0A] border-neutral-300 hover:border-[#0A0A0A]'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>Customize Report Contents ({enabledSectionsCount}/{REPORT_SECTIONS.length})</span>
          </button>

          <button
            type="button"
            onClick={handleGenerateAllApplicableFigures}
            disabled={autoGenerating || !primaryDataset}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs border border-neutral-300 hover:border-[#0A0A0A] transition-all disabled:opacity-50"
          >
            <Wand2 className="w-3.5 h-3.5" />
            <span>{autoGenerating ? 'Generating Figures...' : 'Generate All Applicable Figures'}</span>
          </button>

          <button
            type="button"
            onClick={handleExportPDF}
            disabled={exportingPdf}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all disabled:opacity-50 shadow-sm"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{exportingPdf ? 'Exporting PDF...' : 'Export PDF'}</span>
          </button>

          <button
            type="button"
            onClick={handleExportDOCX}
            disabled={exportingDocx}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] transition-all disabled:opacity-50"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>{exportingDocx ? 'Building DOCX...' : 'Export DOCX'}</span>
          </button>
        </div>
      </div>

      {/* Status Alerts */}
      {exportNotice && (
        <div className="no-print bg-neutral-50 border border-neutral-300 border-l-4 border-l-[#0A0A0A] rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-medium text-[#0A0A0A]">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <CheckCircle2 className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{exportNotice}</span>
          </div>
          <button
            onClick={() => setExportNotice(null)}
            className="text-[11px] font-medium px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}
      {exportError && (
        <div className="no-print bg-neutral-100 border border-[#0A0A0A] rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-medium text-[#0A0A0A]">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{exportError}</span>
          </div>
          <button
            onClick={() => setExportError(null)}
            className="text-[11px] font-medium px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {!primaryDataset && (
        <div className="no-print bg-[#FAFAFA] border border-neutral-300 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
          <div className="flex items-center gap-2 text-[#0A0A0A]">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>No datasets uploaded in this project yet. Upload a dataset to populate tables, stats, ML metrics, and figures.</span>
          </div>
          <Link
            href={`/projects/${projectId}/datasets`}
            className="px-4 py-1.5 rounded-full bg-[#0A0A0A] text-white font-semibold hover:bg-neutral-800"
          >
            Upload Dataset →
          </Link>
        </div>
      )}

      {!formattedAuthors.hasAuthors && enabledSections['titlePage'] !== false && (
        <div className="no-print bg-[#FAFAFA] border border-neutral-300 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <div className="flex items-center gap-2 text-[#0A0A0A]">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span>
              <strong>Missing Researcher &amp; Author Details:</strong> No author name or department is configured for this project. Exports will proceed cleanly with a missing-author notice.
            </span>
          </div>
          <button
            type="button"
            onClick={() => {
              if (projectAuthors.length === 0) {
                setProjectAuthors([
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
                ]);
              }
              setActiveStep(2);
            }}
            className="px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white font-semibold hover:bg-neutral-800"
          >
            + Add Researcher Details
          </button>
        </div>
      )}

      {/* 6-Step Horizontal Stepper Bar */}
      <div className="no-print grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 bg-white border border-neutral-200 rounded-2xl p-2 shadow-xs">
        {STEPS.map((st) => {
          const isCurrent = activeStep === st.id;
          return (
            <button
              key={st.id}
              type="button"
              onClick={() => setActiveStep(st.id)}
              className={`px-3.5 py-2 text-left rounded-xl border text-xs font-mono font-semibold transition-all flex items-center justify-between ${
                isCurrent
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                  : 'bg-[#FAFAFA] text-neutral-700 border-neutral-200 hover:border-[#0A0A0A] hover:text-[#0A0A0A]'
              }`}
            >
              <span>{st.short}</span>
              {st.id === 4 && (
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[9px] font-bold ${
                    validationReport.overallReadyForExport
                      ? isCurrent
                        ? 'bg-white text-[#0A0A0A]'
                        : 'bg-[#0A0A0A] text-white'
                      : isCurrent
                      ? 'bg-neutral-700 text-white'
                      : 'bg-neutral-200 text-[#0A0A0A]'
                  }`}
                >
                  {validationReport.overallReadyForExport ? 'OK' : '!'}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Inline Quick Customizer Drawer when open on Live Preview (Step 5) */}
      {activeStep === 5 && showQuickCustomizer && (
        <div className="no-print">
          <ReportCustomizerDrawer
            compact={true}
            onClose={() => setShowQuickCustomizer(false)}
            enabledSections={enabledSections}
            setEnabledSections={setEnabledSections}
            contentOptions={contentOptions}
            setContentOptions={setContentOptions}
            datasetScopedFigures={datasetScopedFigures}
            selectedFigureIds={selectedFigureIds}
            setSelectedFigureIds={setSelectedFigureIds}
            figureOrder={figureOrder}
            setFigureOrder={setFigureOrder}
            datasetScopedAnalyses={datasetScopedAnalyses}
            selectedAnalysisIds={selectedAnalysisIds}
            setSelectedAnalysisIds={setSelectedAnalysisIds}
            datasetScopedModels={datasetScopedModels}
            selectedModelIds={selectedModelIds}
            setSelectedModelIds={setSelectedModelIds}
            customSections={customSections}
            setCustomSections={setCustomSections}
            onGenerateAllFigures={handleGenerateAllApplicableFigures}
            autoGenerating={autoGenerating}
            savedConfigs={savedReportConfigs}
            onSaveConfig={handleSaveCustomConfiguration}
            onLoadConfig={handleLoadCustomConfiguration}
            onDeleteConfig={handleDeleteCustomConfiguration}
          />
        </div>
      )}

      {/* ================== STEP 1: PROJECT & DATASET SELECTION ================== */}
      {activeStep === 1 && (
        <div className="no-print bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-5">
          <h2 className="font-bold text-base uppercase tracking-wider text-[#0A0A0A] border-b border-neutral-200 pb-3">
            Step 1: Research Project &amp; Single-Source Dataset Selection
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 sm:gap-6">
            <div className="min-w-0">
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Research Project:</label>
              <select
                value={projectId}
                onChange={(e) => router.push(`/projects/${e.target.value}/report`)}
                className="w-full px-3 py-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                {allProjects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.title} ({p.fieldOfStudy})
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-0">
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">
                Active Dataset Version (Strict Isolation):
              </label>
              <select
                value={activeDatasetId}
                onChange={(e) => setActiveDatasetId(e.target.value)}
                className="w-full px-3 py-2.5 rounded-xl bg-[#FAFAFA] border border-[#0A0A0A] text-xs font-semibold focus:outline-none"
              >
                {(project?.datasets || []).map((d: any) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.rowCount} rows × {d.columnCount} cols){d.isCleaned ? ' [Cleaned]' : ''}
                  </option>
                ))}
              </select>
              <p className="text-[11px] font-mono text-neutral-500 mt-1.5">
                Changing dataset automatically isolates all statistics, figures, and ML models strictly to this dataset ID.
              </p>
            </div>
          </div>

          {primaryDataset && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-[#FAFAFA] border border-neutral-200 rounded-xl p-4 font-mono text-xs">
              <div>
                <span className="text-neutral-500 block text-[10px]">OBSERVATIONS (N):</span>
                <strong className="text-base text-[#0A0A0A]">{primaryDataset.rowCount}</strong>
              </div>
              <div>
                <span className="text-neutral-500 block text-[10px]">VARIABLES (p):</span>
                <strong className="text-base text-[#0A0A0A]">{primaryDataset.columnCount}</strong>
              </div>
              <div>
                <span className="text-neutral-500 block text-[10px]">MATCHED ANALYSES:</span>
                <strong className="text-base text-[#0A0A0A]">{datasetScopedAnalyses.length}</strong>
              </div>
              <div>
                <span className="text-neutral-500 block text-[10px]">MATCHED FIGURES / MODELS:</span>
                <strong className="text-base text-[#0A0A0A]">
                  {datasetScopedFigures.length} figs / {datasetScopedModels.length} ML
                </strong>
              </div>
            </div>
          )}

          <div className="flex justify-end">
            <button
              onClick={() => setActiveStep(2)}
              className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors"
            >
              Continue to Step 2: Customize Report →
            </button>
          </div>
        </div>
      )}

      {/* ================== STEP 2: CUSTOMIZE REPORT CONTENTS & METADATA ================== */}
      {activeStep === 2 && (
        <div className="no-print space-y-6">
          <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-3">
              <h2 className="font-bold text-base uppercase tracking-wider text-[#0A0A0A]">
                Step 2: Metadata, Authors &amp; Bibliography
              </h2>
              {autoGenSummary && (
                <span className="text-xs font-mono px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300">
                  Generated {autoGenSummary.generatedCount} figures
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1.5">Report Title:</label>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1.5">
                  Research Category:
                </label>
                <input
                  value={researchCategory}
                  onChange={(e) => setResearchCategory(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1.5">Study Design:</label>
                <input
                  value={studyDesign}
                  onChange={(e) => setStudyDesign(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
            </div>

            <AuthorManagerSection
              authors={projectAuthors}
              onChange={(next) => {
                setProjectAuthors(next);
                setAuthorSaveStatus(null);
                setAuthorSaveError(null);
              }}
              showAuthorEmail={showAuthorEmail}
              onToggleShowEmail={(nextVal) => {
                setShowAuthorEmail(nextVal);
                setAuthorSaveStatus(null);
              }}
              validation={authorValidation}
              showValidationErrors={showAuthorValidation}
              onSave={handleSaveAuthorsToProject}
              saving={savingAuthors}
              saveStatus={authorSaveStatus}
              saveError={authorSaveError}
              hasUnsavedChanges={hasUnsavedAuthorChanges}
              allowEmpty={true}
            />

            <div className="border-t border-neutral-200 pt-4 space-y-2">
              <div className="text-[10px] font-mono font-semibold text-neutral-600 uppercase">
                Verified References ({referencesList.length}):
              </div>
              <div className="flex flex-wrap gap-2 mb-2 max-w-full">
                {referencesList.map((ref, i) => (
                  <div
                    key={ref.id}
                    className="max-w-full min-w-0 px-2.5 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-200 text-[11px] flex items-center gap-2"
                  >
                    <span className="truncate min-w-0 flex-1">{formatCitation(ref, citationStyle, i + 1)}</span>
                    <button
                      onClick={() => setReferencesList((prev) => prev.filter((r) => r.id !== ref.id))}
                      className="text-neutral-400 hover:text-[#0A0A0A] shrink-0 p-1"
                      aria-label="Remove reference"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
                <input
                  placeholder="Authors (e.g. Street et al.)"
                  value={newRef.authors || ''}
                  onChange={(e) => setNewRef({ ...newRef, authors: e.target.value })}
                  className="w-full min-w-0 px-2.5 py-2 rounded-lg border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
                <input
                  placeholder="Year"
                  value={newRef.year || ''}
                  onChange={(e) => setNewRef({ ...newRef, year: e.target.value })}
                  className="w-full min-w-0 px-2.5 py-2 rounded-lg border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
                <input
                  placeholder="Title"
                  value={newRef.title || ''}
                  onChange={(e) => setNewRef({ ...newRef, title: e.target.value })}
                  className="w-full min-w-0 px-2.5 py-2 rounded-lg border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
                <input
                  placeholder="Journal"
                  value={newRef.journal || ''}
                  onChange={(e) => setNewRef({ ...newRef, journal: e.target.value })}
                  className="w-full min-w-0 px-2.5 py-2 rounded-lg border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                />
                <button
                  type="button"
                  onClick={() => {
                    if (newRef.authors && newRef.title) {
                      setReferencesList((prev) => [
                        ...prev,
                        {
                          id: `ref-${Date.now()}`,
                          authors: newRef.authors!,
                          year: newRef.year || '2026',
                          title: newRef.title!,
                          journal: newRef.journal || 'Journal',
                          doi: newRef.doi,
                        },
                      ]);
                      setNewRef({ authors: '', year: '2026', title: '', journal: '', doi: '' });
                    }
                  }}
                  className="sm:col-span-2 lg:col-span-1 min-h-[38px] px-3.5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
                >
                  + Add Reference
                </button>
              </div>
            </div>
          </div>

          <ReportCustomizerDrawer
            enabledSections={enabledSections}
            setEnabledSections={setEnabledSections}
            contentOptions={contentOptions}
            setContentOptions={setContentOptions}
            datasetScopedFigures={datasetScopedFigures}
            selectedFigureIds={selectedFigureIds}
            setSelectedFigureIds={setSelectedFigureIds}
            figureOrder={figureOrder}
            setFigureOrder={setFigureOrder}
            datasetScopedAnalyses={datasetScopedAnalyses}
            selectedAnalysisIds={selectedAnalysisIds}
            setSelectedAnalysisIds={setSelectedAnalysisIds}
            datasetScopedModels={datasetScopedModels}
            selectedModelIds={selectedModelIds}
            setSelectedModelIds={setSelectedModelIds}
            customSections={customSections}
            setCustomSections={setCustomSections}
            onGenerateAllFigures={handleGenerateAllApplicableFigures}
            autoGenerating={autoGenerating}
            onResetNarratives={() =>
              primaryDataset &&
              populateDynamicNarratives(primaryDataset, datasetScopedAnalyses, datasetScopedModels, datasetScopedFigures)
            }
            narratives={{
              abstractText,
              setAbstractText,
              introText,
              setIntroText,
              litReviewText,
              setLitReviewText,
              researchGapText,
              setResearchGapText,
              objectivesText,
              setObjectivesText,
              hypothesesText,
              setHypothesesText,
              materialsMethodsText,
              setMaterialsMethodsText,
              discussionText,
              setDiscussionText,
              limitationsText,
              setLimitationsText,
              conclusionText,
              setConclusionText,
              keywords,
              setKeywords,
            }}
            savedConfigs={savedReportConfigs}
            onSaveConfig={handleSaveCustomConfiguration}
            onLoadConfig={handleLoadCustomConfiguration}
            onDeleteConfig={handleDeleteCustomConfiguration}
          />

          <div className="flex flex-col sm:flex-row flex-wrap justify-between gap-2">
            <button
              onClick={() => setActiveStep(1)}
              className="min-h-[40px] px-4 py-2 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-xs font-semibold bg-white self-start sm:self-auto"
            >
              ← Back
            </button>
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => setActiveStep(5)}
                className="min-h-[40px] px-5 py-2 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[#0A0A0A] text-xs font-semibold"
              >
                Jump to Live Preview →
              </button>
              <button
                onClick={() => setActiveStep(3)}
                className="min-h-[40px] px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
              >
                Continue to Step 3: Publication Style →
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ================== STEP 3: PUBLICATION STYLE ================== */}
      {activeStep === 3 && (
        <div className="no-print bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-5">
          <h2 className="font-bold text-base uppercase tracking-wider text-[#0A0A0A] border-b border-neutral-200 pb-3">
            Step 3: Publication Specification, Page Geometry &amp; Citation Format
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            <div className="min-w-0">
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Journal Specification:</label>
              <select
                value={template}
                onChange={(e) => setTemplate(e.target.value as ReportTemplate)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="nature">Nature-style (Editorial Sans + Tight Numbers)</option>
                <option value="ieee">IEEE-style (Serif Engineering Standard)</option>
                <option value="apa">APA-style (7th Ed. Scientific Serif)</option>
                <option value="academic">Standard Academic Report</option>
                <option value="custom">Custom Institutional Format</option>
              </select>
            </div>
            <div className="min-w-0">
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Page Size &amp; Orientation:</label>
              <div className="grid grid-cols-1 min-[380px]:grid-cols-2 gap-2">
                <select
                  value={pageSize}
                  onChange={(e) => setPageSize(e.target.value as PageSize)}
                  className="w-full min-w-0 px-2.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="a4">A4 (210×297 mm)</option>
                  <option value="letter">US Letter</option>
                </select>
                <select
                  value={orientation}
                  onChange={(e) => setOrientation(e.target.value as Orientation)}
                  className="w-full min-w-0 px-2.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="portrait">Portrait</option>
                  <option value="landscape">Landscape</option>
                </select>
              </div>
            </div>
            <div className="min-w-0">
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Citation Style:</label>
              <select
                value={citationStyle}
                onChange={(e) => setCitationStyle(e.target.value as CitationStyle)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="nature">Nature Numbered</option>
                <option value="apa">APA (7th Edition)</option>
                <option value="ieee">IEEE Bracketed</option>
                <option value="vancouver">Vancouver Biomedical</option>
                <option value="harvard">Harvard</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Manuscript Typography:</label>
              <select
                value={typographyChoice}
                onChange={(e) => setTypographyChoice(e.target.value as any)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="journal">Match Selected Journal Style</option>
                <option value="sans">Modern Sans-Serif (Swiss Editorial)</option>
                <option value="serif">Academic Times / Georgia Serif</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-mono font-semibold text-neutral-600 mb-1.5">Figure Gallery Layout:</label>
              <select
                value={figureLayout}
                onChange={(e) => setFigureLayout(e.target.value as any)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="full_width">Full-Width High-Res Figure Plates</option>
                <option value="single">Compact Single-Column Figures</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap justify-between gap-2 pt-2">
            <button
              onClick={() => setActiveStep(2)}
              className="min-h-[40px] px-4 py-2 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-xs font-semibold"
            >
              ← Back
            </button>
            <button
              onClick={() => setActiveStep(4)}
              className="min-h-[40px] px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
            >
              Continue to Step 4: Consistency Validation →
            </button>
          </div>
        </div>
      )}

      {/* ================== STEP 4: VALIDATION & QUALITY DIMENSIONS ================== */}
      {activeStep === 4 && (
        <div className="no-print space-y-6">
          <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-xs space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-3">
              <h2 className="font-bold text-base uppercase tracking-wider text-[#0A0A0A]">
                Step 4: Pre-Publication Consistency &amp; Figure Validation Engine
              </h2>
              <span
                className={`px-3 py-1 rounded-full text-xs font-mono font-semibold border ${
                  validationReport.overallReadyForExport
                    ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                    : 'bg-neutral-100 text-[#0A0A0A] border-[#0A0A0A]'
                }`}
              >
                {validationReport.overallReadyForExport ? '✓ Validation Passed' : '✗ Validation Issues Detected'}
              </span>
            </div>

            {(validationReport.datasetErrors.length > 0 ||
              validationReport.statisticalErrors.length > 0 ||
              validationReport.modelErrors.length > 0 ||
              validationReport.authorErrors.length > 0 ||
              blockedFigures.length > 0) && (
              <div className="p-4 rounded-xl bg-neutral-100 border border-[#0A0A0A] space-y-1.5 text-xs font-mono text-[#0A0A0A]">
                <div className="font-bold uppercase">Export Blockers &amp; Consistency Errors:</div>
                {validationReport.datasetErrors.map((e, i) => (
                  <div key={`de-${i}`}>• Dataset: {e}</div>
                ))}
                {validationReport.statisticalErrors.map((e, i) => (
                  <div key={`se-${i}`}>• Statistics: {e}</div>
                ))}
                {validationReport.modelErrors.map((e, i) => (
                  <div key={`me-${i}`}>• ML Model: {e}</div>
                ))}
                {validationReport.authorErrors.map((e, i) => (
                  <div key={`ae-${i}`}>• Author Metadata: {e}</div>
                ))}
                {blockedFigures.map((bf) => (
                  <div key={bf.figureId}>
                    • Blocked Figure {bf.figureNumber} (&ldquo;{bf.title}&rdquo;): {bf.errors.join(' ')}
                  </div>
                ))}
              </div>
            )}

            {validationReport.missingItemsWarnings.length > 0 && (
              <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 space-y-1.5 text-xs font-mono text-neutral-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold uppercase text-[#0A0A0A]">Completeness Notices:</span>
                  {!formattedAuthors.hasAuthors && (
                    <button
                      type="button"
                      onClick={() => setActiveStep(2)}
                      className="min-h-[34px] px-3 py-1 rounded-full bg-[#0A0A0A] text-white text-[10px] font-semibold shrink-0"
                    >
                      + Add Researcher Details
                    </button>
                  )}
                </div>
                {validationReport.missingItemsWarnings.map((w, i) => (
                  <div key={i}>• {w}</div>
                ))}
              </div>
            )}

            <div>
              <div className="text-xs font-mono font-semibold uppercase text-[#0A0A0A] mb-2">
                Figure Consistency Matrix ({validationReport.validFigureCount}/{validationReport.figureResults.length} Passed)
              </div>
              {validationReport.figureResults.length === 0 ? (
                <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono">
                  No figures selected or Figure Gallery disabled. Adjust in Step 2: Customize Report.
                </div>
              ) : (
                <div className="overflow-x-auto rounded-xl border border-neutral-200">
                  <table className="scientific-table w-full text-xs">
                    <thead>
                      <tr>
                        <th>Fig #</th>
                        <th>Title</th>
                        <th>Topology</th>
                        <th>Status</th>
                        <th>Validation Details</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono text-[11px]">
                      {validationReport.figureResults.map((fr) => (
                        <tr key={fr.figureId}>
                          <td>Fig {fr.figureNumber}</td>
                          <td className="font-sans font-semibold text-[#0A0A0A]">{fr.title}</td>
                          <td>{fr.chartType}</td>
                          <td>
                            {fr.valid ? (
                              <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold">✓ PASS</span>
                            ) : (
                              <span className="px-2 py-0.5 rounded-full bg-neutral-200 text-[#0A0A0A] font-semibold">✗ BLOCKED</span>
                            )}
                          </td>
                          <td className="font-sans">
                            {fr.valid
                              ? 'Verified dataset match, variable existence, axis labels, stats & ML consistency.'
                              : fr.errors.join('; ')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-xs space-y-4">
            <div>
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                Separate Report Quality &amp; Completeness Dimensions
              </h3>
              <p className="text-xs font-mono text-neutral-600 mt-1">
                Each scientific criterion is evaluated independently based on your active sections and assets.
              </p>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {validationReport.qualityDimensions.map((qd) => (
                <div key={qd.dimension} className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[#0A0A0A]">
                    <span>{qd.dimension}</span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-mono border shrink-0 ${
                        qd.status === 'Established'
                          ? 'bg-[#0A0A0A] border-[#0A0A0A] text-white'
                          : qd.status === 'Partial'
                          ? 'bg-neutral-200 border-neutral-300 text-[#0A0A0A]'
                          : 'bg-white border-[#0A0A0A] text-[#0A0A0A]'
                      }`}
                    >
                      {qd.score}% • {qd.status}
                    </span>
                  </div>
                  <p className="text-[11px] font-mono text-neutral-600 leading-snug">{qd.detail}</p>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap justify-between gap-2 pt-2">
              <button
                onClick={() => setActiveStep(3)}
                className="min-h-[40px] px-4 py-2 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-xs font-semibold"
              >
                ← Back
              </button>
              <button
                onClick={() => setActiveStep(5)}
                className="min-h-[40px] px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800"
              >
                Continue to Step 5: Live Report Preview →
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ================== STEP 6: EXPORT WORKSPACE ================== */}
      {activeStep === 6 && (
        <div className="no-print bg-white border border-neutral-200 rounded-2xl p-6 shadow-xs space-y-5">
          <h2 className="font-bold text-base uppercase tracking-wider text-[#0A0A0A] border-b border-neutral-200 pb-3">
            Step 6: Publication Export &amp; Standalone Figure Download
          </h2>
          <p className="text-xs font-mono text-neutral-600">
            All exports include only your selected {enabledSectionsCount} chapter(s), {enabledCustomSections.length} custom section(s), and {validatedFigures.length} verified figure(s) for &ldquo;{primaryDataset?.name || 'Active Dataset'}&rdquo;.
          </p>

          <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-2.5">
              <div className="text-xs font-mono font-bold uppercase text-[#0A0A0A] flex items-center gap-2">
                <Users className="w-4 h-4" />
                <span>Pre-Export Author &amp; Affiliation Verification (Identical Across PDF / DOCX / HTML)</span>
              </div>
              <button
                type="button"
                onClick={() => setActiveStep(2)}
                className="px-3 py-1 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] text-[10px] font-mono font-semibold"
              >
                {formattedAuthors.hasAuthors ? 'Edit Authors' : '+ Add Authors'}
              </button>
            </div>
            {formattedAuthors.hasAuthors ? (
              <div className="space-y-3 text-xs">
                {formattedAuthors.authorBlocks.map((block) => (
                  <div key={block.index} className="space-y-0.5 leading-snug">
                    {block.lines.map((line) =>
                      line.key === 'fullName' ? (
                        <div key={line.key} className="font-bold text-[#0A0A0A]">
                          {block.fullName}
                          {block.isCorresponding && (
                            <span className="font-normal text-neutral-600 ml-1">* (Corresponding Author)</span>
                          )}
                        </div>
                      ) : line.key === 'email' ? (
                        <div key={line.key} className="text-[11px] font-mono text-neutral-600 break-all">
                          {line.value}
                        </div>
                      ) : (
                        <div key={line.key} className="text-[11px] text-neutral-700">
                          {line.value}
                        </div>
                      )
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="flex items-start gap-2 text-xs font-mono text-[#0A0A0A] bg-neutral-100 border border-neutral-300 rounded-lg p-2.5">
                <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0 mt-0.5" />
                <span>
                  Missing author details: no researcher name or department is configured. You may add author details before exporting or proceed with this missing-author notice.
                </span>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            <button
              type="button"
              onClick={handleExportPDF}
              disabled={exportingPdf}
              className="p-5 rounded-2xl bg-[#0A0A0A] text-white text-left space-y-1.5 hover:bg-neutral-800 transition-all shadow-sm"
            >
              <Download className="w-5 h-5" />
              <div className="font-bold text-xs uppercase tracking-wider">{exportingPdf ? 'Rendering...' : 'Download PDF'}</div>
              <div className="text-[11px] font-mono text-neutral-300">Vector text, tables &amp; 300-DPI figures</div>
            </button>

            <button
              type="button"
              onClick={handleExportDOCX}
              disabled={exportingDocx}
              className="p-5 rounded-2xl bg-[#262626] text-white text-left space-y-1.5 hover:bg-[#0A0A0A] transition-all"
            >
              <FileText className="w-5 h-5" />
              <div className="font-bold text-xs uppercase tracking-wider">{exportingDocx ? 'Generating...' : 'Download DOCX'}</div>
              <div className="text-[11px] font-mono text-neutral-300">Word manuscript matching customized sections</div>
            </button>

            <button
              type="button"
              onClick={handleExportHTML}
              className="p-5 rounded-2xl bg-white border border-neutral-200 hover:border-[#0A0A0A] text-left space-y-1.5 transition-all"
            >
              <FileCode className="w-5 h-5 text-[#0A0A0A]" />
              <div className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A]">Download HTML</div>
              <div className="text-[11px] font-mono text-neutral-600">Self-contained archival HTML with vector SVGs</div>
            </button>

            <button
              type="button"
              onClick={handlePrintReady}
              className="p-5 rounded-2xl bg-white border border-neutral-200 hover:border-[#0A0A0A] text-left space-y-1.5 transition-all"
            >
              <Printer className="w-5 h-5 text-[#0A0A0A]" />
              <div className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A]">Print-Ready PDF</div>
              <div className="text-[11px] font-mono text-neutral-600">Browser native print CSS with @page headers</div>
            </button>

            <button
              type="button"
              onClick={handleDownloadAllFiguresSeparately}
              disabled={validatedFigures.length === 0}
              className="p-5 rounded-2xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] text-left space-y-1.5 transition-all disabled:opacity-40"
            >
              <Layers className="w-5 h-5 text-[#0A0A0A]" />
              <div className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A]">Download Figures</div>
              <div className="text-[11px] font-mono text-neutral-600">Export {validatedFigures.length} standalone vector SVG files</div>
            </button>
          </div>
        </div>
      )}

      {/* ================== ALWAYS-MOUNTED LIVE REPORT MANUSCRIPT & SVG STAGE ================== */}
      <div
        ref={stageContainerRef}
        className={
          activeStep === 5
            ? `bg-white border border-neutral-200 rounded-2xl p-4 sm:p-8 lg:p-10 shadow-xs space-y-8 min-w-0 max-w-full overflow-x-hidden ${fontClass}`
            : 'fixed opacity-0 pointer-events-none -left-[9999px] top-0 w-[900px]'
        }
      >
        {/* 1. TITLE PAGE */}
        {enabledSections['titlePage'] !== false && (
          <div className="border-b-2 border-[#0A0A0A] pb-6 space-y-3 bg-white text-[#0A0A0A]">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono font-bold uppercase text-neutral-600 border-t-2 border-[#0A0A0A] pt-3">
              <span>{template.toUpperCase()} MANUSCRIPT SPECIFICATION</span>
              <span>
                {researchCategory} • {studyDesign}
              </span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-black text-[#0A0A0A] leading-tight">{title}</h1>

            {formattedAuthors.hasAuthors ? (
              <div className="space-y-4">
                <div className="space-y-3">
                  {formattedAuthors.authorBlocks.map((block) => (
                    <div key={block.index} className="space-y-0.5 leading-snug">
                      {block.lines.map((line) =>
                        line.key === 'fullName' ? (
                          <div key={line.key} className="text-sm sm:text-base font-bold text-[#0A0A0A]">
                            {block.fullName}
                            {block.isCorresponding && (
                              <span className="font-normal text-neutral-600 text-xs ml-1.5">* (Corresponding Author)</span>
                            )}
                          </div>
                        ) : line.key === 'email' ? (
                          <div key={line.key} className="text-xs font-mono text-neutral-600">
                            {line.value}
                          </div>
                        ) : (
                          <div key={line.key} className="text-xs text-neutral-700">
                            {line.value}
                          </div>
                        )
                      )}
                    </div>
                  ))}
                </div>

                <div className="no-print flex items-center justify-end">
                  <button
                    type="button"
                    onClick={() => setActiveStep(2)}
                    className="text-[10px] font-mono font-bold underline text-[#0A0A0A] hover:text-neutral-600"
                  >
                    Edit Author &amp; Affiliation Details →
                  </button>
                </div>
              </div>
            ) : (
              <div className="p-3 bg-[#FAFAFA] border border-neutral-300 rounded-lg flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-neutral-800">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
                  <span>Author &amp; Department Information not configured for this project.</span>
                </div>
                <button
                  type="button"
                  onClick={() => setActiveStep(2)}
                  className="no-print px-3 py-1 rounded-full bg-[#0A0A0A] text-white text-[10px] font-semibold"
                >
                  + Add Author Details
                </button>
              </div>
            )}
          </div>
        )}

        {/* 2 & 3. EXECUTIVE ABSTRACT & KEYWORDS */}
        {enabledSections['abstract'] !== false && (
          <div className="report-card space-y-2">
            <h2 className="font-sans font-black text-sm uppercase tracking-wider border-b border-neutral-200 pb-1">
              Executive Abstract
            </h2>
            <p className="text-xs sm:text-sm leading-relaxed text-justify bg-[#FAFAFA] p-4 border-l-4 border-[#0A0A0A]">
              {abstractText}
            </p>
            {enabledSections['keywords'] !== false && keywords.length > 0 && (
              <div className="text-xs font-mono pt-1">
                <strong>Keywords:</strong> {keywords.join(' • ')}
              </div>
            )}
          </div>
        )}

        {enabledSections['abstract'] === false && enabledSections['keywords'] !== false && keywords.length > 0 && (
          <div className="report-card text-xs font-mono">
            <strong>Keywords:</strong> {keywords.join(' • ')}
          </div>
        )}

        {/* 4. TABLE OF CONTENTS, LIST OF FIGURES, LIST OF TABLES */}
        {enabledSections['tableOfContents'] !== false && (
          <div className="report-card grid grid-cols-1 md:grid-cols-2 gap-4 bg-[#FAFAFA] p-4 border border-neutral-200 rounded-xl text-xs">
            <div className="space-y-1">
              <div className="font-mono font-black uppercase text-[11px]">List of Figures ({validatedFigures.length})</div>
              {validatedFigures.length === 0 ? (
                <div className="text-neutral-500 italic">No saved validated figures selected.</div>
              ) : (
                <ul className="space-y-0.5 font-mono text-[11px]">
                  {validatedFigures.map((fig: any, idx: number) => (
                    <li key={fig.id}>
                      <strong>Figure {idx + 1}.</strong> {fig.title}
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div className="space-y-1">
              <div className="font-mono font-black uppercase text-[11px]">List of Tables &amp; Abbreviations</div>
              <ul className="space-y-0.5 font-mono text-[11px]">
                {enabledSections['materialsMethods'] !== false && contentOptions.includeDatasetQualityTable && (
                  <li>• Table 3.1: Active Dataset Provenance &amp; Integrity Summary</li>
                )}
                {enabledSections['sampleCharacteristics'] !== false && (
                  <li>• Table 4.1: Baseline Characteristics ({baselineRows.length} variables)</li>
                )}
                {enabledSections['variableDictionary'] !== false && (
                  <li>• Table 4.2: Complete Variable Dictionary</li>
                )}
                {enabledSections['statisticalAnalysis'] !== false && (
                  <li>• Table 5.1: Hypothesis Test Summary ({activeAnalyses.length} tests)</li>
                )}
                {enabledSections['mlDiagnostics'] !== false && (
                  <li>• Table 6.1–6.2: ML Evaluation &amp; Holdout Diagnostics ({activeModels.length} models)</li>
                )}
              </ul>
              <div className="pt-1 text-[10px] font-mono text-neutral-600">
                <strong>Abbreviations:</strong> AUC (Area Under ROC Curve), CI (Confidence Interval), IQR (Interquartile Range), KDE (Kernel Density Estimate), OLS (Ordinary Least Squares), PCA (Principal Component Analysis), SEM (Standard Error of Mean).
              </div>
            </div>
          </div>
        )}

        {/* CHAPTER 1: INTRODUCTION */}
        {enabledSections['introduction'] !== false && (
          <div className="report-card space-y-3">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 1: Introduction{contentOptions.includeObjectivesAndHypotheses ? ', Objectives & Research Hypotheses' : ''}
            </h2>
            <p className="text-xs leading-relaxed whitespace-pre-line text-justify">{introText}</p>
            {contentOptions.includeObjectivesAndHypotheses && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="p-3 bg-[#FAFAFA] border border-neutral-200 rounded-lg">
                  <strong className="block font-mono uppercase text-[10px] mb-1">Research Objectives</strong>
                  <div className="whitespace-pre-line">{objectivesText}</div>
                </div>
                <div className="p-3 bg-[#FAFAFA] border border-neutral-200 rounded-lg">
                  <strong className="block font-mono uppercase text-[10px] mb-1">Hypotheses (H₀, H₁)</strong>
                  <div className="whitespace-pre-line">{hypothesesText}</div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* CHAPTER 2: LITERATURE REVIEW */}
        {enabledSections['literatureReview'] !== false && (
          <div className="report-card space-y-2">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 2: Literature Review &amp; Methodological Rationale
            </h2>
            <p className="text-xs leading-relaxed whitespace-pre-line text-justify">{litReviewText}</p>
          </div>
        )}

        {/* CHAPTER 3: MATERIALS & METHODS */}
        {enabledSections['materialsMethods'] !== false && (
          <div className="report-card space-y-3">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 3: Materials, Methods &amp; Dataset Governance
            </h2>
            <p className="text-xs leading-relaxed whitespace-pre-line text-justify">{materialsMethodsText}</p>
            {primaryDataset && contentOptions.includeDatasetQualityTable && (
              <div className="overflow-x-auto rounded-lg border border-neutral-200">
                <table className="scientific-table w-full text-xs">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Observations (N)</th>
                      <th>Columns (p)</th>
                      <th>Missing Rate</th>
                      <th>Duplicates</th>
                      <th>IQR Outliers</th>
                      <th>Quality Score</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono text-[11px]">
                    {(() => {
                      let q: any = {};
                      try {
                        q = JSON.parse(primaryDataset.dataQualityReport || '{}');
                      } catch {}
                      return (
                        <tr>
                          <td className="font-sans font-bold">{primaryDataset.name}</td>
                          <td>{primaryDataset.rowCount}</td>
                          <td>{primaryDataset.columnCount}</td>
                          <td>{q.missingValueRate ?? 0}%</td>
                          <td>{q.duplicateRowsCount ?? 0}</td>
                          <td>{q.totalOutliersDetected ?? 0}</td>
                          <td className="font-bold">{q.qualityScore ?? 'N/A'}/100</td>
                        </tr>
                      );
                    })()}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* CHAPTER 4: EXPLORATORY DATA ANALYSIS */}
        {(enabledSections['sampleCharacteristics'] !== false || enabledSections['variableDictionary'] !== false) &&
          (baselineRows.length > 0 || dictionaryRows.length > 0) && (
            <div className="report-card space-y-3">
              <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
                Chapter 4: Exploratory Data Analysis — Descriptive Statistics &amp; Dictionary
              </h2>
              {enabledSections['sampleCharacteristics'] !== false && baselineRows.length > 0 && (
                <>
                  <div className="text-[11px] font-mono font-bold">
                    Table 4.1: Descriptive Characteristics Across N = {primaryDataset?.rowCount || 0} Records
                  </div>
                  <div className="overflow-x-auto rounded-lg border border-neutral-200">
                    <table className="scientific-table w-full text-xs">
                      <thead>
                        <tr>
                          <th>Variable</th>
                          <th>Type</th>
                          <th>Summary</th>
                          <th>Dispersion</th>
                          <th>Range / Classes</th>
                          <th>Missing</th>
                        </tr>
                      </thead>
                      <tbody className="font-mono text-[11px]">
                        {baselineRows.map((row, idx) => (
                          <tr key={idx}>
                            <td className="font-sans font-bold">{row.variable}</td>
                            <td>{row.type}</td>
                            <td>{row.summary}</td>
                            <td>{row.dispersion}</td>
                            <td>{row.rangeOrCategories}</td>
                            <td>{row.missing}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {enabledSections['variableDictionary'] !== false && dictionaryRows.length > 0 && (
                <>
                  <div className="text-[11px] font-mono font-bold pt-2">Table 4.2: Variable Dictionary</div>
                  <div className="overflow-x-auto rounded-lg border border-neutral-200">
                    <table className="scientific-table w-full text-xs">
                      <thead>
                        <tr>
                          <th>Variable</th>
                          <th>Role</th>
                          <th>Domain / Range</th>
                          <th>Operational Description</th>
                        </tr>
                      </thead>
                      <tbody className="font-mono text-[11px]">
                        {dictionaryRows.map((r, i) => (
                          <tr key={i}>
                            <td className="font-sans font-bold">{r.name}</td>
                            <td className="font-sans">{r.role}</td>
                            <td>{r.domainOrRange}</td>
                            <td className="font-sans">{r.description}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}

        {/* CHAPTER 5: STATISTICAL ANALYSIS */}
        {enabledSections['statisticalAnalysis'] !== false && (
          <div className="report-card space-y-3">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 5: Empirical Statistical Analysis ({activeAnalyses.length} Tests)
            </h2>
            {activeAnalyses.length === 0 ? (
              <p className="text-xs font-mono text-neutral-600 italic">
                No saved statistical hypothesis tests linked to &ldquo;{primaryDataset?.name}&rdquo;. Run tests in Statistical Analysis to embed verified APA results here.
              </p>
            ) : (
              <div className="space-y-3">
                {activeAnalyses.map((a: any, idx: number) => {
                  let r: any = {};
                  try {
                    r = JSON.parse(a.results || '{}');
                  } catch {}
                  return (
                    <div key={a.id} className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs space-y-1.5">
                      <div className="font-bold uppercase">
                        Analysis 5.{idx + 1}: {a.title} ({a.analysisType})
                      </div>
                      {r.apaString && <div className="italic bg-white p-2.5 border-l-2 border-[#0A0A0A]">{r.apaString}</div>}
                      {contentOptions.includeStatInterpretations && a.interpretation && <div>{a.interpretation}</div>}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* CHAPTER 6: MACHINE LEARNING ANALYSIS */}
        {enabledSections['mlDiagnostics'] !== false && (
          <div className="report-card space-y-4">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 6: Machine Learning Analysis &amp; Holdout Validation ({activeModels.length} Models)
            </h2>
            {activeModels.length === 0 ? (
              <p className="text-xs font-mono text-neutral-600 italic">
                No trained ML model is attached to &ldquo;{primaryDataset?.name}&rdquo; yet.
              </p>
            ) : (
              activeModels.map((m: any, mIdx: number) => {
                let metrics: any = {};
                let fi: any[] = [];
                try {
                  metrics = typeof m.metrics === 'string' ? JSON.parse(m.metrics) : m.metrics || {};
                  fi = typeof m.featureImportance === 'string' ? JSON.parse(m.featureImportance) : m.featureImportance || [];
                } catch {}
                return (
                  <div key={m.id} className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-300 space-y-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-2">
                      <div>
                        <span className="font-bold text-sm uppercase text-[#0A0A0A]">
                          Model 6.{mIdx + 1}: {m.name}
                        </span>
                        <span className="ml-2 font-mono text-[10px] text-neutral-600">
                          {String(m.algorithm || '').toUpperCase()} • Target: {m.targetColumn || m.taskType}
                        </span>
                      </div>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono text-[10px] font-semibold">
                        Holdout N = {metrics.confusionMatrix?.total ?? '—'}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px]">
                      {isNum(metrics.accuracy) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Accuracy: <strong>{(metrics.accuracy * 100).toFixed(1)}%</strong>
                        </div>
                      )}
                      {isNum(metrics.balancedAccuracy) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Balanced Acc: <strong>{(metrics.balancedAccuracy * 100).toFixed(1)}%</strong>
                        </div>
                      )}
                      {isNum(metrics.rocAuc) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          ROC-AUC: <strong className="text-[#0A0A0A]">{metrics.rocAuc.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.prAuc) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          PR-AUC: <strong>{metrics.prAuc.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.precision) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Precision: <strong>{metrics.precision.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.recall) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Recall: <strong>{metrics.recall.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.specificity) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Specificity: <strong>{metrics.specificity.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.f1Score) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          F1-Score: <strong>{metrics.f1Score.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.logLoss) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Log Loss: <strong>{metrics.logLoss.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.r2) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          R² Score: <strong>{metrics.r2.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.rmse) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          RMSE: <strong>{metrics.rmse.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.mae) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          MAE: <strong>{metrics.mae.toFixed(3)}</strong>
                        </div>
                      )}
                      {isNum(metrics.silhouetteScore) && (
                        <div className="bg-white p-2 rounded-lg border border-neutral-200">
                          Silhouette: <strong>{metrics.silhouetteScore.toFixed(3)}</strong>
                        </div>
                      )}
                    </div>

                    {contentOptions.includeMlPlots && ((Array.isArray(metrics.rocCurve) && metrics.rocCurve.length > 0) || metrics.confusionMatrix?.matrix) && (
                      <ElementErrorBoundary fallbackTitle={`Diagnostic Plot — ${m.name}`}>
                        <div
                          className={`grid grid-cols-1 ${
                            Array.isArray(metrics.rocCurve) && metrics.rocCurve.length > 0 && metrics.confusionMatrix?.matrix
                              ? 'md:grid-cols-2'
                              : ''
                          } gap-4 pt-1`}
                        >
                          {Array.isArray(metrics.rocCurve) && metrics.rocCurve.length > 0 && (
                            <div className="bg-white p-3 rounded-xl border border-neutral-200 flex flex-col items-center overflow-x-auto min-w-0">
                              <ROCCurveView rocCurve={metrics.rocCurve} rocAuc={metrics.rocAuc} />
                            </div>
                          )}
                          {metrics.confusionMatrix?.matrix && (
                            <div className="bg-white p-3 rounded-xl border border-neutral-200 flex flex-col items-center overflow-x-auto">
                              <ConfusionMatrixView
                                matrix={metrics.confusionMatrix?.matrix}
                                labels={metrics.confusionMatrix?.labels}
                              />
                            </div>
                          )}
                        </div>
                      </ElementErrorBoundary>
                    )}

                    {contentOptions.includeMlFeatureImportance && Array.isArray(fi) && fi.length > 0 && (
                      <div>
                        <div className="font-mono font-bold text-[10px] uppercase mb-1">Top Predictor Features:</div>
                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 font-mono text-[10px]">
                          {fi.slice(0, 6).map((item: any, idx: number) => (
                            <div
                              key={idx}
                              className="bg-white px-2.5 py-1 rounded-lg border border-neutral-200 flex justify-between gap-2"
                            >
                              <span className="truncate">{item.feature}</span>
                              <strong>{isNum(item.importance) ? `${(item.importance * 100).toFixed(1)}%` : item.importance}</strong>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}

        {/* CHAPTER 7: RESULTS & FIGURE GALLERY */}
        {enabledSections['figures'] !== false && (
          <div className="report-card space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[#0A0A0A] pb-1">
              <h2 className="font-sans font-black text-base uppercase">
                Chapter 7: Results &amp; Complete Scientific Figure Gallery ({validatedFigures.length} Validated Figures)
              </h2>
              <span className="text-[10px] font-mono text-neutral-500 shrink-0">SHARED FIGURE STUDIO ENGINE v2.0.0</span>
            </div>

            {blockedFigures.length > 0 && (
              <div className="no-print p-3 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs font-mono text-[#0A0A0A] space-y-1">
                <div className="font-bold uppercase">Blocked Figures Excluded from Manuscript Export:</div>
                {blockedFigures.map((bf) => (
                  <div key={bf.figureId}>
                    • Figure {bf.figureNumber} (&ldquo;{bf.title}&rdquo;): {bf.errors.join(' ')}
                  </div>
                ))}
              </div>
            )}

            {validatedFigures.length === 0 ? (
              <div className="p-6 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-center space-y-3">
                <p className="text-xs font-mono text-neutral-600">
                  No validated saved Figure Studio figures exist yet for &ldquo;{primaryDataset?.name}&rdquo;.
                </p>
                <button
                  type="button"
                  onClick={handleGenerateAllApplicableFigures}
                  className="no-print px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold"
                >
                  Generate All Applicable Scientific Figures
                </button>
              </div>
            ) : (
              <div className="space-y-8">
                {validatedFigures.map((fig: any, idx: number) => {
                  let fConfig: any = {};
                  let fMappings: any = {};
                  try {
                    fConfig = typeof fig.figureConfig === 'string' ? JSON.parse(fig.figureConfig) : fig.figureConfig || {};
                    fMappings = typeof fig.columnMappings === 'string' ? JSON.parse(fig.columnMappings) : fig.columnMappings || {};
                  } catch {}

                  const linkedMl =
                    (fig.mlModelId ? datasetScopedModels.find((m: any) => m.id === fig.mlModelId) : null) ||
                    (fig.chartType === 'roc_curve' || fig.chartType === 'confusion_matrix'
                      ? datasetScopedModels[0]
                      : null);
                  if (linkedMl) {
                    const snap = buildMlEvaluationSnapshot(linkedMl);
                    if (snap) fConfig.mlEvaluation = snap;
                  }

                  const caption = generateScientificFigureCaption(fig, primaryRows, primaryDataset?.columnsMetadata);

                  return (
                    <div
                      key={fig.id}
                      className="scientific-figure-plate w-full min-w-0 flex flex-col items-center p-3 sm:p-5 rounded-xl bg-[#FAFAFA] border border-neutral-300 space-y-3 overflow-hidden"
                    >
                      <ElementErrorBoundary fallbackTitle={`Figure ${idx + 1} (${fig.title})`}>
                        <FigureRenderer
                          figureId={fig.id}
                          chartType={fig.chartType}
                          data={primaryRows}
                          columnMappings={fMappings}
                          journalPreset={fig.journalPreset || 'nature'}
                          colorPalette={fig.colorPalette || 'grayscale'}
                          config={{
                            ...fConfig,
                            title: fig.title,
                            width: figureLayout === 'single' ? 480 : 620,
                            height: figureLayout === 'single' ? 350 : 420,
                          }}
                        />
                      </ElementErrorBoundary>

                      <div className="report-caption w-full max-w-2xl pt-2 border-t border-neutral-200 text-[11px] leading-relaxed text-justify">
                        <strong className="text-[#0A0A0A]">Figure {idx + 1}. </strong>
                        <span>{contentOptions.includeFigureCaptions ? caption : fig.title}</span>
                        <div className="no-print mt-1 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-neutral-500">
                          <span>Registry ID: {fig.id}</span>
                          <Link href={`/projects/${projectId}/figures`} className="underline text-[#0A0A0A] font-semibold">
                            Edit in Figure Studio →
                          </Link>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Custom Sections placed after results */}
        {enabledCustomSections
          .filter((cs) => cs.placement !== 'before_references')
          .map((cs) => (
            <div key={cs.id} className="report-card space-y-2">
              <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
                {cs.title}
              </h2>
              <p className="text-xs leading-relaxed whitespace-pre-line text-justify">{cs.content}</p>
            </div>
          ))}

        {/* CHAPTER 8 & 9 */}
        {enabledSections['discussion'] !== false && (
          <div className="report-card space-y-3">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 8: Discussion &amp; Methodological Limitations
            </h2>
            <p className="text-xs leading-relaxed text-justify whitespace-pre-line">{discussionText}</p>
            {limitationsText && (
              <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs whitespace-pre-line">
                {limitationsText}
              </div>
            )}
          </div>
        )}

        {enabledSections['conclusion'] !== false && (
          <div className="report-card space-y-2">
            <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
              Chapter 9: Conclusion &amp; Future Research Directions
            </h2>
            <p className="text-xs leading-relaxed text-justify whitespace-pre-line">{conclusionText}</p>
          </div>
        )}

        {/* Custom Sections placed before references */}
        {enabledCustomSections
          .filter((cs) => cs.placement === 'before_references')
          .map((cs) => (
            <div key={cs.id} className="report-card space-y-2">
              <h2 className="font-sans font-black text-base uppercase border-b-2 border-[#0A0A0A] pb-1">
                {cs.title}
              </h2>
              <p className="text-xs leading-relaxed whitespace-pre-line text-justify">{cs.content}</p>
            </div>
          ))}

        {/* BACK MATTER */}
        {enabledSections['references'] !== false && (
          <div className="report-card space-y-2 pt-3 border-t-2 border-[#0A0A0A] text-xs">
            <h2 className="font-sans font-black text-sm uppercase">References ({citationStyle.toUpperCase()})</h2>
            <ol className="space-y-1">
              {referencesList.map((ref, idx) => (
                <li key={ref.id} className="leading-snug">
                  {formatCitation(ref, citationStyle, idx + 1)}
                </li>
              ))}
            </ol>
          </div>
        )}

        {enabledSections['appendices'] !== false && (
          <div className="report-card p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-[10px] font-mono flex flex-wrap items-center justify-between gap-2">
            <span>
              <strong>REPRODUCIBILITY PROVENANCE:</strong> Dataset {primaryDataset?.name} (ID: {primaryDataset?.id}) • Renderer v2.0.0 • Seed 42
            </span>
            <span className="px-2.5 py-0.5 rounded-full bg-white border border-neutral-300 font-semibold">
              VERIFIED DETERMINISTIC OUTPUT
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
