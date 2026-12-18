'use client';

import React, { useEffect, useState, useRef, useMemo } from 'react';
import Link from 'next/link';
import {
  Sparkles,
  Sliders,
  Download,
  Save,
  CheckCircle2,
  Trash2,
  Layers,
  AlertTriangle,
  Database,
  Check,
  Wand2,
  BrainCircuit,
  Upload,
  Loader2,
  ArrowRight,
} from 'lucide-react';
import FigureRenderer, { FigureConfig } from '@/components/figures/FigureRenderer';
import FigureExporter from '@/components/figures/FigureExporter';
import { JOURNAL_PRESETS, COLOR_PALETTES } from '@/lib/journal-presets';
import { ColumnMetadata } from '@/lib/data-processor';
import { pickBestTargetColumn } from '@/lib/target-selector';
import {
  profileDataset,
  recommendFigures,
  validateFigureSupport,
  DatasetProfile,
  FigureRecommendation,
} from '@/lib/dataset-profiler';
import {
  buildFigureCaptionFromGeometry,
  buildMlEvaluationSnapshot,
  ColumnMappings,
  computeFigureGeometry,
  normalizeChartType,
  RENDERER_VERSION,
} from '@/lib/figure-engine';
import { composePlateSvgElement, serializeSvgElement } from '@/lib/svg-export-utils';
import { trainModel } from '@/lib/ml-engine';

interface FigureStudioViewProps {
  initialProjectId?: string;
}

export default function FigureStudioView({ initialProjectId }: FigureStudioViewProps) {
  const isStandalone = !initialProjectId;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const plateContainerRef = useRef<HTMLDivElement | null>(null);

  const [projects, setProjects] = useState<any[]>([]);
  const [projectId, setProjectId] = useState<string>(initialProjectId || '');
  const [uploadingDataset, setUploadingDataset] = useState(false);

  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [columns, setColumns] = useState<ColumnMetadata[]>([]);
  const [datasetRows, setDatasetRows] = useState<any[]>([]);
  const [projectMlModels, setProjectMlModels] = useState<any[]>([]);
  const [selectedMlModelId, setSelectedMlModelId] = useState<string>('');
  const [savedFigures, setSavedFigures] = useState<any[]>([]);
  const [editingFigureId, setEditingFigureId] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [autoGenerating, setAutoGenerating] = useState(false);
  const [autoSummary, setAutoSummary] = useState<any>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  // Dataset profiling and intelligent recommendations
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [recommendations, setRecommendations] = useState<FigureRecommendation[]>([]);
  const [activeRecId, setActiveRecId] = useState<string | null>(null);

  // Figure state
  const [chartType, setChartType] = useState('box_jitter');
  const [journalPreset, setJournalPreset] = useState('nature');
  const [colorPalette, setColorPalette] = useState('grayscale');
  const [xCol, setXCol] = useState('');
  const [yCol, setYCol] = useState('');
  const [hueCol, setHueCol] = useState('');
  const [yColumns, setYColumns] = useState<string[]>([]);

  // Figure Config
  const [figTitle, setFigTitle] = useState('');
  const [xLabel, setXLabel] = useState('');
  const [yLabel, setYLabel] = useState('');
  const [unitX, setUnitX] = useState('');
  const [unitY, setUnitY] = useState('');
  const [showBracket, setShowBracket] = useState(false);
  const [pText, setPText] = useState('');
  const [layoutMode, setLayoutMode] = useState<'single' | 'plate_1x2' | 'plate_2x2'>('single');

  const applyRecommendation = (rec: FigureRecommendation) => {
    setEditingFigureId(null);
    setActiveRecId(rec.id);
    setChartType(rec.chartType);
    setFigTitle(rec.title);
    setXCol(rec.columnMappings.x || '');
    setYCol(rec.columnMappings.y || '');
    setHueCol(rec.columnMappings.hue || '');
    setYColumns([]);
    setXLabel(rec.figureConfig.xLabel || (rec.columnMappings.x ? rec.columnMappings.x.replace(/_/g, ' ') : ''));
    setYLabel(rec.figureConfig.yLabel || (rec.columnMappings.y ? rec.columnMappings.y.replace(/_/g, ' ') : ''));
    setUnitX(rec.figureConfig.unitX || '');
    setUnitY(rec.figureConfig.unitY || '');
    setShowBracket(!!rec.figureConfig.showBracket);
    setPText(rec.figureConfig.pText || '');
  };

  const loadAndProfileDataset = async (dsId: string, currentDatasets = datasets) => {
    const ds = currentDatasets.find((d) => d.id === dsId);
    let cols: ColumnMetadata[] = [];
    if (ds) {
      try {
        cols = JSON.parse(ds.columnsMetadata || '[]');
        setColumns(cols);
      } catch {
        setColumns([]);
      }
    }

    try {
      const res = await fetch(`/api/datasets/${dsId}/data?all=true`);
      const data = await res.json();
      const rows = data.rows || [];
      setDatasetRows(rows);

      if (cols.length > 0) {
        const prof = profileDataset(cols, rows, ds?.rowCount || rows.length);
        setProfile(prof);
        const recs = recommendFigures(prof, rows);
        setRecommendations(recs);
        if (recs.length > 0) {
          applyRecommendation(recs[0]);
        }
      } else {
        setProfile(null);
        setRecommendations([]);
      }
    } catch (err) {
      console.error('Error profiling dataset:', err);
    }
  };

  const refreshProjectData = async (targetPid: string, preferredDatasetId?: string) => {
    if (!targetPid) return;
    const [projRes, figuresData] = await Promise.all([
      fetch(`/api/projects/${targetPid}`).then((r) => r.json()),
      fetch(`/api/figures?projectId=${targetPid}`).then((r) => r.json()),
    ]);

    if (Array.isArray(figuresData)) {
      setSavedFigures(figuresData);
    } else {
      setSavedFigures([]);
    }

    const mlModels = Array.isArray(projRes?.mlModels) ? projRes.mlModels : [];
    setProjectMlModels(mlModels);

    const dsList = Array.isArray(projRes?.datasets) ? projRes.datasets : [];
    setDatasets(dsList);

    const targetDsId =
      preferredDatasetId && dsList.some((d: any) => d.id === preferredDatasetId)
        ? preferredDatasetId
        : dsList[0]?.id || '';

    if (targetDsId) {
      setSelectedDatasetId(targetDsId);
      const dsModels = mlModels.filter(
        (m: any) => m.datasetId === targetDsId && (m.taskType === 'classification' || m.taskType === 'regression')
      );
      setSelectedMlModelId(dsModels[0]?.id || '');
      await loadAndProfileDataset(targetDsId, dsList);
    } else {
      setSelectedDatasetId('');
      setSelectedMlModelId('');
      setColumns([]);
      setDatasetRows([]);
      setProfile(null);
      setRecommendations([]);
    }
  };

  // Load projects list when mounted standalone on /figures
  useEffect(() => {
    if (initialProjectId) {
      setProjectId(initialProjectId);
      return;
    }
    fetch('/api/projects')
      .then((r) => r.json())
      .then((list) => {
        if (Array.isArray(list) && list.length > 0) {
          setProjects(list);
          const withData = list.find((p) => (p._count?.datasets || 0) > 0) || list[0];
          setProjectId(withData.id);
        } else {
          setProjects([]);
          setLoading(false);
        }
      })
      .catch(() => setLoading(false));
  }, [initialProjectId]);

  useEffect(() => {
    if (!projectId) return;
    setLoading(true);
    setEditingFigureId(null);
    setAutoSummary(null);
    refreshProjectData(projectId)
      .catch((err) => console.error(err))
      .finally(() => setLoading(false));
  }, [projectId]);

  const handleDirectDatasetUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingDataset(true);
    setSaveError(null);
    setSaveNotice(null);

    try {
      let targetPid = projectId;
      const baseName = file.name.replace(/\.[^.]+$/, '');

      if (!targetPid) {
        const projRes = await fetch('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            title: `Figure Studio — ${baseName}`,
            description: `Publication-grade scientific graphics workspace for ${file.name}.`,
            fieldOfStudy: 'Scientific Visualization',
          }),
        });
        const createdProj = await projRes.json();
        if (!projRes.ok) throw new Error(createdProj.error || 'Failed to initialize Figure Studio project');
        targetPid = createdProj.id;
        setProjects((prev) => [createdProj, ...prev]);
        setProjectId(targetPid);
      }

      const fd = new FormData();
      fd.append('projectId', targetPid);
      fd.append('name', baseName);
      fd.append('file', file);

      const dsRes = await fetch('/api/datasets', { method: 'POST', body: fd });
      const uploadedDs = await dsRes.json();
      if (!dsRes.ok) throw new Error(uploadedDs.error || 'Dataset upload failed');

      setLoading(true);
      await refreshProjectData(targetPid, uploadedDs.id);
      setSaveNotice(`Uploaded "${uploadedDs.name}" (${uploadedDs.rowCount} rows × ${uploadedDs.columnCount} cols) and profiled for Figure Studio.`);
    } catch (err: any) {
      setSaveError(err.message || 'Dataset upload failed');
    } finally {
      setUploadingDataset(false);
      setLoading(false);
      e.target.value = '';
    }
  };

  const handleDatasetChange = async (dsId: string) => {
    setSelectedDatasetId(dsId);
    setEditingFigureId(null);
    setAutoSummary(null);
    setUnitX('');
    setUnitY('');
    setShowBracket(false);
    setPText('');
    setHueCol('');
    setLoading(true);
    const dsModels = projectMlModels.filter(
      (m) => m.datasetId === dsId && (m.taskType === 'classification' || m.taskType === 'regression')
    );
    setSelectedMlModelId(dsModels[0]?.id || '');
    await loadAndProfileDataset(dsId, datasets);
    setLoading(false);
  };

  const isMlRegressionChart = chartType === 'actual_vs_predicted';

  const datasetMlModels = useMemo(
    () =>
      projectMlModels.filter(
        (m) =>
          m.datasetId === selectedDatasetId &&
          (isMlRegressionChart ? m.taskType === 'regression' : m.taskType === 'classification')
      ),
    [projectMlModels, selectedDatasetId, isMlRegressionChart]
  );

  const selectedMlModel = useMemo(
    () => datasetMlModels.find((m) => m.id === selectedMlModelId) || datasetMlModels[0] || null,
    [datasetMlModels, selectedMlModelId]
  );

  const handleChartTypeChange = (newType: string) => {
    setChartType(newType);
    setActiveRecId(null);
    setEditingFigureId(null);
    setYColumns([]);
    setUnitX('');
    setUnitY('');
    setShowBracket(false);
    setPText('');
    setHueCol('');
    const numCols = columns.filter((c) => c.type === 'numerical' && !/^(id|sample_id|patient_id)$/i.test(c.name));
    const catCols = columns.filter((c) => c.type === 'categorical' || c.type === 'binary');

    if (newType === 'scatter_regression' || newType === 'line_graph') {
      const dateCol = columns.find((c) => c.type === 'date' || /^(date|time|timestamp)$/i.test(c.name));
      if (newType === 'line_graph' && dateCol && numCols.length >= 1) {
        setXCol(dateCol.name);
        setYCol(numCols[0].name);
        setXLabel(dateCol.name.replace(/_/g, ' '));
        setYLabel(numCols[0].name.replace(/_/g, ' '));
        setFigTitle(`Trajectory: ${numCols[0].name} over ${dateCol.name}`);
      } else if (numCols.length >= 2) {
        setXCol(numCols[0].name);
        setYCol(numCols[1].name);
        setXLabel(numCols[0].name.replace(/_/g, ' '));
        setYLabel(numCols[1].name.replace(/_/g, ' '));
        setFigTitle(`${newType === 'scatter_regression' ? 'OLS Regression' : 'Trajectory'}: ${numCols[1].name} vs ${numCols[0].name}`);
      }
    } else if (newType === 'volcano') {
      const fc = numCols.find((c) => /fc|fold/i.test(c.name));
      const p = numCols.find((c) => /pval|p_val|pvalue|padj|fdr/i.test(c.name));
      if (fc && p) {
        setXCol(fc.name);
        setYCol(p.name);
      } else if (catCols[0]) {
        setXCol(catCols[0].name);
        setYCol(numCols[0]?.name || '');
        setHueCol(catCols[0].name);
      }
      setXLabel('Log2 Fold Change');
      setYLabel('-log10(p-value)');
      setFigTitle('Differential Expression Volcano Plot');
    } else if (newType === 'box_jitter' || newType === 'grouped_bar_error' || newType === 'bar' || newType === 'violin' || newType === 'forest_plot') {
      if (catCols.length > 0) {
        setXCol(catCols[0].name);
        setXLabel(catCols[0].name.replace(/_/g, ' '));
      }
      if (numCols.length > 0) {
        setYCol(numCols[0].name);
        setYLabel(numCols[0].name.replace(/_/g, ' '));
      }
      if (newType === 'grouped_bar_error' && catCols.length < 2 && numCols.length >= 2) {
        const pair = [numCols[0].name, numCols.find((n) => n.name.includes('worst'))?.name || numCols[1].name];
        setYColumns(pair);
        setFigTitle(`Grouped Mean ± SEM: ${pair[0]} vs ${pair[1]}`);
      } else if (catCols[0] && numCols[0]) {
        setFigTitle(`${newType.replace(/_/g, ' ').toUpperCase()}: ${numCols[0].name} by ${catCols[0].name}`);
      }
    } else if (newType === 'histogram_kde') {
      if (numCols.length > 0) {
        setXCol(numCols[0].name);
        setXLabel(numCols[0].name.replace(/_/g, ' '));
        setYLabel('Observation Count');
        setFigTitle(`Empirical Distribution & KDE: ${numCols[0].name}`);
      }
    } else if (newType === 'kaplan_meier') {
      const timeCol = numCols.find((c) => /time|month|day|duration/i.test(c.name)) || numCols[0];
      const eventCol = catCols.find((c) => /status|event|vital|death/i.test(c.name)) || catCols[0];
      if (timeCol) setXCol(timeCol.name);
      if (eventCol) setYCol(eventCol.name);
      setXLabel('Time (Months)');
      setYLabel('Overall Survival Probability S(t)');
      setFigTitle('Kaplan–Meier Survival Analysis');
    } else if (newType === 'roc_curve' || newType === 'confusion_matrix') {
      const clsModel = projectMlModels.find((m) => m.datasetId === selectedDatasetId && m.taskType === 'classification');
      if (clsModel) setSelectedMlModelId(clsModel.id);
      const preferredTarget = pickBestTargetColumn(catCols, {
        preferredTarget: clsModel?.targetColumn || null,
      })?.name;
      const dsTarget = clsModel?.targetColumn || preferredTarget || catCols[0]?.name || '';
      setXCol(dsTarget);
      setYCol(dsTarget);
      setXLabel(newType === 'roc_curve' ? 'False Positive Rate (1 - Specificity)' : `Predicted Class (${dsTarget})`);
      setYLabel(newType === 'roc_curve' ? 'True Positive Rate (Sensitivity)' : `Actual Class (${dsTarget})`);
      setFigTitle(
        clsModel
          ? `${newType === 'roc_curve' ? 'ROC Curve' : 'Holdout Confusion Matrix'}: ${clsModel.name}`
          : `${newType === 'roc_curve' ? 'ROC Curve' : 'Confusion Matrix'}`
      );
    } else if (newType === 'actual_vs_predicted') {
      const regModel = projectMlModels.find((m) => m.datasetId === selectedDatasetId && m.taskType === 'regression');
      if (regModel) setSelectedMlModelId(regModel.id);
      const regTarget = regModel?.targetColumn || numCols[numCols.length - 1]?.name || '';
      setXCol(regTarget);
      setYCol(regTarget);
      setXLabel(`Actual ${regTarget.replace(/_/g, ' ')}`);
      setYLabel(`Predicted ${regTarget.replace(/_/g, ' ')}`);
      setFigTitle(regModel ? `Actual vs Predicted: ${regModel.name}` : `Actual vs Predicted (${regTarget})`);
    } else if (newType === 'pie_chart') {
      const catTarget = pickBestTargetColumn(catCols)?.name || catCols[0]?.name || '';
      setXCol(catTarget);
      setYCol('');
      setXLabel(catTarget.replace(/_/g, ' '));
      setYLabel('Proportion (%)');
      setFigTitle(catTarget ? `Category Distribution: ${catTarget}` : 'Category Proportion Pie Chart');
    } else if (newType === 'pca_plot' || newType === 'heatmap_corr' || newType === 'heatmap') {
      if (catCols[0]) setHueCol(catCols[0].name);
      setXCol(numCols[0]?.name || '');
      setYCol(numCols[1]?.name || '');
      setFigTitle(
        newType === 'pca_plot'
          ? 'Standardized PCA 2D Projection'
          : newType === 'heatmap_corr'
            ? 'Pairwise Pearson Correlation Matrix'
            : '2D Standardized Feature Heatmap'
      );
    }
  };

  const isMlDiagnosticChart =
    chartType === 'roc_curve' || chartType === 'confusion_matrix' || chartType === 'actual_vs_predicted';

  function targetColCandidate(catCols: ColumnMetadata[], x: string, y: string) {
    if (catCols.some((c) => c.name === y)) return y;
    if (catCols.some((c) => c.name === x)) return x;
    return pickBestTargetColumn(catCols)?.name || catCols[0]?.name;
  }

  const liveFallbackMl = useMemo(() => {
    if (!isMlDiagnosticChart || selectedMlModel || datasetRows.length < 12) return null;
    const numCols = columns
      .filter((c) => c.type === 'numerical' && !/^(id|sample_id|patient_id)$/i.test(c.name))
      .map((c) => c.name);
    if (isMlRegressionChart) {
      if (numCols.length < 2) return null;
      const targetCol = numCols.includes(yCol) ? yCol : numCols[numCols.length - 1];
      const feats = numCols.filter((f) => f !== targetCol).slice(0, 12);
      try {
        const trained = trainModel(datasetRows, 'regression', 'linear_regression', feats, targetCol, {
          seed: 42,
          testRatio: 0.25,
        });
        return {
          snapshot: buildMlEvaluationSnapshot({
            id: 'live-holdout-eval',
            name: 'Live Holdout Linear Regression',
            algorithm: 'linear_regression',
            taskType: 'regression',
            targetColumn: targetCol,
            metrics: trained.metrics,
          }),
          taskType: 'regression' as const,
          algo: 'linear_regression',
          features: feats,
          targetColumn: targetCol,
        };
      } catch {
        return null;
      }
    }
    const catCols = columns.filter((c) => c.type === 'categorical' || c.type === 'binary');
    const targetCol = targetColCandidate(catCols, xCol, yCol) || catCols[0]?.name;

    if (!targetCol || numCols.filter((n) => n !== targetCol).length < 2) return null;
    const uniqVals = Array.from(new Set(datasetRows.map((r) => String(r[targetCol] ?? '')).filter(Boolean)));
    if (uniqVals.length < 2 || uniqVals.length > 10) return null;

    const algo = uniqVals.length === 2 ? 'logistic_regression' : 'naive_bayes';
    const feats = numCols.filter((f) => f !== targetCol).slice(0, 12);
    try {
      const trained = trainModel(datasetRows, 'classification', algo, feats, targetCol, {
        seed: 42,
        testRatio: 0.25,
      });
      return {
        snapshot: buildMlEvaluationSnapshot({
          id: 'live-holdout-eval',
          name: `Live Holdout ${algo === 'logistic_regression' ? 'Logistic Regression' : 'Gaussian Naive Bayes'}`,
          algorithm: algo,
          taskType: 'classification',
          targetColumn: targetCol,
          metrics: trained.metrics,
        }),
        taskType: 'classification' as const,
        algo,
        features: feats,
        targetColumn: targetCol,
      };
    } catch {
      return null;
    }
  }, [isMlDiagnosticChart, isMlRegressionChart, selectedMlModel, datasetRows, columns, xCol, yCol]);

  const mlEvaluation = useMemo(() => {
    if (!isMlDiagnosticChart) return undefined;
    if (selectedMlModel) return buildMlEvaluationSnapshot(selectedMlModel);
    return liveFallbackMl?.snapshot || undefined;
  }, [isMlDiagnosticChart, selectedMlModel, liveFallbackMl]);

  const columnMappings: ColumnMappings = useMemo(
    () => ({
      x: xCol,
      y: yCol,
      hue: hueCol,
      yColumns: yColumns.length >= 2 ? yColumns : undefined,
    }),
    [xCol, yCol, hueCol, yColumns]
  );

  const figureConfig: FigureConfig = useMemo(
    () => ({
      title: figTitle,
      xLabel,
      yLabel,
      unitX,
      unitY,
      width: 620,
      height: 420,
      showBracket,
      pText,
      showPoints: true,
      mlEvaluation: mlEvaluation || undefined,
      pBracket:
        showBracket && pText
          ? {
              group1Idx: 0,
              group2Idx: 1,
              pValueText: pText,
              yPos: 15,
            }
          : undefined,
    }),
    [figTitle, xLabel, yLabel, unitX, unitY, showBracket, pText, mlEvaluation]
  );

  const liveGeometry = useMemo(
    () =>
      computeFigureGeometry({
        chartType,
        data: datasetRows,
        columnMappings,
        journalPreset,
        colorPalette,
        config: figureConfig,
      }),
    [chartType, datasetRows, columnMappings, journalPreset, colorPalette, figureConfig]
  );

  const handleSaveOrUpdateFigure = async () => {
    setSaveNotice(null);
    setSaveError(null);

    if (!projectId || !selectedDatasetId) {
      setSaveError('Select or upload a dataset first.');
      return;
    }

    if (!liveGeometry.valid) {
      setSaveError(`Cannot save invalid figure: ${liveGeometry.error}`);
      return;
    }

    setSaving(true);
    try {
      const exportSvgEl =
        svgRef.current ||
        (plateContainerRef.current ? composePlateSvgElement(plateContainerRef.current, 2) : null);
      const svgContent = exportSvgEl ? serializeSvgElement(exportSvgEl) : undefined;
      const caption = buildFigureCaptionFromGeometry(figTitle || 'Scientific Figure', liveGeometry);

      let effectiveMlModelId: string | null = isMlDiagnosticChart ? selectedMlModel?.id || null : null;
      let effectiveFigConfig = { ...figureConfig };

      if (isMlDiagnosticChart && !effectiveMlModelId && liveFallbackMl && selectedDatasetId) {
        try {
          const trainRes = await fetch('/api/ml/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              projectId,
              datasetId: selectedDatasetId,
              name: `${liveFallbackMl.targetColumn} Holdout ${liveFallbackMl.taskType === 'regression' ? 'Regressor' : 'Classifier'} (${liveFallbackMl.algo})`,
              taskType: liveFallbackMl.taskType,
              algorithm: liveFallbackMl.algo,
              features: liveFallbackMl.features,
              targetColumn: liveFallbackMl.targetColumn,
              hyperparameters: { seed: 42, testRatio: 0.25 },
            }),
          });
          if (trainRes.ok) {
            const trainedPayload = await trainRes.json();
            const trainedRecord = trainedPayload?.model || trainedPayload;
            if (trainedRecord?.id) {
              effectiveMlModelId = trainedRecord.id;
              setProjectMlModels((prev) => [trainedRecord, ...prev]);
              setSelectedMlModelId(trainedRecord.id);
              const snap = buildMlEvaluationSnapshot(trainedRecord);
              if (snap) effectiveFigConfig = { ...effectiveFigConfig, mlEvaluation: snap };
            }
          }
        } catch {}
      }

      const payload = {
        projectId,
        datasetId: selectedDatasetId,
        mlModelId: effectiveMlModelId,
        title: figTitle || liveGeometry.normalizedType.replace(/_/g, ' ').toUpperCase(),
        caption,
        chartType: normalizeChartType(chartType),
        journalPreset,
        colorPalette,
        columnMappings,
        figureConfig: effectiveFigConfig,
        statisticsJson: liveGeometry.statistics,
        validationJson: { valid: liveGeometry.valid, warnings: liveGeometry.warnings },
        rendererVersion: RENDERER_VERSION,
        svgContent,
      };

      const url = editingFigureId ? `/api/figures/${editingFigureId}` : '/api/figures';
      const method = editingFigureId ? 'PUT' : 'POST';

      const res = await fetch(url, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to save figure');

      if (editingFigureId) {
        setSavedFigures((prev) => prev.map((f) => (f.id === editingFigureId ? data : f)));
        setSaveNotice(`Updated Figure "${data.title}" cleanly — synced with Publication Report Generator!`);
      } else {
        setSavedFigures((prev) => [...prev, data]);
        setEditingFigureId(data.id);
        setSaveNotice(
          `Saved "${data.title}" (${savedFigures.filter((f) => f.datasetId === selectedDatasetId).length + 1} figures for this dataset) — auto-linked to Report Generator!`
        );
      }
    } catch (err: any) {
      setSaveError(err.message || 'Failed to save figure');
    } finally {
      setSaving(false);
    }
  };

  const handleGenerateAllApplicable = async () => {
    if (!projectId || !selectedDatasetId) return;
    setAutoGenerating(true);
    setSaveNotice(null);
    setSaveError(null);
    setAutoSummary(null);
    try {
      const res = await fetch('/api/figures/auto-generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          datasetId: selectedDatasetId,
          journalPreset,
          colorPalette,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Auto-generation failed');
      setAutoSummary(data);
      await refreshProjectData(projectId, selectedDatasetId);
      setSaveNotice(
        `Generated ${data.generatedCount} verified figure(s) for "${data.datasetName}" (${data.alreadySavedCount} already saved, ${data.skippedCount} skipped due to missing columns).`
      );
    } catch (err: any) {
      setSaveError(err.message || 'Failed to auto-generate figures');
    } finally {
      setAutoGenerating(false);
    }
  };

  const handleDeleteSavedFigure = async (figId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      const res = await fetch(`/api/figures/${figId}`, { method: 'DELETE' });
      if (res.ok) {
        setSavedFigures((prev) => prev.filter((f) => f.id !== figId));
        if (editingFigureId === figId) setEditingFigureId(null);
        setSaveNotice('Removed figure from Project Figure Registry and synchronized Report Generator.');
      }
    } catch {}
  };

  const loadSavedFigureIntoEditor = (fig: any) => {
    setEditingFigureId(fig.id);
    setActiveRecId(null);
    setChartType(fig.chartType);
    setJournalPreset(fig.journalPreset || 'nature');
    setColorPalette(fig.colorPalette || 'grayscale');
    setFigTitle(fig.title);

    if (fig.mlModelId) setSelectedMlModelId(fig.mlModelId);

    try {
      const maps = typeof fig.columnMappings === 'string' ? JSON.parse(fig.columnMappings) : fig.columnMappings || {};
      setXCol(maps.x || '');
      setYCol(maps.y || '');
      setHueCol(maps.hue || '');
      setYColumns(Array.isArray(maps.yColumns) ? maps.yColumns : []);
    } catch {}

    try {
      const cfg = typeof fig.figureConfig === 'string' ? JSON.parse(fig.figureConfig) : fig.figureConfig || {};
      setXLabel(cfg.xLabel || '');
      setYLabel(cfg.yLabel || '');
      setUnitX(cfg.unitX || '');
      setUnitY(cfg.unitY || '');
      setShowBracket(!!cfg.showBracket);
      setPText(cfg.pText || '');
    } catch {}
  };

  const datasetFigures = useMemo(
    () => savedFigures.filter((f) => f.datasetId === selectedDatasetId),
    [savedFigures, selectedDatasetId]
  );

  const staticSupport = profile
    ? validateFigureSupport(chartType, profile, { x: xCol, y: yCol, hue: hueCol })
    : { supported: true };

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Top Header */}
      <div className="flex flex-col gap-4 border-b border-neutral-200 pb-6">
        <div>
          <div className="text-[11px] font-mono font-semibold text-neutral-500 uppercase tracking-[0.18em] mb-1.5">
            Centralized Scientific Graphics &amp; Single Source of Truth
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold text-[#0A0A0A] tracking-tight">
            Research Figure Studio
          </h1>
          <p className="text-sm text-neutral-600 mt-1.5">
            Shared D3/ml-matrix renderer • Linked with active dataset, Welch/ANOVA tests, ML holdout models &amp; Report Generator.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 w-full lg:w-auto min-w-0">
          {isStandalone && projects.length > 0 && (
            <select
              value={projectId}
              onChange={(e) => setProjectId(e.target.value)}
              className="w-full sm:w-auto max-w-full min-w-0 pl-3.5 pr-8 py-2 rounded-full bg-white border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A] focus:outline-none focus:border-[#0A0A0A]"
              aria-label="Select Workspace Project"
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  Project: {p.title}
                </option>
              ))}
            </select>
          )}

          {isStandalone && (
            <label className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold cursor-pointer transition-all">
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
          )}

          <button
            onClick={handleGenerateAllApplicable}
            disabled={autoGenerating || loading || !selectedDatasetId}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] transition-all disabled:opacity-50"
          >
            <Wand2 className="w-3.5 h-3.5" />
            <span>{autoGenerating ? 'Generating Suite...' : 'Generate All Applicable'}</span>
          </button>

          {projectId && (
            <Link
              href={`/projects/${projectId}/report?datasetId=${selectedDatasetId}`}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs border border-neutral-300 hover:border-[#0A0A0A] transition-all"
            >
              <Download className="w-3.5 h-3.5 text-[#0A0A0A]" />
              <span>Open Report ({datasetFigures.length})</span>
            </Link>
          )}

          <FigureExporter svgRef={svgRef} plateRef={plateContainerRef} figureTitle={figTitle || 'figure'} />

          <button
            onClick={handleSaveOrUpdateFigure}
            disabled={saving || !liveGeometry.valid || !selectedDatasetId}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all disabled:opacity-40 shadow-sm"
          >
            <Save className="w-3.5 h-3.5" />
            <span>{saving ? 'Saving...' : editingFigureId ? 'Update Saved Figure' : 'Save Figure'}</span>
          </button>
        </div>
      </div>

      {/* Notifications */}
      {saveNotice && (
        <div className="bg-neutral-50 border border-neutral-300 border-l-4 border-l-[#0A0A0A] rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 text-xs font-medium text-[#0A0A0A] min-w-0 flex-1">
            <CheckCircle2 className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{saveNotice}</span>
          </div>
          <button
            onClick={() => setSaveNotice(null)}
            className="text-[11px] font-medium px-3 py-1.5 rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {saveError && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 text-xs font-medium text-[#0A0A0A] min-w-0 flex-1">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{saveError}</span>
          </div>
          <button
            onClick={() => setSaveError(null)}
            className="text-[11px] font-medium px-3 py-1.5 rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Standalone Empty Dataset Prompt */}
      {!loading && (!projectId || datasets.length === 0) ? (
        <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center space-y-4">
          <Database className="w-8 h-8 mx-auto text-neutral-400" />
          <h3 className="text-sm font-bold text-[#0A0A0A]">Upload or Select a Dataset for Research Figure Studio</h3>
          <p className="text-xs font-mono text-neutral-500 max-w-lg mx-auto">
            Upload a CSV, TSV, or Excel dataset directly or choose a workspace project with existing tabular observations to generate publication-ready vector figures.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <label className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white text-xs font-mono font-semibold hover:bg-neutral-800 cursor-pointer">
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
            <Link
              href={projectId ? `/projects/${projectId}/datasets` : '/projects'}
              className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-full bg-white text-[#0A0A0A] border border-neutral-300 hover:border-[#0A0A0A] text-xs font-mono font-semibold"
            >
              <span>{projectId ? 'Open Project Datasets' : 'Browse Projects'}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>
      ) : (
        <>
          {/* Auto-Generation Summary Breakdown */}
          {autoSummary && (
            <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-2.5">
                <span className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A]">
                  Automatic Figure Suite Generation Summary — {autoSummary.datasetName}
                </span>
                <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 font-semibold text-[#0A0A0A]">
                  Generated: {autoSummary.generatedCount} • Already Saved: {autoSummary.alreadySavedCount} • Skipped: {autoSummary.skippedCount} • Failed: {autoSummary.failedCount}
                </span>
              </div>
              {autoSummary.mlModelUsed && (
                <div className="text-xs font-mono text-neutral-700">
                  Linked ML Evaluation Model: <strong className="text-[#0A0A0A]">{autoSummary.mlModelUsed.name}</strong> (Target:{' '}
                  <code>{autoSummary.mlModelUsed.targetColumn}</code>
                  {autoSummary.mlModelUsed.autoTrained ? ' • Auto-trained deterministically with seed=42' : ''})
                </div>
              )}
              {autoSummary.skippedReasons?.length > 0 && (
                <div className="text-xs font-mono text-neutral-600 space-y-0.5 pt-1">
                  <div className="font-semibold text-[#0A0A0A]">Scientifically Skipped Chart Types:</div>
                  {autoSummary.skippedReasons.map((s: any, idx: number) => (
                    <div key={idx}>
                      • <strong>{s.chartType}</strong>: {s.reason}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Dataset Profile Banner */}
          {profile && (
            <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs space-y-2">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono font-semibold text-[10px] uppercase tracking-wider">
                    Active Dataset Profile
                  </span>
                  <span className="font-bold text-sm text-[#0A0A0A]">{profile.domain}</span>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
                  <span className="px-2.5 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 font-semibold text-[#0A0A0A]">
                    {profile.dimensions.rows} ROWS × {profile.dimensions.cols} COLS
                  </span>
                  <span className="px-2.5 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 font-semibold text-[#0A0A0A]">
                    {profile.numericalCols.length} NUMERICAL
                  </span>
                  <span className="px-2.5 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 font-semibold text-[#0A0A0A]">
                    {profile.categoricalCols.length + profile.binaryCols.length} CATEGORICAL
                  </span>
                  {profile.targetCol && (
                    <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold">
                      TARGET: {profile.targetCol}
                    </span>
                  )}
                </div>
              </div>
              <p className="text-xs text-neutral-600 font-mono">{profile.domainSummary}</p>
            </div>
          )}

          {/* Dynamic Figure Recommendations */}
          {recommendations.length > 0 && (
            <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs space-y-3">
              <div className="text-xs font-mono font-semibold text-neutral-600 uppercase tracking-wider flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-[#0A0A0A]" />
                <span>Recommended Figures for Active Dataset ({recommendations.length})</span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
                {recommendations.map((rec) => {
                  const isActive = activeRecId === rec.id;
                  return (
                    <button
                      key={rec.id}
                      onClick={() => applyRecommendation(rec)}
                      className={`text-left p-3.5 rounded-xl border transition-all flex flex-col justify-between ${
                        isActive
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] shadow-sm'
                          : 'bg-[#FAFAFA] border-neutral-200 hover:border-[#0A0A0A] hover:bg-white'
                      }`}
                    >
                      <div>
                        <div className="flex items-center justify-between text-[9px] font-mono uppercase mb-1.5">
                          <span
                            className={`px-2 py-0.5 rounded-full font-semibold ${
                              isActive
                                ? 'bg-white/15 text-neutral-200 border border-white/20'
                                : 'bg-white border border-neutral-200 text-neutral-600'
                            }`}
                          >
                            {rec.domainCategory}
                          </span>
                          {isActive && <Check className="w-3.5 h-3.5 text-white" />}
                        </div>
                        <div className={`text-xs font-bold leading-snug line-clamp-2 ${isActive ? 'text-white' : 'text-[#0A0A0A]'}`}>
                          {rec.title}
                        </div>
                      </div>
                      <div
                        className={`mt-2.5 pt-1.5 border-t flex items-center justify-between text-[9px] font-mono ${
                          isActive ? 'border-white/15 text-neutral-300' : 'border-neutral-200 text-neutral-500'
                        }`}
                      >
                        <span>{rec.chartType.replace(/_/g, ' ')}</span>
                        <span>Apply →</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Main Studio Workspace */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 sm:gap-8 items-start">
            {/* Left Controls */}
            <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-4 min-w-0">
              <div className="flex items-center justify-between pb-3 border-b border-neutral-200">
                <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
                  <Sliders className="w-4 h-4" />
                  <span>{editingFigureId ? 'Edit Saved Figure' : 'Figure Specification'}</span>
                </h3>
                {editingFigureId && (
                  <button
                    type="button"
                    onClick={() => setEditingFigureId(null)}
                    className="text-[11px] font-medium px-2.5 py-1 rounded-full border border-neutral-300 bg-[#FAFAFA] hover:border-[#0A0A0A]"
                  >
                    New Draft
                  </button>
                )}
              </div>

              <div>
                <label className="block text-[11px] font-mono font-semibold text-neutral-600 mb-1.5 flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5" />
                  <span>Active Dataset Source:</span>
                </label>
                <select
                  value={selectedDatasetId}
                  onChange={(e) => handleDatasetChange(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.rowCount} rows × {d.columnCount} cols)
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-mono font-semibold text-neutral-600 mb-1.5">Chart Topology:</label>
                <select
                  value={chartType}
                  onChange={(e) => handleChartTypeChange(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                >
                  <optgroup label="A. Comparative & Distribution Plots">
                    <option value="box_jitter">1. Box Plot</option>
                    <option value="grouped_bar_error">2. Grouped Bar Chart with Error Bars (SEM)</option>
                    <option value="bar">3. Bar Chart with Error Bars (SEM)</option>
                    <option value="violin">4. Violin Plot (KDE Envelope + Quartile Box)</option>
                    <option value="histogram_kde">5. Distribution Histogram + Smooth KDE Curve</option>
                    <option value="pie_chart">5b. Category Proportion Pie Chart</option>
                  </optgroup>
                  <optgroup label="B. Regression & Continuous Plots">
                    <option value="scatter_regression">6. Scatter Plot + OLS Linear Fit Line</option>
                    <option value="line_graph">7. Line Graph with Trajectory Points</option>
                  </optgroup>
                  <optgroup label="C. Machine Learning & Diagnostics">
                    <option value="roc_curve">8. ROC Curve (TPR vs FPR with AUC Area)</option>
                    <option value="confusion_matrix">9. Confusion Matrix Heatmap (Counts & %)</option>
                    <option value="actual_vs_predicted">9b. Actual vs Predicted Regression Plot</option>
                    <option value="pca_plot">10. PCA 2D Projection (PC1 vs PC2)</option>
                  </optgroup>
                  <optgroup label="D. Genomics & Specialized">
                    <option value="heatmap_corr">11. Correlation Matrix Heatmap</option>
                    <option value="heatmap">12. 2D Numerical Matrix Heatmap (Z-Score)</option>
                    <option value="volcano">13. Volcano Plot (Fold Change vs -log10 p)</option>
                    <option value="kaplan_meier">14. Kaplan–Meier Survival Curve</option>
                    <option value="forest_plot">15. Meta-Analysis Forest Plot (95% CI)</option>
                  </optgroup>
                </select>
              </div>

              {/* Validation Badge */}
              <div>
                {liveGeometry.valid ? (
                  <div className="px-3 py-2 rounded-xl bg-neutral-50 border border-neutral-300 text-[11px] font-mono font-medium text-[#0A0A0A] flex items-center gap-2">
                    <Check className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0" />
                    <span>Validated against active dataset &amp; mathematical engine. Ready to save/export.</span>
                  </div>
                ) : (
                  <div className="px-3 py-2 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-[11px] font-mono font-medium text-[#0A0A0A] flex items-start gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0 mt-0.5" />
                    <span>{liveGeometry.error || staticSupport.reason}</span>
                  </div>
                )}
              </div>

              {/* Saved ML Model Linker for ROC Curve & Confusion Matrix */}
              {isMlDiagnosticChart ? (
                <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 space-y-2">
                  <div className="flex items-center gap-1.5 text-[11px] font-mono font-bold text-[#0A0A0A]">
                    <BrainCircuit className="w-4 h-4" />
                    <span>Linked ML Model Holdout Evaluation</span>
                  </div>
                  {datasetMlModels.length > 0 ? (
                    <select
                      value={selectedMlModel?.id || ''}
                      onChange={(e) => setSelectedMlModelId(e.target.value)}
                      className="w-full px-3 py-2 rounded-lg bg-white border border-neutral-300 text-xs font-mono font-semibold focus:outline-none focus:border-[#0A0A0A]"
                    >
                      {datasetMlModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name} (Target: {m.targetColumn})
                        </option>
                      ))}
                    </select>
                  ) : (
                    <div className="text-[11px] font-mono text-neutral-700 space-y-2">
                      {liveFallbackMl?.snapshot ? (
                        <p className="text-[#0A0A0A] font-semibold">
                          {liveFallbackMl.taskType === 'regression' ? (
                            <>
                              Live Holdout Regressor Ready ({liveFallbackMl.algo.replace(/_/g, ' ')} on <code>{liveFallbackMl.targetColumn}</code> • R²=
                              {liveFallbackMl.snapshot.r2?.toFixed(3) ?? '—'} • RMSE=
                              {liveFallbackMl.snapshot.rmse?.toFixed(3) ?? '—'}). Clicking Save Figure will persist this model automatically.
                            </>
                          ) : (
                            <>
                              Live Holdout Classifier Ready ({liveFallbackMl.algo.replace(/_/g, ' ')} on <code>{liveFallbackMl.targetColumn}</code> • AUC=
                              {liveFallbackMl.snapshot.rocAuc?.toFixed(3) ?? '—'} • Acc=
                              {liveFallbackMl.snapshot.accuracy !== undefined ? `${(liveFallbackMl.snapshot.accuracy * 100).toFixed(1)}%` : '—'}). Clicking Save Figure will persist this model automatically.
                            </>
                          )}
                        </p>
                      ) : (
                        <p>No saved ML model exists yet for this dataset.</p>
                      )}
                      <button
                        type="button"
                        onClick={handleGenerateAllApplicable}
                        className="px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-[11px] font-semibold hover:bg-neutral-800"
                      >
                        Auto-Train Model &amp; Generate All Figures
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1 border-t border-neutral-200">
                  <div className="min-w-0">
                    <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">X-Axis Variable:</label>
                    <select
                      value={xCol}
                      onChange={(e) => {
                        setXCol(e.target.value);
                        setXLabel(e.target.value.replace(/_/g, ' '));
                      }}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                    >
                      <option value="">-- Auto / None --</option>
                      {columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.type})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="min-w-0">
                    <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">Y-Axis Variable:</label>
                    <select
                      value={yCol}
                      onChange={(e) => {
                        setYCol(e.target.value);
                        setYLabel(e.target.value.replace(/_/g, ' '));
                        setYColumns([]);
                      }}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                    >
                      <option value="">-- Auto / None --</option>
                      {columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.type})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}

              {!isMlDiagnosticChart && (
                <div>
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">Hue / Subgroup (Optional):</label>
                  <select
                    value={hueCol}
                    onChange={(e) => setHueCol(e.target.value)}
                    className="w-full px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                  >
                    <option value="">-- None --</option>
                    {columns
                      .filter((c) => c.type === 'categorical' || c.type === 'binary')
                      .map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name} ({c.type})
                        </option>
                      ))}
                  </select>
                </div>
              )}

              {/* Presets & Palette */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">Journal Spec:</label>
                  <select
                    value={journalPreset}
                    onChange={(e) => setJournalPreset(e.target.value)}
                    className="w-full px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                  >
                    {Object.values(JOURNAL_PRESETS).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} ({p.singleColWidthMm} mm)
                      </option>
                    ))}
                  </select>
                </div>
                <div className="min-w-0">
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">Palette:</label>
                  <select
                    value={colorPalette}
                    onChange={(e) => setColorPalette(e.target.value)}
                    className="w-full px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
                  >
                    {Object.values(COLOR_PALETTES).map((pal) => (
                      <option key={pal.id} value={pal.id}>
                        {pal.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {/* Title & Axis Labels */}
              <div className="space-y-2.5 pt-2 border-t border-neutral-200">
                <div>
                  <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">Figure Title:</label>
                  <input
                    type="text"
                    value={figTitle}
                    onChange={(e) => setFigTitle(e.target.value)}
                    className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-medium focus:outline-none focus:border-[#0A0A0A]"
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <input
                    type="text"
                    value={xLabel}
                    onChange={(e) => setXLabel(e.target.value)}
                    placeholder="X Axis Label"
                    className="w-full min-w-0 px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  />
                  <input
                    type="text"
                    value={unitX}
                    onChange={(e) => setUnitX(e.target.value)}
                    placeholder="X Units (e.g. mm)"
                    className="w-full min-w-0 px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  />
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <input
                    type="text"
                    value={yLabel}
                    onChange={(e) => setYLabel(e.target.value)}
                    placeholder="Y Axis Label"
                    className="w-full min-w-0 px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  />
                  <input
                    type="text"
                    value={unitY}
                    onChange={(e) => setUnitY(e.target.value)}
                    placeholder="Y Units (e.g. mg/L)"
                    className="w-full min-w-0 px-2.5 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs focus:outline-none focus:border-[#0A0A0A]"
                  />
                </div>
              </div>
            </div>

            {/* Right Canvas & Registry */}
            <div className="lg:col-span-7 space-y-6 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-2 bg-white border border-neutral-200 rounded-2xl p-3 shadow-xs">
                <span className="text-[11px] font-mono font-semibold text-neutral-600 pl-1">Panel Composition:</span>
                <div className="flex flex-wrap gap-1.5 font-mono text-xs">
                  {(
                    [
                      { id: 'single', label: 'Single Panel' },
                      { id: 'plate_1x2', label: '1x2 Plate (A | B)' },
                      { id: 'plate_2x2', label: '2x2 Plate (A–D)' },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.id}
                      onClick={() => setLayoutMode(m.id)}
                      className={`px-3 py-1.5 rounded-full text-xs font-semibold transition-colors border ${
                        layoutMode === m.id
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                          : 'bg-[#FAFAFA] text-neutral-700 border-neutral-200 hover:border-[#0A0A0A]'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="bg-white border border-neutral-200 rounded-2xl p-3 sm:p-6 shadow-xs flex flex-col items-center justify-center min-h-[280px] sm:min-h-[440px]">
                {loading ? (
                  <div className="py-24 text-center font-mono text-xs text-neutral-500">
                    Profiling active dataset & computing scientific geometry...
                  </div>
                ) : datasetRows.length > 0 ? (
                  layoutMode === 'single' ? (
                    <FigureRenderer
                      chartType={chartType}
                      data={datasetRows}
                      columnMappings={columnMappings}
                      journalPreset={journalPreset}
                      colorPalette={colorPalette}
                      config={figureConfig}
                      svgRef={svgRef}
                    />
                  ) : layoutMode === 'plate_1x2' ? (
                    (() => {
                      const firstNum =
                        columns.find((c) => c.type === 'numerical' && !/^(id|sample_id|patient_id)$/i.test(c.name))?.name || '';
                      const panelBY = columns.some((c) => c.name === yCol && c.type === 'numerical')
                        ? yCol
                        : columns.some((c) => c.name === xCol && c.type === 'numerical')
                          ? xCol
                          : firstNum;
                      return (
                        <div ref={plateContainerRef} className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
                          <FigureRenderer
                            chartType={chartType}
                            data={datasetRows}
                            columnMappings={columnMappings}
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{ ...figureConfig, panelLabel: 'A', width: 320, height: 270 }}
                          />
                          <FigureRenderer
                            chartType="histogram_kde"
                            data={datasetRows}
                            columnMappings={{ x: panelBY }}
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{ ...figureConfig, panelLabel: 'B', width: 320, height: 270, title: `Distribution: ${panelBY}` }}
                          />
                        </div>
                      );
                    })()
                  ) : (
                    (() => {
                      const numColsList = columns.filter((c) => c.type === 'numerical' && !/^(id|sample_id|patient_id)$/i.test(c.name));
                      const catColsList = columns.filter((c) => c.type === 'categorical' || c.type === 'binary');
                      const safeNum = columns.some((c) => c.name === yCol && c.type === 'numerical') ? yCol : numColsList[0]?.name || '';
                      const safeCat = columns.some((c) => c.name === xCol && (c.type === 'categorical' || c.type === 'binary'))
                        ? xCol
                        : catColsList[0]?.name || '';
                      return (
                        <div ref={plateContainerRef} className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full">
                          <FigureRenderer
                            key="A"
                            chartType={chartType}
                            data={datasetRows}
                            columnMappings={columnMappings}
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{ ...figureConfig, panelLabel: 'A', width: 290, height: 230, title: figTitle || 'Panel A' }}
                          />
                          <FigureRenderer
                            key="B"
                            chartType={safeCat && safeNum ? 'violin' : 'scatter_regression'}
                            data={datasetRows}
                            columnMappings={
                              safeCat && safeNum
                                ? { x: safeCat, y: safeNum }
                                : { x: numColsList[0]?.name || '', y: numColsList[1]?.name || '' }
                            }
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{
                              ...figureConfig,
                              panelLabel: 'B',
                              width: 290,
                              height: 230,
                              title: safeCat ? `Violin: ${safeNum}` : 'Scatter Regression',
                            }}
                          />
                          <FigureRenderer
                            key="C"
                            chartType="histogram_kde"
                            data={datasetRows}
                            columnMappings={{ x: safeNum }}
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{ ...figureConfig, panelLabel: 'C', width: 290, height: 230, title: `Distribution: ${safeNum}` }}
                          />
                          <FigureRenderer
                            key="D"
                            chartType={numColsList.length >= 2 ? 'heatmap_corr' : 'bar'}
                            data={datasetRows}
                            columnMappings={numColsList.length >= 2 ? {} : { x: safeCat, y: safeNum }}
                            journalPreset={journalPreset}
                            colorPalette={colorPalette}
                            config={{
                              ...figureConfig,
                              panelLabel: 'D',
                              width: 290,
                              height: 230,
                              title: numColsList.length >= 2 ? 'Correlation Matrix' : 'Bar Summary',
                            }}
                          />
                        </div>
                      );
                    })()
                  )
                ) : (
                  <div className="py-24 text-center font-mono text-xs text-neutral-500">No observations in selected dataset.</div>
                )}

                {liveGeometry.valid && (
                  <div className="mt-3 pt-2 border-t border-neutral-200 w-full text-[11px] font-sans text-neutral-700">
                    <strong>Auto-Caption Preview:</strong> {buildFigureCaptionFromGeometry(figTitle || 'Figure', liveGeometry)}
                  </div>
                )}
              </div>

              {/* Dataset-Scoped Saved Project Figure Registry */}
              <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-neutral-200">
                  <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5" />
                    <span>Saved Registry for Active Dataset ({datasetFigures.length})</span>
                  </div>
                  {projectId && (
                    <Link
                      href={`/projects/${projectId}/report?datasetId=${selectedDatasetId}`}
                      className="text-xs font-medium text-[#0A0A0A] underline hover:opacity-75"
                    >
                      Open Unified Report Pipeline →
                    </Link>
                  )}
                </div>

                {datasetFigures.length === 0 ? (
                  <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 text-xs font-mono text-neutral-600 flex flex-wrap items-center justify-between gap-3">
                    <span>No figures saved yet for this dataset.</span>
                    <button
                      type="button"
                      onClick={handleGenerateAllApplicable}
                      className="min-h-[38px] px-4 py-1.5 rounded-full bg-[#0A0A0A] text-white font-semibold hover:bg-neutral-800 shrink-0"
                    >
                      Generate All Applicable
                    </button>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                    {datasetFigures.map((fig, idx) => (
                      <div
                        key={fig.id}
                        onClick={() => loadSavedFigureIntoEditor(fig)}
                        className={`p-3.5 rounded-xl border cursor-pointer transition-all space-y-1.5 ${
                          editingFigureId === fig.id
                            ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] shadow-sm'
                            : 'bg-[#FAFAFA] border-neutral-200 hover:border-[#0A0A0A] hover:bg-white'
                        }`}
                      >
                        <div
                          className={`flex items-center justify-between text-[9px] font-mono uppercase ${
                            editingFigureId === fig.id ? 'text-neutral-300' : 'text-neutral-500'
                          }`}
                        >
                          <span>
                            Figure {idx + 1} • {fig.chartType.replace(/_/g, ' ')}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => handleDeleteSavedFigure(fig.id, e)}
                            className={`p-0.5 transition-colors ${
                              editingFigureId === fig.id ? 'text-neutral-400 hover:text-white' : 'text-neutral-400 hover:text-[#0A0A0A]'
                            }`}
                            title="Delete figure from registry"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                        <div className={`font-bold text-xs line-clamp-2 ${editingFigureId === fig.id ? 'text-white' : 'text-[#0A0A0A]'}`}>
                          {fig.title}
                        </div>
                        <div
                          className={`text-[9px] font-mono flex items-center justify-between pt-1 ${
                            editingFigureId === fig.id ? 'text-neutral-300' : 'text-neutral-500'
                          }`}
                        >
                          <span className={`font-semibold ${editingFigureId === fig.id ? 'text-white' : 'text-[#0A0A0A]'}`}>✓ Report Synced</span>
                          <span>Edit</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
