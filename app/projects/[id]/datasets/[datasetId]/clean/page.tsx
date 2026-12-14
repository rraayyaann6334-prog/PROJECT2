'use client';

import React, { useEffect, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import Link from 'next/link';
import {
  ArrowLeft,
  Sparkles,
  Trash2,
  CheckCircle2,
  AlertTriangle,
  Plus,
  Play,
  RotateCcw,
  Sliders,
  ShieldCheck,
  FileCheck,
} from 'lucide-react';
import { CleaningStep, ColumnMetadata } from '@/lib/data-processor';

export default function DataCleaningWorkspace() {
  const params = useParams();
  const router = useRouter();
  const projectId = params?.id as string;
  const datasetId = params?.datasetId as string;

  const [dataset, setDataset] = useState<any>(null);
  const [columns, setColumns] = useState<ColumnMetadata[]>([]);
  const [loading, setLoading] = useState(true);
  const [applying, setApplying] = useState(false);

  // Cleaning Step Pipeline Builder
  const [steps, setSteps] = useState<CleaningStep[]>([]);
  const [selectedAction, setSelectedAction] = useState<CleaningStep['action']>('impute_missing');
  const [selectedCol, setSelectedCol] = useState('');
  const [imputeMethod, setImputeMethod] = useState('median');
  const [outlierTreatment, setOutlierTreatment] = useState('filter');
  const [outlierMethod, setOutlierMethod] = useState('iqr');
  const [scaleType, setScaleType] = useState('z_score');
  const [encodingType, setEncodingType] = useState<'label' | 'one_hot'>('label');
  const [targetType, setTargetType] = useState<'numeric' | 'string' | 'date'>('numeric');
  const [textStandardizeMode, setTextStandardizeMode] = useState<'trim' | 'lower' | 'upper' | 'title' | 'trim_lower'>('trim_lower');
  const [filterOp, setFilterOp] = useState<'equals' | 'not_equals' | 'greater_than' | 'less_than' | 'contains'>('greater_than');
  const [filterVal, setFilterVal] = useState('');
  const [newName, setNewName] = useState('');
  const [saveAsNewVersion, setSaveAsNewVersion] = useState(true);
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [pipelineSuccess, setPipelineSuccess] = useState<string | null>(null);

  useEffect(() => {
    if (!datasetId) return;
    setLoading(true);
    fetch(`/api/datasets/${datasetId}`)
      .then((res) => res.json())
      .then((data) => {
        if (!data.error) {
          setDataset(data);
          try {
            const cols = JSON.parse(data.columnsMetadata || '[]');
            setColumns(cols);
            if (cols.length > 0) setSelectedCol(cols[0].name);
          } catch {}
        }
      })
      .catch((err) => console.error(err))
      .finally(() => setLoading(false));
  }, [datasetId]);

  const handleAddStep = () => {
    let description = '';
    const params: Record<string, any> = {};

    if (selectedAction === 'impute_missing') {
      params.method = imputeMethod;
      description = `Impute missing in "${selectedCol}" using ${imputeMethod.toUpperCase()}`;
    } else if (selectedAction === 'remove_outliers') {
      params.treatment = outlierTreatment;
      params.rule = outlierMethod;
      params.method = outlierMethod;
      description = `${outlierTreatment === 'filter' ? 'Filter rows with' : 'Cap'} outliers (${outlierMethod.toUpperCase()}) in "${selectedCol}"`;
    } else if (selectedAction === 'scale_column') {
      params.type = scaleType;
      description = `Scale "${selectedCol}" using ${scaleType === 'z_score' ? 'Z-Score Standardization' : scaleType === 'robust' ? 'Robust IQR Scaling' : 'Min-Max Normalization'}`;
    } else if (selectedAction === 'encode_category') {
      params.type = encodingType;
      description = `Encode "${selectedCol}" via ${encodingType === 'one_hot' ? 'One-Hot Dummy Variables' : 'Integer Label Encoding'}`;
    } else if (selectedAction === 'convert_type') {
      params.targetType = targetType;
      description = `Cast "${selectedCol}" data type to ${targetType.toUpperCase()}`;
    } else if (selectedAction === 'standardize_text') {
      params.operation = textStandardizeMode;
      params.mode = textStandardizeMode;
      description = `Standardize text in "${selectedCol}" (${textStandardizeMode})`;
    } else if (selectedAction === 'filter_rows') {
      params.operator = filterOp;
      params.value = filterVal;
      description = `Filter rows where "${selectedCol}" ${filterOp} "${filterVal}"`;
    } else if (selectedAction === 'drop_duplicates') {
      description = 'Drop all duplicate rows across dataset';
    } else if (selectedAction === 'drop_column') {
      description = `Drop column "${selectedCol}"`;
    }

    const step: CleaningStep = {
      id: `step_${Date.now()}`,
      action: selectedAction,
      column: selectedAction === 'drop_duplicates' ? undefined : selectedCol,
      params,
      description,
    };

    setSteps((prev) => [...prev, step]);
  };

  const handleRemoveStep = (id: string) => {
    setSteps((prev) => prev.filter((s) => s.id !== id));
  };

  const handleExecutePipeline = async () => {
    setPipelineError(null);
    setPipelineSuccess(null);
    if (steps.length === 0) {
      setPipelineError('Add at least one cleaning transformation to the pipeline before executing.');
      return;
    }

    setApplying(true);
    try {
      const res = await fetch(`/api/datasets/${datasetId}/clean`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          steps,
          saveAsNewVersion,
          newName: newName || `${dataset.name} (Cleaned)`,
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Cleaning failed');

      setPipelineSuccess(`Cleaning pipeline successfully executed! Created: ${data.dataset?.name || 'Cleaned Dataset'}`);
      setTimeout(() => {
        router.push(`/projects/${projectId}/datasets/${data.dataset?.id || datasetId}`);
      }, 1200);
    } catch (err: any) {
      setPipelineError(err.message || 'Execution error');
      setApplying(false);
    }
  };

  if (loading) {
    return <div className="py-12 text-center text-xs font-mono">Loading workspace...</div>;
  }

  return (
    <div className="max-w-5xl mx-auto space-y-8">
      {/* Header */}
      <div className="border-b border-neutral-200 pb-5">
        <Link
          href={`/projects/${projectId}/datasets/${datasetId}`}
          className="inline-flex items-center gap-1.5 text-xs font-mono text-neutral-500 hover:text-[#0A0A0A] mb-2 transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>BACK TO EXPLORER</span>
        </Link>
        <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1">
          DATA ENGINEERING
        </div>
        <h1 className="text-3xl font-extrabold text-[#0A0A0A] tracking-tight">
          Cleaning &amp; Imputation Workspace
        </h1>
        <p className="text-xs text-neutral-500 font-mono mt-1">
          Target: <strong className="text-[#0A0A0A]">{dataset?.name}</strong> • Build non-destructive audit-logged transformation steps.
        </p>
      </div>

      {pipelineError && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-4 flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <AlertTriangle className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span className="break-words">{pipelineError}</span>
          </div>
          <button onClick={() => setPipelineError(null)} className="px-3 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0">
            Dismiss
          </button>
        </div>
      )}

      {pipelineSuccess && (
        <div className="bg-neutral-50 border border-neutral-300 border-l-4 border-l-[#0A0A0A] rounded-xl p-4 flex items-center gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
          <CheckCircle2 className="w-4 h-4 text-[#0A0A0A] shrink-0" />
          <span className="min-w-0 break-words">{pipelineSuccess}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 sm:gap-8">
        {/* Left Column: Step Builder */}
        <div className="lg:col-span-7 bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-4 min-w-0">
          <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pb-3 border-b border-neutral-200">
            CONFIGURE TRANSFORMATION STEP
          </div>

          <div>
            <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
              ACTION TYPE:
            </label>
            <select
              value={selectedAction}
              onChange={(e) => setSelectedAction(e.target.value as any)}
              className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
            >
              <option value="impute_missing">Impute Missing Values (Mean, Median, Mode, Drop, Ffill)</option>
              <option value="remove_outliers">Treat Statistical Outliers (1.5×IQR / Z-score &gt; 3)</option>
              <option value="scale_column">Feature Scaling (Z-Score / MinMax / Robust IQR)</option>
              <option value="encode_category">Categorical Encoding (One-Hot Dummies / Label)</option>
              <option value="convert_type">Data Type Conversion (Numeric / String / Date)</option>
              <option value="standardize_text">Text Standardization (Trim, Lower, Upper, Title)</option>
              <option value="filter_rows">Row Filtering (Custom Value Condition)</option>
              <option value="drop_duplicates">Drop Duplicate Rows</option>
              <option value="drop_column">Drop Irrelevant Column</option>
            </select>
          </div>

          {selectedAction !== 'drop_duplicates' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                TARGET COLUMN:
              </label>
              <select
                value={selectedCol}
                onChange={(e) => setSelectedCol(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.type}) {c.missingCount > 0 ? `— ${c.missingCount} missing` : ''}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Conditional Sub-settings */}
          {selectedAction === 'impute_missing' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                IMPUTATION STRATEGY:
              </label>
              <select
                value={imputeMethod}
                onChange={(e) => setImputeMethod(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="median">Median (Recommended for skewed continuous variables)</option>
                <option value="mean">Mean (Standard Gaussian arithmetic average)</option>
                <option value="mode">Mode (Most frequent category or integer)</option>
                <option value="ffill">Forward Fill (Last observed value carried forward)</option>
                <option value="drop_rows">Drop Rows Containing Null in this Column</option>
              </select>
            </div>
          )}

          {selectedAction === 'remove_outliers' && (
            <div className="space-y-3">
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  DETECTION METHOD:
                </label>
                <select
                  value={outlierMethod}
                  onChange={(e) => setOutlierMethod(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="iqr">Tukey 1.5×IQR Rule (Non-Parametric Fence)</option>
                  <option value="z_score">Z-Score Standard Deviation &gt; 3.0</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  OUTLIER TREATMENT:
                </label>
                <select
                  value={outlierTreatment}
                  onChange={(e) => setOutlierTreatment(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="filter">Filter (Exclude extreme outlier rows)</option>
                  <option value="cap">Cap (Winsorize to upper/lower boundaries)</option>
                  <option value="impute_mean">Replace with Arithmetic Mean</option>
                </select>
              </div>
            </div>
          )}

          {selectedAction === 'scale_column' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                SCALING FORMULA:
              </label>
              <select
                value={scaleType}
                onChange={(e) => setScaleType(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="z_score">Z-Score Standardization: (x - μ) / σ</option>
                <option value="min_max">Min-Max Normalization: (x - min) / (max - min)</option>
                <option value="robust">Robust IQR Scaling: (x - median) / IQR</option>
              </select>
            </div>
          )}

          {selectedAction === 'encode_category' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                ENCODING SCHEME:
              </label>
              <select
                value={encodingType}
                onChange={(e) => setEncodingType(e.target.value as any)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="one_hot">One-Hot Encoding (Generate 0/1 Dummy Columns)</option>
                <option value="label">Label Encoding (Map unique strings to integers)</option>
              </select>
            </div>
          )}

          {selectedAction === 'convert_type' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                TARGET DATA TYPE:
              </label>
              <select
                value={targetType}
                onChange={(e) => setTargetType(e.target.value as any)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="numeric">Numerical (Float / Integer)</option>
                <option value="string">Categorical String</option>
                <option value="date">Date / Timestamp</option>
              </select>
            </div>
          )}

          {selectedAction === 'standardize_text' && (
            <div>
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                STRING TRANSFORMATION:
              </label>
              <select
                value={textStandardizeMode}
                onChange={(e) => setTextStandardizeMode(e.target.value as any)}
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="trim_lower">Trim Whitespace &amp; Lowercase</option>
                <option value="trim">Trim Leading &amp; Trailing Whitespace</option>
                <option value="upper">UPPERCASE</option>
                <option value="title">Title Case (Capitalize Each Word)</option>
              </select>
            </div>
          )}

          {selectedAction === 'filter_rows' && (
            <div className="space-y-3">
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  FILTER OPERATOR:
                </label>
                <select
                  value={filterOp}
                  onChange={(e) => setFilterOp(e.target.value as any)}
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                >
                  <option value="greater_than">Greater than (&gt;)</option>
                  <option value="less_than">Less than (&lt;)</option>
                  <option value="equals">Equals (==)</option>
                  <option value="not_equals">Does not equal (!=)</option>
                  <option value="contains">Contains Substring</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                  FILTER VALUE:
                </label>
                <input
                  type="text"
                  value={filterVal}
                  onChange={(e) => setFilterVal(e.target.value)}
                  placeholder="e.g. 50 or Control"
                  className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                />
              </div>
            </div>
          )}

          <button
            onClick={handleAddStep}
            className="w-full py-2.5 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] transition-all flex items-center justify-center gap-1.5"
          >
            <Plus className="w-4 h-4" />
            <span>Add to Pipeline Queue</span>
          </button>
        </div>

        {/* Right Column: Execution Queue */}
        <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs flex flex-col justify-between min-w-0">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 mb-3 border-b border-neutral-200">
              <span className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
                QUEUED STEPS ({steps.length})
              </span>
              {steps.length > 0 && (
                <button
                  onClick={() => setSteps([])}
                  className="text-[10px] font-mono text-neutral-600 hover:text-[#0A0A0A] hover:underline flex items-center gap-1 py-1 px-2 shrink-0"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>CLEAR</span>
                </button>
              )}
            </div>

            {steps.length > 0 ? (
              <div className="space-y-2 mb-4">
                {steps.map((st, idx) => (
                  <div
                    key={st.id}
                    className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200 flex items-start justify-between gap-2"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="text-[10px] font-mono text-neutral-500 font-semibold">
                        STEP {idx + 1}
                      </div>
                      <div className="text-xs font-bold text-[#0A0A0A] mt-0.5 break-words">
                        {st.description}
                      </div>
                    </div>
                    <button
                      onClick={() => handleRemoveStep(st.id)}
                      className="min-h-[36px] min-w-[36px] inline-flex items-center justify-center rounded-lg text-neutral-400 hover:text-[#0A0A0A] hover:bg-white shrink-0"
                      aria-label={`Remove step ${idx + 1}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="py-12 text-center text-xs font-mono text-neutral-400">
                Pipeline is empty. Configure a transformation on the left and click &ldquo;Add to Pipeline Queue&rdquo;.
              </div>
            )}
          </div>

          {/* Execution Settings */}
          <div className="pt-4 border-t border-neutral-200 space-y-3">
            <label className="flex items-center gap-2 cursor-pointer text-xs font-mono">
              <input
                type="checkbox"
                checked={saveAsNewVersion}
                onChange={(e) => setSaveAsNewVersion(e.target.checked)}
                className="w-4 h-4 accent-[#0A0A0A]"
              />
              <span className="font-semibold text-[#0A0A0A]">
                Save as new dataset version (preserves raw original)
              </span>
            </label>

            {saveAsNewVersion && (
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Name for cleaned dataset (e.g. Clinical Trial V2 Cleaned)"
                className="w-full px-3 py-2 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            )}

            <button
              onClick={handleExecutePipeline}
              disabled={applying || steps.length === 0}
              className="w-full py-2.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all disabled:opacity-40 flex items-center justify-center gap-2"
            >
              <Play className="w-4 h-4 text-white" />
              <span>{applying ? 'Executing Pipeline...' : 'Apply Pipeline Now'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

