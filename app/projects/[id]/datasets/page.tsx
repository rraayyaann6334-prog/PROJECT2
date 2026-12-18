'use client';

import React, { useEffect, useState, useRef } from 'react';
import { useParams } from 'next/navigation';
import Link from 'next/link';
import {
  Database,
  Upload,
  FileSpreadsheet,
  FileText,
  CheckCircle2,
  AlertTriangle,
  Download,
  Trash2,
  Sparkles,
  ArrowRight,
  Filter,
} from 'lucide-react';

export default function ProjectDatasetsPage() {
  const params = useParams();
  const projectId = params?.id as string;
  const [datasets, setDatasets] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadStage, setUploadStage] = useState<string>('');
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const uploadLockRef = useRef<boolean>(false);

  const fetchDatasets = async () => {
    try {
      setLoading(true);
      const res = await fetch(`/api/datasets?projectId=${projectId}`);
      const data = await res.json();
      setDatasets(Array.isArray(data) ? data : []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (projectId) fetchDatasets();
  }, [projectId]);

  const handleFileUpload = async (file: File) => {
    if (!file || uploadLockRef.current) return;
    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!['csv', 'tsv', 'xlsx', 'xls'].includes(ext)) {
      setErrorMessage(`Unsupported file format ".${ext || 'unknown'}". Upload a .csv, .tsv, .xlsx, or .xls file.`);
      return;
    }
    if (file.size === 0) {
      setErrorMessage('Uploaded file is empty (0 bytes).');
      return;
    }
    if (file.size > 150 * 1024 * 1024) {
      setErrorMessage('Dataset exceeds 150 MB limit.');
      return;
    }

    uploadLockRef.current = true;
    setUploading(true);
    setUploadProgress(5);
    setUploadStage('Validating & uploading dataset...');
    setErrorMessage(null);
    setUploadSuccess(null);

    const formData = new FormData();
    formData.append('projectId', projectId);
    formData.append('file', file);
    formData.append('name', file.name.replace(/\.[^/.]+$/, ''));

    try {
      const data = await new Promise<any>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/api/datasets');
        xhr.upload.onprogress = (evt) => {
          if (evt.lengthComputable) {
            const pct = Math.min(85, Math.max(8, Math.round((evt.loaded / evt.total) * 85)));
            setUploadProgress(pct);
            setUploadStage(pct < 84 ? `Uploading file (${Math.round((evt.loaded / evt.total) * 100)}%)...` : 'Parsing schema & computing quality audit...');
          }
        };
        xhr.onload = () => {
          setUploadProgress(95);
          if (xhr.status === 413) {
            reject(
              new Error(
                'Dataset exceeds Vercel’s 4.5 MB upload payload limit. Upload files under 4 MB on Vercel or run locally at localhost:3000 for files up to 150 MB.'
              )
            );
            return;
          }
          let parsed: any = {};
          try {
            parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
          } catch {
            reject(new Error(xhr.responseText || `Upload failed with status ${xhr.status}`));
            return;
          }
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed);
          } else {
            reject(new Error(parsed.error || `Upload failed (${xhr.status})`));
          }
        };
        xhr.onerror = () => reject(new Error('Network interruption while uploading dataset.'));
        xhr.send(formData);
      });
      setUploadProgress(100);
      setUploadStage('Dataset indexed successfully.');
      setUploadSuccess(`Uploaded "${data.name || file.name}" (${Number(data.rowCount || 0).toLocaleString()} rows × ${data.columnCount || 0} columns).`);
      await fetchDatasets();
    } catch (err: any) {
      setErrorMessage(err.message || 'File upload error');
    } finally {
      uploadLockRef.current = false;
      setUploading(false);
    }
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  const handleDelete = async (id: string, name: string) => {
    if (!confirm(`Delete dataset "${name}"?`)) return;
    try {
      const res = await fetch(`/api/datasets/${id}`, { method: 'DELETE' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to delete dataset');
      setDatasets((prev) => prev.filter((d) => d.id !== id));
    } catch (err: any) {
      setErrorMessage(err.message || 'Dataset deletion error');
    }
  };

  const handleSeed = async (sampleId: string) => {
    setUploading(true);
    setErrorMessage(null);
    try {
      const res = await fetch(`/api/projects/${projectId}/sample-data`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sampleId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to populate dataset');
      await fetchDatasets();
    } catch (err: any) {
      setErrorMessage(err.message || 'Error populating starter dataset');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b-2 border-[#111111] pb-4">
        <div>
          <div className="text-xs font-mono font-bold text-neutral-500 uppercase tracking-widest mb-1">
            LOCAL DATA ASSETS
          </div>
          <h1 className="text-3xl font-extrabold text-[#0A0A0A] tracking-tight">
            Dataset Manager &amp; Uploader
          </h1>
          <p className="text-xs text-neutral-500 font-mono mt-1">
            CSVs and Excel workbooks stored exclusively in <code className="bg-white px-1.5 py-0.5 rounded border border-neutral-200">./data/datasets</code>.
          </p>
        </div>
      </div>

      {/* Upload Success Banner */}
      {uploadSuccess && (
        <div className="bg-[#FAFAFA] border border-[#0A0A0A] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs font-mono font-semibold text-[#0A0A0A]">{uploadSuccess}</div>
          <button
            type="button"
            onClick={() => setUploadSuccess(null)}
            className="text-xs font-mono font-semibold text-[#0A0A0A] px-3 py-1 rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A]"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Error Alert */}
      {errorMessage && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-2xl p-4 flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3 min-w-0 flex-1">
            <AlertTriangle className="w-5 h-5 text-[#0A0A0A] shrink-0 mt-0.5" />
            <div className="min-w-0">
              <div className="text-xs font-mono font-bold text-[#0A0A0A] uppercase tracking-wider">
                Upload Encountered An Issue
              </div>
              <p className="text-sm font-medium text-neutral-700 mt-0.5 break-words">{errorMessage}</p>
            </div>
          </div>
          <button
            onClick={() => setErrorMessage(null)}
            className="min-h-[38px] text-xs font-mono font-semibold text-[#0A0A0A] uppercase px-3.5 py-1.5 rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A] shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Upload Zone */}
      <div
        onDragEnter={handleDrag}
        onDragOver={handleDrag}
        onDragLeave={handleDrag}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`bg-white border-2 border-dashed rounded-2xl p-6 sm:p-10 text-center cursor-pointer transition-all ${
          dragActive
            ? 'border-[#0A0A0A] bg-neutral-100 scale-[0.99]'
            : 'border-neutral-300 hover:border-[#0A0A0A] hover:bg-[#FAFAFA]'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.tsv,.xlsx,.xls"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.[0]) handleFileUpload(e.target.files[0]);
          }}
        />

        <div className="w-12 h-12 mx-auto rounded-2xl bg-[#0A0A0A] text-white flex items-center justify-center mb-3 shadow-xs">
          <Upload className={`w-5 h-5 text-white ${uploading ? 'animate-bounce' : ''}`} />
        </div>

        <h3 className="text-sm font-bold text-[#0A0A0A] tracking-tight">
          {uploading ? (uploadStage || 'Parsing Dataset Locally...') : 'Drag & Drop CSV or Excel File'}
        </h3>
        {uploading && (
          <div className="max-w-md mx-auto mt-3 space-y-1">
            <div className="w-full h-1.5 bg-neutral-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-[#0A0A0A] transition-all duration-200"
                style={{ width: `${Math.max(8, uploadProgress)}%` }}
              />
            </div>
            <div className="text-[11px] font-mono text-neutral-600">{uploadProgress}% complete</div>
          </div>
        )}
        <p className="text-xs text-neutral-500 mt-1">
          Supports .CSV, .TSV, .XLSX, and .XLS up to 150 MB. Processed locally on your workstation.
        </p>

        <div className="mt-4 flex items-center justify-center gap-2">
          <span className="px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold">
            Browse Hard Drive
          </span>
        </div>
      </div>

      {/* Quick Seed Bar */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs shadow-xs">
        <span className="font-semibold text-[#0A0A0A] flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-[#0A0A0A]" />
          <span>Need test data? Load pre-formatted scientific datasets:</span>
        </span>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => handleSeed('clinical_trial')}
            className="min-h-[38px] px-3.5 py-2 rounded-full bg-[#FAFAFA] text-[#0A0A0A] text-[11px] font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
          >
            + Clinical Trial
          </button>
          <button
            onClick={() => handleSeed('wisconsin_breast_cancer')}
            className="min-h-[38px] px-3.5 py-2 rounded-full bg-[#FAFAFA] text-[#0A0A0A] text-[11px] font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
          >
            + Breast Cancer (WDBC)
          </button>
          <button
            onClick={() => handleSeed('gene_expression')}
            className="min-h-[38px] px-3.5 py-2 rounded-full bg-[#FAFAFA] text-[#0A0A0A] text-[11px] font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
          >
            + Cancer Genomics
          </button>
          <button
            onClick={() => handleSeed('climate_timeseries')}
            className="min-h-[38px] px-3.5 py-2 rounded-full bg-[#FAFAFA] text-[#0A0A0A] text-[11px] font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
          >
            + Climate Series
          </button>
          <button
            onClick={() => handleSeed('perovskite_solar')}
            className="min-h-[38px] px-3.5 py-2 rounded-full bg-[#FAFAFA] text-[#0A0A0A] text-[11px] font-semibold border border-neutral-300 hover:bg-[#0A0A0A] hover:text-white hover:border-[#0A0A0A] transition-colors"
          >
            + Perovskite Solar
          </button>
        </div>
      </div>

      {/* Datasets Table */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)]">
        <div className="flex items-center justify-between pb-3 mb-4 border-b border-neutral-200">
          <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A] flex items-center gap-2">
            <Database className="w-4 h-4 text-[#0A0A0A]" />
            <span>Available Project Datasets ({datasets.length})</span>
          </h3>
        </div>

        {loading ? (
          <div className="py-12 text-center text-xs font-mono text-neutral-500">
            Reading dataset schemas from local SQLite...
          </div>
        ) : datasets.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-neutral-200 bg-[#FAFAFA]">
                  <th className="p-3 font-semibold uppercase text-[10px] tracking-wider text-neutral-500">
                    DATASET NAME
                  </th>
                  <th className="p-3 font-semibold uppercase text-[10px] tracking-wider text-neutral-500">
                    ROWS × COLS
                  </th>
                  <th className="p-3 font-semibold uppercase text-[10px] tracking-wider text-neutral-500">
                    QUALITY SCORE
                  </th>
                  <th className="p-3 font-semibold uppercase text-[10px] tracking-wider text-neutral-500">
                    STATUS
                  </th>
                  <th className="p-3 font-semibold uppercase text-[10px] tracking-wider text-neutral-500 text-right">
                    ACTIONS
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200 font-mono">
                {datasets.map((d) => {
                  let quality: any = {};
                  try {
                    quality = JSON.parse(d.dataQualityReport || '{}');
                  } catch {}

                  const score = quality.qualityScore ?? 95;
                  const scoreColor =
                    score >= 80 ? 'text-[#0A0A0A]' : score >= 60 ? 'text-neutral-600' : 'text-neutral-500';

                  return (
                    <tr key={d.id} className="hover:bg-[#FAFAFA] transition-colors">
                      <td className="p-3 font-sans font-bold text-[#0A0A0A]">
                        <Link
                          href={`/projects/${projectId}/datasets/${d.id}`}
                          className="hover:underline flex items-center gap-1.5"
                        >
                          <FileText className="w-3.5 h-3.5 text-neutral-400" />
                          <span>{d.name}</span>
                        </Link>
                        <div className="text-[10px] font-mono text-neutral-400 font-normal">
                          {d.originalFilename} • {(d.fileSizeBytes / 1024).toFixed(1)} KB
                        </div>
                      </td>

                      <td className="p-3 text-neutral-700">
                        {d.rowCount} × {d.columnCount}
                      </td>

                      <td className="p-3">
                        <span className={`font-bold text-sm ${scoreColor}`}>
                          {score}/100
                        </span>
                        {quality.missingValueRate > 0 && (
                          <div className="text-[10px] text-neutral-500">
                            {quality.missingValueRate}% missing
                          </div>
                        )}
                      </td>

                      <td className="p-3">
                        {d.isCleaned ? (
                          <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-[9px] uppercase">
                            CLEANED V2
                          </span>
                        ) : (
                          <span className="px-2 py-0.5 rounded-full bg-neutral-100 text-neutral-600 border border-neutral-200 font-semibold text-[9px] uppercase">
                            RAW INGEST
                          </span>
                        )}
                      </td>

                      <td className="p-3 text-right font-sans">
                        <div className="flex items-center justify-end gap-1.5">
                          <Link
                            href={`/projects/${projectId}/datasets/${d.id}`}
                            className="min-h-[36px] inline-flex items-center px-3.5 py-1.5 rounded-full bg-white text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-colors whitespace-nowrap"
                          >
                            Explorer
                          </Link>
                          <Link
                            href={`/projects/${projectId}/datasets/${d.id}/clean`}
                            className="min-h-[36px] inline-flex items-center px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors whitespace-nowrap"
                          >
                            Clean
                          </Link>
                          <a
                            href={`/api/datasets/${d.id}/export?format=csv`}
                            className="min-h-[36px] min-w-[36px] inline-flex items-center justify-center rounded-full text-neutral-600 hover:text-[#0A0A0A] border border-neutral-200 hover:border-[#0A0A0A] bg-white"
                            title="Export CSV"
                            aria-label={`Export ${d.name} CSV`}
                          >
                            <Download className="w-3.5 h-3.5" />
                          </a>
                          <button
                            onClick={() => handleDelete(d.id, d.name)}
                            className="min-h-[36px] min-w-[36px] inline-flex items-center justify-center rounded-full text-neutral-500 hover:text-[#0A0A0A] border border-neutral-200 hover:border-[#0A0A0A] bg-white"
                            title="Delete dataset"
                            aria-label={`Delete ${d.name}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-12 text-center text-xs font-mono text-neutral-500 space-y-2">
            <div>No datasets found in this project.</div>
            <p className="text-[11px] text-neutral-400">
              Drag &amp; drop a CSV file above or click any starter study to populate instantly.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

