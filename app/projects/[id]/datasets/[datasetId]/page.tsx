'use client';

import React, { useEffect, useState } from 'react';
import { useParams } from 'next/navigation';
import Link from 'next/link';
import {
  ArrowLeft,
  Database,
  Search,
  Filter,
  BarChart3,
  Image as ImageIcon,
  Sparkles,
  Download,
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  TrendingUp,
} from 'lucide-react';
import { ColumnMetadata } from '@/lib/data-processor';

export default function DatasetExplorerPage() {
  const params = useParams();
  const projectId = params?.id as string;
  const datasetId = params?.datasetId as string;

  const [dataset, setDataset] = useState<any>(null);
  const [columns, setColumns] = useState<ColumnMetadata[]>([]);
  const [rows, setRows] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [dataLoading, setDataLoading] = useState(true);

  // Pagination & Filtering
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [totalRows, setTotalRows] = useState(0);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState('');
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('asc');
  const [activeTab, setActiveTab] = useState<'grid' | 'columns' | 'quality'>('grid');

  useEffect(() => {
    if (!datasetId) return;
    setLoading(true);
    fetch(`/api/datasets/${datasetId}`)
      .then((res) => res.json())
      .then((data) => {
        if (!data.error) {
          setDataset(data);
          try {
            setColumns(JSON.parse(data.columnsMetadata || '[]'));
          } catch {}
        }
      })
      .catch((err) => console.error(err))
      .finally(() => setLoading(false));
  }, [datasetId]);

  const fetchRows = async () => {
    if (!datasetId) return;
    setDataLoading(true);
    try {
      const q = new URLSearchParams({
        page: String(page),
        limit: '25',
        search,
        sortBy,
        sortOrder,
      });
      const res = await fetch(`/api/datasets/${datasetId}/data?${q.toString()}`);
      const data = await res.json();
      if (!data.error) {
        setRows(data.rows || []);
        setTotalPages(data.totalPages || 1);
        setTotalRows(data.totalRows || 0);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setDataLoading(false);
    }
  };

  useEffect(() => {
    fetchRows();
  }, [datasetId, page, search, sortBy, sortOrder]);

  const handleSort = (colName: string) => {
    if (sortBy === colName) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(colName);
      setSortOrder('asc');
    }
    setPage(1);
  };

  if (loading) {
    return (
      <div className="py-16 text-center font-mono text-xs text-neutral-500">
        Loading dataset metadata...
      </div>
    );
  }

  if (!dataset) return <div>Dataset not found.</div>;

  let qualityReport: any = {};
  try {
    qualityReport = JSON.parse(dataset.dataQualityReport || '{}');
  } catch {}

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-neutral-200 pb-5">
        <div>
          <Link
            href={`/projects/${projectId}/datasets`}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-neutral-500 hover:text-[#0A0A0A] mb-2 transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>ALL DATASETS</span>
          </Link>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl sm:text-3xl font-extrabold text-[#0A0A0A] tracking-tight break-words">
              {dataset.name}
            </h1>
            {dataset.isCleaned && (
              <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-[10px] uppercase shrink-0">
                CLEANED VERSION
              </span>
            )}
          </div>
          <div className="text-xs font-mono text-neutral-500 mt-1">
            {dataset.rowCount} Rows • {dataset.columnCount} Columns • Quality Score:{' '}
            <strong className="text-[#0A0A0A] font-bold">{qualityReport.qualityScore ?? 95}/100</strong>
          </div>
        </div>

        {/* Quick Launch Buttons */}
        <div className="flex flex-wrap items-center gap-2">
          <Link
            href={`/projects/${projectId}/datasets/${datasetId}/clean`}
            className="px-4 py-2 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs border border-neutral-300 hover:border-[#0A0A0A] transition-colors"
          >
            Clean &amp; Impute
          </Link>
          <Link
            href={`/projects/${projectId}/analysis`}
            className="px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] transition-colors"
          >
            Run Stats
          </Link>
          <Link
            href={`/projects/${projectId}/figures`}
            className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all"
          >
            Create Figure
          </Link>
          <a
            href={`/api/datasets/${datasetId}/export?format=csv`}
            className="p-2 rounded-full bg-white text-neutral-600 hover:text-[#0A0A0A] border border-neutral-300 hover:border-[#0A0A0A]"
            title="Download CSV"
          >
            <Download className="w-4 h-4" />
          </a>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex items-center gap-2 border-b border-neutral-200 max-w-full overflow-x-auto no-scrollbar">
        <button
          onClick={() => setActiveTab('grid')}
          className={`px-4 py-3 font-mono text-xs font-semibold border-b-2 transition-all whitespace-nowrap shrink-0 min-h-[42px] ${
            activeTab === 'grid'
              ? 'border-[#0A0A0A] text-[#0A0A0A] bg-white'
              : 'border-transparent text-neutral-500 hover:text-[#0A0A0A]'
          }`}
        >
          DATA GRID ({totalRows})
        </button>
        <button
          onClick={() => setActiveTab('columns')}
          className={`px-4 py-3 font-mono text-xs font-semibold border-b-2 transition-all whitespace-nowrap shrink-0 min-h-[42px] ${
            activeTab === 'columns'
              ? 'border-[#0A0A0A] text-[#0A0A0A] bg-white'
              : 'border-transparent text-neutral-500 hover:text-[#0A0A0A]'
          }`}
        >
          COLUMN SCHEMA &amp; DISTRIBUTIONS ({columns.length})
        </button>
        <button
          onClick={() => setActiveTab('quality')}
          className={`px-4 py-3 font-mono text-xs font-semibold border-b-2 transition-all whitespace-nowrap shrink-0 min-h-[42px] ${
            activeTab === 'quality'
              ? 'border-[#0A0A0A] text-[#0A0A0A] bg-white'
              : 'border-transparent text-neutral-500 hover:text-[#0A0A0A]'
          }`}
        >
          DATA QUALITY AUDIT
        </button>
      </div>

      {/* TAB 1: DATA GRID */}
      {activeTab === 'grid' && (
        <div className="space-y-4">
          {/* Search bar & info */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 bg-white border border-neutral-200 rounded-2xl p-3.5 shadow-xs">
            <div className="relative flex-1 max-w-md">
              <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-400" />
              <input
                type="text"
                placeholder="Filter rows across all columns..."
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                className="w-full pl-10 pr-3 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-200 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
              <span className="text-neutral-500">
                Page {page} of {totalPages} ({totalRows} records)
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="min-h-[38px] min-w-[38px] inline-flex items-center justify-center rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A] disabled:opacity-40"
                  aria-label="Previous page"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="min-h-[38px] min-w-[38px] inline-flex items-center justify-center rounded-full border border-neutral-300 bg-white hover:border-[#0A0A0A] disabled:opacity-40"
                  aria-label="Next page"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>

          {/* Virtual Grid */}
          <div className="bg-white border border-neutral-200 rounded-2xl shadow-xs overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-neutral-200 bg-[#FAFAFA]">
                  <th className="p-2 text-[10px] font-mono text-neutral-400 w-12 border-r border-neutral-200 text-center">
                    #
                  </th>
                  {columns.map((col) => (
                    <th
                      key={col.name}
                      onClick={() => handleSort(col.name)}
                      className="p-2.5 font-bold uppercase text-[10px] tracking-wider text-neutral-800 border-r border-neutral-200 cursor-pointer hover:bg-neutral-200 whitespace-nowrap select-none"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span>{col.name}</span>
                        <span className="text-[8px] font-mono px-1 py-0.2 bg-white text-neutral-600 border border-neutral-300">
                          {col.type}
                        </span>
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200 font-mono text-xs">
                {dataLoading ? (
                  <tr>
                    <td colSpan={columns.length + 1} className="p-8 text-center text-neutral-500">
                      Loading rows...
                    </td>
                  </tr>
                ) : rows.length > 0 ? (
                  rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-neutral-50 transition-colors">
                      <td className="p-2 text-center text-neutral-400 text-[10px] border-r border-neutral-200 bg-[#FAFAF8]">
                        {(page - 1) * 25 + idx + 1}
                      </td>
                      {columns.map((col) => {
                        const val = row[col.name];
                        const isNull = val === null || val === undefined || val === '';
                        return (
                          <td
                            key={col.name}
                            className={`p-2 border-r border-neutral-200 whitespace-nowrap truncate max-w-[200px] ${
                              isNull ? 'text-neutral-300 italic' : 'text-neutral-900'
                            }`}
                          >
                            {isNull ? 'null' : String(val)}
                          </td>
                        );
                      })}
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={columns.length + 1} className="p-8 text-center text-neutral-500">
                      No records match the current filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TAB 2: COLUMN SCHEMA & DISTRIBUTIONS */}
      {activeTab === 'columns' && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {columns.map((col) => (
            <div
              key={col.name}
              className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-xs space-y-3"
            >
              <div className="flex items-center justify-between pb-2.5 border-b border-neutral-200">
                <span className="font-bold text-xs text-[#0A0A0A] truncate max-w-[180px]">
                  {col.name}
                </span>
                <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono font-semibold text-[9px] uppercase">
                  {col.type}
                </span>
              </div>

              {col.type === 'numerical' ? (
                <div className="space-y-1.5 font-mono text-[11px]">
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Mean ± SD:</span>
                    <span className="font-bold">
                      {col.mean} ± {col.std}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">SEM:</span>
                    <span className="font-bold">{col.sem ?? '—'}</span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Median (IQR):</span>
                    <span className="font-bold">
                      {col.median} ({col.iqr})
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Mode:</span>
                    <span className="font-bold">{col.mode ?? '—'}</span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Variance:</span>
                    <span className="font-bold">{col.variance ?? '—'}</span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Min — Max:</span>
                    <span className="font-bold">
                      {col.min} — {col.max}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-neutral-100 pb-1">
                    <span className="text-neutral-500">Skewness / Kurtosis:</span>
                    <span className="font-bold">
                      {col.skewness ?? '—'} / {col.kurtosis ?? '—'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-neutral-500">IQR Outliers:</span>
                    <span className="font-bold text-[#0A0A0A]">
                      {col.outlierCount || 0}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="text-[10px] font-mono text-neutral-500">
                    {col.uniqueCount} Unique Values • {col.missingCount} Missing
                  </div>
                  {col.topCategories && (
                    <div className="space-y-1">
                      <div className="grid grid-cols-12 gap-1 text-[9px] font-mono text-neutral-400 font-bold border-b border-neutral-100 pb-0.5">
                        <span className="col-span-5">Category</span>
                        <span className="col-span-2 text-right">N</span>
                        <span className="col-span-2 text-right">%</span>
                        <span className="col-span-3 text-right">Cum %</span>
                      </div>
                      {col.topCategories.map((cat, idx) => (
                        <div key={idx} className="grid grid-cols-12 gap-1 text-[11px] font-mono">
                          <span className="col-span-5 text-neutral-700 truncate">{cat.value}</span>
                          <span className="col-span-2 text-right font-bold">{cat.count}</span>
                          <span className="col-span-2 text-right text-neutral-600">{cat.percentage}%</span>
                          <span className="col-span-3 text-right text-neutral-400 font-bold">
                            {cat.cumulativePercentage ?? cat.percentage}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Missing Rate Footer */}
              <div className="pt-2 border-t border-neutral-200 flex items-center justify-between text-[10px] font-mono text-neutral-500">
                <span>Missing: {col.missingPercentage}%</span>
                <span>Unique: {col.uniqueCount}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* TAB 3: DATA QUALITY AUDIT */}
      {activeTab === 'quality' && (
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-xs space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 pb-4">
            <div className="min-w-0">
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                AUTOMATED DATA INTEGRITY AUDIT
              </h3>
              <p className="text-xs text-neutral-500 mt-0.5">
                Evaluates distribution anomalies, missingness rates, and duplicate rows.
              </p>
            </div>
            <div className="text-left sm:text-right shrink-0">
              <span className="text-[10px] font-mono text-neutral-500 uppercase">COMPOSITE SCORE</span>
              <div className="text-3xl font-extrabold text-[#0A0A0A]">
                {qualityReport.qualityScore ?? 95}/100
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200">
              <div className="text-[11px] font-mono text-neutral-500">MISSING VALUE RATE</div>
              <div className="text-2xl font-extrabold text-[#0A0A0A] mt-1">
                {qualityReport.missingValueRate ?? 0}%
              </div>
              <div className="text-[10px] text-neutral-500 mt-1">
                {qualityReport.columnsWithMissing?.length || 0} columns contain nulls
              </div>
            </div>

            <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200">
              <div className="text-[11px] font-mono text-neutral-500">DUPLICATE ROWS</div>
              <div className="text-2xl font-extrabold text-[#0A0A0A] mt-1">
                {qualityReport.duplicateRowsCount ?? 0}
              </div>
              <div className="text-[10px] text-neutral-500 mt-1">
                Identical records across all columns
              </div>
            </div>

            <div className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200">
              <div className="text-[11px] font-mono text-neutral-500">IQR OUTLIERS DETECTED</div>
              <div className="text-2xl font-extrabold text-[#0A0A0A] mt-1">
                {qualityReport.totalOutliersDetected ?? 0}
              </div>
              <div className="text-[10px] text-neutral-500 mt-1">
                Values outside 1.5 × IQR boundaries
              </div>
            </div>
          </div>

          {qualityReport.warnings && qualityReport.warnings.length > 0 && (
            <div className="p-4 rounded-xl bg-[#FAFAFA] border border-[#0A0A0A] space-y-2">
              <div className="text-xs font-bold text-[#0A0A0A] uppercase flex items-center gap-1.5">
                <AlertTriangle className="w-4 h-4 text-[#0A0A0A]" />
                <span>Detected Quality Flags ({qualityReport.warnings.length})</span>
              </div>
              <ul className="list-disc list-inside text-xs font-mono text-neutral-700 space-y-1">
                {qualityReport.warnings.map((w: string, i: number) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="pt-2 flex justify-end">
            <Link
              href={`/projects/${projectId}/datasets/${datasetId}/clean`}
              className="px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-colors"
            >
              Launch Data Cleaning Workspace →
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}

