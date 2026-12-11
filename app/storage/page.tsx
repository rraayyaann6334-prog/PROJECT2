'use client';

import React, { useEffect, useState } from 'react';
import {
  HardDrive,
  Database,
  Trash2,
  RefreshCw,
  FolderOpen,
  CheckCircle2,
  ShieldCheck,
  Sparkles,
  Server,
  FileText,
} from 'lucide-react';

export default function StorageManagementPage() {
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [vacuuming, setVacuuming] = useState(false);
  const [backingUp, setBackingUp] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [backups, setBackups] = useState<any[]>([]);
  const [missingReport, setMissingReport] = useState<any>(null);
  const [message, setMessage] = useState('');

  const fetchStats = async () => {
    try {
      setLoading(true);
      const res = await fetch('/api/storage/stats');
      const data = await res.json();
      setStats(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const fetchBackups = async () => {
    try {
      const res = await fetch('/api/storage/backup');
      const data = await res.json();
      if (data.backups) setBackups(data.backups);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    fetchStats();
    fetchBackups();
  }, []);

  const handleBackup = async () => {
    setBackingUp(true);
    setMessage('');
    try {
      const res = await fetch('/api/storage/backup', { method: 'POST' });
      const data = await res.json();
      if (data.success) {
        setMessage(`Full backup created successfully: ${data.backupName}`);
        await fetchBackups();
      } else {
        setMessage(`Backup failed: ${data.error}`);
      }
    } catch (err: any) {
      setMessage(`Error: ${err.message}`);
    } finally {
      setBackingUp(false);
    }
  };

  const handleRestore = async (backupName: string) => {
    if (!confirm(`Restore from "${backupName}"? Current database and files will be recovered from this snapshot.`)) return;
    setRestoring(true);
    setMessage('');
    try {
      const res = await fetch('/api/storage/restore', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ backupName }),
      });
      const data = await res.json();
      if (data.success) {
        setMessage(data.message);
        await fetchStats();
      } else {
        setMessage(`Restore failed: ${data.error}`);
      }
    } catch (err: any) {
      setMessage(`Error: ${err.message}`);
    } finally {
      setRestoring(false);
    }
  };

  const handleScanMissingFiles = async () => {
    setScanning(true);
    try {
      const res = await fetch('/api/storage/missing-files');
      const data = await res.json();
      setMissingReport(data);
    } catch (err) {
      console.error(err);
    } finally {
      setScanning(false);
    }
  };

  const handleVacuum = async () => {
    setVacuuming(true);
    setMessage('');
    try {
      const res = await fetch('/api/storage/vacuum', { method: 'POST' });
      const data = await res.json();
      if (data.success) {
        setMessage('SQLite database successfully defragmented via VACUUM.');
        await fetchStats();
      }
    } catch (err: any) {
      setMessage(`Error: ${err.message}`);
    } finally {
      setVacuuming(false);
    }
  };

  const formatBytes = (bytes: number) => {
    if (!bytes || bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${(bytes / Math.pow(k, i)).toFixed(2)} ${sizes[i]}`;
  };

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-10 space-y-6 sm:space-y-8 min-w-0">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-neutral-200 pb-5">
        <div className="min-w-0">
          <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
            HOST SYSTEM FOOTPRINT
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#0A0A0A] tracking-tight flex items-center gap-2.5">
            <HardDrive className="w-6 h-6 sm:w-7 sm:h-7 text-[#0A0A0A] shrink-0" />
            <span>Local Storage Management</span>
          </h1>
          <p className="text-xs text-neutral-500 font-mono mt-1">
            Transparent breakdown of disk space utilized by SQLite and local data directories.
          </p>
        </div>

        <button
          onClick={fetchStats}
          className="min-h-[42px] min-w-[42px] inline-flex items-center justify-center p-2.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] self-start sm:self-auto transition-colors shrink-0"
          title="Refresh storage statistics"
          aria-label="Refresh storage statistics"
        >
          <RefreshCw className={`w-4 h-4 text-[#0A0A0A] ${loading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {/* Primary Storage Footprint Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)]">
          <div className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-wider">
            TOTAL DISK FOOTPRINT
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {formatBytes(stats?.totalSizeBytes)}
          </div>
          <div className="text-[10px] font-mono text-[#0A0A0A] font-medium mt-1">
            Local filesystem storage
          </div>
        </div>

        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)]">
          <div className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-wider">
            SQLITE DATABASE FILE
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {formatBytes(stats?.databaseSizeBytes)}
          </div>
          <div className="text-[10px] font-mono text-neutral-500 mt-1">
            researchmate.db
          </div>
        </div>

        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)]">
          <div className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-wider">
            RAW DATASETS (CSV/XLSX)
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {formatBytes(stats?.datasetsSizeBytes)}
          </div>
          <div className="text-[10px] font-mono text-neutral-500 mt-1">
            {stats?.counts.datasets || 0} local files
          </div>
        </div>

        <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)]">
          <div className="text-[10px] font-mono font-medium text-neutral-500 uppercase tracking-wider">
            FIGURES &amp; REPORTS
          </div>
          <div className="text-2xl font-extrabold text-[#0A0A0A] mt-2">
            {formatBytes((stats?.figuresSizeBytes || 0) + (stats?.reportsSizeBytes || 0))}
          </div>
          <div className="text-[10px] font-mono text-neutral-500 mt-1">
            Lossless vector caches
          </div>
        </div>
      </div>

      {/* Local Filesystem Paths & Architecture */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] space-y-4">
        <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pb-3 border-b border-neutral-200 flex flex-wrap items-center justify-between gap-2">
          <span>HOST PC FILESYSTEM PATHS</span>
          <span className="px-2.5 py-0.5 rounded-full bg-neutral-100 text-[#0A0A0A] text-[10px] font-semibold shrink-0">100% EMBEDDED</span>
        </div>

        <div className="space-y-3 font-mono text-xs">
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <span className="text-neutral-500 text-[10px] block mb-0.5">DATABASE FILE:</span>
            <span className="font-semibold text-[#0A0A0A] break-all">
              {stats?.paths.databaseFile || './data/researchmate.db'}
            </span>
          </div>

          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <span className="text-neutral-500 text-[10px] block mb-0.5">DATASET RAW STORAGE DIRECTORY:</span>
            <span className="font-semibold text-[#0A0A0A] break-all">
              {stats?.paths.datasetsDir || './data/datasets'}
            </span>
          </div>
        </div>
      </div>

      {/* Database Entity Row Breakdown */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] space-y-4">
        <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider pb-3 border-b border-neutral-200">
          SQLITE TABLE RECORD COUNTS
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3 text-center font-mono">
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.projects || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">Projects</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.datasets || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">Datasets</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.analyses || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">Analyses</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.figures || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">Figures</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.mlModels || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">ML Models</div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-xl font-extrabold text-[#0A0A0A]">{stats?.counts.reports || 0}</div>
            <div className="text-[10px] text-neutral-500 mt-0.5">Reports</div>
          </div>
        </div>
      </div>

      {/* Backup & Restoration Section */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-neutral-200">
          <div>
            <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
              DATABASE BACKUPS &amp; SNAPSHOTS
            </div>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Create offline snapshots of SQLite records and raw dataset files to ./data/backups.
            </p>
          </div>
          <button
            onClick={handleBackup}
            disabled={backingUp}
            className="px-5 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all disabled:opacity-50"
          >
            {backingUp ? 'Creating Backup...' : 'Create Backup Snapshot'}
          </button>
        </div>

        {backups.length > 0 ? (
          <div className="divide-y divide-neutral-200 font-mono text-xs">
            {backups.map((b) => (
              <div key={b.name} className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="font-semibold text-[#0A0A0A] break-all">{b.name}</div>
                  <div className="text-[10px] text-neutral-500">
                    Created: {new Date(b.createdAt).toLocaleString()} • Datasets:{' '}
                    {b.manifest?.datasetsCount ?? 'N/A'}
                  </div>
                </div>
                <button
                  onClick={() => handleRestore(b.name)}
                  disabled={restoring}
                  className="min-h-[38px] px-4 py-1.5 rounded-full bg-white border border-neutral-300 text-xs font-semibold hover:border-[#0A0A0A] disabled:opacity-50 transition-colors shrink-0 self-start sm:self-auto"
                >
                  {restoring ? 'Restoring...' : 'Restore'}
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs font-mono text-neutral-400 py-3 text-center">
            No previous backups found. Click above to create your first snapshot.
          </div>
        )}
      </div>

      {/* Missing-File Diagnostic Scan */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-neutral-200">
          <div>
            <div className="text-xs font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
              DATASET INTEGRITY &amp; MISSING-FILE DETECTOR
            </div>
            <p className="text-xs text-neutral-500 font-mono mt-0.5">
              Verify that every SQLite dataset reference points to a valid file on disk.
            </p>
          </div>
          <button
            onClick={handleScanMissingFiles}
            disabled={scanning}
            className="px-5 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] font-mono disabled:opacity-50 transition-colors"
          >
            {scanning ? 'Scanning Filesystem...' : 'Scan Integrity'}
          </button>
        </div>

        {missingReport && (
          <div className={`p-3.5 rounded-xl border font-mono text-xs ${missingReport.healthy ? 'bg-[#FAFAFA] border-neutral-300 text-[#0A0A0A]' : 'bg-neutral-100 border-[#0A0A0A] text-[#0A0A0A]'}`}>
            <div className="font-semibold">
              {missingReport.healthy ? '✓ All dataset files verified intact on local filesystem.' : `Warning: ${missingReport.missingCount} dataset file(s) missing from disk!`}
            </div>
            <div className="text-[10px] text-neutral-500 mt-1">
              Checked {missingReport.totalDatasetsChecked} database records • {missingReport.validDatasets} confirmed on disk.
            </div>
          </div>
        )}
      </div>

      {/* Database Maintenance Tools */}
      <div className="bg-[#0A0A0A] text-white border border-neutral-800 rounded-2xl p-4 sm:p-6 shadow-[0_20px_50px_-18px_rgba(0,0,0,0.28)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-800">
          <span className="text-xs font-mono font-semibold text-white uppercase tracking-wider">
            SQLITE ENGINE OPTIMIZATION
          </span>
          <span className="px-2.5 py-0.5 rounded-full bg-neutral-800 text-neutral-200 text-[10px] font-mono shrink-0">OFFLINE SAFE</span>
        </div>

        <p className="text-xs text-neutral-300 font-mono leading-relaxed">
          The <code className="text-white font-bold">VACUUM</code> operation cleans up fragmentation, reorganizes internal B-trees, and reclaims disk space left behind by deleted datasets or analyses.
        </p>

        {message && (
          <div className="p-3 rounded-xl bg-neutral-900 border border-neutral-700 text-xs font-mono text-white flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>{message}</span>
          </div>
        )}

        <div className="pt-2">
          <button
            onClick={handleVacuum}
            disabled={vacuuming}
            className="px-6 py-2.5 rounded-full bg-white text-[#0A0A0A] font-semibold text-xs hover:bg-neutral-200 transition-all disabled:opacity-50"
          >
            {vacuuming ? 'Vacuuming Database...' : 'Execute SQLite VACUUM'}
          </button>
        </div>
      </div>
    </div>
  );
}

