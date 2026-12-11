'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import {
  FolderKanban,
  Plus,
  Search,
  Database,
  BarChart3,
  Image as ImageIcon,
  BrainCircuit,
  FileText,
  Download,
  Trash2,
  Calendar,
  Layers,
  ChevronRight,
} from 'lucide-react';

export default function ProjectsPage() {
  const [projects, setProjects] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [selectedField, setSelectedField] = useState('ALL');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchProjects = async () => {
    try {
      setLoading(true);
      setErrorMsg(null);
      const res = await fetch('/api/projects');
      const data = await res.json();
      setProjects(Array.isArray(data) ? data : []);
    } catch (err: any) {
      setErrorMsg(err.message || 'Error loading projects');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchProjects();
  }, []);

  const handleDelete = async (id: string, title: string) => {
    if (!confirm(`Permanently delete project "${title}" and all its local datasets and figures?`)) return;
    try {
      setErrorMsg(null);
      const res = await fetch(`/api/projects/${id}`, { method: 'DELETE' });
      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.error || 'Delete failed');
      }
      setProjects((prev) => prev.filter((p) => p.id !== id));
    } catch (err: any) {
      setErrorMsg(err.message || 'Delete failed');
    }
  };

  const fields = ['ALL', ...Array.from(new Set(projects.map((p) => p.fieldOfStudy)))];

  const filtered = projects.filter((p) => {
    const matchesSearch =
      p.title.toLowerCase().includes(search.toLowerCase()) ||
      (p.description && p.description.toLowerCase().includes(search.toLowerCase())) ||
      p.targetJournal.toLowerCase().includes(search.toLowerCase());

    const matchesField = selectedField === 'ALL' || p.fieldOfStudy === selectedField;
    return matchesSearch && matchesField;
  });

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-10 py-6 sm:py-10 space-y-6 sm:space-y-8 min-w-0">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-neutral-200 pb-6">
        <div className="min-w-0">
          <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
            LOCAL STORAGE VAULT
          </div>
          <h1 className="text-2xl sm:text-4xl font-extrabold text-[#0A0A0A] tracking-tight">
            Research Projects ({projects.length})
          </h1>
        </div>

        <Link
          href="/projects/new"
          className="w-full sm:w-auto min-h-[44px] inline-flex items-center justify-center gap-1.5 px-5 py-2.5 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-xs"
        >
          <Plus className="w-4 h-4 text-white" />
          <span>Create Research Project</span>
        </Link>
      </div>

      {/* Filter Bar */}
      <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3 bg-white border border-neutral-200 rounded-2xl p-3.5 shadow-[0_8px_24px_-14px_rgba(0,0,0,0.08)] min-w-0">
        <div className="relative flex-1 min-w-0">
          <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-400" />
          <input
            type="text"
            placeholder="Search projects by title, journal, or keywords..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-10 pr-3 py-2.5 rounded-full bg-[#FAFAFA] border border-neutral-200 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
          />
        </div>

        <div className="flex items-center gap-1.5 max-w-full overflow-x-auto pb-1 lg:pb-0 text-xs no-scrollbar">
          <span className="text-[10px] font-mono text-neutral-400 mr-1 uppercase shrink-0">Field:</span>
          {fields.map((field) => (
            <button
              key={field}
              onClick={() => setSelectedField(field)}
              className={`px-3 py-2 rounded-full text-[11px] font-mono whitespace-nowrap border transition-colors shrink-0 ${
                selectedField === field
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] font-semibold'
                  : 'bg-white text-neutral-600 border-neutral-200 hover:border-[#0A0A0A]'
              }`}
            >
              {field}
            </button>
          ))}
        </div>
      </div>

      {errorMsg && (
        <div className="bg-neutral-100 border border-[#0A0A0A] rounded-xl p-4 flex flex-wrap items-center justify-between gap-2 text-xs font-mono font-semibold text-[#0A0A0A]">
          <span className="min-w-0 break-words">{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)} className="px-3 py-1.5 rounded-full bg-white border border-neutral-300 hover:border-[#0A0A0A] shrink-0">
            Dismiss
          </button>
        </div>
      )}

      {/* Projects Grid */}
      {loading ? (
        <div className="py-20 text-center font-mono text-xs text-neutral-500">
          Loading local projects from SQLite...
        </div>
      ) : filtered.length > 0 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4 sm:gap-6">
          {filtered.map((project) => (
            <div
              key={project.id}
              className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)] flex flex-col justify-between hover:border-[#0A0A0A] hover:-translate-y-0.5 transition-all duration-200"
            >
              <div>
                <div className="flex items-center justify-between mb-3">
                  <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-medium text-[10px] uppercase tracking-wider">
                    {project.targetJournal}
                  </span>
                  <span className="text-[10px] font-mono text-neutral-400 flex items-center gap-1">
                    <Calendar className="w-3 h-3" />
                    {new Date(project.updatedAt).toLocaleDateString()}
                  </span>
                </div>

                <Link
                  href={`/projects/${project.id}`}
                  className="block font-bold text-base text-[#0A0A0A] hover:underline leading-snug line-clamp-2"
                >
                  {project.title}
                </Link>

                <div className="text-[11px] font-mono text-neutral-500 mt-1">
                  {project.fieldOfStudy}
                </div>

                {Array.isArray(project.authors) && project.authors.length > 0 && (
                  <div className="text-[11px] font-mono text-[#0A0A0A] mt-1 truncate">
                    {project.authors.map((a: any) => a.fullName).join(', ')}
                  </div>
                )}

                {project.description && (
                  <p className="text-xs text-neutral-600 mt-2.5 line-clamp-2 leading-relaxed">
                    {project.description}
                  </p>
                )}

                {/* Metrics Breakdown */}
                <div className="grid grid-cols-3 gap-2 py-3 my-4 border-y border-neutral-100 text-center">
                  <div className="p-2 rounded-xl bg-[#FAFAFA] border border-neutral-100">
                    <div className="text-xs font-bold text-[#0A0A0A]">
                      {project._count?.datasets || 0}
                    </div>
                    <div className="text-[9px] font-mono text-neutral-500">Datasets</div>
                  </div>
                  <div className="p-2 rounded-xl bg-[#FAFAFA] border border-neutral-100">
                    <div className="text-xs font-bold text-[#0A0A0A]">
                      {project._count?.analyses || 0}
                    </div>
                    <div className="text-[9px] font-mono text-neutral-500">Analyses</div>
                  </div>
                  <div className="p-2 rounded-xl bg-[#FAFAFA] border border-neutral-100">
                    <div className="text-xs font-bold text-[#0A0A0A]">
                      {project._count?.figures || 0}
                    </div>
                    <div className="text-[9px] font-mono text-neutral-500">Figures</div>
                  </div>
                </div>
              </div>

              {/* Bottom Buttons */}
              <div className="flex items-center justify-between gap-2 pt-2">
                <div className="flex items-center gap-1.5">
                  <a
                    href={`/api/projects/${project.id}/export-bundle`}
                    className="min-h-[40px] min-w-[40px] inline-flex items-center justify-center rounded-full text-neutral-600 hover:text-[#0A0A0A] border border-neutral-200 hover:border-[#0A0A0A] bg-white transition-colors"
                    title="Export local project bundle JSON"
                    aria-label={`Export ${project.title} bundle`}
                  >
                    <Download className="w-4 h-4" />
                  </a>
                  <button
                    onClick={() => handleDelete(project.id, project.title)}
                    className="min-h-[40px] min-w-[40px] inline-flex items-center justify-center rounded-full text-neutral-600 hover:text-[#0A0A0A] border border-neutral-200 hover:border-[#0A0A0A] bg-white transition-colors"
                    title="Delete project"
                    aria-label={`Delete ${project.title}`}
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>

                <Link
                  href={`/projects/${project.id}`}
                  className="min-h-[40px] flex items-center gap-1 px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors whitespace-nowrap"
                >
                  <span>Workspace</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </Link>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="bg-white border border-neutral-200 rounded-2xl p-12 text-center space-y-3">
          <FolderKanban className="w-10 h-10 mx-auto text-neutral-400" />
          <h3 className="font-bold text-sm text-[#0A0A0A]">No matching projects found</h3>
          <p className="text-xs font-mono text-neutral-500">
            Create a new research project or clear your search filters.
          </p>
          <Link
            href="/projects/new"
            className="inline-block px-5 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs"
          >
            Create Project
          </Link>
        </div>
      )}
    </div>
  );
}

