'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Layers,
  Database,
  BarChart3,
  Image as ImageIcon,
  BrainCircuit,
  Bot,
  FileText,
  ArrowLeft,
  ChevronRight,
  Bookmark,
  Menu,
  X,
  MoreHorizontal,
} from 'lucide-react';

interface ProjectSidebarProps {
  projectId: string;
  projectTitle: string;
  targetJournal: string;
  fieldOfStudy: string;
}

export default function ProjectSidebar({
  projectId,
  projectTitle,
  targetJournal,
  fieldOfStudy,
}: ProjectSidebarProps) {
  const pathname = usePathname() || '';
  const [drawerOpen, setDrawerOpen] = useState(false);
  const isAiWorkspace = pathname.endsWith('/ai');

  useEffect(() => {
    setDrawerOpen(false);
  }, [pathname]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawerOpen]);

  const links = [
    {
      href: `/projects/${projectId}`,
      label: 'Project Overview',
      shortLabel: 'Overview',
      icon: Layers,
      exact: true,
    },
    {
      href: `/projects/${projectId}/datasets`,
      label: 'Datasets & Explorer',
      shortLabel: 'Data',
      icon: Database,
      exact: false,
    },
    {
      href: `/projects/${projectId}/analysis`,
      label: 'Statistical Analysis',
      shortLabel: 'Stats',
      icon: BarChart3,
      exact: false,
    },
    {
      href: `/projects/${projectId}/figures`,
      label: 'Research Figure Studio',
      shortLabel: 'Figures',
      icon: ImageIcon,
      exact: false,
    },
    {
      href: `/projects/${projectId}/ml`,
      label: 'AutoML Studio',
      shortLabel: 'AutoML',
      icon: BrainCircuit,
      exact: false,
    },
    {
      href: `/projects/${projectId}/ai`,
      label: 'AI Research Assistant',
      shortLabel: 'AI',
      icon: Bot,
      exact: false,
    },
    {
      href: `/projects/${projectId}/report`,
      label: 'Report Generator',
      shortLabel: 'Report',
      icon: FileText,
      exact: false,
    },
  ];

  const activeLink =
    links.find((l) => (l.exact ? pathname === l.href : pathname.startsWith(l.href))) ||
    links[0];

  // Key one-handed mobile quick-tabs: Overview, Data, Figures, AutoML + Drawer ("More")
  const quickTabs = [links[0], links[1], links[3], links[4]];

  return (
    <>
      {/* Mobile & Tablet Sticky Project Context Sub-Bar (< 1024px) */}
      <div className="lg:hidden sticky top-14 sm:top-16 z-30 bg-white/95 backdrop-blur-md border-b border-neutral-200 px-3.5 sm:px-6 py-2 flex items-center justify-between gap-2.5 no-print">
        <div className="flex items-center gap-2 min-w-0">
          <Link
            href="/projects"
            className="inline-flex items-center justify-center min-h-[40px] min-w-[40px] rounded-xl border border-neutral-200 bg-[#FAFAFA] text-neutral-700 hover:text-[#0A0A0A] hover:border-[#0A0A0A] shrink-0"
            title="All Projects"
            aria-label="Back to All Projects"
          >
            <ArrowLeft className="w-4 h-4" />
          </Link>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 min-w-0">
              <span className="font-bold text-xs text-[#0A0A0A] truncate">
                {projectTitle}
              </span>
              <span className="hidden min-[420px]:inline-block px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[9px] font-mono uppercase shrink-0">
                {targetJournal}
              </span>
            </div>
            <div className="text-[10px] font-mono text-neutral-500 truncate">
              {activeLink.label}
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setDrawerOpen(true)}
          className="inline-flex items-center gap-1.5 min-h-[40px] px-3.5 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold shrink-0 hover:bg-neutral-800 transition-colors"
          aria-label="Open project workspace sections"
          aria-expanded={drawerOpen}
        >
          <Menu className="w-3.5 h-3.5" />
          <span>Workspace</span>
        </button>
      </div>

      {/* Collapsible Mobile / Tablet Project Navigation Drawer (< 1024px) */}
      {drawerOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden flex justify-start no-print"
          role="dialog"
          aria-modal="true"
          aria-label="Project Workspace Navigation"
        >
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-[2px]"
            onClick={() => setDrawerOpen(false)}
          />
          <div className="relative z-10 w-full max-w-[320px] bg-white h-full border-r border-neutral-200 shadow-2xl flex flex-col justify-between overflow-y-auto">
            <div>
              {/* Drawer Project Header */}
              <div className="p-4 border-b border-neutral-200 bg-[#FAFAFA] space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <Link
                    href="/projects"
                    onClick={() => setDrawerOpen(false)}
                    className="inline-flex items-center gap-1.5 text-[11px] font-mono text-neutral-600 hover:text-[#0A0A0A] min-h-[36px]"
                  >
                    <ArrowLeft className="w-3.5 h-3.5" />
                    <span>ALL PROJECTS</span>
                  </Link>
                  <button
                    type="button"
                    onClick={() => setDrawerOpen(false)}
                    className="inline-flex items-center justify-center min-h-[40px] min-w-[40px] rounded-xl bg-white border border-neutral-200 text-[#0A0A0A]"
                    aria-label="Close project menu"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                <h2 className="font-bold text-sm text-[#0A0A0A] leading-snug break-words">
                  {projectTitle}
                </h2>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[10px] font-medium uppercase tracking-wider">
                    {targetJournal}
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-white text-neutral-600 text-[10px] font-mono border border-neutral-200 truncate max-w-[160px]">
                    {fieldOfStudy}
                  </span>
                </div>
              </div>

              {/* Project Modules */}
              <nav className="p-3 space-y-1">
                <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-400 px-3 py-1.5">
                  RESEARCH WORKSPACE
                </div>
                {links.map((link) => {
                  const Icon = link.icon;
                  const isActive = link.exact
                    ? pathname === link.href
                    : pathname.startsWith(link.href);

                  return (
                    <Link
                      key={link.href}
                      href={link.href}
                      onClick={() => setDrawerOpen(false)}
                      className={`flex items-center justify-between px-3.5 py-3 rounded-xl text-sm font-medium tracking-wide transition-all min-h-[46px] ${
                        isActive
                          ? 'bg-[#0A0A0A] text-white shadow-xs'
                          : 'text-neutral-700 hover:bg-neutral-100 hover:text-[#0A0A0A]'
                      }`}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            isActive ? 'text-white' : 'text-neutral-400'
                          }`}
                        />
                        <span className="truncate">{link.label}</span>
                      </div>
                      <ChevronRight
                        className={`w-4 h-4 shrink-0 ${
                          isActive ? 'text-neutral-300' : 'text-neutral-400'
                        }`}
                      />
                    </Link>
                  );
                })}
              </nav>
            </div>

            <div className="p-4 border-t border-neutral-200 bg-[#FAFAFA]">
              <div className="p-3 bg-white rounded-xl border border-neutral-200">
                <div className="flex items-center gap-1.5 text-[10px] font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
                  <Bookmark className="w-3 h-3 text-[#0A0A0A]" />
                  <span>LOCAL INTEGRITY</span>
                </div>
                <p className="text-[10px] text-neutral-500 mt-1 leading-relaxed">
                  SQLite database &amp; file assets reside locally on your workstation.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Desktop / Laptop Fixed Sidebar (>= 1024px) */}
      <aside className="hidden lg:flex w-60 xl:w-64 bg-white border-r border-neutral-200 flex-col justify-between shrink-0 select-none min-h-[calc(100vh-4rem)] no-print">
        <div>
          {/* Project Header Info */}
          <div className="p-5 border-b border-neutral-200 bg-[#FAFAFA]">
            <Link
              href="/projects"
              className="inline-flex items-center gap-1.5 text-[11px] font-mono text-neutral-500 hover:text-[#0A0A0A] mb-3 transition-colors"
            >
              <ArrowLeft className="w-3 h-3" />
              <span>ALL PROJECTS</span>
            </Link>

            <h2 className="font-bold text-sm text-[#0A0A0A] leading-snug truncate" title={projectTitle}>
              {projectTitle}
            </h2>

            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[10px] font-medium uppercase tracking-wider">
                {targetJournal}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-white text-neutral-600 text-[10px] font-mono border border-neutral-200 truncate max-w-[120px]">
                {fieldOfStudy}
              </span>
            </div>
          </div>

          {/* Navigation list */}
          <nav className="p-3.5 space-y-1">
            <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-400 px-3 py-1.5">
              RESEARCH WORKSPACE
            </div>
            {links.map((link) => {
              const Icon = link.icon;
              const isActive = link.exact
                ? pathname === link.href
                : pathname.startsWith(link.href);

              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={`flex items-center justify-between px-3.5 py-2.5 rounded-xl text-xs font-medium tracking-wide transition-all ${
                    isActive
                      ? 'bg-[#0A0A0A] text-white shadow-xs'
                      : 'text-neutral-600 hover:bg-neutral-100 hover:text-[#0A0A0A]'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon
                      className={`w-4 h-4 shrink-0 ${
                        isActive ? 'text-white' : 'text-neutral-400'
                      }`}
                    />
                    <span className="truncate">{link.label}</span>
                  </div>
                  {isActive && <ChevronRight className="w-3.5 h-3.5 text-neutral-300 shrink-0" />}
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Bottom info banner */}
        <div className="p-4 border-t border-neutral-200 bg-[#FAFAFA]">
          <div className="p-3 bg-white rounded-xl border border-neutral-200">
            <div className="flex items-center gap-1.5 text-[10px] font-mono font-semibold text-[#0A0A0A] uppercase tracking-wider">
              <Bookmark className="w-3 h-3 text-[#0A0A0A]" />
              <span>LOCAL INTEGRITY</span>
            </div>
            <p className="text-[10px] text-neutral-500 mt-1 leading-relaxed">
              SQLite database &amp; file assets reside locally on your workstation.
            </p>
          </div>
        </div>
      </aside>

      {/* One-Handed Mobile Bottom Quick Bar inside Project Workspace (Suppressed in AI Chat) */}
      {!isAiWorkspace && (
        <nav
          aria-label="Project Quick Navigation"
          className="fixed bottom-0 inset-x-0 z-40 md:hidden bg-white/95 backdrop-blur-md border-t border-neutral-200 px-1.5 pb-[env(safe-area-inset-bottom)] no-print"
        >
          <div className="grid grid-cols-5 items-center max-w-xl mx-auto">
            {quickTabs.map((link) => {
              const Icon = link.icon;
              const isActive = link.exact
                ? pathname === link.href
                : pathname.startsWith(link.href);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={`flex flex-col items-center justify-center gap-0.5 py-2 min-h-[54px] rounded-xl transition-colors ${
                    isActive
                      ? 'text-[#0A0A0A] font-bold'
                      : 'text-neutral-500 hover:text-[#0A0A0A]'
                  }`}
                >
                  <div
                    className={`px-2.5 py-1 rounded-full transition-colors ${
                      isActive ? 'bg-[#0A0A0A] text-white' : ''
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                  </div>
                  <span className="text-[10px] leading-none">{link.shortLabel}</span>
                </Link>
              );
            })}
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              className="flex flex-col items-center justify-center gap-0.5 py-2 min-h-[54px] text-neutral-500 hover:text-[#0A0A0A]"
              aria-label="Open all project sections"
            >
              <div className="px-2.5 py-1 rounded-full">
                <MoreHorizontal className="w-4 h-4" />
              </div>
              <span className="text-[10px] leading-none">Sections</span>
            </button>
          </div>
        </nav>
      )}
    </>
  );
}

