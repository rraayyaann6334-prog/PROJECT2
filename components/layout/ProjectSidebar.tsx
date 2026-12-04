'use client';

import React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Layers,
  Database,
  Sparkles,
  BarChart3,
  Image as ImageIcon,
  BrainCircuit,
  Bot,
  FileText,
  ArrowLeft,
  ChevronRight,
  Bookmark,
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
  const pathname = usePathname();

  const links = [
    {
      href: `/projects/${projectId}`,
      label: 'Project Overview',
      icon: Layers,
      exact: true,
    },
    {
      href: `/projects/${projectId}/datasets`,
      label: 'Datasets & Explorer',
      icon: Database,
      exact: false,
    },
    {
      href: `/projects/${projectId}/analysis`,
      label: 'Statistical Analysis',
      icon: BarChart3,
      exact: false,
    },
    {
      href: `/projects/${projectId}/figures`,
      label: 'Research Figure Studio',
      icon: ImageIcon,
      exact: false,
    },
    {
      href: `/projects/${projectId}/ml`,
      label: 'AutoML Studio',
      icon: BrainCircuit,
      exact: false,
    },
    {
      href: `/projects/${projectId}/ai`,
      label: 'AI Research Assistant',
      icon: Bot,
      exact: false,
    },
    {
      href: `/projects/${projectId}/report`,
      label: 'Report Generator',
      icon: FileText,
      exact: false,
    },
  ];

  return (
    <aside className="w-64 bg-white border-r border-neutral-200 flex flex-col justify-between shrink-0 select-none min-h-[calc(100vh-4rem)]">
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
                <div className="flex items-center gap-2.5">
                  <Icon
                    className={`w-4 h-4 ${
                      isActive ? 'text-white' : 'text-neutral-400'
                    }`}
                  />
                  <span>{link.label}</span>
                </div>
                {isActive && <ChevronRight className="w-3.5 h-3.5 text-neutral-300" />}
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
  );
}

