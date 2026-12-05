'use client';

import React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Home,
  FolderKanban,
  BrainCircuit,
  Sparkles,
  HardDrive,
  Settings,
  ChevronRight,
  Cpu,
  Image as ImageIcon,
} from 'lucide-react';

interface AppShellProps {
  children: React.ReactNode;
}

export default function AppShell({ children }: AppShellProps) {
  const pathname = usePathname() || '/';
  const isHomepage = pathname === '/';
  // Project sub-pages (/projects/[id]...) already mount their own ProjectSidebar
  const isProjectWorkspace =
    pathname.startsWith('/projects/') && pathname !== '/projects/new';

  if (isHomepage || isProjectWorkspace) {
    return <main>{children}</main>;
  }

  const sidebarLinks = [
    { href: '/dashboard', label: 'Dashboard', icon: Home, exact: true },
    { href: '/projects', label: 'Projects', icon: FolderKanban, exact: false },
    { href: '/figures', label: 'Research Figure Studio', icon: ImageIcon, badge: 'FIG', exact: false },
    { href: '/automl', label: 'AutoML Studio', icon: BrainCircuit, badge: 'ML', exact: false },
    { href: '/ai', label: 'AI Search', icon: Sparkles, exact: false },
    { href: '/storage', label: 'Local Storage', icon: HardDrive, exact: false },
    { href: '/settings', label: 'Settings', icon: Settings, exact: false },
  ];

  return (
    <div className="flex min-h-[calc(100vh-4rem)]">
      {/* Main Workspace Sidebar */}
      <aside className="hidden md:flex w-[272px] bg-white border-r border-neutral-200 flex-col justify-between shrink-0 select-none">
        <div className="p-4 space-y-5">
          <div className="p-3.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <div className="text-[10px] font-mono font-semibold text-neutral-500 uppercase tracking-widest">
              WORKSPACE NAVIGATION
            </div>
            <div className="text-xs font-bold text-[#0A0A0A] mt-0.5">
              ResearchMate Suite
            </div>
          </div>

          <nav className="space-y-1" aria-label="Main Sidebar">
            {sidebarLinks.map((item) => {
              const Icon = item.icon;
              const isActive = item.exact
                ? pathname === item.href
                : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  data-testid={`sidebar-${item.href.replace('/', '')}`}
                  className={`flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl text-xs font-medium tracking-wide transition-all whitespace-nowrap ${
                    isActive
                      ? 'bg-[#0A0A0A] text-white shadow-xs'
                      : 'text-neutral-600 hover:bg-neutral-100 hover:text-[#0A0A0A]'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-neutral-500'}`} />
                    <span className="truncate">{item.label}</span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {item.badge && (
                      <span
                        className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold ${
                          isActive ? 'bg-white text-[#0A0A0A]' : 'bg-[#0A0A0A] text-white'
                        }`}
                      >
                        {item.badge}
                      </span>
                    )}
                    {isActive && <ChevronRight className="w-3.5 h-3.5 text-neutral-300" />}
                  </div>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-neutral-200 bg-[#FAFAFA]">
          <Link
            href="/automl"
            className="block p-3 bg-white rounded-xl border border-neutral-200 hover:border-[#0A0A0A] transition-colors"
          >
            <div className="flex items-center gap-1.5 text-[10px] font-mono font-bold text-[#0A0A0A] uppercase">
              <Cpu className="w-3.5 h-3.5" />
              <span>AutoML Recommendation Engine</span>
            </div>
            <p className="text-[10px] text-neutral-500 mt-1 leading-relaxed">
              89-algorithm 13-category engine, Optuna tuning, SHAP XAI &amp; model comparison.
            </p>
          </Link>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 bg-[#FAFAFA]">{children}</main>
    </div>
  );
}
