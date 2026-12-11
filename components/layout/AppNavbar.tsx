'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Menu,
  X,
  Plus,
  Cpu,
  ChevronRight,
  MoreHorizontal,
} from 'lucide-react';
import { MAIN_NAV_LINKS } from '@/components/layout/nav-links';

export default function AppNavbar() {
  const pathname = usePathname() || '/';
  const isHomepage = pathname === '/';
  const isProjectWorkspace =
    pathname.startsWith('/projects/') && pathname !== '/projects/new';
  const isAiRoute = pathname === '/ai' || pathname.endsWith('/ai');

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [aiStatus, setAiStatus] = useState<{
    online: boolean;
    cloudConfigured: boolean;
    provider: string;
    model: string;
    endpoint: string;
  }>({
    online: false,
    cloudConfigured: false,
    provider: 'groq',
    model: 'openai/gpt-oss-120b',
    endpoint: 'http://localhost:11434',
  });

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [pathname]);

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileMenuOpen(false);
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [mobileMenuOpen]);

  useEffect(() => {
    if (isHomepage) return;
    fetch('/api/ai/status')
      .then((res) => res.json())
      .then((data) => {
        const configured = !!(
          data.active?.configured ??
          data.groq?.configured ??
          data.openai?.configured
        );
        setAiStatus({
          online: !!data.ollama?.online,
          cloudConfigured: configured,
          provider: data.active?.provider || data.primaryProvider || 'groq',
          model:
            data.active?.model ||
            data.groq?.model ||
            data.openai?.model ||
            'openai/gpt-oss-120b',
          endpoint: data.ollama?.endpoint || 'http://localhost:11434',
        });
      })
      .catch(() => {});
  }, [isHomepage]);

  if (isHomepage) return null;

  const engineLabel = aiStatus.cloudConfigured
    ? `${aiStatus.provider.toUpperCase()} ACTIVE`
    : aiStatus.online
    ? 'OLLAMA ACTIVE'
    : 'LOCAL ENGINE';

  const dockLinks = MAIN_NAV_LINKS.slice(0, 4);

  return (
    <>
      <header className="sticky top-0 z-40 bg-white/95 backdrop-blur-md text-[#0A0A0A] border-b border-neutral-200 select-none no-print">
        <div className="max-w-7xl mx-auto px-3.5 sm:px-6 lg:px-8 h-14 sm:h-16 flex items-center justify-between gap-2 sm:gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5 min-w-0 shrink-0">
            <Link href="/" className="flex items-center gap-2 sm:gap-2.5 group whitespace-nowrap">
              <div className="w-8 h-8 rounded-lg bg-[#0A0A0A] text-white font-bold flex items-center justify-center text-xs tracking-wider transition-transform group-hover:scale-105 shrink-0">
                RM
              </div>
              <div className="flex flex-col whitespace-nowrap">
                <span className="font-bold tracking-tight text-[#0A0A0A] text-sm leading-none">
                  ResearchMate
                </span>
                <span className="text-[9px] font-mono tracking-widest text-neutral-400 uppercase mt-0.5">
                  Scientific Platform
                </span>
              </div>
            </Link>
          </div>

          {/* Desktop Center Nav (>= 1024px) */}
          <nav className="hidden lg:flex items-center gap-0.5 xl:gap-1.5 min-w-0" aria-label="Primary Navigation">
            {MAIN_NAV_LINKS.map((item) => {
              const Icon = item.icon;
              const isActive = item.exact
                ? pathname === item.href
                : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center gap-1.5 px-2 xl:px-2.5 py-1.5 rounded-full text-[11px] xl:text-xs font-medium tracking-wide transition-all whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'bg-[#0A0A0A] text-white shadow-xs'
                      : 'text-neutral-600 hover:text-[#0A0A0A] hover:bg-neutral-100'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>

          {/* Desktop Right Status & Primary CTA */}
          <div className="hidden lg:flex items-center gap-2 xl:gap-2.5 shrink-0 whitespace-nowrap">
            <div
              className="hidden xl:flex items-center gap-1.5 px-3 py-1 rounded-full text-[10px] font-mono border bg-neutral-50 text-neutral-600 border-neutral-200 whitespace-nowrap shrink-0"
              title={
                aiStatus.cloudConfigured
                  ? `${aiStatus.provider.toUpperCase()} (${aiStatus.model}) configured`
                  : aiStatus.online
                  ? `Ollama connected at ${aiStatus.endpoint}`
                  : 'Local Scientific Engine active'
              }
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#0A0A0A]" />
              <span>{engineLabel}</span>
            </div>

            <Link
              href="/projects/new"
              className="px-3.5 xl:px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-[0_6px_16px_-6px_rgba(0,0,0,0.3)] whitespace-nowrap shrink-0"
            >
              + Create Project
            </Link>
          </div>

          {/* Mobile & Tablet Controls (< 1024px) */}
          <div className="flex lg:hidden items-center gap-2 shrink-0">
            <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-mono border bg-neutral-50 text-neutral-600 border-neutral-200 whitespace-nowrap">
              <span className="w-1.5 h-1.5 rounded-full bg-[#0A0A0A]" />
              <span>{engineLabel}</span>
            </div>

            <Link
              href="/projects/new"
              className="hidden sm:inline-flex items-center gap-1 px-3 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold whitespace-nowrap min-h-[40px]"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Project</span>
            </Link>

            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              className="inline-flex items-center justify-center min-h-[44px] min-w-[44px] rounded-xl border border-neutral-200 bg-white text-[#0A0A0A] hover:border-[#0A0A0A] transition-colors"
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>
      </header>

      {/* Collapsible Mobile / Tablet Navigation Drawer (< 1024px) */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex justify-end no-print" role="dialog" aria-modal="true" aria-label="ResearchMate Navigation">
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-[2px]"
            onClick={() => setMobileMenuOpen(false)}
          />
          <div className="relative z-10 w-full max-w-[320px] bg-white h-full border-l border-neutral-200 shadow-2xl flex flex-col justify-between overflow-y-auto">
            <div>
              <div className="px-4 py-3.5 border-b border-neutral-200 flex items-center justify-between gap-3 sticky top-0 bg-white z-10">
                <div className="flex items-center gap-2.5 min-w-0">
                  <div className="w-8 h-8 rounded-lg bg-[#0A0A0A] text-white font-bold flex items-center justify-center text-xs shrink-0">
                    RM
                  </div>
                  <div className="min-w-0">
                    <div className="font-bold text-sm text-[#0A0A0A] leading-tight truncate">
                      ResearchMate
                    </div>
                    <div className="text-[10px] font-mono text-neutral-500 uppercase tracking-wider">
                      Navigation Suite
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setMobileMenuOpen(false)}
                  className="inline-flex items-center justify-center min-h-[44px] min-w-[44px] rounded-xl border border-neutral-200 text-[#0A0A0A] hover:border-[#0A0A0A]"
                  aria-label="Close navigation menu"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              <div className="p-3.5 space-y-1.5">
                <div className="px-3 py-1 text-[10px] font-mono uppercase tracking-widest text-neutral-400">
                  PLATFORM MODULES
                </div>
                {MAIN_NAV_LINKS.map((item) => {
                  const Icon = item.icon;
                  const isActive = item.exact
                    ? pathname === item.href
                    : pathname.startsWith(item.href);
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      onClick={() => setMobileMenuOpen(false)}
                      className={`flex items-center justify-between gap-2 px-3.5 py-3 rounded-xl text-sm font-medium transition-all min-h-[46px] ${
                        isActive
                          ? 'bg-[#0A0A0A] text-white'
                          : 'text-neutral-700 hover:bg-neutral-100 hover:text-[#0A0A0A]'
                      }`}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-neutral-500'}`} />
                        <span className="truncate">{item.sidebarLabel}</span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {item.badge && (
                          <span
                            className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold ${
                              isActive ? 'bg-white text-[#0A0A0A]' : 'bg-[#0A0A0A] text-white'
                            }`}
                          >
                            {item.badge}
                          </span>
                        )}
                        <ChevronRight className={`w-4 h-4 ${isActive ? 'text-neutral-300' : 'text-neutral-400'}`} />
                      </div>
                    </Link>
                  );
                })}
              </div>
            </div>

            <div className="p-4 border-t border-neutral-200 bg-[#FAFAFA] space-y-3">
              <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-white border border-neutral-200 text-[11px] font-mono text-neutral-600">
                <span className="flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-[#0A0A0A]" />
                  <span>Inference Status</span>
                </span>
                <span className="font-bold text-[#0A0A0A]">{engineLabel}</span>
              </div>

              <Link
                href="/projects/new"
                onClick={() => setMobileMenuOpen(false)}
                className="w-full min-h-[46px] inline-flex items-center justify-center gap-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-colors"
              >
                <Plus className="w-4 h-4" />
                <span>Create Research Project</span>
              </Link>
            </div>
          </div>
        </div>
      )}

      {/* One-Handed Mobile Bottom Quick Navigation Dock (Outside Project Workspace & Non-AI Chat) */}
      {!isProjectWorkspace && !isAiRoute && (
        <nav
          aria-label="Mobile Quick Navigation"
          className="fixed bottom-0 inset-x-0 z-40 md:hidden bg-white/95 backdrop-blur-md border-t border-neutral-200 px-1.5 pb-[env(safe-area-inset-bottom)] no-print"
        >
          <div className="grid grid-cols-5 items-center">
            {dockLinks.map((item) => {
              const Icon = item.icon;
              const isActive = item.exact
                ? pathname === item.href
                : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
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
                  <span className="text-[10px] leading-none">{item.shortLabel}</span>
                </Link>
              );
            })}
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="flex flex-col items-center justify-center gap-0.5 py-2 min-h-[54px] text-neutral-500 hover:text-[#0A0A0A]"
              aria-label="More navigation options"
            >
              <div className="px-2.5 py-1 rounded-full">
                <MoreHorizontal className="w-4 h-4" />
              </div>
              <span className="text-[10px] leading-none">Menu</span>
            </button>
          </div>
        </nav>
      )}
    </>
  );
}

