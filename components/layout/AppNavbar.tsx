'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  FolderKanban,
  Database,
  BarChart3,
  HardDrive,
  Settings,
  ShieldCheck,
  Cpu,
  Layers,
  Sparkles,
  Home,
  BrainCircuit,
  Image as ImageIcon,
} from 'lucide-react';

export default function AppNavbar() {
  const pathname = usePathname();
  const isHomepage = pathname === '/';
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
    if (isHomepage) return;
    fetch('/api/ai/status')
      .then((res) => res.json())
      .then((data) => {
        const configured = !!(data.active?.configured ?? data.groq?.configured ?? data.openai?.configured);
        setAiStatus({
          online: !!data.ollama?.online,
          cloudConfigured: configured,
          provider: data.active?.provider || data.primaryProvider || 'groq',
          model: data.active?.model || data.groq?.model || data.openai?.model || 'openai/gpt-oss-120b',
          endpoint: data.ollama?.endpoint || 'http://localhost:11434',
        });
      })
      .catch(() => {});
  }, [isHomepage]);

  if (isHomepage) return null;

  const navLinks = [
    { href: '/dashboard', label: 'Dashboard', icon: Home },
    { href: '/projects', label: 'Projects', icon: FolderKanban },
    { href: '/figures', label: 'Figure Studio', icon: ImageIcon },
    { href: '/automl', label: 'AutoML Studio', icon: BrainCircuit },
    { href: '/ai', label: 'AI Search', icon: Sparkles },
    { href: '/storage', label: 'Local Storage', icon: HardDrive },
    { href: '/settings', label: 'Settings', icon: Settings },
  ];

  return (
    <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-md text-[#0A0A0A] border-b border-neutral-200 select-none">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
        {/* Brand */}
        <div className="flex items-center gap-3 shrink-0">
          <Link href="/" className="flex items-center gap-2.5 group whitespace-nowrap">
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

        {/* Center Nav */}
        <nav className="flex items-center gap-1 sm:gap-1.5 min-w-0">
          {navLinks.map((item) => {
            const Icon = item.icon;
            const isActive =
              item.href === '/dashboard'
                ? pathname === '/dashboard'
                : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-xs font-medium tracking-wide transition-all whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-[#0A0A0A] text-white shadow-xs'
                    : 'text-neutral-600 hover:text-[#0A0A0A] hover:bg-neutral-100'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="hidden md:inline">{item.label}</span>
              </Link>
            );
          })}
        </nav>

        {/* Right Status & Primary CTA */}
        <div className="hidden lg:flex items-center gap-2.5 shrink-0 whitespace-nowrap">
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
            <span>
              {aiStatus.cloudConfigured
                ? `${aiStatus.provider.toUpperCase()} ACTIVE`
                : aiStatus.online
                ? 'OLLAMA ACTIVE'
                : 'LOCAL ENGINE'}
            </span>
          </div>

          <Link
            href="/projects/new"
            className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-[0_6px_16px_-6px_rgba(0,0,0,0.3)] whitespace-nowrap shrink-0"
          >
            + Create Project
          </Link>
        </div>
      </div>
    </header>
  );
}

