'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  ArrowRight,
  ArrowDown,
  BarChart3,
  Cpu,
  FileText,
  Database,
  Layers,
  Sparkles,
  Check,
  Menu,
  X,
} from 'lucide-react';
import MonochromeScientificBackdrop from '@/components/home/MonochromeScientificBackdrop';

function useScrollReveal() {
  const ref = useRef<HTMLDivElement | null>(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setVisible(true);
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return { ref, visible };
}

export default function LandingPage() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const pillarsReveal = useScrollReveal();
  const architectureReveal = useScrollReveal();

  const navItems = [
    { href: '/dashboard', label: 'Dashboard' },
    { href: '/projects', label: 'Projects' },
    { href: '/figures', label: 'Figure Studio' },
    { href: '/automl', label: 'AutoML Studio' },
    { href: '/ai', label: 'AI Assistant' },
    { href: '/storage', label: 'Storage' },
    { href: '/settings', label: 'Settings' },
  ];

  const bottomStripFeatures = [
    {
      num: '01',
      title: 'Statistical Analysis',
      subtitle: 'Rigorous & reproducible.',
      icon: BarChart3,
      href: '/projects',
    },
    {
      num: '02',
      title: 'AutoML Studio',
      subtitle: 'Recommend, tune & compare.',
      icon: Cpu,
      href: '/automl',
    },
    {
      num: '03',
      title: 'Scientific Reports',
      subtitle: 'Journal-ready output.',
      icon: FileText,
      href: '/projects',
    },
  ];

  const coreCapabilities = [
    {
      num: '01',
      title: 'Tabular Processing & Cleaning',
      description:
        'Automatic schema profiling, numerical and categorical detection, deterministic missing-value imputation, IQR outlier filtering, and dataset lineage tracking.',
      icon: Database,
      href: '/projects',
    },
    {
      num: '02',
      title: 'Statistical Testing Suite',
      description:
        'Welch’s t-test, Paired t-test, One-Way ANOVA with Tukey HSD, Mann-Whitney U, Pearson/Spearman correlation, Chi-square, and OLS regression with APA reporting.',
      icon: BarChart3,
      href: '/projects',
    },
    {
      num: '03',
      title: 'Publication Figure Studio',
      description:
        'Nature, Science, Cell, and IEEE column-compliant vector SVG charts with p-value brackets, error bars, PCA scatters, heatmaps, and 300 DPI PDF/PNG exports.',
      icon: Layers,
      href: '/projects',
    },
    {
      num: '04',
      title: 'AutoML Studio & Model Recommendation',
      description:
        'Automated dataset profiling, multi-task detection, 89-algorithm (13-category) suitability recommendation, Optuna hyperparameter optimization, SHAP explainability, and 13-section PDF reports.',
      icon: Sparkles,
      href: '/automl',
    },
  ];

  return (
    <div className="min-h-screen bg-[#FAFAFA] text-[#0A0A0A] flex flex-col font-sans selection:bg-[#0A0A0A] selection:text-white scroll-smooth">
      {/* Minimal Luxury Navigation */}
      <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-md border-b border-neutral-200/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-8 lg:px-10 h-16 flex items-center justify-between gap-4 sm:gap-6">
          <Link href="/" className="flex items-center gap-3 group shrink-0">
            <div className="w-8 h-8 rounded-lg bg-[#0A0A0A] text-white font-bold text-xs tracking-wider flex items-center justify-center transition-transform duration-300 group-hover:scale-105">
              RM
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-bold tracking-tight text-[#0A0A0A] text-base">
                ResearchMate
              </span>
              <span className="hidden sm:inline text-[10px] font-mono uppercase tracking-widest text-neutral-400">
                SCIENTIFIC SUITE
              </span>
            </div>
          </Link>

          <nav className="hidden lg:flex items-center gap-6 xl:gap-8">
            {navItems.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className="text-xs font-medium tracking-wide text-neutral-600 hover:text-[#0A0A0A] transition-colors relative py-1 whitespace-nowrap after:content-[''] after:absolute after:left-0 after:bottom-0 after:w-0 after:h-[1px] after:bg-[#0A0A0A] hover:after:w-full after:transition-all after:duration-300"
              >
                {item.label}
              </Link>
            ))}
          </nav>

          <div className="hidden lg:flex items-center gap-3 shrink-0">
            <Link
              href="/dashboard"
              className="px-4 py-2 rounded-full text-xs font-medium text-neutral-700 hover:text-[#0A0A0A] hover:bg-neutral-100 transition-colors"
            >
              Workspace
            </Link>
            <Link
              href="/projects/new"
              className="px-5 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-all shadow-[0_6px_20px_-6px_rgba(0,0,0,0.3)] hover:-translate-y-0.5 whitespace-nowrap"
            >
              Create Project
            </Link>
          </div>

          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            className="lg:hidden min-h-[44px] min-w-[44px] flex items-center justify-center rounded-xl border border-neutral-200 text-[#0A0A0A]"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileMenuOpen}
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {/* Mobile / Tablet Nav Menu */}
        {mobileMenuOpen && (
          <div className="lg:hidden border-t border-neutral-200 bg-white px-4 sm:px-6 py-4 space-y-2 shadow-lg">
            {navItems.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileMenuOpen(false)}
                className="flex items-center justify-between text-sm font-medium text-neutral-700 hover:text-[#0A0A0A] hover:bg-neutral-50 px-3 py-2.5 rounded-xl min-h-[44px]"
              >
                <span>{item.label}</span>
                <ArrowRight className="w-3.5 h-3.5 text-neutral-400" />
              </Link>
            ))}
            <div className="pt-2 flex flex-col sm:flex-row gap-2">
              <Link
                href="/projects/new"
                onClick={() => setMobileMenuOpen(false)}
                className="w-full sm:w-auto text-center px-5 py-3 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold min-h-[44px] inline-flex items-center justify-center"
              >
                Create Project
              </Link>
            </div>
          </div>
        )}
      </header>

      {/* Main Hero Section */}
      <section className="relative overflow-hidden bg-gradient-to-b from-white via-[#FAFAFA] to-[#F5F5F5] border-b border-neutral-200">
        <MonochromeScientificBackdrop />

        <div className="relative z-10 max-w-5xl mx-auto px-4 sm:px-8 lg:px-10 pt-12 pb-14 lg:pt-24 lg:pb-28">
          <div className="flex flex-col items-center text-center space-y-6 sm:space-y-7">
            <div className="animate-rm-fade-up inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-white border border-neutral-200 shadow-xs text-[10px] sm:text-[11px] font-mono uppercase tracking-widest text-neutral-600">
              <span className="w-1.5 h-1.5 rounded-full bg-[#0A0A0A]" />
              <span>Computational Research Architecture</span>
            </div>

            <h1 className="animate-rm-fade-up-1 text-4xl sm:text-6xl xl:text-[4.6rem] font-extrabold tracking-[-0.04em] leading-[1.02] sm:leading-[0.98] text-[#0A0A0A] max-w-4xl">
              From Data to Publication.
            </h1>

            <p className="animate-rm-fade-up-2 text-sm sm:text-lg text-neutral-600 leading-relaxed max-w-2xl font-normal">
              A unified scientific platform for statistical analysis, machine learning, figure generation and publication-ready research reports.
            </p>

            {/* Black Rounded CTA Buttons */}
            <div className="animate-rm-fade-up-3 w-full sm:w-auto flex flex-col sm:flex-row items-stretch sm:items-center justify-center gap-3 pt-1">
              <Link
                href="/projects/new"
                className="inline-flex items-center justify-center gap-2.5 px-7 py-3.5 min-h-[46px] rounded-full bg-[#0A0A0A] text-white text-sm font-semibold tracking-tight shadow-[0_14px_30px_-10px_rgba(0,0,0,0.4)] hover:bg-neutral-800 hover:-translate-y-0.5 transition-all duration-300"
              >
                <span>Create Project</span>
                <ArrowRight className="w-4 h-4" />
              </Link>

              <a
                href="#features"
                className="inline-flex items-center justify-center gap-2.5 px-7 py-3.5 min-h-[46px] rounded-full bg-[#262626] text-white text-sm font-semibold tracking-tight shadow-[0_10px_24px_-10px_rgba(0,0,0,0.3)] hover:bg-[#0A0A0A] hover:-translate-y-0.5 transition-all duration-300"
              >
                <span>Explore Features</span>
                <ArrowDown className="w-4 h-4 text-neutral-300" />
              </a>
            </div>

            {/* Subtle Specification Footnote */}
            <div className="animate-rm-fade-up-3 pt-4 border-t border-neutral-200/80 flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-[11px] font-mono text-neutral-500">
              <span className="inline-flex items-center gap-1.5">
                <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
                SQLite Local Vault
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
                Nature / Science / IEEE
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
                PDF, DOCX &amp; Vector SVG
              </span>
            </div>
          </div>
        </div>

        {/* Bottom Feature Strip */}
        <div className="relative z-10 border-t border-neutral-200 bg-white/85 backdrop-blur-sm">
          <div className="max-w-7xl mx-auto px-5 sm:px-8 lg:px-10">
            <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-neutral-200">
              {bottomStripFeatures.map((item) => {
                const Icon = item.icon;
                return (
                  <Link
                    key={item.num}
                    href={item.href}
                    className="group py-6 md:px-8 first:md:pl-0 last:md:pr-0 flex items-start justify-between gap-4 hover:bg-neutral-50/70 transition-colors"
                  >
                    <div className="flex items-start gap-4">
                      <div className="w-10 h-10 rounded-full border border-neutral-200 bg-neutral-50 flex items-center justify-center shrink-0 group-hover:bg-[#0A0A0A] group-hover:border-[#0A0A0A] transition-colors duration-300">
                        <Icon className="w-4 h-4 text-[#0A0A0A] group-hover:text-white transition-colors duration-300" />
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-[10px] font-mono text-neutral-400">
                            {item.num}
                          </span>
                          <h2 className="text-sm font-bold text-[#0A0A0A] tracking-tight">
                            {item.title}
                          </h2>
                        </div>
                        <p className="text-xs text-neutral-500 mt-1">
                          {item.subtitle}
                        </p>
                      </div>
                    </div>
                    <ArrowRight className="w-4 h-4 text-neutral-300 group-hover:text-[#0A0A0A] group-hover:translate-x-1 transition-all mt-1 shrink-0" />
                  </Link>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Core Scientific Capabilities Section (#features) */}
      <section
        id="features"
        ref={pillarsReveal.ref}
        className={`bg-white py-20 px-5 sm:px-8 lg:px-10 transition-all duration-700 ${
          pillarsReveal.visible ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-6'
        }`}
      >
        <div className="max-w-7xl mx-auto space-y-12">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-neutral-200 pb-6">
            <div className="space-y-2">
              <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-400">
                PLATFORM ARCHITECTURE
              </div>
              <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-[#0A0A0A]">
                Engineered for Empirical Rigor.
              </h2>
            </div>
            <p className="text-sm text-neutral-500 max-w-md leading-relaxed">
              Every statistical test, holdout classification metric, vector graphic, and manuscript export traces directly to your verified project dataset.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {coreCapabilities.map((cap) => {
              const Icon = cap.icon;
              return (
                <Link
                  key={cap.num}
                  href={cap.href}
                  className="group rounded-2xl bg-[#FAFAFA] border border-neutral-200 p-6 flex flex-col justify-between gap-6 hover:bg-white hover:border-[#0A0A0A] hover:shadow-[0_20px_50px_-20px_rgba(0,0,0,0.14)] hover:-translate-y-1 transition-all duration-300"
                >
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <div className="w-10 h-10 rounded-xl bg-white border border-neutral-200 flex items-center justify-center group-hover:bg-[#0A0A0A] group-hover:border-[#0A0A0A] transition-colors">
                        <Icon className="w-4 h-4 text-[#0A0A0A] group-hover:text-white transition-colors" />
                      </div>
                      <span className="text-xs font-mono text-neutral-400">
                        {cap.num}
                      </span>
                    </div>

                    <h3 className="text-base font-bold text-[#0A0A0A] tracking-tight">
                      {cap.title}
                    </h3>
                    <p className="text-xs text-neutral-600 leading-relaxed">
                      {cap.description}
                    </p>
                  </div>

                  <div className="flex items-center gap-1.5 text-xs font-semibold text-[#0A0A0A]">
                    <span>Launch Module</span>
                    <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                  </div>
                </Link>
              );
            })}
          </div>
        </div>
      </section>

      {/* Monochrome Computational Specifications Band */}
      <section
        ref={architectureReveal.ref}
        className={`bg-[#F5F5F5] border-t border-neutral-200 py-16 px-5 sm:px-8 lg:px-10 transition-all duration-700 ${
          architectureReveal.visible ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-6'
        }`}
      >
        <div className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-4">
            <div className="text-[11px] font-mono uppercase tracking-widest text-neutral-500">
              SINGLE-SOURCE INTEGRITY
            </div>
            <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-[#0A0A0A]">
              Deterministic pipelines from raw CSV ingest to journal submission.
            </h2>
            <p className="text-sm text-neutral-600 max-w-2xl leading-relaxed">
              Manage custom researchers and multi-institution affiliations per project, train leakage-free models with fixed random seeds, auto-generate journal-calibrated figures, and compile verified PDF, DOCX, and HTML reports in seconds.
            </p>
            <div className="pt-2 flex flex-wrap gap-3">
              <Link
                href="/projects/new"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 transition-all"
              >
                <span>Create Project</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-full bg-white text-[#0A0A0A] border border-neutral-300 text-xs font-semibold hover:border-[#0A0A0A] transition-all"
              >
                <span>Open Dashboard</span>
              </Link>
            </div>
          </div>

          <div className="lg:col-span-5 bg-white border border-neutral-200 rounded-2xl p-6 shadow-xs space-y-3 font-mono text-xs">
            <div className="text-[10px] uppercase tracking-widest text-neutral-400 pb-2 border-b border-neutral-200">
              PLATFORM SPECIFICATIONS
            </div>
            {[
              { label: 'Persistence Layer', value: 'Local SQLite + Prisma ORM' },
              { label: 'Figure Engine', value: 'Shared Vector SVG (v2.0.0)' },
              { label: 'Export Rasterization', value: '300 / 600 DPI Publication' },
              { label: 'ML Validation', value: 'Stratified 75/25 • Seed 42' },
              { label: 'Manuscript Outputs', value: 'PDF • DOCX • HTML • SVG' },
            ].map((spec) => (
              <div
                key={spec.label}
                className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 py-1.5 border-b border-neutral-100 last:border-b-0"
              >
                <span className="text-neutral-500">{spec.label}</span>
                <span className="font-semibold text-[#0A0A0A]">{spec.value}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Editorial Footer */}
      <footer className="border-t border-neutral-200 bg-white text-neutral-500 py-8 px-4 sm:px-8 lg:px-10 text-xs font-mono">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4 text-center sm:text-left">
          <div className="flex flex-wrap items-center justify-center sm:justify-start gap-2">
            <span className="font-bold text-[#0A0A0A]">RESEARCHMATE</span>
            <span>•</span>
            <span>Precision Scientific Analytics &amp; Reporting Platform</span>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-x-6 gap-y-2">
            <Link href="/dashboard" className="hover:text-[#0A0A0A] transition-colors py-1">
              Dashboard
            </Link>
            <Link href="/projects" className="hover:text-[#0A0A0A] transition-colors py-1">
              Projects
            </Link>
            <Link href="/automl" className="hover:text-[#0A0A0A] transition-colors py-1">
              AutoML
            </Link>
            <Link href="/ai" className="hover:text-[#0A0A0A] transition-colors py-1">
              AI Assistant
            </Link>
            <Link href="/settings" className="hover:text-[#0A0A0A] transition-colors py-1">
              Settings
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
