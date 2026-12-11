'use client';

import React, { useState } from 'react';
import { Check, ShieldCheck } from 'lucide-react';

const COHORT_HEATMAP: number[][] = [
  [1.0, 0.92, 0.88, 0.64, 0.31, 0.18],
  [0.92, 1.0, 0.85, 0.59, 0.28, 0.14],
  [0.88, 0.85, 1.0, 0.71, 0.42, 0.25],
  [0.64, 0.59, 0.71, 1.0, 0.54, 0.33],
  [0.31, 0.28, 0.42, 0.54, 1.0, 0.47],
  [0.18, 0.14, 0.25, 0.33, 0.47, 1.0],
];

const HEATMAP_LABELS = ['Rad', 'Per', 'Area', 'Con', 'Tex', 'Sym'];

function grayscaleCell(val: number): string {
  // Pure monochrome luminance interpolation: 0 -> #F5F5F5, 1 -> #141414
  const c = Math.round(245 - val * 225);
  return `rgb(${c}, ${c}, ${c})`;
}

/**
 * Floating luxury monochrome analytics dashboard preview showcasing:
 * - Statistical cohort comparison charts
 * - Kernel distribution plots
 * - ROC-AUC diagnostic curve
 * - Holdout confusion matrix
 * - ML evaluation metrics
 * - Pearson correlation scientific heatmap
 */
export default function FloatingAnalyticsPreview() {
  const [activeDatasetTab, setActiveDatasetTab] = useState<'cohort' | 'holdout'>('cohort');

  return (
    <div className="relative w-full max-w-[650px] mx-auto lg:ml-auto lg:mr-0 select-none">
      {/* Main Floating Instrument Frame */}
      <div className="relative bg-white/95 backdrop-blur-md border border-neutral-200/90 rounded-2xl p-4 sm:p-5 shadow-[0_28px_70px_-18px_rgba(0,0,0,0.16)] transition-transform duration-500 hover:-translate-y-1">
        {/* Window Top Chrome */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 mb-4 border-b border-neutral-200">
          <div className="flex items-center gap-2.5">
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-neutral-300" />
              <span className="w-2 h-2 rounded-full bg-neutral-400" />
              <span className="w-2 h-2 rounded-full bg-[#0A0A0A]" />
            </div>
            <span className="text-[10px] font-mono tracking-widest uppercase text-neutral-500">
              RESEARCHMATE STUDIO  •  WDBC COHORT (N = 569)
            </span>
          </div>

          <div className="flex items-center gap-1 bg-neutral-100 p-0.5 rounded-full border border-neutral-200">
            <button
              type="button"
              onClick={() => setActiveDatasetTab('cohort')}
              className={`px-3 py-1.5 min-h-[32px] rounded-full text-[10px] font-mono transition-colors ${
                activeDatasetTab === 'cohort'
                  ? 'bg-[#0A0A0A] text-white font-semibold'
                  : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              Statistics
            </button>
            <button
              type="button"
              onClick={() => setActiveDatasetTab('holdout')}
              className={`px-3 py-1.5 min-h-[32px] rounded-full text-[10px] font-mono transition-colors ${
                activeDatasetTab === 'holdout'
                  ? 'bg-[#0A0A0A] text-white font-semibold'
                  : 'text-neutral-600 hover:text-[#0A0A0A]'
              }`}
            >
              Holdout ML
            </button>
          </div>
        </div>

        {/* Top Row: Statistical Chart + Distribution Plot */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 mb-3.5">
          {/* 1. Statistical Box / Jitter Comparison */}
          <div
            className={`group rounded-xl border p-3.5 transition-all duration-300 ${
              activeDatasetTab === 'cohort'
                ? 'bg-neutral-50/70 border-neutral-300'
                : 'bg-white border-neutral-200'
            } hover:border-[#0A0A0A]`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="min-w-0">
                <div className="text-[11px] font-semibold text-[#0A0A0A]">
                  Welch&apos;s Cohort Comparison
                </div>
                <div className="text-[9px] font-mono text-neutral-500">
                  t(286.4) = −22.14 • p &lt; 0.0001
                </div>
              </div>
              <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white text-[9px] font-mono shrink-0">
                d = 2.18
              </span>
            </div>

            <svg viewBox="0 0 220 110" className="w-full h-auto overflow-visible">
              {/* Grid lines */}
              <line x1="26" y1="18" x2="210" y2="18" stroke="#EAEAEA" strokeWidth="0.8" />
              <line x1="26" y1="48" x2="210" y2="48" stroke="#EAEAEA" strokeWidth="0.8" />
              <line x1="26" y1="78" x2="210" y2="78" stroke="#EAEAEA" strokeWidth="0.8" />
              {/* Axes */}
              <line x1="26" y1="12" x2="26" y2="92" stroke="#525252" strokeWidth="1" />
              <line x1="26" y1="92" x2="210" y2="92" stroke="#525252" strokeWidth="1" />

              {/* Significance Bracket */}
              <path d="M 76 22 L 76 16 L 164 16 L 164 22" fill="none" stroke="#0A0A0A" strokeWidth="1" />
              <text x="120" y="13" textAnchor="middle" fontSize="9" fontWeight="700" fill="#0A0A0A">
                p &lt; 0.0001 (***)
              </text>

              {/* Group A (Control/Benign) Box + Jitter */}
              <line x1="76" y1="44" x2="76" y2="84" stroke="#525252" strokeWidth="1" />
              <rect x="60" y="54" width="32" height="22" fill="#E5E5E5" stroke="#262626" strokeWidth="1.2" />
              <line x1="60" y1="65" x2="92" y2="65" stroke="#0A0A0A" strokeWidth="1.8" />
              <circle cx="71" cy="60" r="1.6" fill="#525252" />
              <circle cx="80" cy="68" r="1.6" fill="#525252" />
              <circle cx="75" cy="73" r="1.6" fill="#525252" />
              <circle cx="78" cy="57" r="1.6" fill="#525252" />
              <text x="76" y="104" textAnchor="middle" fontSize="8" fill="#525252" fontFamily="monospace">
                Control
              </text>

              {/* Group B (Treated/Malignant) Box + Jitter */}
              <line x1="164" y1="24" x2="164" y2="62" stroke="#0A0A0A" strokeWidth="1" />
              <rect x="148" y="31" width="32" height="23" fill="#262626" stroke="#0A0A0A" strokeWidth="1.2" />
              <line x1="148" y1="42" x2="180" y2="42" stroke="#FFFFFF" strokeWidth="1.8" />
              <circle cx="159" cy="36" r="1.6" fill="#D4D4D4" />
              <circle cx="168" cy="48" r="1.6" fill="#D4D4D4" />
              <circle cx="163" cy="39" r="1.6" fill="#D4D4D4" />
              <circle cx="166" cy="52" r="1.6" fill="#D4D4D4" />
              <text x="164" y="104" textAnchor="middle" fontSize="8" fill="#0A0A0A" fontWeight="700" fontFamily="monospace">
                Malignant
              </text>
            </svg>
          </div>

          {/* 2. Distribution Histogram & KDE Plot */}
          <div className="group rounded-xl border border-neutral-200 bg-neutral-50/70 p-3.5 transition-all duration-300 hover:border-[#0A0A0A]">
            <div className="flex items-center justify-between mb-2">
              <div>
                <div className="text-[11px] font-semibold text-[#0A0A0A]">
                  Distribution &amp; KDE Density
                </div>
                <div className="text-[9px] font-mono text-neutral-500">
                  Skew = 0.94 • Shapiro W = 0.962
                </div>
              </div>
              <span className="text-[9px] font-mono text-neutral-500">KDE</span>
            </div>

            <svg viewBox="0 0 220 110" className="w-full h-auto overflow-visible">
              <line x1="16" y1="92" x2="210" y2="92" stroke="#525252" strokeWidth="1" />
              <line x1="16" y1="14" x2="16" y2="92" stroke="#525252" strokeWidth="1" />

              {/* Histogram bars */}
              <rect x="26" y="76" width="13" height="16" fill="#E5E5E5" />
              <rect x="41" y="54" width="13" height="38" fill="#D4D4D4" />
              <rect x="56" y="29" width="13" height="63" fill="#A3A3A3" />
              <rect x="71" y="24" width="13" height="68" fill="#737373" />
              <rect x="86" y="42" width="13" height="50" fill="#A3A3A3" />
              <rect x="101" y="64" width="13" height="28" fill="#D4D4D4" />
              <rect x="116" y="57" width="13" height="35" fill="#A3A3A3" />
              <rect x="131" y="38" width="13" height="54" fill="#525252" />
              <rect x="146" y="32" width="13" height="60" fill="#262626" />
              <rect x="161" y="53" width="13" height="39" fill="#525252" />
              <rect x="176" y="74" width="13" height="18" fill="#A3A3A3" />

              {/* KDE Primary Smooth Curve */}
              <path
                d="M 20 90 C 42 86, 56 20, 77 20 C 96 20, 102 68, 120 68 C 134 68, 140 27, 154 27 C 170 27, 182 82, 204 90"
                fill="none"
                stroke="#0A0A0A"
                strokeWidth="1.8"
              />
              {/* Secondary Baseline KDE dashed */}
              <path
                d="M 20 90 C 48 88, 66 36, 94 36 C 122 36, 146 80, 204 91"
                fill="none"
                stroke="#737373"
                strokeWidth="1.1"
                strokeDasharray="3 2.5"
              />
              <text x="112" y="104" textAnchor="middle" fontSize="8" fill="#525252" fontFamily="monospace">
                Normalized Nuclear Radius (σ)
              </text>
            </svg>
          </div>
        </div>

        {/* Bottom Row: ROC Curve + Confusion Matrix + Scientific Heatmap */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
          {/* 3. ROC Curve */}
          <div
            className={`group rounded-xl border p-3 transition-all duration-300 ${
              activeDatasetTab === 'holdout'
                ? 'bg-neutral-50 border-[#0A0A0A]'
                : 'bg-white border-neutral-200'
            } hover:border-[#0A0A0A]`}
          >
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10.5px] font-semibold text-[#0A0A0A]">ROC Curve</span>
              <span className="text-[9px] font-mono font-bold text-[#0A0A0A]">AUC 0.985</span>
            </div>
            <svg viewBox="0 0 130 106" className="w-full h-auto">
              <line x1="18" y1="88" x2="120" y2="88" stroke="#525252" strokeWidth="1" />
              <line x1="18" y1="10" x2="18" y2="88" stroke="#525252" strokeWidth="1" />
              {/* Random diagonal */}
              <line x1="18" y1="88" x2="120" y2="10" stroke="#B3B3B3" strokeWidth="1" strokeDasharray="3 3" />
              {/* AUC Fill & Curve */}
              <path
                d="M 18 88 L 18 32 L 24 22 L 34 15 L 54 12 L 120 10 L 120 88 Z"
                fill="rgba(10, 10, 10, 0.06)"
              />
              <path
                d="M 18 88 L 18 32 L 24 22 L 34 15 L 54 12 L 120 10"
                fill="none"
                stroke="#0A0A0A"
                strokeWidth="2"
              />
              <circle cx="24" cy="22" r="2.2" fill="#0A0A0A" />
              <text x="69" y="101" textAnchor="middle" fontSize="7.5" fill="#737373" fontFamily="monospace">
                FPR (1 − Spec)
              </text>
            </svg>
          </div>

          {/* 4. Confusion Matrix */}
          <div
            className={`group rounded-xl border p-3 transition-all duration-300 ${
              activeDatasetTab === 'holdout'
                ? 'bg-neutral-50 border-[#0A0A0A]'
                : 'bg-white border-neutral-200'
            } hover:border-[#0A0A0A]`}
          >
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10.5px] font-semibold text-[#0A0A0A]">Confusion Matrix</span>
              <span className="text-[9px] font-mono text-neutral-500">N = 143</span>
            </div>

            <div className="grid grid-cols-2 gap-1.5 mt-2">
              <div className="bg-[#262626] text-white rounded-md p-2 text-center">
                <div className="text-xs font-bold font-mono leading-none">49</div>
                <div className="text-[8px] font-mono text-neutral-300 mt-1">TN (92%)</div>
              </div>
              <div className="bg-neutral-100 text-[#0A0A0A] border border-neutral-200 rounded-md p-2 text-center">
                <div className="text-xs font-bold font-mono leading-none">4</div>
                <div className="text-[8px] font-mono text-neutral-500 mt-1">FP (8%)</div>
              </div>
              <div className="bg-neutral-100 text-[#0A0A0A] border border-neutral-200 rounded-md p-2 text-center">
                <div className="text-xs font-bold font-mono leading-none">3</div>
                <div className="text-[8px] font-mono text-neutral-500 mt-1">FN (3%)</div>
              </div>
              <div className="bg-[#0A0A0A] text-white rounded-md p-2 text-center">
                <div className="text-xs font-bold font-mono leading-none">87</div>
                <div className="text-[8px] font-mono text-neutral-300 mt-1">TP (97%)</div>
              </div>
            </div>
            <div className="text-[7.5px] font-mono text-center text-neutral-500 mt-2">
              Holdout Split (Seed 42)
            </div>
          </div>

          {/* 5. Scientific Correlation Heatmap */}
          <div className="group rounded-xl border border-neutral-200 bg-white p-3 transition-all duration-300 hover:border-[#0A0A0A]">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10.5px] font-semibold text-[#0A0A0A]">Corr. Heatmap</span>
              <span className="text-[8.5px] font-mono text-neutral-500">r ∈ [0, 1]</span>
            </div>
            <div className="grid grid-cols-6 gap-0.5 mt-2">
              {COHORT_HEATMAP.flatMap((row, rIdx) =>
                row.map((val, cIdx) => (
                  <div
                    key={`${rIdx}-${cIdx}`}
                    title={`${HEATMAP_LABELS[rIdx]} × ${HEATMAP_LABELS[cIdx]}: r=${val.toFixed(2)}`}
                    className="aspect-square rounded-[2px] border border-white/60 transition-transform hover:scale-110"
                    style={{ backgroundColor: grayscaleCell(val) }}
                  />
                ))
              )}
            </div>
            <div className="flex items-center justify-between text-[7px] font-mono text-neutral-500 mt-1.5 px-0.5">
              {HEATMAP_LABELS.map((lbl) => (
                <span key={lbl}>{lbl}</span>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Floating Publication Standard Badge */}
      <div className="animate-rm-float-delayed hidden sm:flex items-center gap-2 absolute -top-4 right-5 bg-white border border-neutral-300 rounded-full px-3.5 py-1.5 shadow-[0_12px_30px_-8px_rgba(0,0,0,0.14)] text-[10px] font-mono text-[#0A0A0A]">
        <ShieldCheck className="w-3.5 h-3.5 text-[#0A0A0A]" />
        <span>Nature 89 mm Vector SVG  •  300 DPI PDF &amp; DOCX</span>
        <Check className="w-3 h-3 text-neutral-500" />
      </div>
    </div>
  );
}
