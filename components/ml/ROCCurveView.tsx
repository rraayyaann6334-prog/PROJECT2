'use client';

import React from 'react';

interface ROCCurveViewProps {
  rocCurve?: { fpr: number; tpr: number; threshold: number }[];
  rocAuc?: number;
}

export default function ROCCurveView({ rocCurve, rocAuc }: ROCCurveViewProps) {
  if (!rocCurve || rocCurve.length === 0) {
    return (
      <div className="inline-block bg-[#FDFDF9] border border-[#111111] p-4 text-center font-mono text-xs text-[#777777]">
        No ROC curve coordinates recorded for this model.
      </div>
    );
  }

  const points = rocCurve.filter(
    (p) => p && typeof p.fpr === 'number' && Number.isFinite(p.fpr) && typeof p.tpr === 'number' && Number.isFinite(p.tpr)
  );
  if (points.length === 0) {
    return (
      <div className="inline-block bg-[#FDFDF9] border border-[#111111] p-4 text-center font-mono text-xs text-[#777777]">
        No ROC curve coordinates recorded for this model.
      </div>
    );
  }
  const size = 260;
  const padding = 35;
  const plotSize = size - 2 * padding;

  const toX = (fpr: number) => padding + fpr * plotSize;
  const toY = (tpr: number) => padding + (1 - tpr) * plotSize;

  const pathD = points
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.fpr)} ${toY(p.tpr)}`)
    .join(' ');

  const areaD = `${pathD} L ${toX(1)} ${toY(0)} L ${toX(0)} ${toY(0)} Z`;

  return (
    <div className="w-full max-w-full bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 shadow-xs overflow-hidden">
      <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] mb-2 flex flex-wrap items-center justify-between gap-2">
        <span>ROC DISCRIMINATION CURVE</span>
        <span className="px-2.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-mono font-semibold text-[10px] shrink-0">
          AUC = {typeof rocAuc === 'number' && Number.isFinite(rocAuc) ? rocAuc.toFixed(3) : '—'}
        </span>
      </div>

      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[260px] h-auto mx-auto overflow-visible font-mono text-[9px]">
        {/* Shaded Area under curve */}
        <path d={areaD} fill="rgba(10, 10, 10, 0.08)" />

        {/* Diagonal Chance Line (Reference Diagonal) */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#A3A3A3"
          strokeWidth={1}
          strokeDasharray="3 3"
        />

        {/* Axes */}
        <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(0)} stroke="#0A0A0A" strokeWidth={1.2} />
        <line x1={toX(0)} y1={toY(0)} x2={toX(0)} y2={toY(1)} stroke="#0A0A0A" strokeWidth={1.2} />

        {/* ROC Curve Path */}
        <path d={pathD} fill="none" stroke="#0A0A0A" strokeWidth={2} />

        {/* Points */}
        {points.map((p, idx) => (
          <circle
            key={idx}
            cx={toX(p.fpr)}
            cy={toY(p.tpr)}
            r={2.5}
            fill="#FFFFFF"
            stroke="#0A0A0A"
            strokeWidth={1.2}
          />
        ))}

        {/* Labels */}
        <text x={size / 2} y={size - 8} textAnchor="middle" fill="#111111" fontWeight="bold">
          False Positive Rate (1 - Specificity)
        </text>
        <text
          x={-size / 2}
          y={12}
          transform="rotate(-90)"
          textAnchor="middle"
          fill="#111111"
          fontWeight="bold"
        >
          True Positive Rate (Sensitivity)
        </text>
      </svg>
    </div>
  );
}
