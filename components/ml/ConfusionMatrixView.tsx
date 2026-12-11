'use client';

import React from 'react';

interface ConfusionMatrixViewProps {
  matrix?: number[][]; // [actual][predicted]
  labels?: string[];
}

export default function ConfusionMatrixView({ matrix, labels }: ConfusionMatrixViewProps) {
  if (!matrix || matrix.length === 0 || !labels || labels.length === 0) {
    return (
      <div className="inline-block bg-[#FDFDF9] border border-[#111111] p-4 text-center font-mono text-xs text-[#777777]">
        No confusion matrix data recorded for this model.
      </div>
    );
  }

  // Calculate totals and verify matrix sum
  const total = matrix.reduce((acc, row) => acc + row.reduce((a, b) => a + b, 0), 0);
  const maxVal = Math.max(...matrix.flatMap((r) => r));

  const isBinary = labels.length === 2;
  const tn = isBinary ? matrix[0]?.[0] ?? 0 : 0;
  const fp = isBinary ? matrix[0]?.[1] ?? 0 : 0;
  const fn = isBinary ? matrix[1]?.[0] ?? 0 : 0;
  const tp = isBinary ? matrix[1]?.[1] ?? 0 : 0;

  return (
    <div className="w-full max-w-full bg-white border border-neutral-200 rounded-xl p-3 sm:p-4 shadow-xs overflow-hidden">
      <div className="text-xs font-bold uppercase tracking-wider text-[#0A0A0A] mb-3 flex flex-wrap items-center justify-between gap-2">
        <span>CONFUSION MATRIX (ACTUAL VS PREDICTED)</span>
        <span className="text-[10px] font-mono text-neutral-500 font-medium shrink-0">N = {total} (Holdout)</span>
      </div>

      <div className="overflow-x-auto">
        <table className="border-collapse text-xs w-full">
          <thead>
            <tr>
              <th className="p-2 text-[10px] font-mono text-neutral-500 border-b border-r border-neutral-200 bg-[#FAFAFA]">
                ACTUAL ↓ \ PRED →
              </th>
              {labels.map((lbl, idx) => (
                <th
                  key={idx}
                  className="p-2 font-semibold text-center border-b border-neutral-200 bg-[#FAFAFA] min-w-[75px] text-[#0A0A0A]"
                >
                  {lbl}
                </th>
              ))}
              <th className="p-2 font-semibold text-center border-b border-neutral-200 bg-neutral-100 text-[10px] font-mono text-neutral-600">
                Total
              </th>
            </tr>
          </thead>
          <tbody>
            {labels.map((actLabel, rowIdx) => {
              const rowSum = matrix[rowIdx]?.reduce((a, b) => a + b, 0) || 1;
              return (
                <tr key={rowIdx}>
                  <td className="p-2 font-semibold border-r border-neutral-200 bg-[#FAFAFA] text-left text-[#0A0A0A]">
                    {actLabel}
                  </td>
                  {labels.map((predLabel, colIdx) => {
                    const count = matrix[rowIdx]?.[colIdx] || 0;
                    const isDiagonal = rowIdx === colIdx;
                    const rowFraction = count / rowSum;
                    const overallFraction = total > 0 ? count / total : 0;
                    const diagShade = Math.max(0.72, Math.min(0.96, count / (maxVal || 1)));
                    const bgStyle = isDiagonal
                      ? `rgba(10, 10, 10, ${diagShade.toFixed(2)})`
                      : count > 0
                      ? `rgba(115, 115, 115, ${Math.max(0.12, Math.min(0.28, count / (maxVal || 1))).toFixed(2)})`
                      : '#FFFFFF';

                    return (
                      <td
                        key={colIdx}
                        className="p-2.5 border border-neutral-200 text-center font-mono font-bold"
                        style={{ backgroundColor: bgStyle }}
                      >
                        <div className={`text-sm ${isDiagonal ? 'text-white' : 'text-[#0A0A0A]'}`}>{count}</div>
                        <div className={`text-[9px] ${isDiagonal ? 'text-neutral-300' : 'text-neutral-500'}`}>
                          Row: {(rowFraction * 100).toFixed(0)}%
                        </div>
                        <div className={`text-[8px] ${isDiagonal ? 'text-neutral-400' : 'text-neutral-400'}`}>
                          Tot: {(overallFraction * 100).toFixed(0)}%
                        </div>
                      </td>
                    );
                  })}
                  <td className="p-2 border border-neutral-200 text-center font-mono font-bold bg-[#FAFAFA] text-[#0A0A0A]">
                    {rowSum}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {isBinary && (
        <div className="mt-3 pt-2.5 border-t border-neutral-200 grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[9px] text-center">
          <div className="bg-[#0A0A0A] text-white p-1.5 rounded-lg">
            <span className="text-neutral-300 block font-semibold">TP</span>
            <span className="text-white font-bold">{tp}</span>
          </div>
          <div className="bg-neutral-800 text-white p-1.5 rounded-lg">
            <span className="text-neutral-300 block font-semibold">TN</span>
            <span className="text-white font-bold">{tn}</span>
          </div>
          <div className="bg-neutral-100 p-1.5 rounded-lg border border-neutral-200">
            <span className="text-neutral-500 block font-semibold">FP</span>
            <span className="text-[#0A0A0A] font-bold">{fp}</span>
          </div>
          <div className="bg-neutral-100 p-1.5 rounded-lg border border-neutral-200">
            <span className="text-neutral-500 block font-semibold">FN</span>
            <span className="text-[#0A0A0A] font-bold">{fn}</span>
          </div>
        </div>
      )}

      <div className="mt-2.5 text-[10px] font-mono text-neutral-500 flex flex-wrap items-center justify-between gap-2">
        <span className="text-[#0A0A0A] font-semibold">■ Dark Cells: Correct classifications</span>
        <span className="text-neutral-500 font-medium">■ Light Cells: Misclassifications</span>
      </div>
    </div>
  );
}
