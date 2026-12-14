'use client';

import React, { useId, useMemo } from 'react';
import {
  computeFigureGeometry,
  ScientificFigureConfig,
  ColumnMappings,
} from '@/lib/figure-engine';

export type FigureConfig = ScientificFigureConfig;

interface FigureRendererProps {
  chartType: string;
  data: Record<string, any>[];
  columnMappings: ColumnMappings;
  journalPreset?: string;
  colorPalette?: string;
  config?: ScientificFigureConfig;
  svgRef?: React.RefObject<SVGSVGElement | null>;
  figureId?: string;
}

export default function FigureRenderer({
  chartType,
  data = [],
  columnMappings = {},
  journalPreset = 'nature',
  colorPalette = 'grayscale',
  config = {},
  svgRef,
  figureId,
}: FigureRendererProps) {
  const svgUid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const width = config.width || 620;
  const height = config.height || 420;

  const computed = useMemo(
    () =>
      computeFigureGeometry({
        chartType,
        data,
        columnMappings,
        journalPreset,
        colorPalette,
        config,
      }),
    [chartType, data, columnMappings, journalPreset, colorPalette, config]
  );

  const {
    valid,
    error,
    normalizedType,
    statistics,
    xLabelResolved,
    yLabelResolved,
    margin,
    innerWidth,
    innerHeight,
    preset,
    palette,
    chart,
  } = computed;

  if (!valid || !chart) {
    return (
      <div
        className="relative inline-flex flex-col items-center justify-center bg-[#FAFAFA] border border-neutral-200 rounded-2xl p-6 shadow-xs text-center"
        style={{ width: '100%', maxWidth: width, minHeight: Math.max(240, Math.min(340, height)) }}
      >
        <div className="w-8 h-8 rounded-full bg-[#0A0A0A] text-white flex items-center justify-center font-bold text-xs mb-2">
          !
        </div>
        <div className="font-bold text-xs text-[#0A0A0A] uppercase mb-1">
          {config.title || normalizedType.replace(/_/g, ' ').toUpperCase()} — UNSUPPORTED / INVALID MAPPING
        </div>
        <p className="text-[11px] text-neutral-500 font-mono max-w-md leading-relaxed">
          {error || 'Selected dataset does not satisfy statistical requirements for this chart type.'}
        </p>
      </div>
    );
  }

  const c: any = chart;
  const isGrayscale = palette.id === 'grayscale';
  const xTickRotate =
    normalizedType === 'heatmap_corr' ||
    normalizedType === 'heatmap' ||
    (c.xScale?.domain &&
      Array.isArray(c.xScale.domain()) &&
      !c.xScale.ticks &&
      c.xScale.domain().some((lbl: any) => String(lbl).length > 11));

  return (
    <div
      className="relative w-full max-w-full bg-white border border-neutral-200 rounded-2xl p-3 sm:p-4 shadow-xs select-none overflow-hidden"
      data-figure-id={figureId}
    >
      {/* Figure Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 mb-3 border-b border-neutral-200">
        <div className="flex items-center gap-2 min-w-0 flex-1">
          {config.panelLabel && (
            <span className="px-2 py-0.5 rounded-full bg-[#0A0A0A] text-white font-bold text-xs shrink-0">
              {config.panelLabel}
            </span>
          )}
          <span className="font-bold text-xs uppercase tracking-wider text-[#0A0A0A] truncate">
            {config.title || normalizedType.replace(/_/g, ' ').toUpperCase()}
          </span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-[10px] font-mono text-neutral-500 uppercase">{preset.name}</span>
          <span className="px-2 py-0.5 rounded-full bg-neutral-100 text-[#0A0A0A] text-[9px] font-mono border border-neutral-200">
            {preset.singleColWidthMm} mm
          </span>
        </div>
      </div>

      {/* Vector SVG Publication Canvas */}
      <div className="w-full flex justify-center">
        <svg
          ref={svgRef}
          data-figure-id={figureId}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto max-w-full font-sans"
          style={{ maxWidth: `${width}px`, fontFamily: preset.fontFamily }}
        >
        <rect width={width} height={height} fill="#FFFFFF" />

        {config.panelLabel && (
          <text x={14} y={24} fontSize={14} fontWeight="bold" fill="#111111">
            ({config.panelLabel})
          </text>
        )}

        <g transform={`translate(${margin.left}, ${margin.top})`}>
          {/* Axes Frame */}
          {c.type !== 'pie_chart' && (
            <>
              <line x1={0} y1={innerHeight} x2={innerWidth} y2={innerHeight} stroke="#111111" strokeWidth={preset.lineWidth} />
              <line x1={0} y1={0} x2={0} y2={innerHeight} stroke="#111111" strokeWidth={preset.lineWidth} />
            </>
          )}

          {/* Faint horizontal guide grid for continuous Y scales */}
          {c.yScale?.ticks &&
            c.yScale.ticks(5).map((t: number, idx: number) => (
              <line
                key={`grid-${idx}`}
                x1={0}
                y1={c.yScale(t)}
                x2={innerWidth}
                y2={c.yScale(t)}
                stroke="#EFEFEA"
                strokeWidth={0.7}
              />
            ))}

          {/* 1. SCATTER + OLS LINEAR FIT + 95% CONFIDENCE BAND */}
          {c.type === 'scatter_regression' && (
            <>
              {c.ciBandPath && (
                <path d={c.ciBandPath} fill={palette.colors[0]} fillOpacity={0.14} stroke="none" />
              )}
              {c.regressionLine && (
                <line
                  x1={c.regressionLine.x1}
                  y1={c.regressionLine.y1}
                  x2={c.regressionLine.x2}
                  y2={c.regressionLine.y2}
                  stroke="#111111"
                  strokeWidth={1.6}
                  strokeDasharray="5 3"
                />
              )}
              {c.points?.map((pt: any, i: number) => {
                const hIdx = c.hueGroups ? Math.max(0, c.hueGroups.indexOf(pt.hue)) : 0;
                return (
                  <circle
                    key={i}
                    cx={c.xScale(pt.x)}
                    cy={c.yScale(pt.y)}
                    r={3.2}
                    fill={palette.colors[hIdx % palette.colors.length]}
                    fillOpacity={0.78}
                    stroke="#111111"
                    strokeWidth={0.65}
                  />
                );
              })}

              {/* Regression Formula Badge */}
              <g transform={`translate(${Math.max(8, innerWidth - 198)}, 6)`}>
                <rect width={192} height={36} fill="#FFFFFF" fillOpacity={0.94} stroke="#111111" strokeWidth={0.8} />
                <text x={8} y={15} fontSize={8.5} fontWeight="bold" fill="#111111">
                  {statistics.equation}
                </text>
                <text x={8} y={28} fontSize={8} fill="#444444">
                  R² = {statistics.rSquared} | r = {statistics.pearsonR} | n = {statistics.n}
                </text>
              </g>

              {c.hasHueLegend && (
                <g transform={`translate(10, 6)`}>
                  <rect width={115} height={14 + c.hueGroups.length * 14} fill="#FFFFFF" fillOpacity={0.92} stroke="#DCDCD6" />
                  {c.hueGroups.map((hg: string, idx: number) => (
                    <g key={hg} transform={`translate(8, ${12 + idx * 14})`}>
                      <circle cx={4} cy={0} r={3.5} fill={palette.colors[idx % palette.colors.length]} stroke="#111111" strokeWidth={0.6} />
                      <text x={12} y={3} fontSize={8.5} fontWeight="bold" fill="#111111">
                        {hg}
                      </text>
                    </g>
                  ))}
                </g>
              )}
            </>
          )}

          {/* 2. BOX PLOT WITH STATISTICAL OUTLIERS */}
          {c.type === 'box_jitter' && (
            <>
              {c.boxStats?.map((b: any) => {
                const xCenter = (c.xScale(b.group) || 0) + c.xScale.bandwidth() / 2;
                const boxWidth = Math.min(72, c.xScale.bandwidth() * 0.68);
                const xLeft = xCenter - boxWidth / 2;
                const yTop = c.yScale(b.q3);
                const yBottom = c.yScale(b.q1);
                const boxHeight = Math.max(1.5, yBottom - yTop);

                return (
                  <g key={b.group}>
                    <line x1={xCenter} y1={c.yScale(b.whiskerLow)} x2={xCenter} y2={c.yScale(b.whiskerHigh)} stroke="#111111" strokeWidth={1.1} />
                    <line x1={xCenter - boxWidth * 0.28} y1={c.yScale(b.whiskerLow)} x2={xCenter + boxWidth * 0.28} y2={c.yScale(b.whiskerLow)} stroke="#111111" strokeWidth={1.1} />
                    <line x1={xCenter - boxWidth * 0.28} y1={c.yScale(b.whiskerHigh)} x2={xCenter + boxWidth * 0.28} y2={c.yScale(b.whiskerHigh)} stroke="#111111" strokeWidth={1.1} />

                    <rect x={xLeft} y={yTop} width={boxWidth} height={boxHeight} fill={b.color} fillOpacity={0.38} stroke="#111111" strokeWidth={1.2} />
                    <line x1={xLeft} y1={c.yScale(b.median)} x2={xLeft + boxWidth} y2={c.yScale(b.median)} stroke="#111111" strokeWidth={2.2} />

                    {b.jitterPoints
                      ?.filter((pt: any) => pt.isOutlier)
                      .map((pt: any, idx: number) => (
                        <circle
                          key={idx}
                          cx={xCenter}
                          cy={pt.y}
                          r={2.8}
                          fill={isGrayscale ? '#FFFFFF' : '#E63946'}
                          fillOpacity={0.95}
                          stroke="#111111"
                          strokeWidth={1.1}
                        />
                      ))}

                    <text x={xCenter} y={innerHeight - 5} textAnchor="middle" fontSize={8} fontWeight="bold" fill="#333333">
                      n={b.n}
                    </text>
                  </g>
                );
              })}

              {(config.showBracket || c.statTestSummary) && c.boxStats?.length >= 2 && (
                <g transform="translate(0, -18)">
                  {(() => {
                    const x1 = (c.xScale(c.boxStats[0].group) || 0) + c.xScale.bandwidth() / 2;
                    const x2 = (c.xScale(c.boxStats[c.boxStats.length - 1].group) || 0) + c.xScale.bandwidth() / 2;
                    const label = config.pText || c.statTestSummary?.pLabel || '';
                    return (
                      <>
                        <path d={`M ${x1},10 L ${x1},2 L ${x2},2 L ${x2},10`} fill="none" stroke="#111111" strokeWidth={1} />
                        <text x={(x1 + x2) / 2} y={-2} textAnchor="middle" fontSize={8.5} fontWeight="bold" fill="#111111">
                          {label}
                        </text>
                      </>
                    );
                  })()}
                </g>
              )}
            </>
          )}

          {/* 3A. MULTI-SERIES GROUPED BAR CHART WITH SEM & LEGEND */}
          {c.type === 'grouped_bar_error' && c.isMultiSeries && (
            <>
              {c.items?.map((item: any) => {
                const xGroupPos = c.xScale(item.xGroup) || 0;
                const xBar = xGroupPos + (c.xSubScale(item.subGroup) || 0);
                const barW = Math.max(4, c.xSubScale.bandwidth());
                const xCenter = xBar + barW / 2;
                const yZero = c.yScale(0);
                const yVal = c.yScale(item.mean);
                const yTop = Math.min(yZero, yVal);
                const barH = Math.max(1, Math.abs(yZero - yVal));
                const yErrTop = c.yScale(item.mean + item.sem);
                const yErrBottom = c.yScale(item.mean - item.sem);

                return (
                  <g key={`${item.xGroup}-${item.subGroup}`}>
                    <rect x={xBar} y={yTop} width={barW} height={barH} fill={item.color} fillOpacity={0.85} stroke="#111111" strokeWidth={1} />
                    <line x1={xCenter} y1={yErrBottom} x2={xCenter} y2={yErrTop} stroke="#111111" strokeWidth={1.2} />
                    <line x1={xCenter - 4} y1={yErrTop} x2={xCenter + 4} y2={yErrTop} stroke="#111111" strokeWidth={1.2} />
                    <line x1={xCenter - 4} y1={yErrBottom} x2={xCenter + 4} y2={yErrBottom} stroke="#111111" strokeWidth={1.2} />
                    <text x={xCenter} y={Math.max(8, yErrTop - 5)} textAnchor="middle" fontSize={7.5} fontWeight="bold" fill="#111111">
                      {item.mean.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Series Legend */}
              <g transform={`translate(${Math.max(0, innerWidth - 150)}, -28)`}>
                <rect width={150} height={Math.max(20, c.subGroups.length * 14 + 4)} fill="#FFFFFF" stroke="#111111" strokeWidth={0.75} />
                {c.subGroups.map((sg: string, idx: number) => (
                  <g key={sg} transform={`translate(6, ${11 + idx * 14})`}>
                    <rect x={0} y={-7} width={9} height={9} fill={palette.colors[idx % palette.colors.length]} stroke="#111111" strokeWidth={0.6} />
                    <text x={14} y={0} fontSize={8} fontWeight="bold" fill="#111111">
                      {sg.length > 18 ? sg.slice(0, 17) + '…' : sg}
                    </text>
                  </g>
                ))}
              </g>
            </>
          )}

          {/* 3B. BAR CHART WITH SEM */}
          {(c.type === 'bar' || (c.type === 'grouped_bar_error' && !c.isMultiSeries)) && (
            <>
              {c.barStats?.map((b: any) => {
                const xLeft = c.xScale(b.group) || 0;
                const barW = Math.min(84, c.xScale.bandwidth());
                const xBar = xLeft + (c.xScale.bandwidth() - barW) / 2;
                const xCenter = xBar + barW / 2;
                const yZero = c.yScale(0);
                const yVal = c.yScale(b.mean);
                const yTop = Math.min(yZero, yVal);
                const barH = Math.max(1, Math.abs(yZero - yVal));
                const yErrTop = c.yScale(b.mean + b.sem);
                const yErrBottom = c.yScale(b.mean - b.sem);

                return (
                  <g key={b.group}>
                    <rect x={xBar} y={yTop} width={barW} height={barH} fill={b.color} fillOpacity={0.85} stroke="#111111" strokeWidth={1.1} />
                    <line x1={xCenter} y1={yErrBottom} x2={xCenter} y2={yErrTop} stroke="#111111" strokeWidth={1.3} />
                    <line x1={xCenter - 6} y1={yErrTop} x2={xCenter + 6} y2={yErrTop} stroke="#111111" strokeWidth={1.3} />
                    <line x1={xCenter - 6} y1={yErrBottom} x2={xCenter + 6} y2={yErrBottom} stroke="#111111" strokeWidth={1.3} />
                    <text x={xCenter} y={Math.max(10, yErrTop - 6)} textAnchor="middle" fontSize={8} fontWeight="bold" fill="#111111">
                      {b.mean.toFixed(2)} ± {b.sem.toFixed(2)} (n={b.n})
                    </text>
                  </g>
                );
              })}
            </>
          )}

          {/* 4. VIOLIN PLOT */}
          {c.type === 'violin' && (
            <>
              {c.violins?.map((v: any) => (
                <g key={v.group}>
                  <path d={v.pathData} fill={v.color} fillOpacity={0.45} stroke="#111111" strokeWidth={1.2} />
                  {v.jitterPts?.map((jp: any, i: number) => (
                    <circle key={i} cx={jp.x} cy={jp.y} r={1.8} fill="#111111" fillOpacity={0.45} />
                  ))}
                  <rect
                    x={v.xCenter - 4}
                    y={Math.min(v.q1Y, v.q3Y)}
                    width={8}
                    height={Math.max(2, Math.abs(v.q1Y - v.q3Y))}
                    fill="#111111"
                  />
                  <circle cx={v.xCenter} cy={v.medianY} r={3.2} fill="#FFFFFF" stroke="#111111" strokeWidth={1.1} />
                  <text x={v.xCenter} y={innerHeight - 5} textAnchor="middle" fontSize={8} fontWeight="bold" fill="#333333">
                    n={v.n}
                  </text>
                </g>
              ))}
            </>
          )}

          {/* 5. HISTOGRAM + KDE */}
          {c.type === 'histogram_kde' && (
            <>
              {c.bins?.map((bin: any, idx: number) => {
                const x = c.xScale(bin.x0 ?? 0);
                const w = Math.max(1, c.xScale(bin.x1 ?? 0) - x - 1);
                const y = c.yScale(bin.length);
                const h = Math.max(0, innerHeight - y);
                return (
                  <rect key={idx} x={x} y={y} width={w} height={h} fill={palette.colors[0]} fillOpacity={0.55} stroke="#111111" strokeWidth={0.75} />
                );
              })}
              {c.kdePath && <path d={c.kdePath} fill="none" stroke="#111111" strokeWidth={2.1} />}
              {c.summaryBadge && (
                <g transform={`translate(${Math.max(6, innerWidth - 200)}, 4)`}>
                  <rect width={196} height={22} fill="#FFFFFF" fillOpacity={0.92} stroke="#111111" strokeWidth={0.75} />
                  <text x={8} y={14} fontSize={8} fontWeight="bold" fill="#111111">
                    {c.summaryBadge}
                  </text>
                </g>
              )}
            </>
          )}

          {/* 6. LINE GRAPH */}
          {c.type === 'line_graph' && (
            <>
              {c.lines?.map((line: any) => (
                <g key={line.hue}>
                  <path d={line.path} fill="none" stroke={line.color} strokeWidth={2} />
                  {line.points?.map((pt: any, i: number) => (
                    <circle key={i} cx={c.xScale(pt.x)} cy={c.yScale(pt.y)} r={3.2} fill={line.color} stroke="#111111" strokeWidth={0.9} />
                  ))}
                </g>
              ))}
              {c.lines?.length > 1 && (
                <g transform={`translate(10, 6)`}>
                  <rect width={115} height={8 + c.lines.length * 14} fill="#FFFFFF" stroke="#DCDCD6" />
                  {c.lines.map((l: any, idx: number) => (
                    <g key={l.hue} transform={`translate(8, ${12 + idx * 14})`}>
                      <line x1={0} y1={0} x2={12} y2={0} stroke={l.color} strokeWidth={2.2} />
                      <text x={16} y={3} fontSize={8} fontWeight="bold" fill="#111111">
                        {l.hue}
                      </text>
                    </g>
                  ))}
                </g>
              )}
            </>
          )}

          {/* 7. KAPLAN-MEIER */}
          {c.type === 'kaplan_meier' && (
            <>
              <line x1={0} y1={c.medianSurvY} x2={innerWidth} y2={c.medianSurvY} stroke="#888888" strokeDasharray="3 3" />
              <text x={innerWidth - 4} y={c.medianSurvY - 4} textAnchor="end" fontSize={7.5} fill="#666666">
                50% Median Survival
              </text>
              {c.curves?.map((crv: any) => (
                <g key={crv.group}>
                  <path d={crv.stepPath} fill="none" stroke={crv.color} strokeWidth={2.2} />
                  {crv.censoredPts?.map((pt: any, i: number) => (
                    <line key={i} x1={pt.x} y1={pt.y - 4} x2={pt.x} y2={pt.y + 4} stroke={crv.color} strokeWidth={1.4} />
                  ))}
                </g>
              ))}
              {c.curves?.length > 0 && (
                <g transform="translate(10, 6)">
                  <rect
                    width={Math.min(185, Math.max(110, innerWidth - 20))}
                    height={10 + c.curves.length * 14}
                    fill="#FFFFFF"
                    fillOpacity={0.94}
                    stroke="#DCDCD6"
                  />
                  {c.curves.map((crv: any, idx: number) => (
                    <g key={crv.group} transform={`translate(8, ${12 + idx * 14})`}>
                      <line x1={0} y1={0} x2={14} y2={0} stroke={crv.color} strokeWidth={2.2} />
                      <text x={18} y={3} fontSize={7.8} fontWeight="bold" fill="#111111">
                        {String(crv.group).slice(0, 14)} (n={crv.nInitial}, ev={crv.events})
                      </text>
                    </g>
                  ))}
                </g>
              )}
            </>
          )}

          {/* 8. ROC CURVE (ACTUAL ML EVALUATION) */}
          {c.type === 'roc_curve' && (
            <>
              {c.areaPath && <path d={c.areaPath} fill={palette.colors[0]} fillOpacity={0.18} />}
              <line x1={0} y1={innerHeight} x2={innerWidth} y2={0} stroke="#777777" strokeDasharray="4 4" strokeWidth={1.1} />
              <path d={c.rocPath} fill="none" stroke={palette.colors[0]} strokeWidth={2.6} />
              <g transform={`translate(${innerWidth - 155}, ${innerHeight - 48})`}>
                <rect width={148} height={42} fill="#FFFFFF" stroke="#111111" strokeWidth={1} />
                <text x={10} y={17} fontSize={10.5} fontWeight="bold" fill="#111111">
                  AUC = {c.auc}
                </text>
                <text x={10} y={32} fontSize={8} fill="#444444">
                  Holdout N = {c.testSize ?? '—'}
                </text>
              </g>
            </>
          )}

          {/* 9. CONFUSION MATRIX HEATMAP (ACTUAL VS PREDICTED) */}
          {c.type === 'confusion_matrix' && (
            <>
              {c.matrix?.map((row: number[], i: number) => {
                const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                return row.map((val: number, j: number) => {
                  const x = c.xScale(c.labels[j]) || 0;
                  const y = c.yScale(c.labels[i]) || 0;
                  const w = c.xScale.bandwidth();
                  const h = c.yScale.bandwidth();
                  const rowPct = Math.round((val / rowSum) * 100);
                  const totPct = Math.round((val / (c.total || 1)) * 100);
                  const norm = val / (c.maxCellVal || 1);
                  const isDiag = i === j;
                  const fill = isGrayscale
                    ? isDiag
                      ? `rgba(10, 10, 10, ${Math.max(0.14, norm * 0.78)})`
                      : val > 0
                        ? `rgba(115, 115, 115, ${Math.max(0.1, norm * 0.28)})`
                        : '#FAFAFA'
                    : isDiag
                      ? `rgba(39, 201, 138, ${Math.max(0.18, norm * 0.85)})`
                      : val > 0
                        ? `rgba(230, 57, 70, ${Math.max(0.16, norm * 0.75)})`
                        : '#F7F7F2';
                  const darkCell = isGrayscale && isDiag && norm > 0.52;

                  return (
                    <g key={`${i}-${j}`}>
                      <rect x={x} y={y} width={w} height={h} fill={fill} stroke="#111111" strokeWidth={1} />
                      <text x={x + w / 2} y={y + h / 2 - 8} textAnchor="middle" fontSize={15} fontWeight="bold" fill={darkCell ? '#FFFFFF' : '#111111'}>
                        {val}
                      </text>
                      <text x={x + w / 2} y={y + h / 2 + 8} textAnchor="middle" fontSize={9.5} fill={darkCell ? '#E5E5E5' : '#222222'}>
                        Row: {rowPct}%
                      </text>
                      <text x={x + w / 2} y={y + h / 2 + 21} textAnchor="middle" fontSize={8.5} fill={darkCell ? '#D4D4D4' : '#555555'}>
                        Total: {totPct}%
                      </text>
                    </g>
                  );
                });
              })}
            </>
          )}

          {/* 10. FOREST PLOT */}
          {c.type === 'forest_plot' && (
            <>
              <line x1={c.nullLineX} y1={0} x2={c.nullLineX} y2={innerHeight} stroke="#111111" strokeDasharray="3 3" />
              {c.rows?.map((row: any) => {
                const x1 = c.xScale(row.ciLower);
                const x2 = c.xScale(row.ciUpper);
                const xm = c.xScale(row.mean);
                return (
                  <g key={row.group}>
                    <line x1={x1} y1={row.yPos} x2={x2} y2={row.yPos} stroke="#111111" strokeWidth={1.4} />
                    <line x1={x1} y1={row.yPos - 4} x2={x1} y2={row.yPos + 4} stroke="#111111" strokeWidth={1.4} />
                    <line x1={x2} y1={row.yPos - 4} x2={x2} y2={row.yPos + 4} stroke="#111111" strokeWidth={1.4} />
                    <rect x={xm - 4.5} y={row.yPos - 4.5} width={9} height={9} fill={palette.colors[0]} stroke="#111111" />
                  </g>
                );
              })}
              {c.pooled && (
                <g>
                  <polygon
                    points={`${c.xScale(c.pooled.ciLower)},${c.pooled.yPos} ${c.xScale(c.pooled.mean)},${c.pooled.yPos - 7} ${c.xScale(c.pooled.ciUpper)},${c.pooled.yPos} ${c.xScale(c.pooled.mean)},${c.pooled.yPos + 7}`}
                    fill={isGrayscale ? '#0A0A0A' : '#FFE500'}
                    stroke="#111111"
                    strokeWidth={1.2}
                  />
                </g>
              )}
            </>
          )}

          {/* 11. PCA 2D PROJECTION */}
          {c.type === 'pca_plot' && (
            <>
              <line x1={c.xScale(0)} y1={0} x2={c.xScale(0)} y2={innerHeight} stroke="#D4D4CE" strokeDasharray="3 3" />
              <line x1={0} y1={c.yScale(0)} x2={innerWidth} y2={c.yScale(0)} stroke="#D4D4CE" strokeDasharray="3 3" />
              {c.points?.map((pt: any, idx: number) => {
                const hIdx = c.hues ? Math.max(0, c.hues.indexOf(pt.hue)) : 0;
                return (
                  <circle
                    key={idx}
                    cx={c.xScale(pt.pc1)}
                    cy={c.yScale(pt.pc2)}
                    r={3.3}
                    fill={palette.colors[hIdx % palette.colors.length]}
                    fillOpacity={0.78}
                    stroke="#111111"
                    strokeWidth={0.65}
                  />
                );
              })}
              {c.hasHueLegend && (
                <g transform="translate(8, 6)">
                  <rect width={115} height={8 + c.hues.length * 14} fill="#FFFFFF" fillOpacity={0.92} stroke="#111111" strokeWidth={0.75} />
                  {c.hues.map((h: string, idx: number) => (
                    <g key={h} transform={`translate(8, ${11 + idx * 14})`}>
                      <circle cx={4} cy={0} r={3.5} fill={palette.colors[idx % palette.colors.length]} stroke="#111111" strokeWidth={0.6} />
                      <text x={13} y={3} fontSize={8.5} fontWeight="bold" fill="#111111">
                        {h}
                      </text>
                    </g>
                  ))}
                </g>
              )}
            </>
          )}

          {/* 12. CORRELATION MATRIX HEATMAP */}
          {c.type === 'heatmap_corr' && (
            <>
              {c.matrix?.map((cell: any, idx: number) => {
                const x = c.xScale(cell.col2) || 0;
                const y = c.yScale(cell.col1) || 0;
                const w = c.xScale.bandwidth();
                const h = c.yScale.bandwidth();
                const intensity = Math.min(1, Math.abs(cell.r));
                const fill = isGrayscale
                  ? cell.r >= 0
                    ? `rgba(10, 10, 10, ${0.08 + intensity * 0.78})`
                    : `rgba(140, 140, 140, ${0.08 + intensity * 0.34})`
                  : cell.r >= 0
                    ? `rgba(39, 201, 138, ${0.12 + intensity * 0.78})`
                    : `rgba(230, 57, 70, ${0.12 + intensity * 0.78})`;
                const darkCell = isGrayscale && cell.r >= 0 && intensity > 0.55;

                return (
                  <g key={idx}>
                    <rect x={x} y={y} width={w} height={h} fill={fill} stroke="#111111" strokeWidth={0.6} />
                    {w >= 26 && h >= 18 && (
                      <text x={x + w / 2} y={y + h / 2 + 3} textAnchor="middle" fontSize={7.5} fontWeight="bold" fill={darkCell ? '#FFFFFF' : '#111111'}>
                        {cell.r.toFixed(2)}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Correlation Colorbar Legend */}
              <g transform={`translate(${innerWidth + 12}, 0)`}>
                <defs>
                  <linearGradient id={`corrScale_${svgUid}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={isGrayscale ? 'rgba(10, 10, 10, 0.88)' : 'rgba(39, 201, 138, 0.9)'} />
                    <stop offset="50%" stopColor="#FFFFFF" />
                    <stop offset="100%" stopColor={isGrayscale ? 'rgba(140, 140, 140, 0.45)' : 'rgba(230, 57, 70, 0.9)'} />
                  </linearGradient>
                </defs>
                <rect x={0} y={0} width={12} height={innerHeight} fill={`url(#corrScale_${svgUid})`} stroke="#111111" strokeWidth={0.7} />
                <text x={16} y={7} fontSize={7.5} fontWeight="bold" fill="#111111">+1.0</text>
                <text x={16} y={innerHeight / 2 + 3} fontSize={7.5} fill="#555555">0.0</text>
                <text x={16} y={innerHeight} fontSize={7.5} fontWeight="bold" fill="#111111">-1.0</text>
              </g>
            </>
          )}

          {/* 13. 2D NUMERICAL MATRIX HEATMAP (Z-SCORE PROFILE) */}
          {c.type === 'heatmap' && (
            <>
              {c.cells?.map((cell: any, idx: number) => {
                const x = c.xScale(cell.col) || 0;
                const y = c.yScale(cell.rowLabel) || 0;
                const w = c.xScale.bandwidth();
                const h = c.yScale.bandwidth();
                const clamped = Math.max(-2.5, Math.min(2.5, cell.z)) / 2.5;
                const fill = isGrayscale
                  ? clamped >= 0
                    ? `rgba(10, 10, 10, ${0.08 + Math.abs(clamped) * 0.78})`
                    : `rgba(145, 145, 145, ${0.08 + Math.abs(clamped) * 0.36})`
                  : clamped >= 0
                    ? `rgba(39, 201, 138, ${0.1 + Math.abs(clamped) * 0.8})`
                    : `rgba(59, 130, 246, ${0.1 + Math.abs(clamped) * 0.8})`;
                const darkCell = isGrayscale && clamped >= 0 && Math.abs(clamped) > 0.55;
                return (
                  <g key={idx}>
                    <rect x={x} y={y} width={w} height={h} fill={fill} stroke="#111111" strokeWidth={0.5} />
                    {w >= 32 && h >= 14 && (
                      <text x={x + w / 2} y={y + h / 2 + 3} textAnchor="middle" fontSize={7} fontWeight="bold" fill={darkCell ? '#FFFFFF' : '#111111'}>
                        {cell.z.toFixed(1)}
                      </text>
                    )}
                  </g>
                );
              })}
              <g transform={`translate(${innerWidth + 12}, 0)`}>
                <defs>
                  <linearGradient id={`zScale_${svgUid}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={isGrayscale ? 'rgba(10, 10, 10, 0.88)' : 'rgba(39, 201, 138, 0.9)'} />
                    <stop offset="50%" stopColor="#FFFFFF" />
                    <stop offset="100%" stopColor={isGrayscale ? 'rgba(145, 145, 145, 0.45)' : 'rgba(59, 130, 246, 0.9)'} />
                  </linearGradient>
                </defs>
                <rect x={0} y={0} width={12} height={innerHeight} fill={`url(#zScale_${svgUid})`} stroke="#111111" strokeWidth={0.7} />
                <text x={16} y={7} fontSize={7} fontWeight="bold" fill="#111111">+2.5σ</text>
                <text x={16} y={innerHeight / 2 + 3} fontSize={7} fill="#555555">0σ</text>
                <text x={16} y={innerHeight} fontSize={7} fontWeight="bold" fill="#111111">-2.5σ</text>
              </g>
            </>
          )}

          {/* 14. VOLCANO PLOT */}
          {c.type === 'volcano' && (
            <>
              <line x1={0} y1={c.yScale(c.pCutoffNegLog)} x2={innerWidth} y2={c.yScale(c.pCutoffNegLog)} stroke="#777777" strokeDasharray="3 3" />
              <line x1={c.xScale(c.fcCutoff)} y1={0} x2={c.xScale(c.fcCutoff)} y2={innerHeight} stroke="#777777" strokeDasharray="3 3" />
              <line x1={c.xScale(-c.fcCutoff)} y1={0} x2={c.xScale(-c.fcCutoff)} y2={innerHeight} stroke="#777777" strokeDasharray="3 3" />
              {c.points?.map((pt: any, i: number) => (
                <g key={i}>
                  <circle
                    cx={c.xScale(pt.log2Fc)}
                    cy={c.yScale(pt.negLogP)}
                    r={3.2}
                    fill={
                      isGrayscale
                        ? pt.status === 'up'
                          ? '#0A0A0A'
                          : pt.status === 'down'
                            ? '#FFFFFF'
                            : '#A3A3A3'
                        : pt.status === 'up'
                          ? '#27C98A'
                          : pt.status === 'down'
                            ? '#E63946'
                            : '#999999'
                    }
                    fillOpacity={0.85}
                    stroke="#111111"
                    strokeWidth={pt.status === 'down' && isGrayscale ? 1.0 : 0.6}
                  />
                  {c.points.length <= 45 && pt.status !== 'ns' && pt.id && (
                    <text
                      x={c.xScale(pt.log2Fc) > innerWidth - 78 ? c.xScale(pt.log2Fc) - 5 : c.xScale(pt.log2Fc) + 5}
                      y={Math.max(10, Math.min(innerHeight - 6, c.yScale(pt.negLogP) + 2))}
                      textAnchor={c.xScale(pt.log2Fc) > innerWidth - 78 ? 'end' : 'start'}
                      fontSize={7}
                      fontWeight="bold"
                      fill="#111111"
                    >
                      {String(pt.id).slice(0, 16)}
                    </text>
                  )}
                </g>
              ))}
            </>
          )}

          {/* 16. PIE CHART */}
          {c.type === 'pie_chart' && (
            <>
              <g transform={`translate(${c.centerX}, ${c.centerY})`}>
                {c.slices?.map((s: any, idx: number) => (
                  <g key={idx}>
                    <path d={s.path} fill={s.color} stroke="#FFFFFF" strokeWidth={1.6} />
                    {s.percentage >= 5 && (
                      <text
                        x={s.centroidX}
                        y={s.centroidY}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontSize={8.5}
                        fontWeight="bold"
                        fill={isGrayscale && idx % 3 === 0 ? '#FFFFFF' : '#111111'}
                      >
                        {s.percentage.toFixed(1)}%
                      </text>
                    )}
                  </g>
                ))}
              </g>
              {c.slices?.length > 0 && (
                <g transform={`translate(${Math.max(4, innerWidth - 128)}, 4)`}>
                  <rect
                    width={124}
                    height={Math.min(innerHeight - 8, 8 + c.slices.slice(0, 10).length * 14)}
                    fill="#FFFFFF"
                    fillOpacity={0.94}
                    stroke="#DCDCD6"
                    strokeWidth={0.8}
                  />
                  {c.slices.slice(0, 10).map((s: any, idx: number) => (
                    <g key={idx} transform={`translate(7, ${11 + idx * 14})`}>
                      <rect x={0} y={-4} width={9} height={9} fill={s.color} stroke="#111111" strokeWidth={0.6} />
                      <text x={13} y={3} fontSize={7.5} fontWeight="bold" fill="#111111">
                        {String(s.label).slice(0, 11)} ({s.percentage.toFixed(1)}%)
                      </text>
                    </g>
                  ))}
                </g>
              )}
            </>
          )}

          {/* 17. ACTUAL VS PREDICTED PLOT */}
          {c.type === 'actual_vs_predicted' && (
            <>
              {c.identityLine && (
                <line
                  x1={c.identityLine.x1}
                  y1={c.identityLine.y1}
                  x2={c.identityLine.x2}
                  y2={c.identityLine.y2}
                  stroke="#111111"
                  strokeWidth={1.6}
                  strokeDasharray="4 3"
                />
              )}
              {c.points?.map((pt: any, i: number) => (
                <circle
                  key={i}
                  cx={c.xScale(pt.actual)}
                  cy={c.yScale(pt.predicted)}
                  r={3.2}
                  fill={palette.colors[0]}
                  fillOpacity={0.75}
                  stroke="#111111"
                  strokeWidth={0.7}
                />
              ))}
              <g transform="translate(10, 6)">
                <rect width={136} height={38} fill="#FFFFFF" fillOpacity={0.94} stroke="#111111" strokeWidth={0.8} />
                <text x={8} y={14} fontSize={8} fontWeight="bold" fill="#111111">
                  R² = {c.r2} | RMSE = {c.rmse}
                </text>
                <text x={8} y={28} fontSize={7.5} fill="#555555">
                  --- Ideal y = ŷ (n={c.n})
                </text>
              </g>
            </>
          )}

          {/* X-AXIS TICKS & LABEL */}
          {c.type !== 'pie_chart' && c.xScale && (
            <g transform={`translate(0, ${innerHeight})`}>
              {(c.xScale.ticks ? c.xScale.ticks(6) : c.xScale.domain?.() || []).map((tick: any, idx: number) => {
                const xPos = c.xScale.bandwidth ? (c.xScale(tick) || 0) + c.xScale.bandwidth() / 2 : c.xScale(tick);
                const rawLbl =
                  typeof tick === 'number'
                    ? c.isDateX
                      ? new Date(tick).toISOString().slice(0, 10)
                      : Number.isInteger(tick)
                        ? String(tick)
                        : tick.toFixed(1)
                    : String(tick);
                const lbl = rawLbl.length > 15 ? rawLbl.slice(0, 14) + '…' : rawLbl;

                return (
                  <g key={idx} transform={`translate(${xPos}, 0)`}>
                    <line y2={preset.tickLength} stroke="#111111" strokeWidth={preset.lineWidth} />
                    <text
                      y={preset.tickLength + (xTickRotate ? 9 : 12)}
                      dx={xTickRotate ? -4 : 0}
                      transform={xTickRotate ? 'rotate(-32)' : undefined}
                      textAnchor={xTickRotate ? 'end' : 'middle'}
                      fontSize={preset.fontSizeTick}
                      fill="#111111"
                    >
                      {lbl}
                    </text>
                  </g>
                );
              })}
              <text
                x={innerWidth / 2}
                y={xTickRotate ? Math.max(46, margin.bottom - 10) : 38}
                textAnchor="middle"
                fontSize={preset.fontSizeAxis}
                fontWeight="bold"
                fill="#111111"
              >
                {xLabelResolved} {config.unitX ? `(${config.unitX})` : ''}
              </text>
            </g>
          )}

          {/* Y-AXIS TICKS & LABEL */}
          {c.type !== 'pie_chart' && c.yScale && (
            <g>
              {(c.yScale.ticks ? c.yScale.ticks(5) : c.yScale.domain?.() || []).map((tick: any, idx: number) => {
                const yPos = c.yScale.bandwidth ? (c.yScale(tick) || 0) + c.yScale.bandwidth() / 2 : c.yScale(tick);
                const rawLbl = typeof tick === 'number' ? (Math.abs(tick) >= 100 || Number.isInteger(tick) ? tick.toFixed(0) : tick.toFixed(1)) : String(tick);
                const lbl = rawLbl.length > 14 ? rawLbl.slice(0, 13) + '…' : rawLbl;

                return (
                  <g key={idx} transform={`translate(0, ${yPos})`}>
                    <line x2={-preset.tickLength} stroke="#111111" strokeWidth={preset.lineWidth} />
                    <text x={-preset.tickLength - 4} y={3} textAnchor="end" fontSize={preset.fontSizeTick} fill="#111111">
                      {lbl}
                    </text>
                  </g>
                );
              })}
              <text
                transform="rotate(-90)"
                x={-innerHeight / 2}
                y={-(margin.left - 16)}
                textAnchor="middle"
                fontSize={preset.fontSizeAxis}
                fontWeight="bold"
                fill="#111111"
              >
                {yLabelResolved} {config.unitY ? `(${config.unitY})` : ''}
              </text>
            </g>
          )}
        </g>
      </svg>
      </div>
    </div>
  );
}
