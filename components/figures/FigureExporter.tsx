'use client';

import React, { useState } from 'react';
import { FileCode, Image, FileText, Check } from 'lucide-react';
import { jsPDF } from 'jspdf';
import {
  composePlateSvgElement,
  serializeSvgElement,
  svgElementToCanvasData,
  svgElementToPngDataUrl,
} from '@/lib/svg-export-utils';

interface FigureExporterProps {
  svgRef: React.RefObject<SVGSVGElement | null>;
  plateRef?: React.RefObject<HTMLDivElement | null>;
  figureTitle?: string;
}

function canvasToTIFFBlob(canvas: HTMLCanvasElement, dpi = 300): Blob {
  const width = canvas.width;
  const height = canvas.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Cannot get canvas 2d context');
  const imgData = ctx.getImageData(0, 0, width, height).data;

  // Raw RGB bytes
  const rgbData = new Uint8Array(width * height * 3);
  let srcIdx = 0;
  let dstIdx = 0;
  for (let i = 0; i < width * height; i++) {
    rgbData[dstIdx++] = imgData[srcIdx++]; // R
    rgbData[dstIdx++] = imgData[srcIdx++]; // G
    rgbData[dstIdx++] = imgData[srcIdx++]; // B
    srcIdx++; // skip Alpha
  }

  // TIFF little endian header & IFD
  const numTags = 12;
  const ifdSize = 2 + numTags * 12 + 4;
  const extraDataOffset = 8 + ifdSize;
  const bitsPerSampleOffset = extraDataOffset; // 6 bytes: [8, 8, 8]
  const xResOffset = bitsPerSampleOffset + 6; // 8 bytes: dpi / 1
  const yResOffset = xResOffset + 8; // 8 bytes: dpi / 1
  const stripOffset = yResOffset + 8;
  const totalSize = stripOffset + rgbData.length;

  const buffer = new ArrayBuffer(totalSize);
  const view = new DataView(buffer);

  // Header: II (little-endian), 42, offset 8
  view.setUint16(0, 0x4949, false);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);

  // IFD
  let ifdOffset = 8;
  view.setUint16(ifdOffset, numTags, true);
  ifdOffset += 2;

  function writeTag(tag: number, type: number, count: number, valOrOffset: number) {
    view.setUint16(ifdOffset, tag, true);
    view.setUint16(ifdOffset + 2, type, true);
    view.setUint32(ifdOffset + 4, count, true);
    view.setUint32(ifdOffset + 8, valOrOffset, true);
    ifdOffset += 12;
  }

  // 1: ImageWidth
  writeTag(256, 4, 1, width);
  // 2: ImageLength
  writeTag(257, 4, 1, height);
  // 3: BitsPerSample
  writeTag(258, 3, 3, bitsPerSampleOffset);
  // 4: Compression (1 = uncompressed)
  writeTag(259, 3, 1, 1);
  // 5: PhotometricInterpretation (2 = RGB)
  writeTag(262, 3, 1, 2);
  // 6: StripOffsets
  writeTag(273, 4, 1, stripOffset);
  // 7: SamplesPerPixel
  writeTag(277, 3, 1, 3);
  // 8: RowsPerStrip
  writeTag(278, 4, 1, height);
  // 9: StripByteCounts
  writeTag(279, 4, 1, rgbData.length);
  // 10: XResolution
  writeTag(282, 5, 1, xResOffset);
  // 11: YResolution
  writeTag(283, 5, 1, yResOffset);
  // 12: ResolutionUnit (2 = inch)
  writeTag(296, 3, 1, 2);

  // Next IFD = 0
  view.setUint32(ifdOffset, 0, true);

  // Write BitsPerSample [8, 8, 8]
  view.setUint16(bitsPerSampleOffset, 8, true);
  view.setUint16(bitsPerSampleOffset + 2, 8, true);
  view.setUint16(bitsPerSampleOffset + 4, 8, true);

  // Write XResolution & YResolution (RATIONAL = 2 uint32s: dpi, 1)
  view.setUint32(xResOffset, dpi, true);
  view.setUint32(xResOffset + 4, 1, true);
  view.setUint32(yResOffset, dpi, true);
  view.setUint32(yResOffset + 4, 1, true);

  // Copy RGB raster data into buffer
  new Uint8Array(buffer, stripOffset).set(rgbData);

  return new Blob([buffer], { type: 'image/tiff' });
}

export default function FigureExporter({ svgRef, plateRef, figureTitle = 'figure' }: FigureExporterProps) {
  const [downloading, setDownloading] = useState<string | null>(null);

  const resolveExportSvg = (): SVGSVGElement | null => {
    if (svgRef.current) return svgRef.current;
    return composePlateSvgElement(plateRef?.current ?? null, 2);
  };

  const getCleanFileName = (ext: string) => {
    return `${figureTitle.replace(/[^a-zA-Z0-9_-]/g, '_')}_${Date.now()}.${ext}`;
  };

  // 1. Export Vector SVG
  const exportSVG = () => {
    const targetSvg = resolveExportSvg();
    if (!targetSvg) return;
    setDownloading('svg');
    const source = serializeSvgElement(targetSvg);

    const blob = new Blob([source], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = getCleanFileName('svg');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    setTimeout(() => setDownloading(null), 1000);
  };

  // 2. Export High-DPI Raster PNG
  const exportPNG = async (dpi = 300) => {
    const targetSvg = resolveExportSvg();
    if (!targetSvg) return;
    setDownloading(`png-${dpi}`);
    try {
      const { dataUrl } = await svgElementToPngDataUrl(targetSvg, dpi / 96);
      const link = document.createElement('a');
      link.href = dataUrl;
      link.download = getCleanFileName('png');
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (err) {
      console.error('PNG export error:', err);
    } finally {
      setTimeout(() => setDownloading(null), 1000);
    }
  };

  // 3. Export Native TIFF (Publication Standard 300 DPI)
  const exportTIFF = async (dpi = 300) => {
    const targetSvg = resolveExportSvg();
    if (!targetSvg) return;
    setDownloading('tiff');
    try {
      const { canvas } = await svgElementToCanvasData(targetSvg, dpi / 96);
      const tiffBlob = canvasToTIFFBlob(canvas, dpi);
      const tiffUrl = URL.createObjectURL(tiffBlob);
      const link = document.createElement('a');
      link.href = tiffUrl;
      link.download = getCleanFileName('tiff');
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(tiffUrl);
    } catch (err) {
      console.error('TIFF generation error:', err);
    } finally {
      setTimeout(() => setDownloading(null), 1000);
    }
  };

  // 4. Export PDF
  const exportPDF = async () => {
    const targetSvg = resolveExportSvg();
    if (!targetSvg) return;
    setDownloading('pdf');
    try {
      const { dataUrl, width, height } = await svgElementToCanvasData(targetSvg, 2);
      const isLandscape = width > height;
      const pdf = new jsPDF({
        orientation: isLandscape ? 'landscape' : 'portrait',
        unit: 'mm',
        format: 'a4',
      });

      const pageW = isLandscape ? 297 : 210;
      const pageH = isLandscape ? 210 : 297;
      const marginX = 15;
      const topY = 28;
      const maxDrawW = pageW - marginX * 2;
      const maxDrawH = pageH - topY - 15;
      let drawW = maxDrawW;
      let drawH = (drawW * height) / Math.max(1, width);
      if (drawH > maxDrawH) {
        drawH = maxDrawH;
        drawW = (drawH * width) / Math.max(1, height);
      }

      pdf.setFont('helvetica', 'bold');
      pdf.setFontSize(14);
      pdf.text(figureTitle, marginX, 15);
      pdf.setFont('helvetica', 'normal');
      pdf.setFontSize(9);
      pdf.setTextColor(100);
      pdf.text('Generated via ResearchMate Local Scientific Platform (300 DPI)', marginX, 22);

      pdf.addImage(dataUrl, 'PNG', marginX, topY, drawW, drawH);
      pdf.save(getCleanFileName('pdf'));
    } catch (err) {
      console.error('PDF export error:', err);
    } finally {
      setTimeout(() => setDownloading(null), 1000);
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-2">
      {/* SVG Download */}
      <button
        onClick={exportSVG}
        className="flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white text-[#0A0A0A] text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-all"
        title="Download lossless vector SVG for direct journal submission"
      >
        {downloading === 'svg' ? (
          <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
        ) : (
          <FileCode className="w-3.5 h-3.5 text-[#0A0A0A]" />
        )}
        <span>Vector SVG</span>
      </button>

      {/* 300 DPI PNG */}
      <button
        onClick={() => exportPNG(300)}
        className="flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white text-[#0A0A0A] text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-all"
        title="Export publication raster 300 DPI PNG"
      >
        {downloading === 'png-300' ? (
          <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
        ) : (
          <Image className="w-3.5 h-3.5 text-[#0A0A0A]" />
        )}
        <span>PNG (300 DPI)</span>
      </button>

      {/* TIFF Export */}
      <button
        onClick={() => exportTIFF(300)}
        className="flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white text-[#0A0A0A] text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-all font-mono"
        title="Export publication standard 300 DPI uncompressed TIFF"
      >
        {downloading === 'tiff' ? (
          <Check className="w-3.5 h-3.5 text-[#0A0A0A]" />
        ) : (
          <Image className="w-3.5 h-3.5 text-[#0A0A0A]" />
        )}
        <span>TIFF (300 DPI)</span>
      </button>

      {/* PDF Export */}
      <button
        onClick={exportPDF}
        className="flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#262626] text-white text-xs font-semibold hover:bg-[#0A0A0A] transition-all"
        title="Generate publication PDF figure page"
      >
        {downloading === 'pdf' ? (
          <Check className="w-3.5 h-3.5 text-white" />
        ) : (
          <FileText className="w-3.5 h-3.5 text-white" />
        )}
        <span>Export PDF</span>
      </button>
    </div>
  );
}
