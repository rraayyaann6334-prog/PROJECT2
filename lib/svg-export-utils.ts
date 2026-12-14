/**
 * High-resolution SVG Serialization & Raster Conversion Utilities
 * Shared cleanly by Figure Studio (SVG/PNG/TIFF/PDF) and Report Generator (PDF/DOCX/HTML).
 */

export function serializeSvgElement(svgEl: SVGSVGElement): string {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const vb = svgEl.getAttribute('viewBox') || `0 0 ${svgEl.clientWidth || 620} ${svgEl.clientHeight || 420}`;
  const [, , vbW, vbH] = vb.split(/\s+/).map(Number);
  const w = vbW || svgEl.clientWidth || 620;
  const h = vbH || svgEl.clientHeight || 420;

  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
  clone.setAttribute('width', String(w));
  clone.setAttribute('height', String(h));
  clone.setAttribute('viewBox', `0 0 ${w} ${h}`);

  const serializer = new XMLSerializer();
  return serializer.serializeToString(clone);
}

export function composePlateSvgElement(
  containerEl: HTMLElement | null,
  cols = 2,
  gap = 16
): SVGSVGElement | null {
  if (!containerEl || typeof document === 'undefined') return null;
  const childSvgs = Array.from(containerEl.querySelectorAll('svg'));
  if (childSvgs.length === 0) return null;

  const panels = childSvgs.map((svg) => {
    const vb = (svg.getAttribute('viewBox') || '').trim().split(/\s+/).map(Number);
    const w = (vb.length === 4 && vb[2] > 0 ? vb[2] : Number(svg.getAttribute('width')) || svg.clientWidth || 320);
    const h = (vb.length === 4 && vb[3] > 0 ? vb[3] : Number(svg.getAttribute('height')) || svg.clientHeight || 260);
    return { svg, w, h };
  });

  const numCols = Math.max(1, cols);
  const numRows = Math.ceil(panels.length / numCols);
  const colWidths = Array.from({ length: numCols }, (_, cIdx) => {
    let maxW = 0;
    for (let rIdx = 0; rIdx < numRows; rIdx++) {
      const p = panels[rIdx * numCols + cIdx];
      if (p) maxW = Math.max(maxW, p.w);
    }
    return maxW;
  });
  const rowHeights = Array.from({ length: numRows }, (_, rIdx) => {
    let maxH = 0;
    for (let cIdx = 0; cIdx < numCols; cIdx++) {
      const p = panels[rIdx * numCols + cIdx];
      if (p) maxH = Math.max(maxH, p.h);
    }
    return maxH;
  });

  const totalW = colWidths.reduce((a, b) => a + b, 0) + gap * (numCols + 1);
  const totalH = rowHeights.reduce((a, b) => a + b, 0) + gap * (numRows + 1);

  const ns = 'http://www.w3.org/2000/svg';
  const composite = document.createElementNS(ns, 'svg');
  composite.setAttribute('xmlns', ns);
  composite.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
  composite.setAttribute('width', String(totalW));
  composite.setAttribute('height', String(totalH));
  composite.setAttribute('viewBox', `0 0 ${totalW} ${totalH}`);

  const bg = document.createElementNS(ns, 'rect');
  bg.setAttribute('width', String(totalW));
  bg.setAttribute('height', String(totalH));
  bg.setAttribute('fill', '#FFFFFF');
  composite.appendChild(bg);

  panels.forEach((p, idx) => {
    const rIdx = Math.floor(idx / numCols);
    const cIdx = idx % numCols;
    const x = gap + colWidths.slice(0, cIdx).reduce((a, b) => a + b + gap, 0);
    const y = gap + rowHeights.slice(0, rIdx).reduce((a, b) => a + b + gap, 0);
    const g = document.createElementNS(ns, 'g');
    g.setAttribute('transform', `translate(${x}, ${y})`);
    Array.from(p.svg.childNodes).forEach((node) => {
      g.appendChild(node.cloneNode(true));
    });
    composite.appendChild(g);
  });

  return composite;
}

export function svgElementToCanvasData(
  svgEl: SVGSVGElement,
  scale = 4
): Promise<{ canvas: HTMLCanvasElement; dataUrl: string; width: number; height: number; svgString: string }> {
  return new Promise((resolve, reject) => {
    const svgString = serializeSvgElement(svgEl);
    const vb = svgEl.getAttribute('viewBox') || '0 0 620 420';
    const parts = vb.split(/\s+/).map(Number);
    const baseW = parts[2] || svgEl.clientWidth || 620;
    const baseH = parts[3] || svgEl.clientHeight || 420;

    const canvasW = Math.round(baseW * scale);
    const canvasH = Math.round(baseH * scale);

    const canvas = document.createElement('canvas');
    canvas.width = canvasW;
    canvas.height = canvasH;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      reject(new Error('Canvas 2D context unavailable'));
      return;
    }

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, canvasW, canvasH);

    const img = new window.Image();
    const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);

    img.onload = () => {
      try {
        ctx.drawImage(img, 0, 0, canvasW, canvasH);
        const dataUrl = canvas.toDataURL('image/png');
        URL.revokeObjectURL(url);
        resolve({ canvas, dataUrl, width: baseW, height: baseH, svgString });
      } catch (err) {
        URL.revokeObjectURL(url);
        reject(err);
      }
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

export async function svgElementToPngDataUrl(
  svgEl: SVGSVGElement,
  scale = 4
): Promise<{ dataUrl: string; width: number; height: number; svgString: string }> {
  const { dataUrl, width, height, svgString } = await svgElementToCanvasData(svgEl, scale);
  return { dataUrl, width, height, svgString };
}
