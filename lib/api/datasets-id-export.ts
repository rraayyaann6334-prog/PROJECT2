import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { readDatasetFile } from '@/lib/local-storage';
import Papa from 'papaparse';

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const { searchParams } = new URL(req.url);
    const format = searchParams.get('format') || 'csv';

    const dataset = await prisma.dataset.findUnique({
      where: { id },
    });

    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    const rows = readDatasetFile(id, 50000, 2500000);

    if (format === 'json') {
      let jsonStr = '[]';
      try {
        jsonStr = JSON.stringify(rows, null, 2);
      } catch {
        jsonStr = JSON.stringify(rows.slice(0, 5000), null, 2);
      }
      return new NextResponse(jsonStr, {
        status: 200,
        headers: {
          'Content-Type': 'application/json',
          'Content-Disposition': `attachment; filename="${dataset.name.replace(/[^a-zA-Z0-9]/g, '_')}.json"`,
        },
      });
    }

    // Neutralize spreadsheet formula injection (CSV/Excel DDE) while preserving real negative numbers
    const sanitizeCsvCell = (val: unknown): unknown => {
      if (typeof val !== 'string') return val;
      if (!val) return val;
      if (/^[=+\-@\t\r]/.test(val)) {
        if (/^-\d+(\.\d+)?([eE][+-]?\d+)?$/.test(val.trim())) {
          return val;
        }
        return `'${val}`;
      }
      return val;
    };

    const safeRows = rows.map((row) => {
      const copy: Record<string, any> = {};
      for (const [k, v] of Object.entries(row)) {
        copy[k] = sanitizeCsvCell(v);
      }
      return copy;
    });

    // Default: CSV export
    let csv = '';
    try {
      csv = Papa.unparse(safeRows);
    } catch {
      csv = Papa.unparse(safeRows.slice(0, 5000));
    }
    return new NextResponse(csv, {
      status: 200,
      headers: {
        'Content-Type': 'text/csv; charset=utf-8',
        'Content-Disposition': `attachment; filename="${dataset.name.replace(/[^a-zA-Z0-9]/g, '_')}.csv"`,
      },
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

