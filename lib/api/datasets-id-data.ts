import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { readDatasetFile, readDatasetRowsAsync } from '@/lib/local-storage';

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const { searchParams } = new URL(req.url);

    const page = parseInt(searchParams.get('page') || '1', 10);
    const limit = parseInt(searchParams.get('limit') || '50', 10);
    const search = searchParams.get('search')?.toLowerCase() || '';
    const sortBy = searchParams.get('sortBy');
    const sortOrder = searchParams.get('sortOrder') || 'asc';
    const all = searchParams.get('all') === 'true';

    // Retrieve dataset metadata for accurate row count
    const datasetMeta = await prisma.dataset.findUnique({
      where: { id },
      select: { rowCount: true },
    });
    const totalDbRows = datasetMeta?.rowCount || 0;

    if (all) {
      // Return safe capped rows for plotting/modeling (up to 10,000 rows)
      const rows = readDatasetFile(id, 10000, 1000000);
      return NextResponse.json({
        rows,
        totalRows: totalDbRows || rows.length,
      });
    }

    // Fast streaming pagination when no custom sorting is applied
    if (!sortBy) {
      const startIndex = Math.max(0, (page - 1) * limit);
      const { rows, matchingCount } = await readDatasetRowsAsync(id, {
        offset: startIndex,
        limit,
        maxRows: 50000,
        search,
      });

      const effectiveTotal = search ? matchingCount : (totalDbRows || matchingCount);

      return NextResponse.json({
        rows,
        page,
        limit,
        totalRows: effectiveTotal,
        totalPages: Math.ceil(effectiveTotal / limit) || 1,
      });
    }

    // When sorting is requested, read up to 50,000 records safely
    const allRows = readDatasetFile(id, 50000, 2500000);
    let filtered = allRows;
    if (search) {
      filtered = filtered.filter((row) =>
        Object.values(row).some((val) =>
          val !== null && val !== undefined && String(val).toLowerCase().includes(search)
        )
      );
    }

    const toSortableNum = (v: any): number | null => {
      if (typeof v === 'number') return Number.isFinite(v) ? v : null;
      if (typeof v !== 'string') return null;
      const t = v.trim();
      if (!t) return null;
      const cleaned = /^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$/.test(t) ? t.replace(/,/g, '') : t;
      const n = Number(cleaned);
      return Number.isFinite(n) ? n : null;
    };

    const isMissingSortCell = (v: any): boolean => {
      if (v === null || v === undefined) return true;
      if (typeof v === 'number') return !Number.isFinite(v);
      const s = String(v).trim().toLowerCase();
      return s === '' || s === 'na' || s === 'n/a' || s === 'nan' || s === 'null' || s === 'none' || s === 'undefined';
    };

    filtered.sort((a, b) => {
      const valA = a[sortBy];
      const valB = b[sortBy];
      const missA = isMissingSortCell(valA);
      const missB = isMissingSortCell(valB);
      if (missA && missB) return 0;
      if (missA) return 1;
      if (missB) return -1;
      if (valA === valB) return 0;

      const numA = toSortableNum(valA);
      const numB = toSortableNum(valB);
      if (numA !== null && numB !== null) {
        return sortOrder === 'asc' ? numA - numB : numB - numA;
      }
      if (numA !== null) return -1;
      if (numB !== null) return 1;
      return sortOrder === 'asc'
        ? String(valA).localeCompare(String(valB))
        : String(valB).localeCompare(String(valA));
    });

    const startIndex = Math.max(0, (page - 1) * limit);
    const paginatedRows = filtered.slice(startIndex, startIndex + limit);
    const effectiveTotal = search ? filtered.length : (totalDbRows || filtered.length);

    return NextResponse.json({
      rows: paginatedRows,
      page,
      limit,
      totalRows: effectiveTotal,
      totalPages: Math.ceil(effectiveTotal / limit) || 1,
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

