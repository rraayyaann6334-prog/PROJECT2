import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import prisma, { ensureProjectExists } from '@/lib/db';
import { parseCSVString, parseExcelBuffer, inspectDataset } from '@/lib/data-processor';
import { saveDatasetFile } from '@/lib/local-storage';
import { buildDatasetUnderstanding } from '@/lib/dataset-understanding';

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const projectId = searchParams.get('projectId');

    const datasets = await prisma.dataset.findMany({
      where: projectId ? { projectId } : undefined,
      orderBy: { createdAt: 'desc' },
      include: {
        _count: {
          select: {
            analyses: true,
            figures: true,
            mlModels: true,
          },
        },
      },
    });

    return NextResponse.json(datasets);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

export async function POST(req: NextRequest) {
  try {
    const contentType = req.headers.get('content-type') || '';
    let projectId = '';
    let name = '';
    let filename = '';
    let fileType = 'csv';
    let rows: Record<string, any>[] = [];
    let fileSizeBytes = 0;

    if (contentType.includes('multipart/form-data')) {
      const formData = await req.formData();
      projectId = (formData.get('projectId') as string) || '';
      name = (formData.get('name') as string) || '';
      const file = formData.get('file') as File | null;

      if (!file) {
        return NextResponse.json({ error: 'No file uploaded' }, { status: 400 });
      }

      filename = file.name;
      fileSizeBytes = file.size;
      const ext = filename.split('.').pop()?.toLowerCase() || '';
      const ALLOWED_EXTS = new Set(['csv', 'tsv', 'xlsx', 'xls']);
      if (!ALLOWED_EXTS.has(ext)) {
        return NextResponse.json(
          { error: `Unsupported file format ".${ext || 'unknown'}". Please upload a .csv, .tsv, .xlsx, or .xls dataset.` },
          { status: 400 }
        );
      }
      fileType = ext;

      if (fileSizeBytes > 150 * 1024 * 1024) {
        return NextResponse.json(
          { error: `File size (${(fileSizeBytes / (1024 * 1024)).toFixed(1)} MB) exceeds local browser memory limits. Please upload a dataset under 150 MB.` },
          { status: 400 }
        );
      }

      const buffer = Buffer.from(await file.arrayBuffer());

      if (ext === 'xlsx' || ext === 'xls') {
        try {
          rows = parseExcelBuffer(buffer);
        } catch (e: any) {
          return NextResponse.json({ error: 'Excel parsing error: ' + (e.message || 'Corrupted workbook') }, { status: 400 });
        }
      } else {
        let text = '';
        try {
          text = buffer.toString('utf-8');
        } catch (e: any) {
          return NextResponse.json({
            error: 'File size exceeds JavaScript in-memory string limit. Please downsample or split large CSV before ingestion.',
          }, { status: 400 });
        }
        try {
          rows = parseCSVString(text);
        } catch (e: any) {
          return NextResponse.json({ error: 'CSV parsing error: ' + (e.message || 'Invalid CSV structure') }, { status: 400 });
        }
      }
    } else {
      // JSON body
      const body = await req.json();
      projectId = body.projectId;
      name = body.name || 'Dataset';
      filename = body.filename || 'data.csv';
      fileType = body.fileType || 'csv';

      if (body.csvContent) {
        rows = parseCSVString(body.csvContent);
        fileSizeBytes = Buffer.byteLength(body.csvContent);
      } else if (Array.isArray(body.rows)) {
        rows = body.rows;
        fileSizeBytes = rows.length * 128;
      }
    }

    if (!projectId) {
      return NextResponse.json({ error: 'projectId is required' }, { status: 400 });
    }

    if (!rows || rows.length === 0) {
      return NextResponse.json({ error: 'Parsed dataset contains zero records or is invalid' }, { status: 400 });
    }

    const projectCheck = await ensureProjectExists(projectId);
    if (!projectCheck.exists) {
      return NextResponse.json(
        { error: 'Referenced research project no longer exists. Please select or create a project first.' },
        { status: 404 }
      );
    }

    // Inspect columns & data quality
    const { columns, qualityReport } = inspectDataset(rows);
    const parentProj = await prisma.project.findUnique({
      where: { id: projectId },
      select: { title: true, fieldOfStudy: true },
    });

    const dataset = await prisma.dataset.create({
      data: {
        projectId,
        name: name || filename.replace(/\.[^/.]+$/, ''),
        originalFilename: filename || 'dataset.csv',
        fileType,
        filePath: '',
        rowCount: rows.length,
        columnCount: columns.length,
        fileSizeBytes,
        columnsMetadata: JSON.stringify(columns),
        dataQualityReport: JSON.stringify(qualityReport),
      },
    });

    // Save rows to local file via chunked streaming writer
    const filePath = saveDatasetFile(dataset.id, rows);
    let finalSizeBytes = fileSizeBytes;
    try {
      const stats = fs.statSync(filePath);
      finalSizeBytes = stats.size;
    } catch {}

    const understanding = buildDatasetUnderstanding({
      datasetId: dataset.id,
      projectId,
      datasetName: dataset.name,
      originalFilename: dataset.originalFilename,
      fileType,
      rowCount: rows.length,
      columnCount: columns.length,
      fileSizeBytes: finalSizeBytes || fileSizeBytes,
      columns,
      qualityReport,
      rowsSample: rows.slice(0, 2000),
      projectTitle: parentProj?.title,
      fieldOfStudy: parentProj?.fieldOfStudy,
    });

    const updated = await prisma.dataset.update({
      where: { id: dataset.id },
      data: {
        filePath,
        fileSizeBytes: finalSizeBytes || fileSizeBytes,
        understandingJson: JSON.stringify(understanding),
      },
    });

    // Audit log
    await prisma.auditLog.create({
      data: {
        projectId,
        action: 'DATASET_UPLOADED',
        entityType: 'Dataset',
        entityId: dataset.id,
        details: JSON.stringify({ name: dataset.name, rows: rows.length, columns: columns.length }),
      },
    });

    return NextResponse.json(updated, { status: 201 });
  } catch (error: any) {
    console.error('Error saving dataset:', error);
    return NextResponse.json({ error: error.message || 'Dataset processing failed' }, { status: 500 });
  }
}

