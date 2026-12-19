import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { deleteDatasetFile, readDatasetFile } from '@/lib/local-storage';
import { cleanupAutoMlFiles } from '@/lib/automl-bridge';
import { buildDatasetUnderstanding, AnalyticsTaskSuitability } from '@/lib/dataset-understanding';

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const dataset = await prisma.dataset.findUnique({
      where: { id },
      include: {
        project: {
          select: { id: true, title: true, targetJournal: true, fieldOfStudy: true },
        },
        _count: {
          select: { analyses: true, figures: true, mlModels: true },
        },
      },
    });

    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    let understanding: any = null;
    try {
      const raw = JSON.parse(dataset.understandingJson || '{}');
      if (raw && raw.version && raw.datasetId) understanding = raw;
    } catch {}

    if (!understanding) {
      let cols: any[] = [];
      let qual: any = {};
      try { cols = JSON.parse(dataset.columnsMetadata || '[]'); } catch {}
      try { qual = JSON.parse(dataset.dataQualityReport || '{}'); } catch {}
      const rowsSample = readDatasetFile(dataset.id, 1500, 100000);
      understanding = buildDatasetUnderstanding({
        datasetId: dataset.id,
        projectId: dataset.projectId,
        datasetName: dataset.name,
        originalFilename: dataset.originalFilename,
        fileType: dataset.fileType,
        rowCount: dataset.rowCount,
        columnCount: dataset.columnCount,
        fileSizeBytes: dataset.fileSizeBytes,
        columns: cols,
        qualityReport: qual,
        rowsSample,
        projectTitle: dataset.project?.title,
        fieldOfStudy: dataset.project?.fieldOfStudy,
      });
      await prisma.dataset.update({
        where: { id: dataset.id },
        data: { understandingJson: JSON.stringify(understanding) },
      }).catch(() => {});
    }

    return NextResponse.json({ ...dataset, understanding });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

export async function PUT(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const body = await req.json();
    const dataset = await prisma.dataset.findUnique({
      where: { id },
      include: { project: { select: { id: true, title: true, fieldOfStudy: true } } },
    });
    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    let cols: any[] = [];
    let qual: any = {};
    let existingUnd: any = null;
    try { cols = JSON.parse(dataset.columnsMetadata || '[]'); } catch {}
    try { qual = JSON.parse(dataset.dataQualityReport || '{}'); } catch {}
    try {
      const parsed = JSON.parse(dataset.understandingJson || '{}');
      if (parsed && parsed.datasetId) existingUnd = parsed;
    } catch {}

    const rowsSample = existingUnd?.numericCorrelations?.length > 0 ? [] : readDatasetFile(dataset.id, 1500, 100000);
    const updatedUnd = buildDatasetUnderstanding({
      datasetId: dataset.id,
      projectId: dataset.projectId,
      datasetName: dataset.name,
      originalFilename: dataset.originalFilename,
      fileType: dataset.fileType,
      rowCount: dataset.rowCount,
      columnCount: dataset.columnCount,
      fileSizeBytes: dataset.fileSizeBytes,
      columns: cols,
      qualityReport: qual,
      rowsSample,
      projectTitle: dataset.project?.title,
      fieldOfStudy: dataset.project?.fieldOfStudy,
      userConfirmedTarget: body.targetVariable !== undefined ? body.targetVariable : undefined,
      userConfirmedTask: body.primaryTask as AnalyticsTaskSuitability | undefined,
      userConfirmedTopic: body.researchTopic !== undefined ? body.researchTopic : undefined,
      existingUnderstanding: existingUnd,
    });

    const updated = await prisma.dataset.update({
      where: { id },
      data: { understandingJson: JSON.stringify(updatedUnd) },
    });

    return NextResponse.json({ ...updated, understanding: updatedUnd });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to confirm dataset profile' }, { status: 500 });
  }
}

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const [jobs, artifacts] = await Promise.all([
      prisma.autoMlJob.findMany({ where: { datasetId: id }, select: { id: true } }),
      prisma.autoMlModelArtifact.findMany({
        where: { datasetId: id },
        select: { artifactFilePath: true },
      }),
    ]);

    cleanupAutoMlFiles(
      jobs.map((j) => j.id),
      artifacts.map((a) => a.artifactFilePath || '').filter(Boolean)
    );
    deleteDatasetFile(id);

    await prisma.dataset.delete({
      where: { id },
    });

    return NextResponse.json({ success: true, deletedId: id });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

