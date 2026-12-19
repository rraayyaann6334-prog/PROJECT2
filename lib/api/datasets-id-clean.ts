import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import prisma from '@/lib/db';
import { readDatasetFile, saveDatasetFile } from '@/lib/local-storage';
import { applyCleaningStep, inspectDataset, CleaningStep } from '@/lib/data-processor';
import { buildDatasetUnderstanding } from '@/lib/dataset-understanding';

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const body = await req.json();
    const steps: CleaningStep[] = body.steps || [];
    const saveAsNewVersion = body.saveAsNewVersion ?? true;
    const newName = body.newName || 'Cleaned Dataset';

    const originalDataset = await prisma.dataset.findUnique({
      where: { id },
    });

    if (!originalDataset) {
      return NextResponse.json({ error: 'Original dataset not found' }, { status: 404 });
    }

    let rows = readDatasetFile(id, 50000, 2500000);
    if (!rows || rows.length === 0) {
      return NextResponse.json({ error: 'Dataset file not found or contains zero rows' }, { status: 400 });
    }

    // Apply cleaning steps sequentially
    for (const step of steps) {
      rows = applyCleaningStep(rows, step);
    }

    const { columns, qualityReport } = inspectDataset(rows);

    let targetDataset;

    if (saveAsNewVersion) {
      // Create new dataset record linked to parent
      targetDataset = await prisma.dataset.create({
        data: {
          projectId: originalDataset.projectId,
          name: newName,
          originalFilename: originalDataset.originalFilename,
          fileType: originalDataset.fileType,
          filePath: '',
          rowCount: rows.length,
          columnCount: columns.length,
          fileSizeBytes: 0,
          columnsMetadata: JSON.stringify(columns),
          dataQualityReport: JSON.stringify(qualityReport),
          isCleaned: true,
          parentDatasetId: originalDataset.id,
          cleaningSteps: JSON.stringify(steps),
        },
      });

      const filePath = saveDatasetFile(targetDataset.id, rows);
      let sizeBytes = 0;
      try {
        sizeBytes = fs.statSync(filePath).size;
      } catch {}

      targetDataset = await prisma.dataset.update({
        where: { id: targetDataset.id },
        data: {
          filePath,
          fileSizeBytes: sizeBytes,
          understandingJson: JSON.stringify(
            buildDatasetUnderstanding({
              datasetId: targetDataset.id,
              projectId: originalDataset.projectId,
              datasetName: targetDataset.name,
              originalFilename: targetDataset.originalFilename,
              fileType: targetDataset.fileType,
              rowCount: rows.length,
              columnCount: columns.length,
              fileSizeBytes: sizeBytes,
              columns,
              qualityReport,
              rowsSample: rows.slice(0, 2000),
            })
          ),
        },
      });
    } else {
      // Overwrite current
      const filePath = saveDatasetFile(originalDataset.id, rows);
      let sizeBytes = 0;
      try {
        sizeBytes = fs.statSync(filePath).size;
      } catch {}

      targetDataset = await prisma.dataset.update({
        where: { id: originalDataset.id },
        data: {
          rowCount: rows.length,
          columnCount: columns.length,
          fileSizeBytes: sizeBytes,
          columnsMetadata: JSON.stringify(columns),
          dataQualityReport: JSON.stringify(qualityReport),
          isCleaned: true,
          cleaningSteps: JSON.stringify(steps),
          filePath,
          understandingJson: JSON.stringify(
            buildDatasetUnderstanding({
              datasetId: originalDataset.id,
              projectId: originalDataset.projectId,
              datasetName: originalDataset.name,
              originalFilename: originalDataset.originalFilename,
              fileType: originalDataset.fileType,
              rowCount: rows.length,
              columnCount: columns.length,
              fileSizeBytes: sizeBytes,
              columns,
              qualityReport,
              rowsSample: rows.slice(0, 2000),
            })
          ),
        },
      });
    }

    // Audit log
    await prisma.auditLog.create({
      data: {
        projectId: originalDataset.projectId,
        action: 'DATASET_CLEANED',
        entityType: 'Dataset',
        entityId: targetDataset.id,
        details: JSON.stringify({
          originalId: originalDataset.id,
          stepsCount: steps.length,
          newRowCount: rows.length,
          newQualityScore: qualityReport.qualityScore,
        }),
      },
    });

    return NextResponse.json({
      success: true,
      dataset: targetDataset,
      qualityReport,
      rowCount: rows.length,
      columnCount: columns.length,
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

