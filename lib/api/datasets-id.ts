import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { deleteDatasetFile } from '@/lib/local-storage';
import { cleanupAutoMlFiles } from '@/lib/automl-bridge';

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

    return NextResponse.json(dataset);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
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

