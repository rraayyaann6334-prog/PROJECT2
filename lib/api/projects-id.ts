import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { deleteDatasetFile } from '@/lib/local-storage';
import { cleanupAutoMlFiles } from '@/lib/automl-bridge';
import { normalizeAuthorList, validateAuthors } from '@/lib/author-utils';

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const project = await prisma.project.findUnique({
      where: { id },
      include: {
        authors: {
          orderBy: { sortOrder: 'asc' },
        },
        datasets: {
          orderBy: { createdAt: 'desc' },
        },
        analyses: {
          orderBy: { createdAt: 'desc' },
        },
        figures: {
          orderBy: { createdAt: 'desc' },
        },
        mlModels: {
          orderBy: { createdAt: 'desc' },
        },
        autoMlArtifacts: {
          orderBy: [{ isRecommended: 'desc' }, { validationScore: 'desc' }],
        },
        autoMlJobs: {
          orderBy: { createdAt: 'desc' },
          take: 20,
        },
        reports: {
          orderBy: { createdAt: 'desc' },
        },
        auditLogs: {
          take: 20,
          orderBy: { timestamp: 'desc' },
        },
      },
    });

    if (!project) {
      return NextResponse.json({ error: 'Project not found' }, { status: 404 });
    }

    return NextResponse.json(project);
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

    const hasAuthorsUpdate = Array.isArray(body.authors);
    const normalizedAuthors = hasAuthorsUpdate ? normalizeAuthorList(body.authors) : [];

    if (hasAuthorsUpdate && normalizedAuthors.length > 0) {
      const authValidation = validateAuthors(normalizedAuthors);
      if (!authValidation.valid) {
        const firstFieldErr = Object.values(authValidation.fieldErrors)
          .flatMap((fe) => Object.values(fe))
          .find(Boolean);
        const msg = firstFieldErr || authValidation.globalErrors[0] || 'Invalid author details';
        return NextResponse.json({ error: msg, validation: authValidation }, { status: 400 });
      }
    }

    const updated = await prisma.$transaction(async (tx) => {
      if (hasAuthorsUpdate) {
        await tx.projectAuthor.deleteMany({
          where: { projectId: id },
        });
      }

      const proj = await tx.project.update({
        where: { id },
        data: {
          ...(body.title !== undefined ? { title: body.title } : {}),
          ...(body.description !== undefined ? { description: body.description } : {}),
          ...(body.fieldOfStudy !== undefined ? { fieldOfStudy: body.fieldOfStudy } : {}),
          ...(body.targetJournal !== undefined ? { targetJournal: body.targetJournal } : {}),
          ...(body.tags !== undefined ? { tags: JSON.stringify(body.tags) } : {}),
          ...(typeof body.showAuthorEmail === 'boolean'
            ? { showAuthorEmail: body.showAuthorEmail }
            : {}),
          ...(hasAuthorsUpdate
            ? {
                authors: {
                  create: normalizedAuthors.map((a, idx) => ({
                    fullName: a.fullName,
                    department: a.department,
                    institution: a.institution || '',
                    academicDegree: a.academicDegree || '',
                    designation: a.designation || '',
                    email: a.email || '',
                    affiliation: a.affiliation || '',
                    country: a.country || '',
                    isCorresponding: Boolean(a.isCorresponding),
                    sortOrder: idx,
                  })),
                },
              }
            : {}),
        },
        include: {
          authors: {
            orderBy: { sortOrder: 'asc' },
          },
        },
      });

      if (hasAuthorsUpdate) {
        await tx.auditLog.create({
          data: {
            projectId: id,
            action: 'AUTHORS_UPDATED',
            entityType: 'Project',
            entityId: id,
            details: JSON.stringify({
              authorCount: normalizedAuthors.length,
              authorNames: normalizedAuthors.map((a) => a.fullName),
            }),
          },
        });
      }

      return proj;
    });

    return NextResponse.json(updated);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 400 });
  }
}

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const [datasets, jobs, artifacts] = await Promise.all([
      prisma.dataset.findMany({
        where: { projectId: id },
        select: { id: true },
      }),
      prisma.autoMlJob.findMany({
        where: { projectId: id },
        select: { id: true },
      }),
      prisma.autoMlModelArtifact.findMany({
        where: { projectId: id },
        select: { artifactFilePath: true },
      }),
    ]);

    cleanupAutoMlFiles(
      jobs.map((j) => j.id),
      artifacts.map((a) => a.artifactFilePath || '').filter(Boolean)
    );

    // Clean up filesystem dataset files
    for (const d of datasets) {
      deleteDatasetFile(d.id);
    }

    await prisma.project.delete({
      where: { id },
    });

    return NextResponse.json({ success: true, deletedId: id });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

