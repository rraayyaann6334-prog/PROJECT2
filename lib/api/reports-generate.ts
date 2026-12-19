import { after, NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import {
  AiWritingMode,
  GeneratedReportBundle,
  ReportChapterKey,
  runReportGenerationJobInBackground,
} from '@/lib/ai-report-generator';

const VALID_WRITING_MODES = new Set<AiWritingMode>([
  'concise_academic',
  'standard_academic',
  'detailed_research',
]);

const VALID_CHAPTERS = new Set<ReportChapterKey>([
  'all',
  'keywords',
  'abstract',
  'introduction',
  'problemStatement',
  'literatureReview',
  'materialsMethods',
  'edaNarrative',
  'mlNarrative',
  'discussion',
  'conclusion',
]);

function safeParseJson<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function formatJobPayload(job: any) {
  if (!job) return null;
  return {
    id: job.id,
    projectId: job.projectId,
    datasetId: job.datasetId,
    status: job.status,
    progressPct: job.progressPct,
    currentStage: job.currentStage,
    targetChapter: job.targetChapter,
    writingMode: job.writingMode || 'detailed_research',
    chapters: safeParseJson<Partial<GeneratedReportBundle>>(job.chaptersJson, {}),
    evidence: safeParseJson<Record<string, any>>(job.evidenceJson, {}),
    errorMessage: job.errorMessage,
    createdAt: job.createdAt,
    updatedAt: job.updatedAt,
    completedAt: job.completedAt,
  };
}

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const jobId = searchParams.get('jobId');
    const projectId = searchParams.get('projectId');
    const datasetId = searchParams.get('datasetId');

    if (jobId) {
      const job = await prisma.reportGenerationJob.findUnique({ where: { id: jobId } });
      if (!job) {
        return NextResponse.json({ error: 'Report generation job not found' }, { status: 404 });
      }
      return NextResponse.json({ job: formatJobPayload(job) });
    }

    if (!projectId) {
      return NextResponse.json({ error: 'jobId or projectId is required' }, { status: 400 });
    }

    const jobs = await prisma.reportGenerationJob.findMany({
      where: {
        projectId,
        ...(datasetId ? { datasetId } : {}),
      },
      orderBy: { createdAt: 'desc' },
      take: 15,
    });

    const staleCutoff = Date.now() - 4 * 60 * 1000;
    const activeJob =
      jobs.find(
        (j) =>
          (j.status === 'QUEUED' || j.status === 'PROCESSING') &&
          new Date(j.updatedAt).getTime() >= staleCutoff
      ) || null;
    const latestCompleted = jobs.find((j) => j.status === 'COMPLETED' || j.status === 'PARTIAL') || null;
    const latestJob = jobs[0] || null;

    return NextResponse.json({
      activeJob: formatJobPayload(activeJob),
      latestCompleted: formatJobPayload(latestCompleted),
      latestJob: formatJobPayload(latestJob),
      recentJobs: jobs.map(formatJobPayload),
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to read report job status' }, { status: 500 });
  }
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      projectId,
      datasetId = null,
      chapter = 'all',
      writingMode: rawWritingMode = 'detailed_research',
      customInstructions,
      preserveChapters = [],
      onlyChapters,
      targetVariable = null,
      researchTopic = null,
      existingBundle,
      syncAwait = false,
    } = body || {};

    const writingMode: AiWritingMode = VALID_WRITING_MODES.has(rawWritingMode)
      ? rawWritingMode
      : 'detailed_research';

    if (!projectId) {
      return NextResponse.json({ error: 'projectId is required' }, { status: 400 });
    }

    const check = await ensureProjectExists(projectId);
    if (!check.exists) {
      return NextResponse.json({ error: 'Project not found' }, { status: 404 });
    }

    const targetChapter: ReportChapterKey = VALID_CHAPTERS.has(chapter) ? chapter : 'all';

    // Prevent duplicate concurrent active jobs for the exact same project/dataset/chapter
    const staleCutoff = new Date(Date.now() - 3 * 60 * 1000);
    const activeExisting = await prisma.reportGenerationJob.findFirst({
      where: {
        projectId,
        ...(datasetId ? { datasetId } : {}),
        targetChapter,
        status: { in: ['QUEUED', 'PROCESSING'] },
        updatedAt: { gte: staleCutoff },
      },
      orderBy: { createdAt: 'desc' },
    });

    if (activeExisting) {
      return NextResponse.json({
        job: formatJobPayload(activeExisting),
        deduplicated: true,
      });
    }

    const job = await prisma.reportGenerationJob.create({
      data: {
        projectId,
        datasetId,
        status: 'QUEUED',
        progressPct: 2,
        currentStage:
          targetChapter === 'all'
            ? 'Queued for full AI scientific chapter generation'
            : `Queued for regenerating "${targetChapter}"`,
        targetChapter,
        writingMode,
        chaptersJson: existingBundle ? JSON.stringify(existingBundle) : '{}',
      },
    });

    const jobTask = () =>
      runReportGenerationJobInBackground({
        jobId: job.id,
        projectId,
        datasetId,
        targetChapter,
        writingMode,
        customInstructions,
        preserveChapters: Array.isArray(preserveChapters) ? preserveChapters : [],
        onlyChapters: Array.isArray(onlyChapters)
          ? onlyChapters.filter((c: any) => VALID_CHAPTERS.has(c) && c !== 'all')
          : undefined,
        targetVariable,
        researchTopic,
        existingBundle,
      });

    if (syncAwait) {
      await jobTask();
      const finished = await prisma.reportGenerationJob.findUnique({ where: { id: job.id } });
      return NextResponse.json({ job: formatJobPayload(finished) }, { status: 200 });
    }

    try {
      after(async () => {
        await jobTask();
      });
    } catch {
      void jobTask();
    }

    return NextResponse.json({ job: formatJobPayload(job) }, { status: 202 });
  } catch (error: any) {
    return NextResponse.json(
      { error: error.message || 'Failed to launch report generation job' },
      { status: 500 }
    );
  }
}
