import fs from 'fs';
import path from 'path';
import { PrismaClient } from '@prisma/client';

const globalForPrisma = globalThis as unknown as {
  prisma: PrismaClient | undefined;
};

const SCHEMA_DDL_STATEMENTS: string[] = [
  `CREATE TABLE IF NOT EXISTS "Project" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "title" TEXT NOT NULL,
    "description" TEXT,
    "fieldOfStudy" TEXT NOT NULL DEFAULT 'General Science',
    "targetJournal" TEXT NOT NULL DEFAULT 'Nature',
    "tags" TEXT NOT NULL DEFAULT '[]',
    "showAuthorEmail" BOOLEAN NOT NULL DEFAULT true,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
  )`,
  `CREATE TABLE IF NOT EXISTS "ProjectAuthor" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "fullName" TEXT NOT NULL,
    "department" TEXT NOT NULL,
    "institution" TEXT NOT NULL DEFAULT '',
    "academicDegree" TEXT NOT NULL DEFAULT '',
    "designation" TEXT NOT NULL DEFAULT '',
    "email" TEXT NOT NULL DEFAULT '',
    "affiliation" TEXT NOT NULL DEFAULT '',
    "country" TEXT NOT NULL DEFAULT '',
    "isCorresponding" BOOLEAN NOT NULL DEFAULT false,
    "sortOrder" INTEGER NOT NULL DEFAULT 0,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "ProjectAuthor_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "ProjectAuthor_projectId_sortOrder_idx" ON "ProjectAuthor"("projectId", "sortOrder")`,
  `CREATE TABLE IF NOT EXISTS "Dataset" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "originalFilename" TEXT NOT NULL,
    "fileType" TEXT NOT NULL DEFAULT 'csv',
    "filePath" TEXT NOT NULL,
    "rowCount" INTEGER NOT NULL DEFAULT 0,
    "columnCount" INTEGER NOT NULL DEFAULT 0,
    "fileSizeBytes" INTEGER NOT NULL DEFAULT 0,
    "columnsMetadata" TEXT NOT NULL DEFAULT '[]',
    "dataQualityReport" TEXT NOT NULL DEFAULT '{}',
    "understandingJson" TEXT NOT NULL DEFAULT '{}',
    "isCleaned" BOOLEAN NOT NULL DEFAULT false,
    "parentDatasetId" TEXT,
    "cleaningSteps" TEXT NOT NULL DEFAULT '[]',
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "Dataset_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "StatisticalAnalysis" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT,
    "title" TEXT NOT NULL,
    "analysisType" TEXT NOT NULL,
    "selectedColumns" TEXT NOT NULL DEFAULT '[]',
    "groupColumn" TEXT,
    "parameters" TEXT NOT NULL DEFAULT '{}',
    "results" TEXT NOT NULL DEFAULT '{}',
    "interpretation" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "StatisticalAnalysis_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "StatisticalAnalysis_datasetId_fkey" FOREIGN KEY ("datasetId") REFERENCES "Dataset" ("id") ON DELETE SET NULL ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "ScientificFigure" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT,
    "mlModelId" TEXT,
    "title" TEXT NOT NULL,
    "caption" TEXT,
    "chartType" TEXT NOT NULL,
    "journalPreset" TEXT NOT NULL DEFAULT 'nature',
    "colorPalette" TEXT NOT NULL DEFAULT 'grayscale',
    "columnMappings" TEXT NOT NULL DEFAULT '{}',
    "figureConfig" TEXT NOT NULL DEFAULT '{}',
    "statisticsJson" TEXT NOT NULL DEFAULT '{}',
    "validationJson" TEXT NOT NULL DEFAULT '{}',
    "rendererVersion" TEXT NOT NULL DEFAULT '2.0.0',
    "svgContent" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "ScientificFigure_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "ScientificFigure_datasetId_fkey" FOREIGN KEY ("datasetId") REFERENCES "Dataset" ("id") ON DELETE SET NULL ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "MlModel" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "taskType" TEXT NOT NULL,
    "algorithm" TEXT NOT NULL,
    "features" TEXT NOT NULL DEFAULT '[]',
    "targetColumn" TEXT,
    "hyperparameters" TEXT NOT NULL DEFAULT '{}',
    "metrics" TEXT NOT NULL DEFAULT '{}',
    "featureImportance" TEXT NOT NULL DEFAULT '[]',
    "modelArtifact" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "MlModel_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "MlModel_datasetId_fkey" FOREIGN KEY ("datasetId") REFERENCES "Dataset" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "ResearchReport" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "title" TEXT NOT NULL,
    "authors" TEXT NOT NULL DEFAULT '',
    "affiliation" TEXT NOT NULL DEFAULT '',
    "authorsJson" TEXT NOT NULL DEFAULT '[]',
    "abstract" TEXT,
    "sections" TEXT NOT NULL DEFAULT '[]',
    "targetJournal" TEXT NOT NULL DEFAULT 'Nature',
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "ResearchReport_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "SystemSettings" (
    "id" TEXT NOT NULL PRIMARY KEY DEFAULT 'system_settings',
    "ollamaEndpoint" TEXT NOT NULL DEFAULT 'http://localhost:11434',
    "ollamaModel" TEXT NOT NULL DEFAULT 'llama3',
    "journalPreset" TEXT NOT NULL DEFAULT 'nature',
    "defaultDpi" INTEGER NOT NULL DEFAULT 300,
    "localPinProtected" BOOLEAN NOT NULL DEFAULT false,
    "pinHash" TEXT,
    "autoSaveIntervalSec" INTEGER NOT NULL DEFAULT 30,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
  )`,
  `CREATE TABLE IF NOT EXISTS "AuditLog" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT,
    "action" TEXT NOT NULL,
    "entityType" TEXT NOT NULL,
    "entityId" TEXT,
    "details" TEXT NOT NULL DEFAULT '{}',
    "timestamp" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AuditLog_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE TABLE IF NOT EXISTS "Document" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT,
    "conversationId" TEXT,
    "filename" TEXT NOT NULL,
    "fileType" TEXT NOT NULL,
    "fileSizeBytes" INTEGER NOT NULL DEFAULT 0,
    "pageCount" INTEGER NOT NULL DEFAULT 1,
    "summary" TEXT,
    "metadataJson" TEXT NOT NULL DEFAULT '{}',
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "Document_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "Document_projectId_idx" ON "Document"("projectId")`,
  `CREATE INDEX IF NOT EXISTS "Document_conversationId_idx" ON "Document"("conversationId")`,
  `CREATE TABLE IF NOT EXISTS "DocumentChunk" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "documentId" TEXT NOT NULL,
    "projectId" TEXT,
    "chunkIndex" INTEGER NOT NULL DEFAULT 0,
    "pageNumber" INTEGER,
    "sheetName" TEXT,
    "sectionTitle" TEXT,
    "rowRange" TEXT,
    "tableIndex" INTEGER,
    "content" TEXT NOT NULL,
    "keywords" TEXT NOT NULL DEFAULT '',
    "vectorJson" TEXT,
    CONSTRAINT "DocumentChunk_documentId_fkey" FOREIGN KEY ("documentId") REFERENCES "Document" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "DocumentChunk_projectId_idx" ON "DocumentChunk"("projectId")`,
  `CREATE INDEX IF NOT EXISTS "DocumentChunk_documentId_idx" ON "DocumentChunk"("documentId")`,
  `CREATE TABLE IF NOT EXISTS "AiConversation" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "title" TEXT NOT NULL DEFAULT 'New Research Chat',
    "mode" TEXT NOT NULL DEFAULT 'researchmate',
    "projectId" TEXT,
    "datasetId" TEXT,
    "model" TEXT NOT NULL DEFAULT 'openai/gpt-oss-120b',
    "lastResponseId" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AiConversation_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE SET NULL ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "AiConversation_projectId_idx" ON "AiConversation"("projectId")`,
  `CREATE INDEX IF NOT EXISTS "AiConversation_updatedAt_idx" ON "AiConversation"("updatedAt")`,
  `CREATE TABLE IF NOT EXISTS "AiMessage" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "conversationId" TEXT NOT NULL,
    "role" TEXT NOT NULL,
    "content" TEXT NOT NULL,
    "model" TEXT,
    "provider" TEXT,
    "mode" TEXT,
    "routeUsed" TEXT,
    "sourcesJson" TEXT NOT NULL DEFAULT '[]',
    "toolCallsJson" TEXT NOT NULL DEFAULT '[]',
    "documentRefsJson" TEXT NOT NULL DEFAULT '[]',
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AiMessage_conversationId_fkey" FOREIGN KEY ("conversationId") REFERENCES "AiConversation" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "AiMessage_conversationId_idx" ON "AiMessage"("conversationId")`,
  `CREATE TABLE IF NOT EXISTS "AutoMlJob" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'queued',
    "progressPct" INTEGER NOT NULL DEFAULT 0,
    "currentStage" TEXT NOT NULL DEFAULT 'Queued',
    "researchObjective" TEXT NOT NULL DEFAULT '',
    "taskType" TEXT NOT NULL DEFAULT '',
    "targetColumn" TEXT,
    "primaryMetric" TEXT NOT NULL DEFAULT '',
    "datasetProfileJson" TEXT NOT NULL DEFAULT '{}',
    "taskDetectionJson" TEXT NOT NULL DEFAULT '{}',
    "recommendationJson" TEXT NOT NULL DEFAULT '{}',
    "preprocessingPlanJson" TEXT NOT NULL DEFAULT '{}',
    "resultsJson" TEXT NOT NULL DEFAULT '{}',
    "configJson" TEXT NOT NULL DEFAULT '{}',
    "recommendedModelId" TEXT,
    "errorMessage" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "completedAt" DATETIME,
    CONSTRAINT "AutoMlJob_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "AutoMlJob_datasetId_fkey" FOREIGN KEY ("datasetId") REFERENCES "Dataset" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "AutoMlJob_projectId_idx" ON "AutoMlJob"("projectId")`,
  `CREATE INDEX IF NOT EXISTS "AutoMlJob_datasetId_idx" ON "AutoMlJob"("datasetId")`,
  `CREATE TABLE IF NOT EXISTS "AutoMlModelArtifact" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "jobId" TEXT,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "taskType" TEXT NOT NULL,
    "algorithm" TEXT NOT NULL,
    "algorithmLabel" TEXT NOT NULL,
    "version" INTEGER NOT NULL DEFAULT 1,
    "primaryMetric" TEXT NOT NULL,
    "validationScore" REAL,
    "testScore" REAL,
    "cvMean" REAL,
    "cvStd" REAL,
    "cvScoresJson" TEXT NOT NULL DEFAULT '[]',
    "metricsJson" TEXT NOT NULL DEFAULT '{}',
    "hyperparametersJson" TEXT NOT NULL DEFAULT '{}',
    "featureImportanceJson" TEXT NOT NULL DEFAULT '[]',
    "explainabilityJson" TEXT NOT NULL DEFAULT '{}',
    "chartsDataJson" TEXT NOT NULL DEFAULT '{}',
    "preprocessingJson" TEXT NOT NULL DEFAULT '{}',
    "limitationsJson" TEXT NOT NULL DEFAULT '[]',
    "trainingDurationMs" INTEGER NOT NULL DEFAULT 0,
    "artifactFilePath" TEXT,
    "isRecommended" BOOLEAN NOT NULL DEFAULT false,
    "savedToWorkspace" BOOLEAN NOT NULL DEFAULT false,
    "mlModelId" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AutoMlModelArtifact_jobId_fkey" FOREIGN KEY ("jobId") REFERENCES "AutoMlJob" ("id") ON DELETE SET NULL ON UPDATE CASCADE,
    CONSTRAINT "AutoMlModelArtifact_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "AutoMlModelArtifact_datasetId_fkey" FOREIGN KEY ("datasetId") REFERENCES "Dataset" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "AutoMlModelArtifact_projectId_idx" ON "AutoMlModelArtifact"("projectId")`,
  `CREATE INDEX IF NOT EXISTS "AutoMlModelArtifact_jobId_idx" ON "AutoMlModelArtifact"("jobId")`,
  `CREATE TABLE IF NOT EXISTS "ReportGenerationJob" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "projectId" TEXT NOT NULL,
    "datasetId" TEXT,
    "status" TEXT NOT NULL DEFAULT 'QUEUED',
    "progressPct" INTEGER NOT NULL DEFAULT 0,
    "currentStage" TEXT NOT NULL DEFAULT 'Queued',
    "targetChapter" TEXT NOT NULL DEFAULT 'all',
    "writingMode" TEXT NOT NULL DEFAULT 'detailed_research',
    "chaptersJson" TEXT NOT NULL DEFAULT '{}',
    "evidenceJson" TEXT NOT NULL DEFAULT '{}',
    "errorMessage" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "completedAt" DATETIME,
    CONSTRAINT "ReportGenerationJob_projectId_fkey" FOREIGN KEY ("projectId") REFERENCES "Project" ("id") ON DELETE CASCADE ON UPDATE CASCADE
  )`,
  `CREATE INDEX IF NOT EXISTS "ReportGenerationJob_projectId_datasetId_idx" ON "ReportGenerationJob"("projectId", "datasetId")`,
  `CREATE INDEX IF NOT EXISTS "ReportGenerationJob_status_idx" ON "ReportGenerationJob"("status")`,
];

/**
 * Ensures Vercel's ephemeral /tmp SQLite database exists when running in a
 * read-only serverless filesystem (or when pointing DATABASE_URL at file:/tmp/...).
 */
function resolveServerlessSqliteUrl(): string | undefined {
  const isVercel = process.env.VERCEL === '1';
  const envUrl = (process.env.DATABASE_URL || '').trim();

  // Remote DB (e.g. Postgres / Turso / LibSQL): leave intact
  if (envUrl && !envUrl.startsWith('file:')) {
    return isVercel ? envUrl : undefined;
  }

  // Relative local SQLite path outside Vercel (e.g. file:../data/researchmate.db)
  if (!isVercel && (!envUrl || (!envUrl.startsWith('file:/tmp/') && !envUrl.startsWith('file://tmp/')))) {
    return undefined;
  }

  const tmpDbPath =
    envUrl.startsWith('file:/') && !envUrl.startsWith('file:..') && !envUrl.startsWith('file:./')
      ? envUrl.slice(5)
      : '/tmp/researchmate.db';

  try {
    const needsSeed =
      !fs.existsSync(/*turbopackIgnore: true*/ tmpDbPath) ||
      fs.statSync(/*turbopackIgnore: true*/ tmpDbPath).size < 4096;

    if (needsSeed) {
      const parentDir = path.dirname(tmpDbPath);
      if (!fs.existsSync(/*turbopackIgnore: true*/ parentDir)) {
        fs.mkdirSync(/*turbopackIgnore: true*/ parentDir, { recursive: true });
      }
      const templatePath = path.join(/*turbopackIgnore: true*/ process.cwd(), 'prisma', 'template.db');
      if (fs.existsSync(/*turbopackIgnore: true*/ templatePath)) {
        fs.copyFileSync(/*turbopackIgnore: true*/ templatePath, tmpDbPath);
      }
    }
  } catch (err) {
    console.warn('Unable to initialize SQLite file at', tmpDbPath, err);
  }

  return `file:${tmpDbPath}`;
}

const serverlessDbUrl = resolveServerlessSqliteUrl();

export const prisma =
  globalForPrisma.prisma ??
  new PrismaClient({
    ...(serverlessDbUrl ? { datasources: { db: { url: serverlessDbUrl } } } : {}),
    log: process.env.NODE_ENV === 'development' ? ['warn', 'error'] : ['error'],
  });

if (process.env.NODE_ENV !== 'production') globalForPrisma.prisma = prisma;

let schemaReadyPromise: Promise<void> | null = null;

/**
 * Verifies core tables (especially AiConversation, AiMessage, Document, ProjectAuthor)
 * exist in SQLite and creates any missing tables idempotently so fresh or empty
 * serverless /tmp databases never fail with "table does not exist".
 */
export async function ensureDatabaseSchemaReady(): Promise<void> {
  if (!schemaReadyPromise) {
    schemaReadyPromise = (async () => {
      try {
        const rows = (await prisma.$queryRawUnsafe(
          `SELECT name FROM sqlite_master WHERE type='table' AND name IN ('Project','ProjectAuthor','AiConversation','AiMessage','Document','DocumentChunk','ScientificFigure','AutoMlJob','AutoMlModelArtifact','ReportGenerationJob')`
        )) as { name: string }[];

        if (Array.isArray(rows) && rows.length >= 10) {
          const [reportJobCols, dsCols] = await Promise.all([
            prisma.$queryRawUnsafe(`PRAGMA table_info("ReportGenerationJob")`) as Promise<{ name: string }[]>,
            prisma.$queryRawUnsafe(`PRAGMA table_info("Dataset")`) as Promise<{ name: string }[]>,
          ]);
          const hasWritingMode = Array.isArray(reportJobCols) && reportJobCols.some((c) => c.name === 'writingMode');
          const hasUnderstanding = Array.isArray(dsCols) && dsCols.some((c) => c.name === 'understandingJson');
          if (hasWritingMode && hasUnderstanding) {
            return;
          }
        }
      } catch {
        // Proceed to run DDL initialization
      }

      for (const ddl of SCHEMA_DDL_STATEMENTS) {
        try {
          await prisma.$executeRawUnsafe(ddl);
        } catch (err) {
          console.warn('Schema bootstrap statement warning:', err);
        }
      }

      // Safely add academicDegree / showAuthorEmail columns if upgrading an older SQLite table
      try {
        const authorCols = (await prisma.$queryRawUnsafe(
          `PRAGMA table_info("ProjectAuthor")`
        )) as { name: string }[];
        if (Array.isArray(authorCols) && !authorCols.some((c) => c.name === 'academicDegree')) {
          await prisma.$executeRawUnsafe(
            `ALTER TABLE "ProjectAuthor" ADD COLUMN "academicDegree" TEXT NOT NULL DEFAULT ''`
          );
        }
        const projectCols = (await prisma.$queryRawUnsafe(
          `PRAGMA table_info("Project")`
        )) as { name: string }[];
        if (Array.isArray(projectCols) && !projectCols.some((c) => c.name === 'showAuthorEmail')) {
          await prisma.$executeRawUnsafe(
            `ALTER TABLE "Project" ADD COLUMN "showAuthorEmail" BOOLEAN NOT NULL DEFAULT true`
          );
        }
        const reportJobCols = (await prisma.$queryRawUnsafe(
          `PRAGMA table_info("ReportGenerationJob")`
        )) as { name: string }[];
        if (Array.isArray(reportJobCols) && !reportJobCols.some((c) => c.name === 'writingMode')) {
          await prisma.$executeRawUnsafe(
            `ALTER TABLE "ReportGenerationJob" ADD COLUMN "writingMode" TEXT NOT NULL DEFAULT 'detailed_research'`
          );
        }
        const datasetCols = (await prisma.$queryRawUnsafe(
          `PRAGMA table_info("Dataset")`
        )) as { name: string }[];
        if (Array.isArray(datasetCols) && !datasetCols.some((c) => c.name === 'understandingJson')) {
          await prisma.$executeRawUnsafe(
            `ALTER TABLE "Dataset" ADD COLUMN "understandingJson" TEXT NOT NULL DEFAULT '{}'`
          );
        }
      } catch {
        // Ignore if table check unavailable
      }
    })();
  }

  try {
    await schemaReadyPromise;
  } catch (err) {
    schemaReadyPromise = null;
    throw err;
  }
}

/**
 * Ensures the referenced project exists before inserting child records.
 * On Vercel ephemeral /tmp SQLite, auto-recovers the project row if missing
 * (e.g. after a serverless cold start) to prevent foreign key failures.
 */
export async function ensureProjectExists(
  projectId: string,
  fallbackTitle?: string
): Promise<{ exists: boolean; recovered?: boolean }> {
  if (!projectId) return { exists: false };

  const existing = await prisma.project.findUnique({
    where: { id: projectId },
    select: { id: true },
  });
  if (existing) {
    return { exists: true };
  }

  if (process.env.VERCEL === '1') {
    await prisma.project.upsert({
      where: { id: projectId },
      update: {},
      create: {
        id: projectId,
        title: fallbackTitle || 'Research Project',
        description: '',
        fieldOfStudy: 'General Science',
        targetJournal: 'Nature',
        tags: '[]',
      },
    });
    return { exists: true, recovered: true };
  }

  return { exists: false };
}

export default prisma;

