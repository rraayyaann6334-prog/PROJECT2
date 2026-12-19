import { NextRequest, NextResponse } from 'next/server';
import { ensureDatabaseSchemaReady } from '@/lib/db';
import * as automl from '@/lib/api/automl';
import * as aiChat from '@/lib/api/ai-chat';
import * as aiConversations from '@/lib/api/ai-conversations';
import * as aiDocuments from '@/lib/api/ai-documents';
import * as aiStatus from '@/lib/api/ai-status';
import * as datasets from '@/lib/api/datasets';
import * as datasetsId from '@/lib/api/datasets-id';
import * as datasetsIdClean from '@/lib/api/datasets-id-clean';
import * as datasetsIdData from '@/lib/api/datasets-id-data';
import * as datasetsIdExport from '@/lib/api/datasets-id-export';
import * as figures from '@/lib/api/figures';
import * as figuresAuto from '@/lib/api/figures-auto';
import * as figuresId from '@/lib/api/figures-id';
import * as mlId from '@/lib/api/ml-id';
import * as mlPredict from '@/lib/api/ml-predict';
import * as mlTrain from '@/lib/api/ml-train';
import * as projects from '@/lib/api/projects';
import * as projectsId from '@/lib/api/projects-id';
import * as projectsIdExportBundle from '@/lib/api/projects-id-export-bundle';
import * as projectsIdReportDocx from '@/lib/api/projects-id-report-docx';
import * as projectsIdSampleData from '@/lib/api/projects-id-sample-data';
import * as reports from '@/lib/api/reports';
import * as reportsGenerate from '@/lib/api/reports-generate';
import * as reportsId from '@/lib/api/reports-id';
import * as settings from '@/lib/api/settings';
import * as statsId from '@/lib/api/stats-id';
import * as statsRun from '@/lib/api/stats-run';
import * as storageBackup from '@/lib/api/storage-backup';
import * as storageMissingFiles from '@/lib/api/storage-missing-files';
import * as storageRestore from '@/lib/api/storage-restore';
import * as storageStats from '@/lib/api/storage-stats';
import * as storageVacuum from '@/lib/api/storage-vacuum';
import * as workspaceHydrate from '@/lib/api/workspace-hydrate';

export const dynamic = 'force-dynamic';
export const maxDuration = 60;

type HttpMethod = 'GET' | 'POST' | 'PUT' | 'DELETE';

function withRuntimeHeader(res: NextResponse | Response): NextResponse | Response {
  try {
    res.headers.set(
      'x-researchmate-runtime',
      process.env.VERCEL === '1' ? 'vercel-serverless' : 'local'
    );
  } catch {}
  return res;
}

async function dispatch(
  method: HttpMethod,
  req: NextRequest,
  slug: string[] = []
) {
  await ensureDatabaseSchemaReady();
  const [s0, s1, s2, s3] = slug;
  const ctx = s1 ? { params: Promise.resolve({ id: s1 }) } : undefined;

  let response: NextResponse | Response | null = null;

  // AI routes
  if (s0 === 'ai' && s1 === 'chat' && slug.length === 2 && method === 'POST') {
    response = await aiChat.POST(req);
  } else if (s0 === 'ai' && s1 === 'status' && slug.length === 2 && method === 'GET') {
    response = await aiStatus.GET(req);
  } else if (s0 === 'ai' && s1 === 'conversations' && slug.length === 2) {
    if (method === 'GET') response = await aiConversations.GET(req);
    else if (method === 'POST') response = await aiConversations.POST(req);
  } else if (s0 === 'ai' && s1 === 'conversations' && s2 && slug.length === 3) {
    const convCtx = { params: Promise.resolve({ id: s2 }) };
    if (method === 'GET') response = await aiConversations.getConversationById(req, convCtx);
    else if (method === 'PUT') response = await aiConversations.updateConversationById(req, convCtx);
    else if (method === 'DELETE') response = await aiConversations.deleteConversationById(req, convCtx);
  } else if (s0 === 'ai' && s1 === 'documents' && slug.length === 2) {
    if (method === 'GET') response = await aiDocuments.GET(req);
    else if (method === 'POST') response = await aiDocuments.POST(req);
  } else if (s0 === 'ai' && s1 === 'documents' && s2 && slug.length === 3 && method === 'DELETE') {
    response = await aiDocuments.deleteDocumentById(req, { params: Promise.resolve({ id: s2 }) });

  // Datasets routes
  } else if (s0 === 'datasets' && slug.length === 1) {
    if (method === 'GET') response = await datasets.GET(req);
    else if (method === 'POST') response = await datasets.POST(req);
  } else if (s0 === 'datasets' && s1 && slug.length === 2) {
    if (method === 'GET') response = await datasetsId.GET(req, ctx!);
    else if (method === 'PUT') response = await datasetsId.PUT(req, ctx!);
    else if (method === 'DELETE') response = await datasetsId.DELETE(req, ctx!);
  } else if (s0 === 'datasets' && s1 && s2 === 'clean' && slug.length === 3 && method === 'POST') {
    response = await datasetsIdClean.POST(req, ctx!);
  } else if (s0 === 'datasets' && s1 && s2 === 'data' && slug.length === 3 && method === 'GET') {
    response = await datasetsIdData.GET(req, ctx!);
  } else if (s0 === 'datasets' && s1 && s2 === 'export' && slug.length === 3 && method === 'GET') {
    response = await datasetsIdExport.GET(req, ctx!);

  // Figures routes
  } else if (s0 === 'figures' && slug.length === 1) {
    if (method === 'GET') response = await figures.GET(req);
    else if (method === 'POST') response = await figures.POST(req);
  } else if (s0 === 'figures' && s1 === 'auto-generate' && slug.length === 2 && method === 'POST') {
    response = await figuresAuto.POST(req);
  } else if (s0 === 'figures' && s1 && slug.length === 2) {
    if (method === 'GET') response = await figuresId.GET(req, ctx!);
    else if (method === 'PUT') response = await figuresId.PUT(req, ctx!);
    else if (method === 'DELETE') response = await figuresId.DELETE(req, ctx!);

  // ML routes (static routes before [id])
  } else if (s0 === 'ml' && s1 === 'predict' && slug.length === 2 && method === 'POST') {
    response = await mlPredict.POST(req);
  } else if (s0 === 'ml' && s1 === 'train' && slug.length === 2 && method === 'POST') {
    response = await mlTrain.POST(req);
  } else if (s0 === 'ml' && s1 && slug.length === 2) {
    if (method === 'GET') response = await mlId.GET(req, ctx!);
    else if (method === 'DELETE') response = await mlId.DELETE(req, ctx!);

  // AutoML routes
  } else if (s0 === 'automl' && s1 === 'capabilities' && slug.length === 2 && method === 'GET') {
    response = await automl.getCapabilities();
  } else if (s0 === 'automl' && s1 === 'algorithms' && slug.length === 2 && method === 'GET') {
    response = await automl.getAlgorithmCatalog();
  } else if (s0 === 'automl' && s1 === 'analyze' && slug.length === 2 && method === 'POST') {
    response = await automl.analyzeDataset(req);
  } else if (s0 === 'automl' && s1 === 'jobs' && slug.length === 2) {
    if (method === 'GET') response = await automl.listJobsAndModels(req);
    else if (method === 'POST') response = await automl.startTrainingJob(req);
  } else if (s0 === 'automl' && s1 === 'jobs' && s2 && slug.length === 3 && method === 'GET') {
    response = await automl.getJobStatus(req, { params: Promise.resolve({ id: s2 }) });
  } else if (s0 === 'automl' && s1 === 'models' && s2 && s3 === 'predict' && slug.length === 4 && method === 'POST') {
    response = await automl.predictWithArtifact(req, { params: Promise.resolve({ id: s2 }) });
  } else if (s0 === 'automl' && s1 === 'models' && s2 && s3 === 'save-workspace' && slug.length === 4 && method === 'POST') {
    response = await automl.saveArtifactToWorkspace(req, { params: Promise.resolve({ id: s2 }) });
  } else if (s0 === 'automl' && s1 === 'models' && s2 && s3 === 'download' && slug.length === 4 && method === 'GET') {
    response = await automl.downloadArtifactOrReport(req, { params: Promise.resolve({ id: s2 }) });

  // Projects routes
  } else if (s0 === 'projects' && slug.length === 1) {
    if (method === 'GET') response = await projects.GET(req);
    else if (method === 'POST') response = await projects.POST(req);
  } else if (s0 === 'projects' && s1 && slug.length === 2) {
    if (method === 'GET') response = await projectsId.GET(req, ctx!);
    else if (method === 'PUT') response = await projectsId.PUT(req, ctx!);
    else if (method === 'DELETE') response = await projectsId.DELETE(req, ctx!);
  } else if (s0 === 'projects' && s1 && s2 === 'export-bundle' && slug.length === 3 && method === 'GET') {
    response = await projectsIdExportBundle.GET(req, ctx!);
  } else if (s0 === 'projects' && s1 && s2 === 'sample-data' && slug.length === 3 && method === 'POST') {
    response = await projectsIdSampleData.POST(req, ctx!);
  } else if (s0 === 'projects' && s1 && s2 === 'report' && s3 === 'docx' && slug.length === 4 && method === 'POST') {
    response = await projectsIdReportDocx.POST(req, ctx!);

  // Reports routes (static 'generate' before [id])
  } else if (s0 === 'reports' && slug.length === 1) {
    if (method === 'GET') response = await reports.GET(req);
    else if (method === 'POST') response = await reports.POST(req);
  } else if (s0 === 'reports' && s1 === 'generate' && slug.length === 2) {
    if (method === 'GET') response = await reportsGenerate.GET(req);
    else if (method === 'POST') response = await reportsGenerate.POST(req);
  } else if (s0 === 'reports' && s1 && slug.length === 2) {
    if (method === 'GET') response = await reportsId.GET(req, ctx!);
    else if (method === 'PUT') response = await reportsId.PUT(req, ctx!);
    else if (method === 'DELETE') response = await reportsId.DELETE(req, ctx!);

  // Settings route
  } else if (s0 === 'settings' && slug.length === 1) {
    if (method === 'GET') response = await settings.GET(req);
    else if (method === 'PUT') response = await settings.PUT(req);
  } else if (s0 === 'settings' && s1 === 'verify-pin' && slug.length === 2 && method === 'POST') {
    response = await settings.verifyPin(req);

  // Stats routes (static 'run' before [id])
  } else if (s0 === 'stats' && s1 === 'run' && slug.length === 2 && method === 'POST') {
    response = await statsRun.POST(req);
  } else if (s0 === 'stats' && s1 && slug.length === 2) {
    if (method === 'GET') response = await statsId.GET(req, ctx!);
    else if (method === 'DELETE') response = await statsId.DELETE(req, ctx!);

  // Storage routes
  } else if (s0 === 'storage' && s1 === 'backup' && slug.length === 2) {
    if (method === 'GET') response = await storageBackup.GET();
    else if (method === 'POST') response = await storageBackup.POST(req);
  } else if (s0 === 'storage' && s1 === 'missing-files' && slug.length === 2 && method === 'GET') {
    response = await storageMissingFiles.GET();
  } else if (s0 === 'storage' && s1 === 'restore' && slug.length === 2 && method === 'POST') {
    response = await storageRestore.POST(req);
  } else if (s0 === 'storage' && s1 === 'stats' && slug.length === 2 && method === 'GET') {
    response = await storageStats.GET(req);
  } else if (s0 === 'storage' && s1 === 'vacuum' && slug.length === 2 && method === 'POST') {
    response = await storageVacuum.POST(req);

  // Serverless workspace hydration
  } else if (s0 === 'workspace' && s1 === 'hydrate' && slug.length === 2) {
    if (method === 'GET') response = await workspaceHydrate.GET();
    else if (method === 'POST') response = await workspaceHydrate.POST(req);
  }

  if (!response) {
    return NextResponse.json(
      { error: `API endpoint /api/${slug.join('/')} (${method}) not found` },
      { status: 404 }
    );
  }

  return withRuntimeHeader(response);
}

type RouteCtx = { params: Promise<{ slug?: string[] }> };

export async function GET(req: NextRequest, { params }: RouteCtx) {
  const { slug = [] } = await params;
  return dispatch('GET', req, slug);
}

export async function POST(req: NextRequest, { params }: RouteCtx) {
  const { slug = [] } = await params;
  return dispatch('POST', req, slug);
}

export async function PUT(req: NextRequest, { params }: RouteCtx) {
  const { slug = [] } = await params;
  return dispatch('PUT', req, slug);
}

export async function DELETE(req: NextRequest, { params }: RouteCtx) {
  const { slug = [] } = await params;
  return dispatch('DELETE', req, slug);
}
