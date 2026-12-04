import fs from 'fs';
import path from 'path';
import { NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import { parseCSVString, parseExcelBuffer } from '@/lib/data-processor';
import {
  getAutoMlDirs,
  launchBackgroundAutoMlJob,
  readAutoMlJobFiles,
  resolveDatasetStoragePath,
  runPythonAutoMlAction,
} from '@/lib/automl-bridge';

function safeJsonParse<T = any>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export async function getCapabilities() {
  try {
    const caps = await runPythonAutoMlAction('capabilities', {}, 30000);
    return NextResponse.json(caps);
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to inspect ML runtime' }, { status: 500 });
  }
}

export async function analyzeDataset(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      datasetId,
      researchObjective = '',
      taskOverride = null,
      targetOverride = null,
      computeBudget = 'balanced',
    } = body;

    if (!datasetId) {
      return NextResponse.json({ error: 'datasetId is required' }, { status: 400 });
    }

    const dataset = await prisma.dataset.findUnique({ where: { id: datasetId } });
    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    const filePath = resolveDatasetStoragePath(dataset.id, dataset.filePath);
    const analysis = await runPythonAutoMlAction('analyze', {
      filePath,
      fileType: filePath.endsWith('.json') ? 'json' : dataset.fileType,
      researchObjective,
      taskOverride,
      targetOverride,
      computeBudget,
    });

    return NextResponse.json({
      dataset: {
        id: dataset.id,
        name: dataset.name,
        rowCount: dataset.rowCount,
        columnCount: dataset.columnCount,
      },
      ...analysis,
    });
  } catch (error: any) {
    return NextResponse.json(
      { error: error.message || 'Dataset AutoML analysis failed' },
      { status: 500 }
    );
  }
}

export async function listJobsAndModels(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const projectId = searchParams.get('projectId');
    if (!projectId) {
      return NextResponse.json({ error: 'projectId is required' }, { status: 400 });
    }

    const [jobs, artifacts] = await Promise.all([
      prisma.autoMlJob.findMany({
        where: { projectId },
        orderBy: { createdAt: 'desc' },
        take: 15,
      }),
      prisma.autoMlModelArtifact.findMany({
        where: { projectId },
        orderBy: [{ isRecommended: 'desc' }, { createdAt: 'desc' }],
        take: 40,
      }),
    ]);

    return NextResponse.json({ jobs, artifacts });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to load AutoML state' }, { status: 500 });
  }
}

export async function startTrainingJob(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      projectId,
      datasetId,
      researchObjective = '',
      taskOverride = null,
      targetOverride = null,
      timeColumn = null,
      groupColumn = null,
      primaryMetric = '',
      computeBudget = 'balanced',
      selectedAlgorithms = null,
      selectedFeatures = null,
      preprocessingOptions = {},
    } = body;

    if (!projectId || !datasetId) {
      return NextResponse.json({ error: 'projectId and datasetId are required' }, { status: 400 });
    }

    await ensureProjectExists(projectId);
    const dataset = await prisma.dataset.findUnique({ where: { id: datasetId } });
    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    const filePath = resolveDatasetStoragePath(dataset.id, dataset.filePath);

    const job = await prisma.autoMlJob.create({
      data: {
        projectId,
        datasetId,
        status: 'queued',
        progressPct: 2,
        currentStage: 'Initializing background AutoML orchestrator',
        researchObjective: String(researchObjective || ''),
        taskType: String(taskOverride || ''),
        targetColumn: targetOverride ? String(targetOverride) : null,
        primaryMetric: String(primaryMetric || ''),
        configJson: JSON.stringify({
          computeBudget,
          selectedAlgorithms,
          selectedFeatures,
          timeColumn,
          groupColumn,
          preprocessingOptions,
        }),
      },
    });

    launchBackgroundAutoMlJob(job.id, {
      filePath,
      fileType: filePath.endsWith('.json') ? 'json' : dataset.fileType,
      datasetName: dataset.name,
      researchObjective,
      taskOverride,
      targetOverride,
      timeColumn,
      groupColumn,
      primaryMetric,
      computeBudget,
      selectedAlgorithms,
      selectedFeatures,
      preprocessingOptions,
    });

    return NextResponse.json({
      jobId: job.id,
      status: 'running',
      progressPct: 4,
      currentStage: 'AutoML background worker started',
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to start AutoML job' }, { status: 500 });
  }
}

async function syncArtifactToWorkspaceMlModel(artifact: any, projectId: string, datasetId: string) {
  const inputCols = safeJsonParse<Record<string, any>>(artifact.preprocessingJson, {})?.inputColumns || [];
  const metricsObj = safeJsonParse<Record<string, any>>(artifact.metricsJson, {});
  const fiArr = safeJsonParse<any[]>(artifact.featureImportanceJson, []);
  const hpObj = safeJsonParse<Record<string, any>>(artifact.hyperparametersJson, {});

  // Map core taskType cleanly into compatible strings
  const mlModel = await prisma.mlModel.create({
    data: {
      projectId,
      datasetId,
      name: artifact.name,
      taskType: artifact.taskType,
      algorithm: artifact.algorithm,
      features: JSON.stringify(inputCols),
      targetColumn: metricsObj.targetColumn || null,
      hyperparameters: JSON.stringify(hpObj),
      metrics: JSON.stringify(metricsObj),
      featureImportance: JSON.stringify(fiArr),
      modelArtifact: JSON.stringify({
        kind: 'python_automl_v2',
        autoMlArtifactId: artifact.id,
        artifactFilePath: artifact.artifactFilePath,
        primaryMetric: artifact.primaryMetric,
      }),
    },
  });

  await prisma.autoMlModelArtifact.update({
    where: { id: artifact.id },
    data: { savedToWorkspace: true, mlModelId: mlModel.id },
  });

  return mlModel;
}

export async function getJobStatus(
  _req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const job = await prisma.autoMlJob.findUnique({
      where: { id },
      include: { artifacts: { orderBy: [{ isRecommended: 'desc' }, { createdAt: 'asc' }] } },
    });

    if (!job) {
      return NextResponse.json({ error: 'AutoML job not found' }, { status: 404 });
    }

    if (job.status === 'completed' || job.status === 'failed') {
      return NextResponse.json({
        ...job,
        profile: safeJsonParse(job.datasetProfileJson, null),
        taskDetection: safeJsonParse(job.taskDetectionJson, null),
        algorithmRecommendation: safeJsonParse(job.recommendationJson, null),
        preprocessingPlan: safeJsonParse(job.preprocessingPlanJson, null),
        results: safeJsonParse(job.resultsJson, null),
      });
    }

    // Read fresh progress/result from worker files
    const { progress, result } = readAutoMlJobFiles(id);

    if (result && result.status === 'completed') {
      const existingCount = await prisma.autoMlModelArtifact.count({ where: { jobId: id } });
      if (existingCount === 0 && Array.isArray(result.leaderboard)) {
        let recArtifactId: string | null = null;
        for (const item of result.leaderboard) {
          const priorCount = await prisma.autoMlModelArtifact.count({
            where: { projectId: job.projectId, algorithm: item.algorithm },
          });
          const version = priorCount + 1;

          const enrichedMetrics = {
            ...(item.metrics || {}),
            ...(item.charts || {}),
            targetColumn: result.targetColumn || null,
          };

          const createdArt = await prisma.autoMlModelArtifact.create({
            data: {
              jobId: id,
              projectId: job.projectId,
              datasetId: job.datasetId,
              name: `${item.algorithmLabel} (AutoML v${version})`,
              taskType: result.taskType,
              algorithm: item.algorithm,
              algorithmLabel: item.algorithmLabel,
              version,
              primaryMetric: item.primaryMetric || result.primaryMetric,
              validationScore: item.validationScore ?? null,
              testScore: item.testScore ?? null,
              cvMean: item.cvMean ?? null,
              cvStd: item.cvStd ?? null,
              cvScoresJson: JSON.stringify(item.cvScores || []),
              metricsJson: JSON.stringify(enrichedMetrics),
              hyperparametersJson: JSON.stringify(item.hyperparameters || {}),
              featureImportanceJson: JSON.stringify(item.featureImportance || []),
              explainabilityJson: JSON.stringify(item.explainability || {}),
              chartsDataJson: JSON.stringify(item.charts || {}),
              preprocessingJson: JSON.stringify({
                ...(result.preprocessingPlan || {}),
                inputColumns: item.inputColumns || [],
                splitMeta: result.splitMeta || {},
              }),
              limitationsJson: JSON.stringify(item.limitations || []),
              trainingDurationMs: Number(item.trainingDurationMs || 0),
              artifactFilePath: item.artifactFilePath || null,
              isRecommended: Boolean(item.isRecommended),
            },
          });

          item.dbArtifactId = createdArt.id;
          item.version = version;

          if (item.isRecommended) {
            recArtifactId = createdArt.id;
            try {
              const mlRecord = await syncArtifactToWorkspaceMlModel(
                createdArt,
                job.projectId,
                job.datasetId
              );
              item.mlModelId = mlRecord.id;
            } catch {}
          }
        }

        const updatedJob = await prisma.autoMlJob.update({
          where: { id },
          data: {
            status: 'completed',
            progressPct: 100,
            currentStage: result.currentStage || 'Completed',
            taskType: result.taskType || '',
            targetColumn: result.targetColumn || null,
            primaryMetric: result.primaryMetric || '',
            datasetProfileJson: JSON.stringify(result.profile || {}),
            taskDetectionJson: JSON.stringify(result.taskDetection || {}),
            recommendationJson: JSON.stringify({
              algorithmRecommendation: result.algorithmRecommendation || {},
              bestRecommendation: result.bestRecommendation || {},
            }),
            preprocessingPlanJson: JSON.stringify({
              ...(result.preprocessingPlan || {}),
              splitMeta: result.splitMeta || {},
            }),
            resultsJson: JSON.stringify({
              leaderboard: result.leaderboard || [],
              report: result.report || {},
              splitMeta: result.splitMeta || {},
              bestRecommendation: result.bestRecommendation || {},
            }),
            recommendedModelId: recArtifactId,
            completedAt: new Date(),
          },
          include: { artifacts: { orderBy: [{ isRecommended: 'desc' }, { createdAt: 'asc' }] } },
        });

        await prisma.auditLog.create({
          data: {
            projectId: job.projectId,
            action: 'AUTOML_COMPLETED',
            entityType: 'AutoMlJob',
            entityId: id,
            details: JSON.stringify({
              taskType: result.taskType,
              recommended: result.bestRecommendation?.recommendedLabel,
              modelsTrained: result.leaderboard?.length || 0,
            }),
          },
        });

        return NextResponse.json({
          ...updatedJob,
          profile: result.profile,
          taskDetection: result.taskDetection,
          algorithmRecommendation: result.algorithmRecommendation,
          preprocessingPlan: { ...(result.preprocessingPlan || {}), splitMeta: result.splitMeta || {} },
          results: {
            leaderboard: result.leaderboard || [],
            report: result.report || {},
            splitMeta: result.splitMeta || {},
            bestRecommendation: result.bestRecommendation || {},
          },
        });
      }
    }

    if ((result && result.status === 'failed') || (progress && progress.status === 'failed')) {
      const errMsg = result?.error || progress?.error || 'AutoML worker failed unexpectedly.';
      const failedJob = await prisma.autoMlJob.update({
        where: { id },
        data: {
          status: 'failed',
          progressPct: 100,
          currentStage: 'Failed',
          errorMessage: String(errMsg),
        },
      });
      return NextResponse.json(failedJob);
    }

    if (progress) {
      await prisma.autoMlJob.update({
        where: { id },
        data: {
          status: progress.status || 'running',
          progressPct: Number(progress.progressPct || job.progressPct),
          currentStage: String(progress.currentStage || job.currentStage),
        },
      });
      return NextResponse.json({
        ...job,
        status: progress.status || 'running',
        progressPct: Number(progress.progressPct || job.progressPct),
        currentStage: String(progress.currentStage || job.currentStage),
      });
    }

    return NextResponse.json(job);
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to poll job status' }, { status: 500 });
  }
}

export async function predictWithArtifact(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const artifact = await prisma.autoMlModelArtifact.findUnique({ where: { id } });
    if (!artifact || !artifact.artifactFilePath) {
      return NextResponse.json({ error: 'Saved serialized model artifact not found' }, { status: 404 });
    }

    const contentType = req.headers.get('content-type') || '';
    const { predictionsDir } = getAutoMlDirs();
    const outCsv = path.join(predictionsDir, `pred_${id}_${Date.now()}.csv`);

    if (contentType.includes('multipart/form-data')) {
      const formData = await req.formData();
      const file = formData.get('file') as File | null;
      const horizonSteps = Number(formData.get('horizonSteps') || 12);

      let inputJsonPath: string | null = null;
      if (file) {
        const buffer = Buffer.from(await file.arrayBuffer());
        const ext = file.name.split('.').pop()?.toLowerCase() || 'csv';
        const rows = ext === 'xlsx' || ext === 'xls' ? parseExcelBuffer(buffer) : parseCSVString(buffer.toString('utf-8'));
        inputJsonPath = path.join(predictionsDir, `in_${id}_${Date.now()}.json`);
        fs.writeFileSync(inputJsonPath, JSON.stringify(rows), 'utf-8');
      }

      try {
        const predRes = await runPythonAutoMlAction('predict', {
          artifactPath: artifact.artifactFilePath,
          inputFilePath: inputJsonPath,
          outputCsvPath: outCsv,
          horizonSteps,
        });
        const csvContent = fs.existsSync(/*turbopackIgnore: true*/ outCsv)
          ? fs.readFileSync(outCsv, 'utf-8')
          : '';
        return NextResponse.json({ ...predRes, csvContent });
      } finally {
        if (inputJsonPath && fs.existsSync(/*turbopackIgnore: true*/ inputJsonPath)) fs.unlinkSync(inputJsonPath);
        if (fs.existsSync(/*turbopackIgnore: true*/ outCsv)) fs.unlinkSync(outCsv);
      }
    } else {
      const body = await req.json();
      const records = Array.isArray(body.records)
        ? body.records
        : body.inputValues
        ? [body.inputValues]
        : undefined;
      const horizonSteps = Number(body.horizonSteps || 12);

      try {
        const predRes = await runPythonAutoMlAction('predict', {
          artifactPath: artifact.artifactFilePath,
          records,
          outputCsvPath: outCsv,
          horizonSteps,
        });
        const csvContent = fs.existsSync(/*turbopackIgnore: true*/ outCsv)
          ? fs.readFileSync(outCsv, 'utf-8')
          : '';
        return NextResponse.json({ ...predRes, csvContent });
      } finally {
        if (fs.existsSync(/*turbopackIgnore: true*/ outCsv)) fs.unlinkSync(outCsv);
      }
    }
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Prediction failed' }, { status: 500 });
  }
}

export async function saveArtifactToWorkspace(
  _req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const artifact = await prisma.autoMlModelArtifact.findUnique({ where: { id } });
    if (!artifact) {
      return NextResponse.json({ error: 'AutoML model artifact not found' }, { status: 404 });
    }
    if (artifact.savedToWorkspace && artifact.mlModelId) {
      const existing = await prisma.mlModel.findUnique({ where: { id: artifact.mlModelId } });
      if (existing) return NextResponse.json({ saved: true, mlModel: existing });
    }
    const mlModel = await syncArtifactToWorkspaceMlModel(artifact, artifact.projectId, artifact.datasetId);
    return NextResponse.json({ saved: true, mlModel });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to save model to workspace' }, { status: 500 });
  }
}

export async function downloadArtifactOrReport(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    const { searchParams } = new URL(req.url);
    const kind = searchParams.get('type') || 'model';

    if (kind === 'report') {
      const job = await prisma.autoMlJob.findUnique({ where: { id } });
      if (!job) {
        return NextResponse.json({ error: 'AutoML job not found' }, { status: 404 });
      }
      const results = safeJsonParse<Record<string, any>>(job.resultsJson, {});
      const md = results?.report?.markdown || '# ResearchMate AutoML Report\nNo report content generated.';
      const format = searchParams.get('format') || 'markdown';
      if (format === 'json') {
        return new NextResponse(JSON.stringify(results?.report || {}, null, 2), {
          headers: {
            'Content-Type': 'application/json',
            'Content-Disposition': `attachment; filename="researchmate_automl_report_${id.slice(0, 8)}.json"`,
          },
        });
      }
      return new NextResponse(md, {
        headers: {
          'Content-Type': 'text/markdown; charset=utf-8',
          'Content-Disposition': `attachment; filename="researchmate_automl_report_${id.slice(0, 8)}.md"`,
        },
      });
    }

    const artifact = await prisma.autoMlModelArtifact.findUnique({ where: { id } });
    if (!artifact) {
      return NextResponse.json({ error: 'Model artifact not found' }, { status: 404 });
    }

    if (kind === 'metrics') {
      const evaluationReport = {
        id: artifact.id,
        name: artifact.name,
        version: artifact.version,
        taskType: artifact.taskType,
        algorithm: artifact.algorithm,
        algorithmLabel: artifact.algorithmLabel,
        primaryMetric: artifact.primaryMetric,
        validationScore: artifact.validationScore,
        testScore: artifact.testScore,
        cvMean: artifact.cvMean,
        cvStd: artifact.cvStd,
        cvScores: safeJsonParse(artifact.cvScoresJson, []),
        hyperparameters: safeJsonParse(artifact.hyperparametersJson, {}),
        metrics: safeJsonParse(artifact.metricsJson, {}),
        featureImportance: safeJsonParse(artifact.featureImportanceJson, []),
        explainability: safeJsonParse(artifact.explainabilityJson, {}),
        limitations: safeJsonParse(artifact.limitationsJson, []),
        createdAt: artifact.createdAt,
      };
      return new NextResponse(JSON.stringify(evaluationReport, null, 2), {
        headers: {
          'Content-Type': 'application/json',
          'Content-Disposition': `attachment; filename="${artifact.algorithm}_v${artifact.version}_evaluation.json"`,
        },
      });
    }

    if (!artifact.artifactFilePath || !fs.existsSync(/*turbopackIgnore: true*/ artifact.artifactFilePath)) {
      return NextResponse.json({ error: 'Serialized .joblib model binary not found on disk' }, { status: 404 });
    }

    const fileBuf = fs.readFileSync(artifact.artifactFilePath);
    return new NextResponse(fileBuf, {
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Disposition': `attachment; filename="${artifact.algorithm}_v${artifact.version}.joblib"`,
      },
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Download failed' }, { status: 500 });
  }
}
