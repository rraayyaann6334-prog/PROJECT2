import fs from 'fs';
import path from 'path';
import { NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import { parseCSVString, parseExcelBuffer } from '@/lib/data-processor';
import { readDatasetFile } from '@/lib/local-storage';
import {
  getAutoMlDirs,
  isPythonAutoMlEnabled,
  isPythonRuntimeError,
  launchBackgroundAutoMlJob,
  readAutoMlJobFiles,
  resolveDatasetStoragePath,
  runPythonAutoMlAction,
} from '@/lib/automl-bridge';
import {
  analyzeDatasetServerless,
  getServerlessCapabilities,
  predictServerlessArtifact,
  runServerlessAutoMlTraining,
} from '@/lib/automl-serverless';
import { getCatalogAlgorithms, getCatalogCategories } from '@/lib/automl-catalog';

function safeJsonParse<T = any>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function loadDatasetRowsForAutoMl(dataset: any): Record<string, any>[] {
  const fromStorage = readDatasetFile(dataset.id, 30000, 1500000);
  if (fromStorage.length > 0) return fromStorage;

  if (dataset.filePath && fs.existsSync(/*turbopackIgnore: true*/ dataset.filePath)) {
    const lower = String(dataset.filePath).toLowerCase();
    if (lower.endsWith('.json')) {
      const parsed = JSON.parse(fs.readFileSync(/*turbopackIgnore: true*/ dataset.filePath, 'utf-8'));
      if (Array.isArray(parsed)) return parsed;
    } else if (lower.endsWith('.xlsx') || lower.endsWith('.xls')) {
      return parseExcelBuffer(fs.readFileSync(/*turbopackIgnore: true*/ dataset.filePath));
    } else {
      return parseCSVString(fs.readFileSync(/*turbopackIgnore: true*/ dataset.filePath, 'utf-8'));
    }
  }
  throw new Error(`Dataset rows for '${dataset.name || dataset.id}' are not loaded on disk.`);
}

export async function getAlgorithmCatalog() {
  return NextResponse.json({
    categories: getCatalogCategories(),
    algorithms: getCatalogAlgorithms(),
  });
}

export async function getCapabilities() {
  try {
    if (!isPythonAutoMlEnabled()) {
      return NextResponse.json(getServerlessCapabilities());
    }
    try {
      const caps = await runPythonAutoMlAction('capabilities', {}, 30000);
      return NextResponse.json(caps);
    } catch (pyErr) {
      if (isPythonRuntimeError(pyErr)) {
        return NextResponse.json(getServerlessCapabilities());
      }
      throw pyErr;
    }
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

    const savedUnd = safeJsonParse<Record<string, any>>(dataset.understandingJson, {});
    const resolvedTarget = targetOverride || savedUnd?.userConfirmedTarget || null;
    const resolvedTask =
      taskOverride ||
      (savedUnd?.userConfirmed && savedUnd?.primaryTask && savedUnd.primaryTask !== 'descriptive_only'
        ? savedUnd.primaryTask
        : null);

    const runServerlessAnalyze = () => {
      const rows = loadDatasetRowsForAutoMl(dataset);
      const analysis = analyzeDatasetServerless(rows, {
        researchObjective: researchObjective || savedUnd?.suggestedProblemFocus || '',
        taskOverride: resolvedTask,
        targetOverride: resolvedTarget,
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
    };

    if (!isPythonAutoMlEnabled()) {
      return runServerlessAnalyze();
    }

    try {
      const filePath = resolveDatasetStoragePath(dataset.id, dataset.filePath);
      const analysis = await runPythonAutoMlAction('analyze', {
        filePath,
        fileType: filePath.endsWith('.json') ? 'json' : dataset.fileType,
        researchObjective: researchObjective || savedUnd?.suggestedProblemFocus || '',
        taskOverride: resolvedTask,
        targetOverride: resolvedTarget,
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
    } catch (pyErr) {
      if (isPythonRuntimeError(pyErr)) {
        return runServerlessAnalyze();
      }
      throw pyErr;
    }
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
      manualHyperparameters = {},
      validationStrategy = 'auto',
      trainingMode = 'auto',
    } = body;

    if (!projectId || !datasetId) {
      return NextResponse.json({ error: 'projectId and datasetId are required' }, { status: 400 });
    }

    await ensureProjectExists(projectId);
    const dataset = await prisma.dataset.findUnique({ where: { id: datasetId } });
    if (!dataset) {
      return NextResponse.json({ error: 'Dataset not found' }, { status: 404 });
    }

    const savedUnd = safeJsonParse<Record<string, any>>(dataset.understandingJson, {});
    const resolvedTarget = targetOverride || savedUnd?.userConfirmedTarget || null;
    const resolvedTask =
      taskOverride ||
      (savedUnd?.userConfirmed && savedUnd?.primaryTask && savedUnd.primaryTask !== 'descriptive_only'
        ? savedUnd.primaryTask
        : null);

    const job = await prisma.autoMlJob.create({
      data: {
        projectId,
        datasetId,
        status: 'queued',
        progressPct: 2,
        currentStage: 'Initializing Automated ML orchestrator',
        researchObjective: String(researchObjective || savedUnd?.suggestedProblemFocus || ''),
        taskType: String(resolvedTask || ''),
        targetColumn: resolvedTarget ? String(resolvedTarget) : null,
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

    const executeServerlessTraining = async () => {
      try {
        const rows = loadDatasetRowsForAutoMl(dataset);
        const result = runServerlessAutoMlTraining({
          jobId: job.id,
          rows,
          datasetName: dataset.name,
          researchObjective: researchObjective || savedUnd?.suggestedProblemFocus || '',
          taskOverride: resolvedTask,
          targetOverride: resolvedTarget,
          timeColumn,
          primaryMetric,
          computeBudget,
          selectedAlgorithms,
          selectedFeatures,
          preprocessingOptions: {
            ...preprocessingOptions,
            manualHyperparameters,
            validationStrategy,
            trainingMode,
          },
        });
        await persistCompletedAutoMlResult(job, result);
        return NextResponse.json({
          jobId: job.id,
          status: 'completed',
          progressPct: 100,
          currentStage: 'AutoML pipeline completed cleanly',
        });
      } catch (tsErr: any) {
        await prisma.autoMlJob.update({
          where: { id: job.id },
          data: { status: 'failed', progressPct: 100, currentStage: 'Failed', errorMessage: tsErr.message || 'AutoML training failed' },
        });
        return NextResponse.json({ error: tsErr.message || 'AutoML training failed' }, { status: 500 });
      }
    };

    if (!isPythonAutoMlEnabled()) {
      return await executeServerlessTraining();
    }

    try {
      const filePath = resolveDatasetStoragePath(dataset.id, dataset.filePath);
      launchBackgroundAutoMlJob(job.id, {
        filePath,
        fileType: filePath.endsWith('.json') ? 'json' : dataset.fileType,
        datasetName: dataset.name,
        researchObjective: researchObjective || savedUnd?.suggestedProblemFocus || '',
        taskOverride: resolvedTask,
        targetOverride: resolvedTarget,
        timeColumn,
        groupColumn,
        primaryMetric,
        computeBudget,
        selectedAlgorithms,
        selectedFeatures,
        preprocessingOptions,
        manualHyperparameters,
        validationStrategy,
        trainingMode,
      });

      return NextResponse.json({
        jobId: job.id,
        status: 'running',
        progressPct: 4,
        currentStage: 'AutoML background worker started',
      });
    } catch (pyErr) {
      if (isPythonRuntimeError(pyErr)) {
        return await executeServerlessTraining();
      }
      throw pyErr;
    }
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Failed to start AutoML job' }, { status: 500 });
  }
}

async function syncArtifactToWorkspaceMlModel(
  artifact: any,
  projectId: string,
  datasetId: string,
  fallbackTargetColumn?: string | null
) {
  const preObj = safeJsonParse<Record<string, any>>(artifact.preprocessingJson, {});
  const inputCols = preObj?.inputColumns || [];
  const metricsObj = safeJsonParse<Record<string, any>>(artifact.metricsJson, {});
  const fiArr = safeJsonParse<any[]>(artifact.featureImportanceJson, []);
  const hpObj = safeJsonParse<Record<string, any>>(artifact.hyperparametersJson, {});
  const resolvedTarget = metricsObj.targetColumn || fallbackTargetColumn || null;

  const serializedTs = preObj?.serializedArtifact;
  const storedArtifactJson = serializedTs
    ? {
        kind: 'ts_automl_v1',
        autoMlArtifactId: artifact.id,
        primaryMetric: artifact.primaryMetric,
        ...serializedTs,
      }
    : {
        kind: 'python_automl_v2',
        autoMlArtifactId: artifact.id,
        artifactFilePath: artifact.artifactFilePath,
        primaryMetric: artifact.primaryMetric,
      };

  const existing = await prisma.mlModel.findFirst({
    where: {
      projectId,
      datasetId,
      algorithm: artifact.algorithm,
      ...(resolvedTarget ? { targetColumn: resolvedTarget } : {}),
    },
    orderBy: { createdAt: 'desc' },
  });

  const payloadData = {
    name: artifact.name,
    taskType: artifact.taskType,
    algorithm: artifact.algorithm,
    features: JSON.stringify(inputCols),
    targetColumn: resolvedTarget,
    hyperparameters: JSON.stringify(hpObj),
    metrics: JSON.stringify({
      ...metricsObj,
      validationScore: artifact.validationScore ?? metricsObj.validationScore ?? null,
      testScore: artifact.testScore ?? metricsObj.testScore ?? null,
      cvMean: artifact.cvMean ?? metricsObj.cvMean ?? null,
      cvStd: artifact.cvStd ?? metricsObj.cvStd ?? null,
      trainingDurationMs: artifact.trainingDurationMs ?? metricsObj.trainingDurationMs ?? null,
      isRecommended: Boolean(artifact.isRecommended),
      primaryMetric: artifact.primaryMetric,
    }),
    featureImportance: JSON.stringify(fiArr),
    modelArtifact: JSON.stringify(storedArtifactJson),
  };

  const mlModel = existing
    ? await prisma.mlModel.update({ where: { id: existing.id }, data: payloadData })
    : await prisma.mlModel.create({ data: { projectId, datasetId, ...payloadData } });

  await prisma.autoMlModelArtifact.update({
    where: { id: artifact.id },
    data: { savedToWorkspace: true, mlModelId: mlModel.id },
  });

  return mlModel;
}

async function persistCompletedAutoMlResult(job: any, result: any) {
  const id = job.id;
  const existingCount = await prisma.autoMlModelArtifact.count({ where: { jobId: id } });
  let recArtifactId: string | null = null;

  if (existingCount === 0 && Array.isArray(result.leaderboard)) {
    for (const item of result.leaderboard) {
      const priorCount = await prisma.autoMlModelArtifact.count({
        where: { projectId: job.projectId, algorithm: item.algorithm },
      });
      const version = priorCount + 1;

      const enrichedMetrics = {
        ...(item.metrics || {}),
        ...(item.charts || {}),
        targetColumn: result.targetColumn || job.targetColumn || null,
        validationScore: item.validationScore ?? null,
        testScore: item.testScore ?? null,
        cvMean: item.cvMean ?? null,
        cvStd: item.cvStd ?? null,
        trainingDurationMs: Number(item.trainingDurationMs || 0),
        isRecommended: Boolean(item.isRecommended),
        primaryMetric: item.primaryMetric || result.primaryMetric,
        pros: item.pros || [],
        cons: item.cons || [],
        limitations: item.limitations || [],
      };

      const serializedArtifact = item.serializedArtifact || result.artifactsMap?.[item.id] || null;
      let resolvedPath = item.artifactFilePath || null;
      if (!resolvedPath && serializedArtifact) {
        try {
          const { modelsDir } = getAutoMlDirs();
          const jsonPath = path.join(modelsDir, `${item.id}.json`);
          fs.writeFileSync(jsonPath, JSON.stringify(serializedArtifact), 'utf-8');
          resolvedPath = jsonPath;
        } catch {}
      }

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
            ...(serializedArtifact ? { serializedArtifact } : {}),
          }),
          limitationsJson: JSON.stringify(item.limitations || []),
          trainingDurationMs: Number(item.trainingDurationMs || 0),
          artifactFilePath: resolvedPath,
          isRecommended: Boolean(item.isRecommended),
        },
      });

      item.dbArtifactId = createdArt.id;
      item.version = version;

      if (item.isRecommended) {
        recArtifactId = createdArt.id;
      }
      // Sync ALL trained models in the benchmark cleanly to MlModel so Report Generator & Figure Studio never see "0 ML Models"
      try {
        const mlRecord = await syncArtifactToWorkspaceMlModel(
          createdArt,
          job.projectId,
          job.datasetId,
          result.targetColumn || job.targetColumn || null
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
        taskType: result.taskType || '',
        targetColumn: result.targetColumn || null,
        primaryMetric: result.primaryMetric || '',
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

  return { updatedJob };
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
      const parsedResults = safeJsonParse(job.resultsJson, null) as Record<string, any> | null;
      return NextResponse.json({
        ...job,
        profile: safeJsonParse(job.datasetProfileJson, null),
        taskDetection: safeJsonParse(job.taskDetectionJson, null),
        algorithmRecommendation: safeJsonParse(job.recommendationJson, null),
        preprocessingPlan: safeJsonParse(job.preprocessingPlanJson, null),
        results: parsedResults
          ? {
              ...parsedResults,
              taskType: parsedResults.taskType || job.taskType,
              primaryMetric: parsedResults.primaryMetric || job.primaryMetric,
              targetColumn: parsedResults.targetColumn ?? job.targetColumn,
            }
          : null,
      });
    }

    // Read fresh progress/result from worker files
    const { progress, result } = readAutoMlJobFiles(id);

    if (result && result.status === 'completed') {
      const { updatedJob } = await persistCompletedAutoMlResult(job, result);
      return NextResponse.json({
        ...updatedJob,
        profile: result.profile,
        taskDetection: result.taskDetection,
        algorithmRecommendation: result.algorithmRecommendation,
        preprocessingPlan: { ...(result.preprocessingPlan || {}), splitMeta: result.splitMeta || {} },
        results: {
          taskType: result.taskType || job.taskType || '',
          targetColumn: result.targetColumn ?? job.targetColumn ?? null,
          primaryMetric: result.primaryMetric || job.primaryMetric || '',
          leaderboard: result.leaderboard || [],
          report: result.report || {},
          splitMeta: result.splitMeta || {},
          bestRecommendation: result.bestRecommendation || {},
        },
      });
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
    if (!artifact) {
      return NextResponse.json({ error: 'Saved serialized model artifact not found' }, { status: 404 });
    }

    const preObj = safeJsonParse<Record<string, any>>(artifact.preprocessingJson, {});
    const serializedTs =
      preObj?.serializedArtifact ||
      (artifact.artifactFilePath?.endsWith('.json') && fs.existsSync(/*turbopackIgnore: true*/ artifact.artifactFilePath)
        ? safeJsonParse(fs.readFileSync(/*turbopackIgnore: true*/ artifact.artifactFilePath, 'utf-8'), null)
        : null);

    const contentType = req.headers.get('content-type') || '';

    if (serializedTs) {
      if (contentType.includes('multipart/form-data')) {
        const formData = await req.formData();
        const file = formData.get('file') as File | null;
        const horizonSteps = Number(formData.get('horizonSteps') || 12);
        let rows: Record<string, any>[] = [];
        if (file) {
          const buffer = Buffer.from(await file.arrayBuffer());
          const ext = file.name.split('.').pop()?.toLowerCase() || 'csv';
          rows = ext === 'xlsx' || ext === 'xls' ? parseExcelBuffer(buffer) : parseCSVString(buffer.toString('utf-8'));
        }
        return NextResponse.json(predictServerlessArtifact(serializedTs, rows, horizonSteps));
      }

      const body = await req.json();
      let records = Array.isArray(body.records)
        ? body.records
        : body.inputValues
        ? [body.inputValues]
        : [];
      if (records.length === 0 && body.datasetId) {
        const targetDs = await prisma.dataset.findUnique({ where: { id: String(body.datasetId) } });
        if (!targetDs) return NextResponse.json({ error: 'Selected dataset not found' }, { status: 404 });
        records = loadDatasetRowsForAutoMl(targetDs);
      }
      if (
        serializedTs.taskType !== 'time_series' &&
        serializedTs.taskType !== 'association_rule_mining' &&
        records.length === 0
      ) {
        return NextResponse.json(
          { error: 'Provide non-empty records, inputValues, file, or datasetId for prediction.' },
          { status: 400 }
        );
      }
      const horizonSteps = Number(body.horizonSteps || 12);
      try {
        return NextResponse.json(predictServerlessArtifact(serializedTs, records, horizonSteps));
      } catch (valErr: any) {
        return NextResponse.json({ error: valErr.message || 'Invalid prediction payload' }, { status: 400 });
      }
    }

    if (!artifact.artifactFilePath || !isPythonAutoMlEnabled()) {
      return NextResponse.json(
        { error: 'This model binary requires a Python workstation runtime or needs retraining in serverless mode.' },
        { status: 400 }
      );
    }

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
      let records = Array.isArray(body.records)
        ? body.records
        : body.inputValues
        ? [body.inputValues]
        : undefined;
      let inputFilePath: string | undefined;
      if (!records && body.datasetId) {
        const targetDs = await prisma.dataset.findUnique({ where: { id: String(body.datasetId) } });
        if (!targetDs) return NextResponse.json({ error: 'Selected dataset not found' }, { status: 404 });
        inputFilePath = resolveDatasetStoragePath(targetDs.id, targetDs.filePath);
      }
      if (
        (!records || records.length === 0) &&
        !inputFilePath &&
        artifact.taskType !== 'time_series' &&
        artifact.taskType !== 'association_rule_mining'
      ) {
        return NextResponse.json(
          { error: 'Provide non-empty records, inputValues, file, or datasetId for prediction.' },
          { status: 400 }
        );
      }
      const horizonSteps = Number(body.horizonSteps || 12);

      try {
        const predRes = await runPythonAutoMlAction('predict', {
          artifactPath: artifact.artifactFilePath,
          records,
          inputFilePath,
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

    if (artifact.artifactFilePath && fs.existsSync(/*turbopackIgnore: true*/ artifact.artifactFilePath)) {
      const fileBuf = fs.readFileSync(artifact.artifactFilePath);
      const ext = artifact.artifactFilePath.endsWith('.json') ? 'json' : 'joblib';
      return new NextResponse(fileBuf, {
        headers: {
          'Content-Type': ext === 'json' ? 'application/json' : 'application/octet-stream',
          'Content-Disposition': `attachment; filename="${artifact.algorithm}_v${artifact.version}.${ext}"`,
        },
      });
    }

    const preObj = safeJsonParse<Record<string, any>>(artifact.preprocessingJson, {});
    if (preObj?.serializedArtifact) {
      return new NextResponse(JSON.stringify(preObj.serializedArtifact, null, 2), {
        headers: {
          'Content-Type': 'application/json',
          'Content-Disposition': `attachment; filename="${artifact.algorithm}_v${artifact.version}.json"`,
        },
      });
    }

    return NextResponse.json({ error: 'Serialized model binary not found on disk' }, { status: 404 });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'Download failed' }, { status: 500 });
  }
}
