import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/lib/db';
import { predictSample, MLModelArtifact } from '@/lib/ml-engine';
import { isPythonAutoMlEnabled, runPythonAutoMlAction } from '@/lib/automl-bridge';
import { predictServerlessArtifact } from '@/lib/automl-serverless';

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const { modelId, inputValues = {} } = body;

    if (!modelId) {
      return NextResponse.json({ error: 'modelId is required' }, { status: 400 });
    }

    const modelRecord = await prisma.mlModel.findUnique({
      where: { id: modelId },
    });

    if (!modelRecord || !modelRecord.modelArtifact) {
      return NextResponse.json({ error: 'Model artifact not found' }, { status: 404 });
    }

    const parsedArtifact: any = JSON.parse(modelRecord.modelArtifact);
    if (parsedArtifact?.kind === 'ts_automl_v1') {
      const predRes = predictServerlessArtifact(parsedArtifact, [inputValues]);
      const firstPred: any = predRes.predictions?.[0];
      return NextResponse.json({
        success: true,
        prediction: firstPred?.prediction ?? 'N/A',
        confidence: firstPred?.confidence ?? undefined,
        explanation:
          firstPred?.explanation ||
          `Serverless AutoML Pipeline (${modelRecord.algorithm}) inference executed cleanly.`,
      });
    }

    if (parsedArtifact?.kind === 'python_automl_v2' && parsedArtifact.artifactFilePath) {
      if (!isPythonAutoMlEnabled()) {
        return NextResponse.json(
          { error: 'Python workstation runtime unavailable for legacy .joblib model; retrain in AutoML Studio to enable serverless inference.' },
          { status: 400 }
        );
      }
      const pyRes = await runPythonAutoMlAction<any>('predict', {
        artifactPath: parsedArtifact.artifactFilePath,
        records: [inputValues],
      });
      const firstPred = pyRes?.predictions?.[0];
      return NextResponse.json({
        success: true,
        prediction: firstPred?.prediction ?? 'N/A',
        confidence: firstPred?.confidence ?? undefined,
        explanation: `Python AutoML Pipeline (${modelRecord.algorithm}) inference executed on serialized model artifact.`,
      });
    }

    const artifact: MLModelArtifact = parsedArtifact;
    const result = predictSample(artifact, inputValues);

    return NextResponse.json({
      success: true,
      prediction: result.prediction,
      confidence: result.confidence,
      explanation: result.explanation,
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

