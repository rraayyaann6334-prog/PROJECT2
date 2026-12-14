import { NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import { SAMPLE_DATASETS } from '@/lib/sample-datasets';
import { inspectDataset } from '@/lib/data-processor';
import { saveDatasetFile } from '@/lib/local-storage';
import { runIndependentTTest, runOneWayANOVA } from '@/lib/stats-engine';
import { trainModel } from '@/lib/ml-engine';

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id: projectId } = await params;
    const body = await req.json();
    const sampleId = body.sampleId || 'clinical_trial';

    const projectCheck = await ensureProjectExists(projectId);
    if (!projectCheck.exists) {
      return NextResponse.json(
        { error: 'Referenced research project was not found. Please recreate or reopen the project.' },
        { status: 404 }
      );
    }

    const sample = SAMPLE_DATASETS.find((s) => s.id === sampleId) || SAMPLE_DATASETS[0];
    const data = sample.data;

    // Inspect schema
    const { columns, qualityReport } = inspectDataset(data);

    // Create DB dataset record
    const dataset = await prisma.dataset.create({
      data: {
        projectId,
        name: sample.name,
        originalFilename: sample.filename,
        fileType: 'csv',
        filePath: '',
        rowCount: data.length,
        columnCount: columns.length,
        fileSizeBytes: Buffer.byteLength(JSON.stringify(data)),
        columnsMetadata: JSON.stringify(columns),
        dataQualityReport: JSON.stringify(qualityReport),
      },
    });

    // Save actual rows to local filesystem
    const filePath = saveDatasetFile(dataset.id, data);
    await prisma.dataset.update({
      where: { id: dataset.id },
      data: { filePath },
    });

    // Automatically seed an initial analysis and figure for seamless out-of-the-box delight!
    if (sampleId === 'clinical_trial') {
      const controlVals = data.filter((d) => d.cohort === 'Control').map((d) => d.post_treatment_crp);
      const drugVals = data.filter((d) => d.cohort === 'Drug_100mg').map((d) => d.post_treatment_crp);
      const ttest = runIndependentTTest(controlVals, drugVals);

      await prisma.statisticalAnalysis.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Primary Efficacy: Control vs Drug 100mg Post-Treatment CRP',
          analysisType: 'ttest_ind',
          selectedColumns: JSON.stringify(['post_treatment_crp']),
          groupColumn: 'cohort',
          parameters: JSON.stringify({ alpha: 0.05 }),
          results: JSON.stringify(ttest),
          interpretation: 'Kinase inhibitor Drug-X at 100mg induced a statistically significant reduction in post-treatment CRP levels compared to control.',
        },
      });

      // Seed initial Figure
      await prisma.scientificFigure.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Therapeutic Suppression: Post-Treatment CRP across Cohort Arms',
          chartType: 'box_jitter',
          journalPreset: 'nature',
          colorPalette: 'grayscale',
          columnMappings: JSON.stringify({ x: 'cohort', y: 'post_treatment_crp' }),
          figureConfig: JSON.stringify({
            title: 'Biomarker Response (CRP)',
            xLabel: 'Treatment Cohort',
            yLabel: 'Post-Treatment CRP (mg/L)',
            showPoints: false,
          }),
        },
      });

      // Seed ML Model
      try {
        const mlResult = trainModel(
          data,
          'classification',
          'logistic_regression',
          ['age', 'bmi', 'baseline_crp_mg_l', 'systolic_bp'],
          'responder'
        );
        await prisma.mlModel.create({
          data: {
            projectId,
            datasetId: dataset.id,
            name: 'Clinical Responder Classifier (Logistic Regression)',
            taskType: 'classification',
            algorithm: 'logistic_regression',
            features: JSON.stringify(['age', 'bmi', 'baseline_crp_mg_l', 'systolic_bp']),
            targetColumn: 'responder',
            metrics: JSON.stringify(mlResult.metrics),
            featureImportance: JSON.stringify(mlResult.featureImportance),
            modelArtifact: JSON.stringify(mlResult.artifact),
          },
        });
      } catch (err) {
        console.error('Initial ML seed error:', err);
      }
    } else if (sampleId === 'wisconsin_breast_cancer') {
      const benignVals = data.filter((d) => d.diagnosis === 'B').map((d) => d.radius_mean);
      const maligVals = data.filter((d) => d.diagnosis === 'M').map((d) => d.radius_mean);
      const ttest = runIndependentTTest(benignVals, maligVals);

      await prisma.statisticalAnalysis.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Cellular Morphometry Divergence: Benign vs Malignant Mean Radius',
          analysisType: 'ttest_ind',
          selectedColumns: JSON.stringify(['radius_mean']),
          groupColumn: 'diagnosis',
          parameters: JSON.stringify({ alpha: 0.05 }),
          results: JSON.stringify(ttest),
          interpretation: 'Nuclear radius exhibits statistically significant divergence between histopathologically confirmed benign and malignant lesions.',
        },
      });

      await prisma.scientificFigure.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Diagnostic Divergence: Mean Nuclear Radius by Diagnosis',
          chartType: 'box_jitter',
          journalPreset: 'nature',
          colorPalette: 'grayscale',
          columnMappings: JSON.stringify({ x: 'diagnosis', y: 'radius_mean' }),
          figureConfig: JSON.stringify({
            title: 'Diagnostic Divergence: Nuclear Radius (μm)',
            xLabel: 'Diagnosis (B: Benign, M: Malignant)',
            yLabel: 'Mean Radius (μm)',
            showPoints: false,
          }),
        },
      });

      try {
        const mlResult = trainModel(
          data,
          'classification',
          'logistic_regression',
          ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean'],
          'diagnosis'
        );
        await prisma.mlModel.create({
          data: {
            projectId,
            datasetId: dataset.id,
            name: 'Breast Mass Malignancy Classifier (Logistic Regression)',
            taskType: 'classification',
            algorithm: 'logistic_regression',
            features: JSON.stringify(['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']),
            targetColumn: 'diagnosis',
            metrics: JSON.stringify(mlResult.metrics),
            featureImportance: JSON.stringify(mlResult.featureImportance),
            modelArtifact: JSON.stringify(mlResult.artifact),
          },
        });
      } catch (err) {
        console.error('Breast cancer ML seed error:', err);
      }
    } else if (sampleId === 'gene_expression') {
      const stageGroups: Record<string, number[]> = {};
      for (const d of data) {
        const g = String(d.stage || 'Unknown');
        if (!stageGroups[g]) stageGroups[g] = [];
        if (typeof d.ki67_pct === 'number') stageGroups[g].push(d.ki67_pct);
      }
      if (Object.keys(stageGroups).length >= 2) {
        const anova = runOneWayANOVA(stageGroups);
        await prisma.statisticalAnalysis.create({
          data: {
            projectId,
            datasetId: dataset.id,
            title: 'Proliferation Index Divergence: Ki-67 across Tumor Stages',
            analysisType: 'anova',
            selectedColumns: JSON.stringify(['ki67_pct']),
            groupColumn: 'stage',
            parameters: JSON.stringify({ alpha: 0.05 }),
            results: JSON.stringify(anova),
            interpretation: 'Ki-67 proliferation index diverges significantly across histologic tumor stages.',
          },
        });
      }

      await prisma.scientificFigure.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Oncogene Proliferation Index (Ki-67%) across Tumor Stage',
          chartType: 'box_jitter',
          journalPreset: 'nature',
          colorPalette: 'grayscale',
          columnMappings: JSON.stringify({ x: 'stage', y: 'ki67_pct' }),
          figureConfig: JSON.stringify({
            title: 'Ki-67 Proliferation across Stages',
            xLabel: 'Tumor Stage',
            yLabel: 'Ki-67 Proliferation (%)',
            showPoints: true,
          }),
        },
      });

      try {
        const mlResult = trainModel(
          data,
          'classification',
          'logistic_regression',
          ['tp53_norm', 'egfr_norm', 'myc_norm', 'ki67_pct', 'tumor_size_cm'],
          'metastasis'
        );
        await prisma.mlModel.create({
          data: {
            projectId,
            datasetId: dataset.id,
            name: 'Metastasis Status Classifier (Logistic Regression)',
            taskType: 'classification',
            algorithm: 'logistic_regression',
            features: JSON.stringify(['tp53_norm', 'egfr_norm', 'myc_norm', 'ki67_pct', 'tumor_size_cm']),
            targetColumn: 'metastasis',
            metrics: JSON.stringify(mlResult.metrics),
            featureImportance: JSON.stringify(mlResult.featureImportance),
            modelArtifact: JSON.stringify(mlResult.artifact),
          },
        });
      } catch (err) {
        console.error('Gene expression ML seed error:', err);
      }
    } else if (sampleId === 'perovskite_solar') {
      const compGroups: Record<string, number[]> = {};
      for (const d of data) {
        const g = String(d.composition || 'Unknown');
        if (!compGroups[g]) compGroups[g] = [];
        if (typeof d.efficiency_pct === 'number') compGroups[g].push(d.efficiency_pct);
      }
      if (Object.keys(compGroups).length >= 2) {
        const anova = runOneWayANOVA(compGroups);
        await prisma.statisticalAnalysis.create({
          data: {
            projectId,
            datasetId: dataset.id,
            title: 'Photovoltaic Efficiency across Halide Compositions',
            analysisType: 'anova',
            selectedColumns: JSON.stringify(['efficiency_pct']),
            groupColumn: 'composition',
            parameters: JSON.stringify({ alpha: 0.05 }),
            results: JSON.stringify(anova),
            interpretation: 'Power conversion efficiency varies by perovskite halide composition.',
          },
        });
      }

      await prisma.scientificFigure.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Bandgap (eV) vs Power Conversion Efficiency (%)',
          chartType: 'scatter_regression',
          journalPreset: 'science',
          colorPalette: 'grayscale',
          columnMappings: JSON.stringify({ x: 'bandgap_ev', y: 'efficiency_pct' }),
          figureConfig: JSON.stringify({
            title: 'Bandgap vs Photovoltaic Efficiency',
            xLabel: 'Bandgap (eV)',
            yLabel: 'Efficiency (%)',
          }),
        },
      });
    } else if (sampleId === 'climate_timeseries') {
      await prisma.scientificFigure.create({
        data: {
          projectId,
          datasetId: dataset.id,
          title: 'Atmospheric CO2 Forcing vs Global Surface Temperature',
          chartType: 'scatter_regression',
          journalPreset: 'nature',
          colorPalette: 'grayscale',
          columnMappings: JSON.stringify({ x: 'co2_ppm', y: 'surface_temp_c' }),
          figureConfig: JSON.stringify({
            title: 'Atmospheric CO2 vs Surface Temperature',
            xLabel: 'Atmospheric CO2 (ppm)',
            yLabel: 'Surface Temperature (°C)',
          }),
        },
      });
    }

    return NextResponse.json({ success: true, datasetId: dataset.id, name: sample.name });
  } catch (error: any) {
    console.error('Error seeding sample data:', error);
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

