import { NextRequest, NextResponse } from 'next/server';
import {
  Document,
  Packer,
  Paragraph,
  HeadingLevel,
  TextRun,
  AlignmentType,
  Table,
  TableRow,
  TableCell,
  WidthType,
  ShadingType,
  ImageRun,
} from 'docx';
import {
  AuthorInput,
  formatAuthorAffiliations,
  isGenericPlaceholderAuthorValue,
} from '@/lib/author-utils';

function dataUrlToBuffer(dataUrl?: string): Buffer | null {
  if (!dataUrl || typeof dataUrl !== 'string') return null;
  const idx = dataUrl.indexOf('base64,');
  if (idx === -1) return null;
  try {
    return Buffer.from(dataUrl.slice(idx + 7), 'base64');
  } catch {
    return null;
  }
}

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id: projectId } = await params;
    const body = await req.json();

    const {
      title = 'Scientific Research Manuscript',
      authors = '',
      affiliation = '',
      structuredAuthors = undefined,
      showAuthorEmail = true,
      correspondingAuthor = {},
      researchCategory = 'Quantitative Scientific Research',
      studyDesign = 'Empirical Quantitative Study',
      template = 'Nature Portfolio Academic Manuscript',
      citationStyle = 'APA 7th Edition',
      activeSections = {},
      contentOptions = {},
      customSections = [],
      abstract = '',
      keywords = [],
      introduction = '',
      problemStatement = '',
      researchAim = '',
      literatureReview = '',
      researchGap = '',
      objectives = '',
      researchQuestions = '',
      hypotheses = '',
      materialsMethods = '',
      edaNarrative = '',
      mlNarrative = '',
      datasetDescription = '',
      datasetsTable = [],
      sampleCharacteristicsTable = [],
      variableDictionaryTable = [],
      statisticalAnalysis = [],
      results = '',
      figures = [],
      mlModels = [],
      discussion = '',
      limitations = '',
      conclusion = '',
      references = [],
      validationSummary = null,
    } = body;

    const isEnabled = (secId: string) => {
      if (activeSections && typeof activeSections[secId] === 'boolean') {
        return activeSections[secId];
      }
      return true;
    };

    const optEnabled = (key: string) => {
      if (contentOptions && typeof contentOptions[key] === 'boolean') {
        return contentOptions[key];
      }
      return true;
    };

    const enabledCustomSections: any[] = Array.isArray(customSections)
      ? customSections.filter((s: any) => s && s.enabled !== false && (s.title || s.content))
      : [];

    const createHeading1 = (text: string) =>
      new Paragraph({
        text,
        heading: HeadingLevel.HEADING_1,
        spacing: { before: 320, after: 120 },
      });

    const createHeading2 = (text: string) =>
      new Paragraph({
        text,
        heading: HeadingLevel.HEADING_2,
        spacing: { before: 240, after: 100 },
      });

    const createParagraphs = (content: string) => {
      const paragraphs = (content || 'Not specified.')
        .split('\n')
        .map((p) => p.trim())
        .filter(Boolean);

      return paragraphs.map(
        (text) =>
          new Paragraph({
            children: [
              new TextRun({
                text,
                size: 21,
                font: 'Calibri',
              }),
            ],
            spacing: { after: 120, line: 340 },
          })
      );
    };

    const createTable = (headers: string[], rows: (string | number)[][]) => {
      const headerRow = new TableRow({
        tableHeader: true,
        children: headers.map(
          (h) =>
            new TableCell({
              shading: { fill: 'F2F2F2', type: ShadingType.CLEAR },
              children: [
                new Paragraph({
                  children: [new TextRun({ text: h, bold: true, size: 18, font: 'Calibri' })],
                  spacing: { before: 70, after: 70 },
                }),
              ],
            })
        ),
      });

      const dataRows = rows.map(
        (r) =>
          new TableRow({
            children: r.map(
              (c) =>
                new TableCell({
                  children: [
                    new Paragraph({
                      children: [
                        new TextRun({
                          text: String(c !== undefined && c !== null ? c : '—'),
                          size: 18,
                          font: 'Calibri',
                        }),
                      ],
                      spacing: { before: 55, after: 55 },
                    }),
                  ],
                })
            ),
          })
      );

      return new Table({
        width: { size: 100, type: WidthType.PERCENTAGE },
        rows: [headerRow, ...dataRows],
      });
    };

    const children: (Paragraph | Table)[] = [];

    // 1. Title Page (Monochrome Academic Manuscript Title Page)
    if (isEnabled('titlePage')) {
      const resolvedStructured: AuthorInput[] =
        Array.isArray(structuredAuthors)
          ? structuredAuthors
          : authors && !isGenericPlaceholderAuthorValue(authors)
          ? [
              {
                fullName: authors,
                department:
                  affiliation && !isGenericPlaceholderAuthorValue(affiliation)
                    ? affiliation
                    : '',
                email: correspondingAuthor?.email || '',
                isCorresponding: Boolean(correspondingAuthor?.email || correspondingAuthor?.name),
              },
            ]
          : [];

      const formattedAuthors = formatAuthorAffiliations(resolvedStructured, {
        showEmail: showAuthorEmail,
      });

      children.push(
        new Paragraph({
          text: title,
          heading: HeadingLevel.TITLE,
          alignment: AlignmentType.CENTER,
          spacing: { before: 200, after: 140 },
        })
      );

      if (formattedAuthors.hasAuthors) {
        formattedAuthors.authorBlocks.forEach((block, blockIdx) => {
          const isLastBlock = blockIdx === formattedAuthors.authorBlocks.length - 1;
          block.lines.forEach((line, lineIdx) => {
            const isLastLine = lineIdx === block.lines.length - 1;
            const afterSpacing = isLastLine ? (isLastBlock ? 180 : 120) : 35;

            if (line.key === 'fullName') {
              const nameRuns: TextRun[] = [
                new TextRun({ text: block.fullName, bold: true, size: 22, color: '0A0A0A', font: 'Calibri' }),
              ];
              if (block.isCorresponding) {
                nameRuns.push(
                  new TextRun({
                    text: ' * (Corresponding Author)',
                    size: 19,
                    color: '525252',
                    font: 'Calibri',
                  })
                );
              }
              children.push(
                new Paragraph({
                  alignment: AlignmentType.CENTER,
                  children: nameRuns,
                  spacing: { after: afterSpacing },
                })
              );
            } else {
              children.push(
                new Paragraph({
                  alignment: AlignmentType.CENTER,
                  children: [
                    new TextRun({
                      text: line.value,
                      italics: line.key === 'department',
                      size: line.key === 'email' ? 18 : 19,
                      color: line.key === 'email' ? '525252' : '333333',
                      font: 'Calibri',
                    }),
                  ],
                  spacing: { after: afterSpacing },
                })
              );
            }
          });
        });
      } else {
        children.push(
          new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [
              new TextRun({
                text: 'Author & Department Information: Not configured (exported with missing-author warning).',
                italics: true,
                size: 18,
                color: '666666',
                font: 'Calibri',
              }),
            ],
            spacing: { after: 140 },
          })
        );
      }

      children.push(
        new Paragraph({
          children: [
            new TextRun({ text: `Category: ${researchCategory} • Design: ${studyDesign}\n`, size: 18, color: '555555' }),
            new TextRun({ text: `Format: ${template} • Citation Style: ${citationStyle} • Project: ${projectId}`, size: 18, color: '555555' }),
          ],
          spacing: { after: 260 },
        })
      );
    }

    // 2. Abstract & Keywords
    if (isEnabled('abstract')) {
      children.push(createHeading1('EXECUTIVE ABSTRACT'), ...createParagraphs(abstract));
    }

    if (isEnabled('keywords') && keywords.length > 0) {
      children.push(
        new Paragraph({
          children: [
            new TextRun({ text: 'Keywords: ', bold: true, size: 20 }),
            new TextRun({ text: keywords.join('; '), italics: true, size: 20 }),
          ],
          spacing: { after: 200 },
        })
      );
    }

    // 3. List of Figures, List of Tables & Abbreviations
    if (isEnabled('tableOfContents')) {
      children.push(createHeading1('LIST OF FIGURES & ABBREVIATIONS'));
      if (figures.length > 0) {
        figures.forEach((f: any, idx: number) => {
          children.push(
            new Paragraph({
              children: [new TextRun({ text: `Figure ${f.figureNumber || idx + 1}. ${f.title}`, size: 19 })],
              spacing: { after: 60 },
            })
          );
        });
      }
      children.push(
        new Paragraph({
          children: [
            new TextRun({ text: 'Abbreviations: ', bold: true, size: 19 }),
            new TextRun({
              text: 'AUC (Area Under Curve), CI (Confidence Interval), FPR (False Positive Rate), IQR (Interquartile Range), KDE (Kernel Density Estimate), ML (Machine Learning), OLS (Ordinary Least Squares), PCA (Principal Component Analysis), SD (Standard Deviation), SEM (Standard Error of the Mean), TPR (True Positive Rate).',
              size: 19,
            }),
          ],
          spacing: { before: 100, after: 200 },
        })
      );
    }

    // Chapter 1: Introduction, Problem Statement, Aim, Objectives, Hypotheses
    if (isEnabled('introduction')) {
      children.push(createHeading1('CHAPTER 1: INTRODUCTION, PROBLEM STATEMENT & HYPOTHESES'));
      children.push(...createParagraphs(introduction));
      if (problemStatement) {
        children.push(createHeading2('1.2 Problem Statement'), ...createParagraphs(problemStatement));
      }
      if (optEnabled('includeObjectivesAndHypotheses')) {
        if (researchAim) {
          children.push(createHeading2('1.3 Research Aim & Gap'), ...createParagraphs(researchAim));
          if (researchGap) children.push(...createParagraphs(researchGap));
        } else if (researchGap) {
          children.push(createHeading2('1.3 Research Gap'), ...createParagraphs(researchGap));
        }
        if (objectives) {
          children.push(createHeading2('1.4 Research Objectives'), ...createParagraphs(objectives));
        }
        if (researchQuestions || hypotheses) {
          children.push(
            createHeading2('1.5 Research Questions & Statistical Hypotheses'),
            ...(researchQuestions ? createParagraphs(researchQuestions) : []),
            ...(hypotheses ? createParagraphs(hypotheses) : [])
          );
        }
      }
    }

    // Chapter 2: Literature Review
    if (isEnabled('literatureReview')) {
      children.push(createHeading1('CHAPTER 2: LITERATURE REVIEW & PRIOR WORK'), ...createParagraphs(literatureReview));
    }

    // Chapter 3: Materials & Methods
    if (isEnabled('materialsMethods')) {
      children.push(createHeading1('CHAPTER 3: MATERIALS & METHODS'), ...createParagraphs(materialsMethods));
      if (datasetDescription) children.push(...createParagraphs(datasetDescription));
      if (datasetsTable.length > 0 && optEnabled('includeDatasetQualityTable')) {
        children.push(
          createHeading2('Table 3.1: Active Dataset Provenance & Integrity'),
          createTable(
            ['Dataset Name', 'Rows (N)', 'Cols (p)', 'Missing Rate', 'Duplicates', 'Outliers', 'Quality Score'],
            datasetsTable.map((d: any) => [d.name, d.rows, d.cols, d.missing, d.duplicates ?? 0, d.outliers, d.score])
          ),
          new Paragraph({ text: '', spacing: { after: 160 } })
        );
      }
    }

    // Chapter 4: Exploratory Data Analysis (Narrative, Table 1, Table 2 & Statistical Tests)
    if (isEnabled('sampleCharacteristics') || isEnabled('variableDictionary') || isEnabled('statisticalAnalysis')) {
      children.push(createHeading1('CHAPTER 4: EXPLORATORY DATA ANALYSIS & STATISTICAL FINDINGS'));
      if (edaNarrative) {
        children.push(...createParagraphs(edaNarrative));
      }
      if (isEnabled('sampleCharacteristics') && sampleCharacteristicsTable.length > 0) {
        children.push(
          createHeading2('Table 4.1: Baseline Descriptive Characteristics'),
          createTable(
            ['Variable', 'Type', 'Central Tendency', 'Dispersion', 'Range / Classes', 'Missing'],
            sampleCharacteristicsTable.map((row: any) => [
              row.variable,
              row.type,
              row.summary,
              row.dispersion,
              row.rangeOrCategories,
              row.missing,
            ])
          ),
          new Paragraph({ text: '', spacing: { after: 180 } })
        );
      }
      if (isEnabled('variableDictionary') && variableDictionaryTable.length > 0) {
        children.push(
          createHeading2('Table 4.2: Complete Variable Dictionary'),
          createTable(
            ['Variable Name', 'Type', 'Role', 'Missing', 'Domain / Range', 'Description'],
            variableDictionaryTable.map((row: any) => [
              row.name,
              row.type,
              row.role,
              row.missingRate,
              row.domainOrRange,
              row.description,
            ])
          ),
          new Paragraph({ text: '', spacing: { after: 180 } })
        );
      }
    }

    // Statistical Hypothesis Tests (Subsection 4.3)
    if (isEnabled('statisticalAnalysis')) {
      children.push(createHeading2('4.3 Empirical Statistical Hypothesis Testing'));
      if (statisticalAnalysis.length > 0) {
        statisticalAnalysis.forEach((a: any, idx: number) => {
          children.push(createHeading2(`Analysis 5.${idx + 1}: ${a.title}`));
          if (a.apaString) {
            children.push(...createParagraphs(`Result: "${a.apaString}"`));
          }
          if (a.interpretation && optEnabled('includeStatInterpretations')) {
            children.push(...createParagraphs(`Interpretation: ${a.interpretation}`));
          }
          if (a.statsGrid?.length > 0) {
            children.push(
              createTable(
                ['Statistical Metric', 'Value'],
                a.statsGrid.map((g: any) => [g.label, g.value])
              ),
              new Paragraph({ text: '', spacing: { after: 140 } })
            );
          }
        });
      } else {
        children.push(...createParagraphs('No statistical hypothesis tests attached to active dataset.'));
      }
    }

    // Chapter 5: Machine Learning Results & Diagnostics
    if (isEnabled('mlDiagnostics')) {
      children.push(createHeading1('CHAPTER 5: MACHINE LEARNING RESULTS & HOLDOUT EVALUATION'));
      if (mlNarrative) {
        children.push(...createParagraphs(mlNarrative));
      }
      if (mlModels.length > 0) {
        // Model Comparison Table
        children.push(
          createHeading2(`Table 5.1: Machine Learning Benchmark Comparison (${mlModels.length} Model(s))`),
          createTable(
            ['Model', 'Target', 'Accuracy / R2', 'Precision', 'Recall', 'F1 / RMSE', 'ROC-AUC / MAE'],
            mlModels.map((m: any) => {
              const mt = m.metrics || {};
              return [
                m.name,
                m.target || '—',
                typeof mt.accuracy === 'number'
                  ? `${(mt.accuracy * 100).toFixed(1)}%`
                  : typeof mt.r2 === 'number'
                    ? `R2=${mt.r2.toFixed(3)}`
                    : '—',
                typeof mt.precision === 'number' ? mt.precision.toFixed(3) : '—',
                typeof mt.recall === 'number' ? mt.recall.toFixed(3) : '—',
                typeof mt.f1Score === 'number'
                  ? mt.f1Score.toFixed(3)
                  : typeof mt.rmse === 'number'
                    ? mt.rmse.toFixed(3)
                    : '—',
                typeof mt.rocAuc === 'number'
                  ? mt.rocAuc.toFixed(3)
                  : typeof mt.mae === 'number'
                    ? mt.mae.toFixed(3)
                    : '—',
              ];
            })
          ),
          new Paragraph({ text: '', spacing: { after: 140 } })
        );
        mlModels.forEach((m: any, idx: number) => {
          children.push(
            createHeading2(`Model 5.${idx + 1}: ${m.name}`),
            ...createParagraphs(
              `Algorithm: ${m.algorithm?.toUpperCase()} | Task: ${m.taskType?.toUpperCase()} | Target Variable: ${m.target} | Holdout N = ${m.metrics?.confusionMatrix?.total ?? '—'}`
            )
          );
          const clsRep = m.metrics?.classificationReport;
          if (clsRep && Array.isArray(clsRep.perClass) && clsRep.perClass.length > 0) {
            children.push(
              createHeading2(`Classification Report — ${m.name}`),
              createTable(
                ['Class Label', 'Precision', 'Recall', 'F1-Score', 'Support'],
                [
                  ...clsRep.perClass.map((c: any) => [
                    String(c.label),
                    typeof c.precision === 'number' ? c.precision.toFixed(3) : '—',
                    typeof c.recall === 'number' ? c.recall.toFixed(3) : '—',
                    typeof c.f1Score === 'number' ? c.f1Score.toFixed(3) : '—',
                    String(c.support ?? '—'),
                  ]),
                  ...(clsRep.weightedAvg
                    ? [[
                        'Weighted Avg',
                        typeof clsRep.weightedAvg.precision === 'number' ? clsRep.weightedAvg.precision.toFixed(3) : '—',
                        typeof clsRep.weightedAvg.recall === 'number' ? clsRep.weightedAvg.recall.toFixed(3) : '—',
                        typeof clsRep.weightedAvg.f1Score === 'number' ? clsRep.weightedAvg.f1Score.toFixed(3) : '—',
                        String(clsRep.weightedAvg.support ?? '—'),
                      ]]
                    : []),
                ]
              ),
              new Paragraph({ text: '', spacing: { after: 120 } })
            );
          }

          const excludedKeys = new Set([
            'confusionMatrix',
            'rocCurve',
            'prCurve',
            'learningCurve',
            'testPredictions',
            'crossValidation',
            'targetColumn',
          ]);
          const metricPairs: [string, any][] = Object.entries(m.metrics || {}).filter(
            ([k, v]) => !excludedKeys.has(k) && v !== null && v !== undefined && (typeof v === 'number' || typeof v === 'string') && (typeof v !== 'number' || Number.isFinite(v))
          );
          if (metricPairs.length > 0) {
            children.push(
              createTable(
                ['Evaluation Metric', 'Holdout Test Score'],
                metricPairs.map(([k, v]) => [
                  k.toUpperCase(),
                  typeof v === 'number'
                    ? k === 'accuracy' || k === 'balancedAccuracy'
                      ? `${(v * 100).toFixed(1)}%`
                      : v.toFixed(3)
                    : String(v),
                ])
              ),
              new Paragraph({ text: '', spacing: { after: 120 } })
            );
          }

          if (optEnabled('includeMlPlots') && m.metrics?.confusionMatrix?.matrix && Array.isArray(m.metrics.confusionMatrix.labels)) {
            const labels: string[] = m.metrics.confusionMatrix.labels || ['Neg', 'Pos'];
            const mat: number[][] = m.metrics.confusionMatrix.matrix;
            const total = m.metrics.confusionMatrix.total || 1;
            children.push(
              createTable(
                ['Actual \\ Predicted', ...labels.map((l: string) => `Pred: ${l}`), 'Total'],
                labels.map((lbl: string, rIdx: number) => {
                  const rowSum = (mat[rIdx] || []).reduce((a, b) => a + b, 0) || 1;
                  return [
                    `Actual: ${lbl}`,
                    ...labels.map((_: string, cIdx: number) => {
                      const c = mat[rIdx]?.[cIdx] ?? 0;
                      return labels.length > 5
                        ? `${c} (${Math.round((c / rowSum) * 100)}%)`
                        : `${c} (${Math.round((c / rowSum) * 100)}% row, ${Math.round((c / total) * 100)}% tot)`;
                    }),
                    rowSum,
                  ];
                })
              ),
              new Paragraph({ text: '', spacing: { after: 120 } })
            );
          }

          if (optEnabled('includeMlFeatureImportance') && Array.isArray(m.topFeatures) && m.topFeatures.length > 0) {
            children.push(
              createTable(
                ['Top Predictor Feature', 'Relative Weight'],
                m.topFeatures.map((f: any) => [f.feature, f.importance])
              ),
              new Paragraph({ text: '', spacing: { after: 160 } })
            );
          }

          if (optEnabled('includeMlPlots')) {
            const embedMlImg = (pngUrl: string | undefined, cap: string) => {
              const buf = dataUrlToBuffer(pngUrl);
              if (!buf) return;
              children.push(
                new Paragraph({
                  alignment: AlignmentType.CENTER,
                  children: [
                    new ImageRun({
                      type: 'png',
                      data: buf,
                      transformation: { width: 420, height: 310 },
                    }),
                  ],
                  spacing: { before: 80, after: 40 },
                }),
                new Paragraph({
                  alignment: AlignmentType.CENTER,
                  children: [new TextRun({ text: cap, italics: true, size: 17, color: '525252' })],
                  spacing: { after: 140 },
                })
              );
            };
            embedMlImg(m.rocPng, `Diagnostic Plot — ${m.name}`);
            embedMlImg(m.cmPng, `Confusion Matrix Heatmap — ${m.name}`);
          }
        });
      } else {
        children.push(...createParagraphs('No ML models selected for the active dataset.'));
      }
    }

    // 5.3 Validated Scientific Figures
    if (isEnabled('figures')) {
      children.push(createHeading2('5.3 Embedded Scientific Figure Gallery'));
      if (results) children.push(...createParagraphs(results));
      if (figures.length > 0) {
        figures.forEach((fig: any, idx: number) => {
          const figNum = fig.figureNumber || idx + 1;
          children.push(createHeading2(`Figure ${figNum}. ${fig.title}`));

          const imgBuf = dataUrlToBuffer(fig.pngDataUrl);
          if (imgBuf) {
            const wPx = 540;
            const hPx = Math.round(wPx * ((fig.height || 420) / (fig.width || 620)));
            children.push(
              new Paragraph({
                alignment: AlignmentType.CENTER,
                children: [
                  new ImageRun({
                    type: 'png',
                    data: imgBuf,
                    transformation: { width: wPx, height: hPx },
                  }),
                ],
                spacing: { before: 80, after: 80 },
              })
            );
          }

          if (optEnabled('includeFigureCaptions')) {
            children.push(
              new Paragraph({
                children: [
                  new TextRun({ text: `Figure ${figNum}. `, bold: true, size: 19 }),
                  new TextRun({ text: fig.caption || fig.title, italics: true, size: 19 }),
                ],
                spacing: { after: 200 },
              })
            );
          }
        });
      } else {
        children.push(...createParagraphs('No validated saved Figure Studio figures included.'));
      }
    }

    // Custom Sections after results
    enabledCustomSections
      .filter((s: any) => s.placement !== 'before_references')
      .forEach((s: any) => {
        children.push(createHeading1(String(s.title || 'CUSTOM SECTION').toUpperCase()), ...createParagraphs(s.content));
      });

    // Chapter 6 & 7: Discussion, Limitations, Conclusion
    if (isEnabled('discussion')) {
      children.push(
        createHeading1('CHAPTER 6: DISCUSSION & LIMITATIONS'),
        ...createParagraphs(discussion),
        ...(limitations ? [createHeading2('6.2 Methodological Limitations'), ...createParagraphs(limitations)] : [])
      );
    }

    if (isEnabled('conclusion')) {
      children.push(createHeading1('CHAPTER 7: CONCLUSION & FUTURE SCOPE'), ...createParagraphs(conclusion));
    }

    // Custom Sections before references
    enabledCustomSections
      .filter((s: any) => s.placement === 'before_references')
      .forEach((s: any) => {
        children.push(createHeading1(String(s.title || 'CUSTOM SECTION').toUpperCase()), ...createParagraphs(s.content));
      });

    // References & Appendices
    if (isEnabled('references')) {
      children.push(createHeading1('REFERENCES'));
      if (references.length > 0) {
        references.forEach((refStr: string) => {
          children.push(
            new Paragraph({
              children: [new TextRun({ text: refStr, size: 19, font: 'Calibri' })],
              spacing: { after: 90, line: 300 },
            })
          );
        });
      } else {
        children.push(...createParagraphs('No references supplied.'));
      }
    }

    if (isEnabled('appendices')) {
      children.push(
        createHeading1('APPENDICES & REPRODUCIBILITY STATEMENT'),
        createTable(
          ['Parameter', 'Verified Specification'],
          [
            ['Figure Renderer Version', 'ResearchMate Shared Figure Engine v2.0.0'],
            ['Deterministic Seed', '42'],
            ['Included Validated Figures', String(figures.length)],
            ['Validation Status', validationSummary?.overallReadyForExport ? 'Passed Consistency Audit' : 'Contains Warnings'],
          ]
        )
      );
    }

    const doc = new Document({
      sections: [{ properties: {}, children }],
    });

    const buffer = await Packer.toBuffer(doc);

    return new Response(new Uint8Array(buffer), {
      status: 200,
      headers: {
        'Content-Type': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'Content-Disposition': `attachment; filename="${title.replace(/[^a-zA-Z0-9_-]/g, '_')}_Publication_Manuscript.docx"`,
      },
    });
  } catch (error: any) {
    console.error('Error generating DOCX:', error);
    return NextResponse.json({ error: error.message || 'DOCX generation failed' }, { status: 500 });
  }
}
