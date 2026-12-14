import OpenAI from 'openai';
import prisma from '@/lib/db';
import {
  checkOllamaStatus,
  generateOfflineScientificInsight,
  getOpenAIConfig,
  getProviderCredentials,
  queryLocalOllama,
  RuntimeAIConfigOverrides,
} from '@/lib/scientific-inference';
import { OperatingMode, QueryRoute, RoutingDecision } from '@/lib/ai-router';
import { searchDocumentsHybrid, RetrievedDocumentPassage } from '@/lib/document-engine';
import {
  inspectActiveDatasetTool,
  runDatasetCorrelationTool,
  runDatasetStatisticalTestTool,
  evaluateOrTrainMlTool,
  DatasetToolExecution,
} from '@/lib/dataset-tools';

export interface SourceCitation {
  kind: 'web' | 'document' | 'dataset' | 'general';
  title: string;
  url?: string;
  publishedDate?: string;
  location?: string;
  snippet?: string;
}

export interface StreamEventPayload {
  type:
    | 'meta'
    | 'status'
    | 'delta'
    | 'citation'
    | 'tool_result'
    | 'done'
    | 'error';
  [key: string]: any;
}

export interface RunGptSolParams {
  prompt: string;
  mode: OperatingMode;
  routing: RoutingDecision;
  projectId?: string | null;
  datasetId?: string | null;
  documentIds?: string[];
  history: { role: 'user' | 'assistant'; content: string }[];
  previousResponseId?: string | null;
  configOverride?: RuntimeAIConfigOverrides;
  signal?: AbortSignal;
  onEvent: (event: StreamEventPayload) => void;
}

const GROQ_FALLBACK_MODELS = [
  'openai/gpt-oss-120b',
  'openai/gpt-oss-20b',
  'llama-3.3-70b-versatile',
  'llama-3.1-8b-instant',
];

/**
 * Verifies active AI model identifier strictly from configuration.
 */
export function getVerifiedModelId(): string {
  const { model } = getOpenAIConfig();
  return model || 'openai/gpt-oss-120b';
}

function getFunctionDefinitions(hasDataset: boolean, hasDocuments: boolean) {
  const defs: {
    name: string;
    description: string;
    parameters: Record<string, any>;
  }[] = [];

  if (hasDocuments) {
    defs.push({
      name: 'search_uploaded_documents',
      description:
        'Search uploaded PDF, DOCX, DOC, TXT, MD, CSV, XLSX, XLS, and JSON documents for passages, pages, or tables.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Search query including page numbers or table keywords if asked.' },
          topK: { type: 'number', description: 'Number of top passages to retrieve (default 6).' },
        },
        required: ['query'],
      },
    });
  }

  if (hasDataset) {
    defs.push(
      {
        name: 'inspect_active_dataset',
        description:
          'Inspect actual dataset dimensions, missing values by column, duplicate rows, outliers, numerical stats, and class distributions.',
        parameters: {
          type: 'object',
          properties: {},
        },
      },
      {
        name: 'compute_correlation_analysis',
        description: 'Compute real Pearson or Spearman correlations on active numerical dataset columns.',
        parameters: {
          type: 'object',
          properties: {
            colA: { type: 'string' },
            colB: { type: 'string' },
            method: { type: 'string', enum: ['pearson', 'spearman'] },
          },
        },
      },
      {
        name: 'run_statistical_test',
        description:
          'Execute real hypothesis testing (ttest_ind, anova_oneway, mann_whitney, chi_square, linear_regression, descriptive) on actual dataset columns.',
        parameters: {
          type: 'object',
          properties: {
            testType: {
              type: 'string',
              enum: ['descriptive', 'ttest_ind', 'anova_oneway', 'mann_whitney', 'chi_square', 'linear_regression'],
            },
            column: { type: 'string' },
            groupOrSecondColumn: { type: 'string' },
          },
          required: ['testType', 'column'],
        },
      },
      {
        name: 'evaluate_or_train_ml_model',
        description:
          'Inspect trained ML models (confusion matrix, ROC-AUC, feature importance) or train/benchmark models (logistic_regression, decision_tree, random_forest, knn, svm, naive_bayes) on the real dataset.',
        parameters: {
          type: 'object',
          properties: {
            action: { type: 'string', enum: ['inspect_saved', 'train_model', 'benchmark_models'] },
            algorithm: {
              type: 'string',
              enum: ['logistic_regression', 'decision_tree', 'random_forest', 'knn', 'svm', 'naive_bayes'],
            },
            targetColumn: { type: 'string' },
          },
          required: ['action'],
        },
      }
    );
  }

  return defs;
}

function buildResponsesTools(hasDataset: boolean, hasDocuments: boolean): OpenAI.Responses.Tool[] {
  return getFunctionDefinitions(hasDataset, hasDocuments).map((d) => ({
    type: 'function' as const,
    name: d.name,
    description: d.description,
    strict: false,
    parameters: d.parameters,
  }));
}

function buildChatCompletionTools(hasDataset: boolean, hasDocuments: boolean): OpenAI.Chat.Completions.ChatCompletionTool[] {
  return getFunctionDefinitions(hasDataset, hasDocuments).map((d) => ({
    type: 'function' as const,
    function: {
      name: d.name,
      description: d.description,
      parameters: d.parameters,
    },
  }));
}

async function gatherProjectSnapshot(projectId?: string | null, datasetId?: string | null) {
  if (!projectId) return null;

  const projectBase = await prisma.project.findUnique({
    where: { id: projectId },
    include: {
      datasets: { orderBy: { createdAt: 'desc' } },
      reports: { orderBy: { updatedAt: 'desc' }, take: 3 },
      documents: { orderBy: { createdAt: 'desc' }, take: 10 },
    },
  });

  if (!projectBase) return null;

  const activeDs =
    (datasetId ? projectBase.datasets.find((d) => d.id === datasetId) : null) || projectBase.datasets[0] || null;
  const dsScope = activeDs ? { datasetId: activeDs.id } : {};

  const [analyses, mlModels, figures] = await Promise.all([
    prisma.statisticalAnalysis.findMany({
      where: { projectId, ...dsScope },
      orderBy: { createdAt: 'desc' },
      take: 6,
    }),
    prisma.mlModel.findMany({
      where: { projectId, ...dsScope },
      orderBy: { createdAt: 'desc' },
      take: 5,
    }),
    prisma.scientificFigure.findMany({
      where: { projectId, ...dsScope },
      orderBy: { updatedAt: 'desc' },
      take: 6,
    }),
  ]);

  const project = {
    ...projectBase,
    analyses,
    mlModels,
    figures,
  };

  return { project, activeDs };
}

async function executeResearchMateToolCall(params: {
  name: string;
  args: Record<string, any>;
  prompt: string;
  projectId?: string | null;
  datasetId?: string | null;
  documentIds?: string[];
  precomputedTools: DatasetToolExecution[];
  onEvent: (event: StreamEventPayload) => void;
}): Promise<any> {
  const { name, args, prompt, projectId, datasetId, documentIds, precomputedTools, onEvent } = params;

  onEvent({ type: 'status', phase: 'tool_call', message: `Executing tool: ${name}...` });

  if (name === 'search_uploaded_documents') {
    const sr = await searchDocumentsHybrid({
      query: String(args.query || prompt),
      projectId,
      documentIds,
      topK: Number(args.topK || 6),
    });
    return sr.passages.map((p) => ({
      citation: p.citationLabel,
      score: p.score,
      content: p.content,
    }));
  }

  if (name === 'inspect_active_dataset' && projectId) {
    const res = await inspectActiveDatasetTool(projectId, datasetId || undefined);
    precomputedTools.push(res);
    onEvent({ type: 'tool_result', tool: res.tool, summary: res.summary });
    return res.data;
  }

  if (name === 'compute_correlation_analysis' && projectId) {
    const res = await runDatasetCorrelationTool(
      projectId,
      datasetId || undefined,
      args.colA,
      args.colB,
      args.method || 'pearson'
    );
    precomputedTools.push(res);
    onEvent({ type: 'tool_result', tool: res.tool, summary: res.summary });
    return res.data;
  }

  if (name === 'run_statistical_test' && projectId) {
    const res = await runDatasetStatisticalTestTool({
      projectId,
      datasetId: datasetId || undefined,
      testType: args.testType,
      column: args.column,
      groupOrSecondColumn: args.groupOrSecondColumn,
    });
    precomputedTools.push(res);
    onEvent({ type: 'tool_result', tool: res.tool, summary: res.summary });
    return res.data;
  }

  if (name === 'evaluate_or_train_ml_model' && projectId) {
    const res = await evaluateOrTrainMlTool({
      projectId,
      datasetId: datasetId || undefined,
      action: args.action || 'inspect_saved',
      algorithm: args.algorithm,
      targetColumn: args.targetColumn,
    });
    precomputedTools.push(res);
    onEvent({ type: 'tool_result', tool: res.tool, summary: res.summary });
    return res.data;
  }

  return { error: `Unknown or unlinked tool: ${name}` };
}

function buildInstructions(params: {
  routing: RoutingDecision;
  projectSnapshot: Awaited<ReturnType<typeof gatherProjectSnapshot>>;
  retrievedPassages: RetrievedDocumentPassage[];
  precomputedTools: DatasetToolExecution[];
  providerLabel: string;
  modelId: string;
}): string {
  const { routing, projectSnapshot, retrievedPassages, precomputedTools, providerLabel, modelId } = params;

  const sourceDiscipline = `SOURCE & FORMATTING RULES:
1. When referencing evidence, cite clearly:
   - [Uploaded Document - <filename>, Page <n>] for uploaded file excerpts
   - [Internet Source - <Title> (<URL>)] for web search findings
   - [Dataset Calculation - Actual Results] for verified dataset/ML numbers
   - [General AI Knowledge] for domain concepts
2. NEVER fabricate numbers, p-values, ROC-AUC scores, dates, citations, or URLs. If unknown, state clearly.
3. Format using clean GitHub Flavored Markdown, structured tables, KaTeX math ($...$ inline, $$...$$ block), and language-tagged fenced code blocks.`;

  if (routing.mode === 'general' && routing.route === 'general') {
    return `You are ResearchMate AI powered by ${providerLabel} (${modelId}), acting as a helpful, accurate general-purpose AI assistant.
Answer any user question or doubt clearly across science, coding, engineering, mathematics, medicine, economics, writing, history, and everyday problem solving.
Give direct, well-structured answers with practical examples when helpful. Do not force dataset framing onto general questions.
${sourceDiscipline}`;
  }

  if (routing.mode === 'web_search' || routing.route === 'web_search') {
    return `You are ResearchMate AI Web Search Engine powered by ${providerLabel} (${modelId}).
Execute internet search via the browser_search tool to verify current facts, papers, and updates. Compare authoritative findings, include dates where available, and cite source URLs as clickable Markdown links.
${sourceDiscipline}`;
  }

  const parts: string[] = [
    `You are ResearchMate AI Research Scientist powered by ${providerLabel} (${modelId}).`,
    `Active Route: ${routing.route.toUpperCase()} (${routing.reason})`,
  ];

  if (routing.route === 'mixed') {
    parts.push(`REQUIRED SECTIONS FOR MIXED QUESTIONS:
## 1. Information from Uploaded Research
(Strict findings from uploaded files / dataset calculations.)

## 2. External Information and Comparison
(Live internet search comparison with clickable source links.)`);
  } else if (routing.route === 'document') {
    parts.push(`DOCUMENT GROUNDING RULE:
Answer primarily from retrieved document passages below, citing filenames, page numbers, sheets, or tables. If absent, say:
"I could not find this information in your uploaded report. I can answer using general knowledge or search external sources."`);
  } else if (routing.route === 'dataset') {
    parts.push(`DATASET COMPUTATION RULE:
Use ONLY the exact numbers returned by dataset inspection, statistical tests, and ML evaluation tools.`);
  }

  if (projectSnapshot) {
    const { project, activeDs } = projectSnapshot;
    parts.push(`\n=== ACTIVE PROJECT ===
Project: "${project.title}" | Field: ${project.fieldOfStudy} | Journal: ${project.targetJournal}`);
    if (activeDs) {
      parts.push(`Active Dataset: "${activeDs.name}" (${activeDs.rowCount} rows × ${activeDs.columnCount} cols)`);
    }
    if (project.analyses.length > 0) {
      parts.push(
        `Saved Analyses (${project.analyses.length}): ` +
          project.analyses.map((a: any) => `${a.title} (${a.analysisType})`).join('; ')
      );
    }
    if (project.mlModels.length > 0) {
      parts.push(
        `Saved ML Models (${project.mlModels.length}):\n` +
          project.mlModels
            .map((m: any) => `- ${m.name} [${m.algorithm}, target=${m.targetColumn}]: ${m.metrics.slice(0, 350)}`)
            .join('\n')
      );
    }
  }

  if (retrievedPassages.length > 0) {
    parts.push(
      `\n=== RETRIEVED UPLOADED DOCUMENT PASSAGES (${retrievedPassages.length}) ===\n` +
        retrievedPassages
          .map((p, idx) => `--- Passage ${idx + 1} ${p.citationLabel} (Relevance: ${p.score}) ---\n${p.content.slice(0, 900)}`)
          .join('\n\n')
    );
  } else if (routing.useDocuments) {
    parts.push(`\n=== UPLOADED DOCUMENTS ===\nNo matching passages found in uploaded documents for this query.`);
  }

  if (precomputedTools.length > 0) {
    parts.push(
      `\n=== REAL DATASET & ML ENGINE COMPUTATIONS ===\n` +
        precomputedTools
          .map((t) => `[Tool: ${t.tool}] ${t.summary}\nData: ${JSON.stringify(t.data).slice(0, 2200)}`)
          .join('\n\n')
    );
  }

  parts.push(`\n${sourceDiscipline}`);
  return parts.join('\n');
}

function compactHistory(history: { role: 'user' | 'assistant'; content: string }[]) {
  return history.slice(-8).map((msg) => ({
    role: msg.role,
    content: msg.role === 'assistant' && msg.content.length > 1000 ? `${msg.content.slice(0, 1000)}\n...(truncated)` : msg.content,
  }));
}

/**
 * Executes streaming Chat Completions against Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)
 * with native browser_search web retrieval, function tools, and automatic rate-limit failover across Groq models.
 */
async function runGroqStreamingChat(params: {
  apiKey: string;
  baseURL: string;
  primaryModel: string;
  prompt: string;
  routing: RoutingDecision;
  instructions: string;
  history: { role: 'user' | 'assistant'; content: string }[];
  hasDataset: boolean;
  hasDocuments: boolean;
  projectId?: string | null;
  datasetId?: string | null;
  documentIds?: string[];
  precomputedTools: DatasetToolExecution[];
  sources: SourceCitation[];
  signal?: AbortSignal;
  onEvent: (event: StreamEventPayload) => void;
}) {
  const {
    apiKey,
    baseURL,
    primaryModel,
    prompt,
    routing,
    instructions,
    history,
    hasDataset,
    hasDocuments,
    projectId,
    datasetId,
    documentIds,
    precomputedTools,
    sources,
    signal,
    onEvent,
  } = params;

  const client = new OpenAI({
    apiKey,
    baseURL,
    timeout: 45000,
    maxRetries: 1,
  });

  const candidateModels = [
    primaryModel,
    ...GROQ_FALLBACK_MODELS.filter((m) => m !== primaryModel),
  ];

  const compactHist = compactHistory(history);
  let lastErr: any = null;

  for (let mIdx = 0; mIdx < candidateModels.length; mIdx++) {
    const modelToUse = candidateModels[mIdx];
    const isOssModel = modelToUse.startsWith('openai/gpt-oss');

    const baseMessages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
      { role: 'system', content: instructions },
      ...compactHist.map((h) => ({ role: h.role, content: h.content })),
      { role: 'user', content: prompt },
    ];

    const attemptWithTools = async (allowBrowserSearch: boolean) => {
      const messages = [...baseMessages];
      const chatTools: any[] = [];
      if (routing.useWebSearch && isOssModel && allowBrowserSearch) {
        chatTools.push({ type: 'browser_search' });
      } else if (routing.mode === 'researchmate' && !routing.useWebSearch) {
        chatTools.push(...buildChatCompletionTools(hasDataset, hasDocuments));
      }

      let fullText = '';
      let lastChunkId: string | null = null;
      let sawReasoning = false;

      if (mIdx > 0) {
        onEvent({
          type: 'meta',
          model: modelToUse,
          mode: routing.mode,
          route: routing.route,
          reason: routing.reason,
        });
      }

      for (let round = 0; round < 3; round++) {
        if (routing.useWebSearch && allowBrowserSearch && round === 0) {
          onEvent({
            type: 'status',
            phase: 'web_search',
            message: `Searching live web sources via Groq (${modelToUse})...`,
          });
        } else if (round === 0) {
          onEvent({
            type: 'status',
            phase: 'reasoning',
            message: `Generating answer with Groq (${modelToUse})...`,
          });
        }

        const requestBody: any = {
          model: modelToUse,
          messages,
          stream: true,
          max_tokens: 4096,
        };
        if (isOssModel) {
          requestBody.reasoning_effort = routing.useWebSearch ? 'low' : 'medium';
        }
        // Only supply tools before final round so last round always yields synthesized assistant text
        if (chatTools.length > 0 && round < 2) {
          requestBody.tools = chatTools;
          requestBody.tool_choice = 'auto';
        }

        const stream = (await client.chat.completions.create(requestBody, {
          signal,
        })) as unknown as AsyncIterable<OpenAI.Chat.Completions.ChatCompletionChunk>;

        let roundText = '';
        const toolCallsAcc: Record<number, { id: string; name: string; arguments: string }> = {};

        for await (const chunk of stream) {
          lastChunkId = chunk.id || lastChunkId;
          const delta: any = chunk.choices?.[0]?.delta;
          if (!delta) continue;

          if (delta.reasoning && !sawReasoning) {
            sawReasoning = true;
            onEvent({
              type: 'status',
              phase: 'reasoning',
              message: `Reasoning with Groq (${modelToUse})...`,
            });
          }

          if (Array.isArray(delta.executed_tools)) {
            for (const et of delta.executed_tools) {
              if (et?.name === 'browser.search' || et?.type === 'browser_search') {
                onEvent({ type: 'status', phase: 'web_search', message: 'Analyzing live search results...' });
                const results = et?.search_results?.results;
                if (Array.isArray(results)) {
                  for (const r of results) {
                    if (r?.url && !sources.some((s) => s.url === r.url)) {
                      const cit: SourceCitation = {
                        kind: 'web',
                        title: r.title || r.url,
                        url: r.url,
                        snippet: r.content ? String(r.content).slice(0, 180) : undefined,
                      };
                      sources.push(cit);
                      onEvent({ type: 'citation', citation: cit });
                    }
                  }
                }
              } else if (et?.name === 'browser.open') {
                onEvent({ type: 'status', phase: 'web_search', message: 'Reading source pages...' });
              }
            }
          }

          if (typeof delta.content === 'string' && delta.content.length > 0) {
            roundText += delta.content;
            fullText += delta.content;
            onEvent({ type: 'delta', delta: delta.content });
          }

          if (Array.isArray(delta.tool_calls)) {
            for (const tc of delta.tool_calls) {
              const idx = tc.index ?? 0;
              if (!toolCallsAcc[idx]) {
                toolCallsAcc[idx] = {
                  id: tc.id || `call_${round}_${idx}`,
                  name: tc.function?.name || '',
                  arguments: tc.function?.arguments || '',
                };
              } else {
                if (tc.id) toolCallsAcc[idx].id = tc.id;
                if (tc.function?.name) toolCallsAcc[idx].name += tc.function.name;
                if (tc.function?.arguments) toolCallsAcc[idx].arguments += tc.function.arguments;
              }
            }
          }
        }

        const pendingCalls = Object.values(toolCallsAcc).filter((c) => c.name);
        if (pendingCalls.length === 0) {
          break;
        }

        messages.push({
          role: 'assistant',
          content: roundText || null,
          tool_calls: pendingCalls.map((c) => ({
            id: c.id,
            type: 'function' as const,
            function: { name: c.name, arguments: c.arguments || '{}' },
          })),
        });

        for (const call of pendingCalls) {
          let args: Record<string, any> = {};
          try {
            args = call.arguments ? JSON.parse(call.arguments) : {};
          } catch {}

          let outputObj: any;
          try {
            outputObj = await executeResearchMateToolCall({
              name: call.name,
              args,
              prompt,
              projectId,
              datasetId,
              documentIds,
              precomputedTools,
              onEvent,
            });
          } catch (toolErr: any) {
            outputObj = { error: toolErr.message || 'Tool execution error' };
          }

          messages.push({
            role: 'tool',
            tool_call_id: call.id,
            content: JSON.stringify(outputObj).slice(0, 4500),
          });
        }
      }

      if (!fullText.trim()) {
        throw new Error(`Model ${modelToUse} completed without streaming text output.`);
      }

      onEvent({
        type: 'done',
        responseId: lastChunkId,
        model: modelToUse,
        provider: 'groq',
        routeUsed: routing.route,
        sources,
      });

      return {
        fullText,
        responseId: lastChunkId,
        model: modelToUse,
        provider: 'groq',
        sources,
        toolExecutions: precomputedTools,
        routeUsed: routing.route,
      };
    };

    try {
      return await attemptWithTools(true);
    } catch (err: any) {
      const isAborted = signal?.aborted || err?.name === 'AbortError';
      if (isAborted) {
        onEvent({
          type: 'done',
          aborted: true,
          responseId: null,
          model: modelToUse,
          provider: 'groq',
          routeUsed: routing.route,
          sources,
        });
        return {
          fullText: '',
          responseId: null,
          model: modelToUse,
          provider: 'groq',
          sources,
          toolExecutions: precomputedTools,
          routeUsed: routing.route,
        };
      }

      const msg = String(err?.message || '');
      const status = err?.status;

      // If browser_search tool failed on this tier/model, retry same model directly without browser_search
      if (routing.useWebSearch && isOssModel && (status === 400 || /browser_search|tool_use_failed|Failed to call a function/i.test(msg))) {
        try {
          onEvent({
            type: 'status',
            phase: 'reasoning',
            message: `Answering directly via Groq (${modelToUse})...`,
          });
          return await attemptWithTools(false);
        } catch (retryErr: any) {
          lastErr = retryErr;
        }
      } else {
        lastErr = err;
      }

      const isAuthErr = status === 401 || /invalid_api_key|incorrect api key/i.test(msg);
      const isRecoverable =
        !isAuthErr &&
        (status === 429 ||
          status === 404 ||
          status === 400 ||
          status === 503 ||
          /rate_limit_exceeded|tokens per minute|TPM|model_not_found|decommissioned|completed without streaming/i.test(msg));

      if (isRecoverable && mIdx < candidateModels.length - 1) {
        onEvent({
          type: 'status',
          phase: 'reasoning',
          message: `Switching from ${modelToUse} to ${candidateModels[mIdx + 1]}...`,
        });
        continue;
      }

      throw lastErr;
    }
  }

  throw lastErr || new Error('Groq inference failed across configured models');
}

export async function streamGptSolResponse(params: RunGptSolParams): Promise<{
  fullText: string;
  responseId: string | null;
  model: string;
  provider: string;
  sources: SourceCitation[];
  toolExecutions: DatasetToolExecution[];
  routeUsed: QueryRoute;
}> {
  const {
    prompt,
    routing,
    projectId,
    datasetId,
    documentIds,
    history,
    previousResponseId,
    configOverride,
    signal,
    onEvent,
  } = params;
  const creds = getProviderCredentials(configOverride);
  const initialModel = creds.activeProvider === 'groq' ? creds.groq.model : creds.openai.model || 'gpt-4o-mini';

  onEvent({
    type: 'meta',
    model: initialModel,
    provider: creds.activeProvider,
    mode: routing.mode,
    route: routing.route,
    reason: routing.reason,
  });

  // 1. Pre-execute local hybrid document retrieval & dataset computations when routed
  const projectSnapshot = await gatherProjectSnapshot(projectId, datasetId);
  let retrievedPassages: RetrievedDocumentPassage[] = [];
  const precomputedTools: DatasetToolExecution[] = [];
  const sources: SourceCitation[] = [];

  if (routing.useDocuments && (projectId || (documentIds && documentIds.length > 0))) {
    onEvent({ type: 'status', phase: 'document_search', message: 'Searching indexed documents via hybrid retrieval...' });
    const searchRes = await searchDocumentsHybrid({
      query: prompt,
      projectId,
      documentIds,
      topK: 6,
    });
    retrievedPassages = searchRes.passages;
    for (const p of retrievedPassages) {
      sources.push({
        kind: 'document',
        title: p.filename,
        location: [
          p.pageNumber ? `Page ${p.pageNumber}` : null,
          p.sheetName ? `Sheet ${p.sheetName}` : null,
          p.rowRange ? p.rowRange : null,
          p.tableIndex ? `Table ${p.tableIndex}` : null,
        ]
          .filter(Boolean)
          .join(' • '),
        snippet: p.content.slice(0, 180),
      });
    }
  }

  if (routing.useDatasetTools && projectId) {
    onEvent({ type: 'status', phase: 'dataset_compute', message: 'Running actual calculations on active dataset...' });
    const inspection = await inspectActiveDatasetTool(projectId, datasetId || undefined);
    precomputedTools.push(inspection);
    if (inspection.datasetName) {
      sources.push({
        kind: 'dataset',
        title: inspection.datasetName,
        location: `${inspection.data.rowCount ?? 0} rows × ${inspection.data.columnCount ?? 0} cols`,
      });
    }

    if (/\b(correlat|heatmap)\b/i.test(prompt)) {
      const corr = await runDatasetCorrelationTool(projectId, datasetId || undefined);
      precomputedTools.push(corr);
    }

    if (/\b(confusion matrix|roc|auc|model|logistic|random forest|compare|accuracy|suitable)\b/i.test(prompt)) {
      const savedOrTrained = await evaluateOrTrainMlTool({
        projectId,
        datasetId: projectSnapshot?.activeDs?.id || datasetId || undefined,
        action:
          /\bcompare|benchmark|most suitable\b/i.test(prompt)
            ? 'benchmark_models'
            : projectSnapshot?.project.mlModels?.length
            ? 'inspect_saved'
            : 'train_model',
      });
      precomputedTools.push(savedOrTrained);
      sources.push({
        kind: 'dataset',
        title: 'Actual ML Evaluation',
        location: savedOrTrained.summary,
      });
    }

    precomputedTools.forEach((t) => onEvent({ type: 'tool_result', tool: t.tool, summary: t.summary }));
  }

  sources.forEach((s) => onEvent({ type: 'citation', citation: s }));

  const hasDataset = Boolean(projectSnapshot?.activeDs);
  const hasDocuments = Boolean(projectSnapshot?.project.documents?.length || (documentIds && documentIds.length > 0));

  const providerOrder: Array<'groq' | 'openai'> =
    creds.activeProvider === 'openai' ? ['openai', 'groq'] : ['groq', 'openai'];

  let lastProviderErr: any = null;

  for (const prov of providerOrder) {
    if (prov === 'groq' && creds.groq.apiKey) {
      const instructions = buildInstructions({
        routing,
        projectSnapshot,
        retrievedPassages,
        precomputedTools,
        providerLabel: 'Groq Cloud AI',
        modelId: creds.groq.model,
      });
      onEvent({
        type: 'meta',
        model: creds.groq.model,
        provider: 'groq',
        mode: routing.mode,
        route: routing.route,
        reason: routing.reason,
      });
      try {
        return await runGroqStreamingChat({
          apiKey: creds.groq.apiKey,
          baseURL: creds.groq.baseURL || 'https://api.groq.com/openai/v1',
          primaryModel: creds.groq.model,
          prompt,
          routing,
          instructions,
          history,
          hasDataset,
          hasDocuments,
          projectId,
          datasetId: projectSnapshot?.activeDs?.id || datasetId,
          documentIds,
          precomputedTools,
          sources,
          signal,
          onEvent,
        });
      } catch (err: any) {
        if (signal?.aborted || err?.name === 'AbortError') {
          onEvent({ type: 'done', aborted: true, responseId: null, model: creds.groq.model, provider: 'groq', routeUsed: routing.route, sources });
          return { fullText: '', responseId: null, model: creds.groq.model, provider: 'groq', sources, toolExecutions: precomputedTools, routeUsed: routing.route };
        }
        lastProviderErr = err;
        onEvent({ type: 'status', phase: 'reasoning', message: 'Groq unavailable, checking failover provider...' });
      }
    }

    if (prov === 'openai' && creds.openai.apiKey) {
      const activeOpenAiModel = creds.openai.model || 'gpt-4o-mini';
      const instructions = buildInstructions({
        routing,
        projectSnapshot,
        retrievedPassages,
        precomputedTools,
        providerLabel: 'OpenAI',
        modelId: activeOpenAiModel,
      });
      onEvent({
        type: 'meta',
        model: activeOpenAiModel,
        provider: 'openai',
        mode: routing.mode,
        route: routing.route,
        reason: routing.reason,
      });
      try {
        const openai = new OpenAI({
          apiKey: creds.openai.apiKey,
          baseURL: creds.openai.baseURL,
          timeout: 45000,
          maxRetries: 1,
        });

        const tools: OpenAI.Responses.Tool[] = [];
        if (routing.useWebSearch) {
          tools.push({ type: 'web_search' });
        }
        if (routing.mode === 'researchmate') {
          tools.push(...buildResponsesTools(hasDataset, hasDocuments));
        }

        const inputMessages: OpenAI.Responses.ResponseInputItem[] = [];
        for (const msg of history.slice(-14)) {
          inputMessages.push({
            role: msg.role,
            content: msg.content,
          });
        }
        inputMessages.push({ role: 'user', content: prompt });

        const supportsReasoning = /^(o[134]|gpt-5)/i.test(activeOpenAiModel);
        let fullText = '';
        let lastResponseId: string | null = null;
        let currentInput: OpenAI.Responses.ResponseInput = inputMessages;
        let chainPrevId: string | undefined =
          typeof previousResponseId === 'string' && previousResponseId.startsWith('resp_')
            ? previousResponseId
            : undefined;

        for (let round = 0; round < 3; round++) {
          if (routing.useWebSearch && round === 0) {
            onEvent({ type: 'status', phase: 'web_search', message: 'Executing live OpenAI Web Search...' });
          } else if (round === 0) {
            onEvent({ type: 'status', phase: 'reasoning', message: `Generating response with ${activeOpenAiModel}...` });
          }

          const stream: AsyncIterable<OpenAI.Responses.ResponseStreamEvent> = (await openai.responses.create(
            {
              model: activeOpenAiModel,
              instructions,
              input: currentInput,
              ...(chainPrevId ? { previous_response_id: chainPrevId } : {}),
              ...(supportsReasoning ? { reasoning: { effort: 'medium' } } : {}),
              ...(tools.length > 0 ? { tools } : {}),
              ...(routing.useWebSearch ? { include: ['web_search_call.action.sources'] } : {}),
              stream: true,
            },
            { signal }
          )) as unknown as AsyncIterable<OpenAI.Responses.ResponseStreamEvent>;

          let completedResponse: OpenAI.Responses.Response | null = null;

          for await (const event of stream) {
            if (event.type === 'response.web_search_call.in_progress') {
              onEvent({ type: 'status', phase: 'web_search', message: 'Searching the web...' });
            } else if (event.type === 'response.web_search_call.searching') {
              onEvent({ type: 'status', phase: 'web_search', message: 'Analyzing web sources...' });
            } else if (event.type === 'response.web_search_call.completed') {
              onEvent({ type: 'status', phase: 'reasoning', message: 'Synthesizing cited web findings...' });
            } else if (event.type === 'response.output_text.delta') {
              fullText += event.delta;
              onEvent({ type: 'delta', delta: event.delta });
            } else if (event.type === 'response.output_text.annotation.added') {
              const ann = event.annotation as any;
              if (ann && ann.type === 'url_citation' && ann.url) {
                const cit: SourceCitation = {
                  kind: 'web',
                  title: ann.title || ann.url,
                  url: ann.url,
                };
                if (!sources.some((s) => s.url === cit.url)) {
                  sources.push(cit);
                  onEvent({ type: 'citation', citation: cit });
                }
              }
            } else if (event.type === 'response.completed') {
              completedResponse = event.response;
              lastResponseId = event.response.id;
            } else if (event.type === 'response.failed') {
              throw new Error(event.response.error?.message || 'OpenAI Responses API execution failed');
            }
          }

          if (!completedResponse) break;

          for (const item of completedResponse.output || []) {
            if ((item as any).type === 'web_search_call') {
              const wsSources = (item as any).action?.sources;
              if (Array.isArray(wsSources)) {
                for (const ws of wsSources) {
                  if (ws?.url && !sources.some((s) => s.url === ws.url)) {
                    const cit: SourceCitation = {
                      kind: 'web',
                      title: ws.title || ws.url,
                      url: ws.url,
                      publishedDate: ws.published_date || undefined,
                    };
                    sources.push(cit);
                    onEvent({ type: 'citation', citation: cit });
                  }
                }
              }
            }
          }

          const fnCalls = (completedResponse.output || []).filter(
            (item): item is OpenAI.Responses.ResponseFunctionToolCall => item.type === 'function_call'
          );

          if (fnCalls.length === 0) break;

          const fnOutputs: OpenAI.Responses.ResponseInputItem.FunctionCallOutput[] = [];
          for (const call of fnCalls) {
            let args: Record<string, any> = {};
            try {
              args = call.arguments ? JSON.parse(call.arguments) : {};
            } catch {}

            let outputObj: any;
            try {
              outputObj = await executeResearchMateToolCall({
                name: call.name,
                args,
                prompt,
                projectId,
                datasetId: projectSnapshot?.activeDs?.id || datasetId,
                documentIds,
                precomputedTools,
                onEvent,
              });
            } catch (toolErr: any) {
              outputObj = { error: toolErr.message || 'Tool execution error' };
            }

            fnOutputs.push({
              type: 'function_call_output',
              call_id: call.call_id,
              output: JSON.stringify(outputObj),
            });
          }

          chainPrevId = completedResponse.id;
          currentInput = fnOutputs;
        }

        if (!fullText.trim()) {
          throw new Error(`OpenAI model ${activeOpenAiModel} returned empty output.`);
        }

        onEvent({
          type: 'done',
          responseId: lastResponseId,
          model: activeOpenAiModel,
          provider: 'openai_responses',
          routeUsed: routing.route,
          sources,
        });

        return {
          fullText,
          responseId: lastResponseId,
          model: activeOpenAiModel,
          provider: 'openai_responses',
          sources,
          toolExecutions: precomputedTools,
          routeUsed: routing.route,
        };
      } catch (err: any) {
        if (signal?.aborted || err?.name === 'AbortError') {
          onEvent({ type: 'done', aborted: true, responseId: null, model: activeOpenAiModel, provider: 'openai', routeUsed: routing.route, sources });
          return { fullText: '', responseId: null, model: activeOpenAiModel, provider: 'openai', sources, toolExecutions: precomputedTools, routeUsed: routing.route };
        }
        lastProviderErr = err;
        onEvent({ type: 'status', phase: 'reasoning', message: 'OpenAI unavailable, checking next fallback...' });
      }
    }
  }

  // Fallback Stage 3: Local Ollama (if reachable)
  try {
    let ollamaEndpoint = 'http://localhost:11434';
    let ollamaModel = 'llama3';
    try {
      const settings = await prisma.systemSettings.findUnique({ where: { id: 'system_settings' } });
      if (settings?.ollamaEndpoint) ollamaEndpoint = settings.ollamaEndpoint;
      if (settings?.ollamaModel) ollamaModel = settings.ollamaModel;
    } catch {}
    const isLocalOllamaUrl = ollamaEndpoint.includes('localhost') || ollamaEndpoint.includes('127.0.0.1');
    if (!(process.env.VERCEL === '1' && isLocalOllamaUrl)) {
      const ollamaStatus = await checkOllamaStatus(ollamaEndpoint);
      if (ollamaStatus.online) {
        const chosenModel = ollamaStatus.models.some((m) => m.name === ollamaModel)
          ? ollamaModel
          : ollamaStatus.models[0]?.name || ollamaModel;
        onEvent({
          type: 'meta',
          model: chosenModel,
          provider: 'local_ollama',
          mode: routing.mode,
          route: routing.route,
          reason: routing.reason,
        });
        onEvent({ type: 'status', phase: 'reasoning', message: `Failover: generating response via local Ollama (${chosenModel})...` });
        const sysInst = buildInstructions({
          routing,
          projectSnapshot,
          retrievedPassages,
          precomputedTools,
          providerLabel: 'Local Ollama',
          modelId: chosenModel,
        });
        const ollamaText = await queryLocalOllama(ollamaEndpoint, chosenModel, prompt, sysInst);
        if (ollamaText.trim()) {
          onEvent({ type: 'delta', delta: ollamaText });
          onEvent({
            type: 'done',
            responseId: null,
            model: chosenModel,
            provider: 'local_ollama',
            routeUsed: routing.route,
            sources,
          });
          return {
            fullText: ollamaText,
            responseId: null,
            model: chosenModel,
            provider: 'local_ollama',
            sources,
            toolExecutions: precomputedTools,
            routeUsed: routing.route,
          };
        }
      }
    }
  } catch (ollamaErr: any) {
    lastProviderErr = ollamaErr;
  }

  // Fallback Stage 4: Deterministic Local Scientific Engine (strictly from real DB/tool data)
  if (projectSnapshot || retrievedPassages.length > 0 || precomputedTools.length > 0) {
    const activeDs = projectSnapshot?.activeDs;
    let parsedCols: any[] = [];
    if (activeDs?.columnsMetadata) {
      try {
        parsedCols = JSON.parse(activeDs.columnsMetadata);
      } catch {}
    }
    const parseJsonSafe = <T,>(raw: any, fallback: T): T => {
      if (!raw) return fallback;
      try {
        return typeof raw === 'string' ? JSON.parse(raw) : raw;
      } catch {
        return fallback;
      }
    };

    const offlineParts: string[] = [];
    if (lastProviderErr) {
      offlineParts.push(
        `> *External LLM provider unavailable (${String(lastProviderErr?.message || 'error').slice(0, 140)}). Falling back to verified local ResearchMate records.*`
      );
    }
    if (retrievedPassages.length > 0) {
      offlineParts.push(
        `### Retrieved Document Passages\n` +
          retrievedPassages
            .slice(0, 5)
            .map((p) => `- **${p.citationLabel}** (Score: ${p.score})\n  > ${p.content.slice(0, 420).replace(/\n+/g, ' ')}`)
            .join('\n')
      );
    }
    if (precomputedTools.length > 0) {
      offlineParts.push(
        `### Verified Dataset Calculations\n` +
          precomputedTools.map((t) => `- **${t.tool}**: ${t.summary}`).join('\n')
      );
    }

    const deterministicReply = generateOfflineScientificInsight(prompt, {
      projectId: projectSnapshot?.project.id,
      projectName: projectSnapshot?.project.title,
      fieldOfStudy: projectSnapshot?.project.fieldOfStudy,
      targetJournal: projectSnapshot?.project.targetJournal,
      projectDescription: projectSnapshot?.project.description || undefined,
      datasetId: activeDs?.id,
      datasetName: activeDs?.name,
      rowCount: activeDs?.rowCount,
      columnCount: activeDs?.columnCount,
      columns: parsedCols,
      analyses: projectSnapshot?.project.analyses?.map((a: any) => {
        const resObj = parseJsonSafe<Record<string, any>>(a.results, {});
        return {
          id: a.id,
          title: a.title,
          testType: a.analysisType,
          statistic: resObj?.tStatistic ?? resObj?.fStatistic ?? resObj?.uStatistic ?? resObj?.chiSquare,
          pValue: resObj?.pValue,
          significant: resObj?.significant,
          apaString: resObj?.apaString,
          interpretation: a.interpretation || undefined,
        };
      }),
      mlModels: projectSnapshot?.project.mlModels?.map((m: any) => {
        const met = parseJsonSafe<Record<string, any>>(m.metrics, {});
        const fi = parseJsonSafe<any[]>(m.featureImportance, []);
        const feats = parseJsonSafe<string[]>(m.features, []);
        return {
          id: m.id,
          name: m.name || m.algorithm,
          algorithm: m.algorithm,
          taskType: m.taskType,
          targetColumn: m.targetColumn || undefined,
          features: feats,
          metrics: met,
          confusionMatrix: met?.confusionMatrix,
          rocAuc: met?.rocAuc,
          featureImportance: fi,
        };
      }),
      savedFigures: projectSnapshot?.project.figures?.map((f: any) => ({
        id: f.id,
        title: f.title,
        chartType: f.chartType,
        journalPreset: f.journalPreset,
        colorPalette: f.colorPalette || 'grayscale',
        columnMappings: parseJsonSafe<Record<string, any>>(f.columnMappings, {}),
      })),
    });

    offlineParts.push(deterministicReply);
    const offlineText = offlineParts.join('\n\n');

    onEvent({
      type: 'meta',
      model: 'researchmate-local-engine',
      provider: 'offline_scientific_engine',
      mode: routing.mode,
      route: routing.route,
      reason: routing.reason,
    });
    onEvent({ type: 'delta', delta: offlineText });
    onEvent({
      type: 'done',
      responseId: null,
      model: 'researchmate-local-engine',
      provider: 'offline_scientific_engine',
      routeUsed: routing.route,
      sources,
    });

    return {
      fullText: offlineText,
      responseId: null,
      model: 'researchmate-local-engine',
      provider: 'offline_scientific_engine',
      sources,
      toolExecutions: precomputedTools,
      routeUsed: routing.route,
    };
  }

  const errMsg =
    lastProviderErr?.message ||
    'No AI provider is available (configure GROQ_API_KEY or OPENAI_API_KEY in .env / Settings, or run local Ollama).';
  const code =
    lastProviderErr?.code ||
    (lastProviderErr?.status === 429
      ? 'rate_limit_or_quota'
      : lastProviderErr?.status === 401
      ? 'invalid_api_key'
      : 'api_key_missing');
  const resolvedStatus = lastProviderErr?.status || 401;
  onEvent({
    type: 'error',
    status: resolvedStatus,
    code,
    model: initialModel,
    message: errMsg,
    localResults: { retrievedPassages, precomputedTools, sources },
  });
  const thrown: any = new Error(errMsg);
  thrown.status = resolvedStatus;
  thrown.code = code;
  throw thrown;
}
