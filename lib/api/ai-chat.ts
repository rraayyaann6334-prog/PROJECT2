import { NextRequest, NextResponse } from 'next/server';
import prisma, { ensureProjectExists } from '@/lib/db';
import { extractAIConfigOverrides, getOpenAIConfig } from '@/lib/scientific-inference';
import { routeUserQuery, OperatingMode } from '@/lib/ai-router';
import { streamGptSolResponse, StreamEventPayload } from '@/lib/gpt-sol-engine';

// Simple per-instance sliding window rate limiter (protection against abuse)
const rateBuckets = new Map<string, number[]>();
function checkRateLimit(clientKey: string, limit = 40, windowMs = 60000): boolean {
  const now = Date.now();
  const timestamps = (rateBuckets.get(clientKey) || []).filter((t) => now - t < windowMs);
  if (timestamps.length >= limit) return false;
  timestamps.push(now);
  rateBuckets.set(clientKey, timestamps);
  return true;
}

function formatVerifiedLocalFindings(localResults: any): string {
  const passages = localResults?.retrievedPassages || [];
  const tools = localResults?.precomputedTools || [];
  const sections: string[] = [];

  if (passages.length > 0) {
    sections.push(
      `#### Verified Retrieved Document Passages\n` +
        passages
          .slice(0, 5)
          .map(
            (p: any) =>
              `- **${p.citationLabel}** *(Score: ${p.score})*\n  > ${String(p.content).slice(0, 450).replace(/\n+/g, ' ')}`
          )
          .join('\n')
    );
  }

  if (tools.length > 0) {
    const blocks: string[] = [];
    for (const t of tools) {
      blocks.push(`##### [Dataset Calculation - Actual Results] \`${t.tool}\`\n${t.summary}`);
      if (t.tool === 'inspect_active_dataset' && t.data?.available) {
        if (Array.isArray(t.data.categoricalDistributions) && t.data.categoricalDistributions.length > 0) {
          for (const cat of t.data.categoricalDistributions) {
            const rows = (cat.categories || [])
              .map((c: any) => `| \`${c.value}\` | ${c.count} | ${c.percentage}% |`)
              .join('\n');
            if (rows) {
              blocks.push(
                `**Class Distribution (\`${cat.column}\`):**\n| Category | Count | Percentage |\n| :--- | :--- | :--- |\n${rows}`
              );
            }
          }
        }
        if (Array.isArray(t.data.missingByColumn)) {
          blocks.push(
            t.data.missingByColumn.length > 0
              ? `**Missing Values by Column:** ${t.data.missingByColumn
                  .map((m: any) => `\`${m.column}\` (${m.missingCount} / ${m.missingPercentage}%)`)
                  .join(', ')}`
              : `**Missing Values:** 0 missing observations across all ${t.data.columnCount} columns.`
          );
        }
      } else if (t.tool === 'evaluate_ml_models') {
        const modelObj = t.data?.savedModels?.[0] || t.data;
        const cm = modelObj?.confusionMatrix || modelObj?.metrics?.confusionMatrix;
        if (cm) {
          const labels = cm.labels || ['Negative', 'Positive'];
          blocks.push(
            `**Actual Confusion Matrix (\`${modelObj.algorithm || 'model'}\`, Target: \`${modelObj.targetColumn || t.data.target || 'target'}\`):**\n` +
              `| Actual \\ Predicted | ${labels[0]} | ${labels[1]} |\n| :--- | :--- | :--- |\n` +
              `| **${labels[0]}** | ${cm.tn ?? cm.matrix?.[0]?.[0] ?? 0} | ${cm.fp ?? cm.matrix?.[0]?.[1] ?? 0} |\n` +
              `| **${labels[1]}** | ${cm.fn ?? cm.matrix?.[1]?.[0] ?? 0} | ${cm.tp ?? cm.matrix?.[1]?.[1] ?? 0} |`
          );
        }
      }
    }
    sections.push(blocks.join('\n\n'));
  }

  return sections.join('\n\n');
}

export async function POST(req: NextRequest) {
  try {
    const clientIp = req.headers.get('x-forwarded-for') || 'local';
    if (!checkRateLimit(clientIp)) {
      return NextResponse.json(
        { error: 'Rate limit exceeded. Please wait briefly before sending more queries.' },
        { status: 429 }
      );
    }

    const body = await req.json();
    const {
      prompt,
      mode = 'researchmate' as OperatingMode,
      conversationId,
      projectId,
      datasetId,
      documentIds = [],
      editFromMessageId,
      regenerate = false,
      stream: wantStream = true,
    } = body;

    if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
      return NextResponse.json({ error: 'Query prompt is required' }, { status: 400 });
    }

    const activeMode: OperatingMode =
      mode === 'general' || mode === 'web_search' || mode === 'researchmate' ? mode : 'researchmate';

    const configOverride = extractAIConfigOverrides(req.headers);
    const { model: verifiedModel } = getOpenAIConfig(configOverride);

    // Ensure valid project reference if projectId supplied
    let validProjectId: string | null = null;
    if (projectId) {
      const check = await ensureProjectExists(projectId);
      if (check.exists) validProjectId = projectId;
    }

    // Load or create persistent conversation
    let conversation = conversationId
      ? await prisma.aiConversation.findUnique({ where: { id: conversationId } })
      : null;

    if (!conversation) {
      conversation = await prisma.aiConversation.create({
        data: {
          title: prompt.trim().slice(0, 64) + (prompt.trim().length > 64 ? '…' : ''),
          mode: activeMode,
          projectId: validProjectId,
          datasetId: datasetId || null,
          model: verifiedModel,
        },
      });
    } else {
      await prisma.aiConversation.update({
        where: { id: conversation.id },
        data: {
          mode: activeMode,
          projectId: validProjectId ?? conversation.projectId,
          datasetId: datasetId ?? conversation.datasetId,
          model: verifiedModel,
        },
      });
    }

    const effectiveProjectId = validProjectId ?? conversation.projectId;
    const effectiveDatasetId = datasetId ?? conversation.datasetId;

    // Handle Edit & Resend or Regenerate by pruning messages at/after target
    if (editFromMessageId) {
      const targetMsg = await prisma.aiMessage.findUnique({ where: { id: editFromMessageId } });
      if (targetMsg && targetMsg.conversationId === conversation.id) {
        await prisma.aiMessage.deleteMany({
          where: {
            conversationId: conversation.id,
            createdAt: { gte: targetMsg.createdAt },
          },
        });
      }
    } else if (regenerate) {
      const lastAsst = await prisma.aiMessage.findFirst({
        where: { conversationId: conversation.id, role: 'assistant' },
        orderBy: { createdAt: 'desc' },
      });
      if (lastAsst) {
        await prisma.aiMessage.delete({ where: { id: lastAsst.id } });
      }
    }

    // Save user message unless regenerating existing last prompt
    let savedUserMsg: { id: string } | null = null;
    if (!regenerate) {
      savedUserMsg = await prisma.aiMessage.create({
        data: {
          conversationId: conversation.id,
          role: 'user',
          content: prompt.trim(),
          mode: activeMode,
          model: verifiedModel,
        },
        select: { id: true },
      });
    }

    // Load newest 24 messages in chronological order for multi-turn context
    const storedHistoryDesc = await prisma.aiMessage.findMany({
      where: { conversationId: conversation.id },
      orderBy: { createdAt: 'desc' },
      take: 24,
    });
    const storedHistory = storedHistoryDesc.reverse();

    // Exclude just-appended user message from history array passed to Responses engine
    const priorHistory =
      storedHistory.length > 0 && storedHistory[storedHistory.length - 1].role === 'user'
        ? storedHistory.slice(0, -1)
        : storedHistory;

    const historyItems = priorHistory.map((m) => ({
      role: (m.role === 'assistant' ? 'assistant' : 'user') as 'user' | 'assistant',
      content: m.content,
    }));

    // Check available datasets & documents for intelligent query routing
    const [dsCount, docCount] = await Promise.all([
      effectiveProjectId ? prisma.dataset.count({ where: { projectId: effectiveProjectId } }) : Promise.resolve(0),
      effectiveProjectId || (Array.isArray(documentIds) && documentIds.length > 0)
        ? prisma.document.count({
            where:
              Array.isArray(documentIds) && documentIds.length > 0
                ? { id: { in: documentIds }, ...(effectiveProjectId ? { projectId: effectiveProjectId } : {}) }
                : { projectId: effectiveProjectId! },
          })
        : Promise.resolve(0),
    ]);

    const routing = routeUserQuery({
      prompt: prompt.trim(),
      mode: activeMode,
      hasProject: Boolean(effectiveProjectId),
      hasDataset: dsCount > 0 || Boolean(effectiveDatasetId),
      hasDocuments: docCount > 0,
      historyText: historyItems.slice(-4).map((h) => h.content).join(' '),
    });

    // Streaming SSE Path
    if (wantStream) {
      const encoder = new TextEncoder();
      const abortController = new AbortController();
      req.signal?.addEventListener('abort', () => abortController.abort());

      const stream = new ReadableStream({
        async start(controller) {
          const send = (payload: StreamEventPayload | Record<string, any>) => {
            try {
              controller.enqueue(encoder.encode(`data: ${JSON.stringify(payload)}\n\n`));
            } catch {}
          };

          send({
            type: 'conversation',
            conversationId: conversation!.id,
            title: conversation!.title,
          });

          let emittedErrorPayload: any = null;
          try {
            const result = await streamGptSolResponse({
              prompt: prompt.trim(),
              mode: activeMode,
              routing,
              projectId: effectiveProjectId,
              datasetId: effectiveDatasetId,
              documentIds: Array.isArray(documentIds) ? documentIds : [],
              history: historyItems,
              previousResponseId: conversation!.lastResponseId,
              configOverride,
              signal: abortController.signal,
              onEvent: (ev) => {
                if (ev.type === 'error') emittedErrorPayload = ev;
                send(ev);
              },
            });

            if (result.fullText.trim()) {
              const savedAsst = await prisma.aiMessage.create({
                data: {
                  conversationId: conversation!.id,
                  role: 'assistant',
                  content: result.fullText,
                  model: result.model,
                  provider: result.provider,
                  mode: activeMode,
                  routeUsed: result.routeUsed,
                  sourcesJson: JSON.stringify(result.sources || []),
                  toolCallsJson: JSON.stringify(
                    (result.toolExecutions || []).map((t) => ({ tool: t.tool, summary: t.summary }))
                  ),
                },
              });

              await prisma.aiConversation.update({
                where: { id: conversation!.id },
                data: {
                  lastResponseId: result.responseId,
                  updatedAt: new Date(),
                },
              });

              send({
                type: 'saved',
                messageId: savedAsst.id,
                userMessageId: savedUserMsg?.id || null,
                conversationId: conversation!.id,
              });
            }
          } catch (err: any) {
            const errMsg = err?.message || 'OpenAI execution error';
            const localFindings = formatVerifiedLocalFindings(emittedErrorPayload?.localResults);
            if (localFindings) {
              send({ type: 'delta', delta: localFindings });
            }
            if (!emittedErrorPayload) {
              send({
                type: 'error',
                code: err?.code || 'openai_error',
                status: err?.status || 500,
                model: verifiedModel,
                message: errMsg,
              });
            }
          } finally {
            try {
              controller.close();
            } catch {}
          }
        },
        cancel() {
          abortController.abort();
        },
      });

      return new Response(stream, {
        headers: {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
        },
      });
    }

    // Non-streaming JSON mode (useful for programmatic API tests)
    const collectedSources: any[] = [];
    let errorEvent: any = null;

    try {
      const result = await streamGptSolResponse({
        prompt: prompt.trim(),
        mode: activeMode,
        routing,
        projectId: effectiveProjectId,
        datasetId: effectiveDatasetId,
        documentIds: Array.isArray(documentIds) ? documentIds : [],
        history: historyItems,
        previousResponseId: conversation.lastResponseId,
        configOverride,
        onEvent: (ev) => {
          if (ev.type === 'citation') collectedSources.push(ev.citation);
          if (ev.type === 'error') errorEvent = ev;
        },
      });

      const savedAsst = await prisma.aiMessage.create({
        data: {
          conversationId: conversation.id,
          role: 'assistant',
          content: result.fullText,
          model: result.model,
          provider: result.provider,
          mode: activeMode,
          routeUsed: result.routeUsed,
          sourcesJson: JSON.stringify(result.sources || []),
          toolCallsJson: JSON.stringify(
            (result.toolExecutions || []).map((t) => ({ tool: t.tool, summary: t.summary }))
          ),
        },
      });

      await prisma.aiConversation.update({
        where: { id: conversation.id },
        data: {
          lastResponseId: result.responseId,
          updatedAt: new Date(),
        },
      });

      return NextResponse.json({
        conversationId: conversation.id,
        messageId: savedAsst.id,
        userMessageId: savedUserMsg?.id || null,
        response: result.fullText,
        model: result.model,
        provider: result.provider,
        mode: activeMode,
        routeUsed: result.routeUsed,
        sources: result.sources,
        toolExecutions: result.toolExecutions.map((t) => ({ tool: t.tool, summary: t.summary })),
      });
    } catch (err: any) {
      return NextResponse.json(
        {
          conversationId: conversation.id,
          error: err.message,
          code: errorEvent?.code || err.code || 'openai_error',
          status: errorEvent?.status || err.status || 500,
          model: verifiedModel,
          routing,
          localResults: errorEvent?.localResults || null,
        },
        { status: errorEvent?.status || err.status || 502 }
      );
    }
  } catch (error: any) {
    console.error('AI chat endpoint error:', error);
    return NextResponse.json({ error: error.message || 'Internal AI error' }, { status: 500 });
  }
}
