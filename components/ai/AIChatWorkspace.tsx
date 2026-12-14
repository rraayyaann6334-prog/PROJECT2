'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  Bot,
  Send,
  Square,
  Plus,
  Search,
  Globe,
  FlaskConical,
  Sparkles,
  Paperclip,
  Trash2,
  Edit2,
  Check,
  X,
  Copy,
  RotateCcw,
  FileText,
  Database,
  Settings,
  PanelLeft,
  ChevronDown,
  AlertTriangle,
  ExternalLink,
  ShieldCheck,
  Cpu,
} from 'lucide-react';
import MarkdownMessage from './MarkdownMessage';
import type { OperatingMode } from '@/lib/ai-router';

interface ChatSource {
  kind: 'web' | 'document' | 'dataset' | 'general';
  title: string;
  url?: string;
  publishedDate?: string;
  location?: string;
  snippet?: string;
}

interface ChatMessageItem {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  model?: string | null;
  provider?: string | null;
  mode?: string | null;
  routeUsed?: string | null;
  sources?: ChatSource[];
  tools?: { tool: string; summary: string }[];
  errorNotice?: { code?: string; message?: string; status?: number } | null;
  createdAt?: string;
}

interface ConversationSummary {
  id: string;
  title: string;
  mode: string;
  projectId: string | null;
  datasetId: string | null;
  model: string;
  updatedAt: string;
  _count?: { messages: number };
}

export default function AIChatWorkspace({
  initialProjectId = '',
}: {
  initialProjectId?: string;
}) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [docsOpen, setDocsOpen] = useState(false);

  const [mode, setMode] = useState<OperatingMode>(initialProjectId ? 'researchmate' : 'general');
  const [projects, setProjects] = useState<any[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string>(initialProjectId);
  const [activeProject, setActiveProject] = useState<any>(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [convSearch, setConvSearch] = useState('');
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [renamingConvId, setRenamingConvId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState('');

  const [documents, setDocuments] = useState<any[]>([]);
  const [uploadingDoc, setUploadingDoc] = useState(false);
  const [docError, setDocError] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [inputPrompt, setInputPrompt] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [liveStatus, setLiveStatus] = useState<string>('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState('');

  const [aiStatus, setAiStatus] = useState<any>(null);

  const abortRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);
  const pendingDatasetOverrideRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const getAiAuthHeaders = (): Record<string, string> => {
    const hdrs: Record<string, string> = {};
    try {
      const raw = localStorage.getItem('rm_ai_config');
      if (raw) {
        const cfg = JSON.parse(raw);
        if (cfg.aiProvider) hdrs['x-ai-provider'] = cfg.aiProvider;
        if (cfg.groqModel) hdrs['x-groq-model'] = cfg.groqModel;
        if (cfg.openaiModel) hdrs['x-openai-model'] = cfg.openaiModel;
      }
    } catch {}
    return hdrs;
  };

  const loadAiStatus = async () => {
    try {
      const res = await fetch('/api/ai/status', { headers: getAiAuthHeaders() });
      const data = await res.json();
      setAiStatus(data);
    } catch {}
  };

  const loadProjects = async () => {
    try {
      const res = await fetch('/api/projects');
      const data = await res.json();
      if (Array.isArray(data)) setProjects(data);
    } catch {}
  };

  const loadConversations = async (searchQuery = convSearch) => {
    try {
      const q = new URLSearchParams();
      if (searchQuery.trim()) q.set('q', searchQuery.trim());
      if (initialProjectId) q.set('projectId', initialProjectId);
      const res = await fetch(`/api/ai/conversations?${q.toString()}`);
      const data = await res.json();
      if (Array.isArray(data)) setConversations(data);
    } catch {}
  };

  const loadDocuments = async (projId = selectedProjectId) => {
    try {
      const q = projId ? `?projectId=${projId}` : '';
      const res = await fetch(`/api/ai/documents${q}`);
      const data = await res.json();
      if (Array.isArray(data)) setDocuments(data);
    } catch {}
  };

  useEffect(() => {
    loadAiStatus();
    loadProjects();
    loadConversations('');
    if (typeof window !== 'undefined' && window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedProjectId) {
      setActiveProject(null);
      setSelectedDatasetId('');
      loadDocuments('');
      return;
    }
    fetch(`/api/projects/${selectedProjectId}`)
      .then((r) => r.json())
      .then((data) => {
        if (!data.error) {
          setActiveProject(data);
          const pendingDs = pendingDatasetOverrideRef.current;
          pendingDatasetOverrideRef.current = null;
          if (pendingDs && data.datasets?.some((d: any) => d.id === pendingDs)) {
            setSelectedDatasetId(pendingDs);
          } else {
            const firstDs = data.datasets?.[0];
            setSelectedDatasetId(firstDs?.id || '');
          }
        }
      })
      .catch(() => {});
    loadDocuments(selectedProjectId);
  }, [selectedProjectId]);

  useEffect(() => {
    const timer = setTimeout(() => loadConversations(convSearch), 200);
    return () => clearTimeout(timer);
  }, [convSearch]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streaming, liveStatus]);

  const openConversation = async (convId: string) => {
    try {
      const res = await fetch(`/api/ai/conversations/${convId}`);
      const data = await res.json();
      if (!res.ok) return;
      setActiveConvId(data.id);
      if (data.mode === 'general' || data.mode === 'web_search' || data.mode === 'researchmate') {
        setMode(data.mode);
      }
      if (data.projectId && data.projectId !== selectedProjectId) {
        pendingDatasetOverrideRef.current = data.datasetId || null;
        setSelectedProjectId(data.projectId);
      } else if (data.datasetId) {
        setSelectedDatasetId(data.datasetId);
      }

      const loadedMsgs: ChatMessageItem[] = (data.messages || []).map((m: any) => {
        let sources: ChatSource[] = [];
        let tools: any[] = [];
        try {
          sources = JSON.parse(m.sourcesJson || '[]');
        } catch {}
        try {
          tools = JSON.parse(m.toolCallsJson || '[]');
        } catch {}
        return {
          id: m.id,
          role: m.role,
          content: m.content,
          model: m.model,
          provider: m.provider,
          mode: m.mode,
          routeUsed: m.routeUsed,
          sources,
          tools,
          createdAt: new Date(m.createdAt).toLocaleTimeString(),
        };
      });
      setMessages(loadedMsgs);
      if (typeof window !== 'undefined' && window.innerWidth < 1024) {
        setSidebarOpen(false);
      }
    } catch {}
  };

  const handleNewChat = () => {
    if (streaming) abortRef.current?.abort();
    setActiveConvId(null);
    setMessages([]);
    setEditingMsgId(null);
    setLiveStatus('');
  };

  const handleRenameConversation = async (convId: string) => {
    if (!renameText.trim()) {
      setRenamingConvId(null);
      return;
    }
    try {
      const res = await fetch(`/api/ai/conversations/${convId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: renameText.trim() }),
      });
      if (res.ok) {
        setConversations((prev) =>
          prev.map((c) => (c.id === convId ? { ...c, title: renameText.trim() } : c))
        );
      }
    } finally {
      setRenamingConvId(null);
    }
  };

  const handleDeleteConversation = async (convId: string) => {
    try {
      const res = await fetch(`/api/ai/conversations/${convId}`, { method: 'DELETE' });
      if (res.ok) {
        setConversations((prev) => prev.filter((c) => c.id !== convId));
        if (activeConvId === convId) {
          handleNewChat();
        }
      }
    } catch {}
  };

  const handleClearConversation = async () => {
    if (!activeConvId) {
      setMessages([]);
      return;
    }
    try {
      await fetch(`/api/ai/conversations/${activeConvId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'clear' }),
      });
      setMessages([]);
      loadConversations();
    } catch {}
  };

  const handleDocumentUpload = async (file: File) => {
    if (!file) return;
    setUploadingDoc(true);
    setDocError(null);
    setDocsOpen(true);

    const formData = new FormData();
    formData.append('file', file);
    if (selectedProjectId) formData.append('projectId', selectedProjectId);
    if (activeConvId) formData.append('conversationId', activeConvId);

    try {
      const res = await fetch('/api/ai/documents', {
        method: 'POST',
        body: formData,
      });
      const text = await res.text();
      let data: any = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        throw new Error(text || `Upload error (${res.status})`);
      }
      if (!res.ok) throw new Error(data.error || 'Document upload failed');
      await loadDocuments();
      if (mode === 'general') setMode('researchmate');
    } catch (err: any) {
      setDocError(err.message || 'Document upload failed');
    } finally {
      setUploadingDoc(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      const res = await fetch(`/api/ai/documents/${docId}`, { method: 'DELETE' });
      if (res.ok) {
        setDocuments((prev) => prev.filter((d) => d.id !== docId));
      }
    } catch {}
  };

  const runStreamingQuery = async (opts: {
    promptText: string;
    editFromMessageId?: string;
    regenerate?: boolean;
  }) => {
    const { promptText, editFromMessageId, regenerate = false } = opts;
    if (!promptText.trim() || streaming || inFlightRef.current) return;

    inFlightRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    setStreaming(true);
    setLiveStatus('Routing query...');

    const tempAsstId = `asst_live_${Date.now()}`;
    const tempUserId = `usr_live_${Date.now()}`;
    const timeNow = new Date().toLocaleTimeString();

    if (editFromMessageId) {
      setMessages((prev) => {
        const idx = prev.findIndex((m) => m.id === editFromMessageId);
        const kept = idx >= 0 ? prev.slice(0, idx) : prev;
        return [
          ...kept,
          {
            id: tempUserId,
            role: 'user',
            content: promptText.trim(),
            mode,
            createdAt: timeNow,
          },
          {
            id: tempAsstId,
            role: 'assistant',
            content: '',
            model: aiStatus?.active?.model || aiStatus?.groq?.model || aiStatus?.openai?.model || 'openai/gpt-oss-120b',
            mode,
            sources: [],
            tools: [],
            createdAt: timeNow,
          },
        ];
      });
    } else if (regenerate) {
      setMessages((prev) => {
        const lastUserIdx = [...prev].reverse().findIndex((m) => m.role === 'user');
        const cutIdx = lastUserIdx >= 0 ? prev.length - 1 - lastUserIdx : prev.length - 1;
        const base = prev.slice(0, cutIdx + 1);
        return [
          ...base,
          {
            id: tempAsstId,
            role: 'assistant',
            content: '',
            model: aiStatus?.active?.model || aiStatus?.groq?.model || aiStatus?.openai?.model || 'openai/gpt-oss-120b',
            mode,
            sources: [],
            tools: [],
            createdAt: timeNow,
          },
        ];
      });
    } else {
      setMessages((prev) => [
        ...prev,
        {
          id: tempUserId,
          role: 'user',
          content: promptText.trim(),
          mode,
          createdAt: timeNow,
        },
        {
          id: tempAsstId,
          role: 'assistant',
          content: '',
          model: aiStatus?.active?.model || aiStatus?.groq?.model || aiStatus?.openai?.model || 'openai/gpt-oss-120b',
          mode,
          sources: [],
          tools: [],
          createdAt: timeNow,
        },
      ]);
      setInputPrompt('');
    }

    try {
      const res = await fetch('/api/ai/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getAiAuthHeaders() },
        body: JSON.stringify({
          prompt: promptText.trim(),
          mode,
          conversationId: activeConvId,
          projectId: selectedProjectId || null,
          datasetId: selectedDatasetId || null,
          documentIds: documents.map((d) => d.id),
          editFromMessageId,
          regenerate,
          stream: true,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(errData.error || `Request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const rawEv of events) {
          const line = rawEv.trim();
          if (!line.startsWith('data:')) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr) continue;

          let ev: any;
          try {
            ev = JSON.parse(jsonStr);
          } catch {
            continue;
          }

          if (ev.type === 'conversation' && ev.conversationId) {
            setActiveConvId(ev.conversationId);
          } else if (ev.type === 'meta') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId
                  ? { ...m, model: ev.model, mode: ev.mode, routeUsed: ev.route }
                  : m
              )
            );
          } else if (ev.type === 'status') {
            setLiveStatus(ev.message || '');
          } else if (ev.type === 'delta') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId ? { ...m, content: (m.content || '') + (ev.delta || '') } : m
              )
            );
          } else if (ev.type === 'citation' && ev.citation) {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== tempAsstId) return m;
                const existing = m.sources || [];
                if (ev.citation.url && existing.some((s) => s.url === ev.citation.url)) return m;
                return { ...m, sources: [...existing, ev.citation] };
              })
            );
          } else if (ev.type === 'tool_result') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId
                  ? { ...m, tools: [...(m.tools || []), { tool: ev.tool, summary: ev.summary }] }
                  : m
              )
            );
          } else if (ev.type === 'error') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId
                  ? {
                      ...m,
                      errorNotice: {
                        code: ev.code,
                        status: ev.status,
                        message: ev.message,
                      },
                    }
                  : m
              )
            );
          } else if (ev.type === 'saved' && ev.messageId) {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id === tempAsstId) return { ...m, id: ev.messageId };
                if (ev.userMessageId && m.id === tempUserId) return { ...m, id: ev.userMessageId };
                return m;
              })
            );
          } else if (ev.type === 'done') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAsstId
                  ? {
                      ...m,
                      provider: ev.provider || m.provider,
                      routeUsed: ev.routeUsed || m.routeUsed,
                      sources: Array.isArray(ev.sources) && ev.sources.length > 0 ? ev.sources : m.sources,
                    }
                  : m
              )
            );
          }
        }
      }

      await loadConversations();
    } catch (err: any) {
      if (err?.name !== 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === tempAsstId
              ? {
                  ...m,
                  errorNotice: { code: 'request_error', message: err.message || 'Connection error' },
                }
              : m
          )
        );
      }
    } finally {
      inFlightRef.current = false;
      setStreaming(false);
      setLiveStatus('');
      abortRef.current = null;
    }
  };

  const handleRegenerate = () => {
    const lastUser = [...messages].reverse().find((m) => m.role === 'user');
    if (lastUser) {
      runStreamingQuery({ promptText: lastUser.content, regenerate: true });
    }
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const activeProvider = aiStatus?.active?.provider || aiStatus?.primaryProvider || 'groq';
  const verifiedModel = aiStatus?.active?.model || aiStatus?.groq?.model || aiStatus?.openai?.model || 'openai/gpt-oss-120b';
  const starterPrompts: Record<OperatingMode, { label: string; prompt: string }[]> = {
    general: [
      { label: 'Concept & Theory', prompt: 'What is the difference between supervised and unsupervised learning?' },
      { label: 'Python Code', prompt: 'Explain Python inheritance with a clean example.' },
      { label: 'Quantum Physics', prompt: 'Explain quantum computing clearly with key mathematical principles.' },
      { label: 'AI Foundations', prompt: 'What is artificial intelligence and how do modern reasoning models work?' },
    ],
    web_search: [
      { label: 'Latest AI News', prompt: 'What are the latest developments in artificial intelligence?' },
      { label: 'Breast Cancer Papers', prompt: 'Find recent published research about breast cancer detection and classification.' },
      { label: 'Python Updates', prompt: 'What are the latest developments in Python?' },
      { label: 'Compare Studies', prompt: 'Compare two recently published scientific studies on clinical ML diagnostics.' },
    ],
    researchmate: [
      { label: 'Dataset Audit', prompt: 'Analyse my active dataset, calculate missing values, and explain target class distribution.' },
      { label: 'ML & Confusion Matrix', prompt: 'Generate a confusion matrix using an actual trained model on the active dataset.' },
      { label: 'Report Summary', prompt: 'Summarise my uploaded research report and highlight limitations.' },
      { label: 'Literature Comparison', prompt: 'Compare my research methodology and findings with current external scientific literature.' },
    ],
  };

  return (
    <div className="flex h-[calc(100dvh-3.5rem)] sm:h-[calc(100dvh-4rem)] w-full overflow-hidden bg-[#FAFAFA] text-[#0A0A0A] min-w-0">
      {/* Mobile / Tablet Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-black/40 z-30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Left Conversation History Drawer */}
      <aside
        className={`${
          sidebarOpen ? 'translate-x-0 w-[85vw] max-w-[288px] lg:w-72' : '-translate-x-full w-0 overflow-hidden'
        } fixed lg:static inset-y-0 left-0 top-14 sm:top-16 lg:top-0 z-40 bg-white border-r border-neutral-200 flex flex-col transition-all duration-150 shrink-0`}
      >
        <div className="p-3.5 border-b border-neutral-200 space-y-2.5 bg-white">
          <button
            type="button"
            onClick={handleNewChat}
            className="w-full flex items-center justify-center gap-2 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all shadow-xs"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>New Chat</span>
          </button>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={convSearch}
              onChange={(e) => setConvSearch(e.target.value)}
              placeholder="Search conversations..."
              className="w-full pl-8 pr-3 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-200 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-2.5 space-y-1">
          <div className="px-2 py-1 text-[10px] font-mono font-semibold uppercase tracking-wider text-neutral-400">
            Conversation History ({conversations.length})
          </div>
          {conversations.length === 0 ? (
            <div className="p-4 text-center text-[11px] font-mono text-neutral-400">
              No saved chats yet. Ask any question to start.
            </div>
          ) : (
            conversations.map((c) => {
              const isActive = activeConvId === c.id;
              return (
                <div
                  key={c.id}
                  className={`group p-2.5 rounded-xl border transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                      : 'bg-white hover:bg-[#FAFAFA] border-transparent hover:border-neutral-200'
                  }`}
                  onClick={() => openConversation(c.id)}
                >
                  {renamingConvId === c.id ? (
                    <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                      <input
                        type="text"
                        value={renameText}
                        onChange={(e) => setRenameText(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleRenameConversation(c.id)}
                        autoFocus
                        className="flex-1 px-2 py-0.5 rounded text-xs bg-white text-[#0A0A0A] border border-neutral-300 focus:outline-none"
                      />
                      <button
                        onClick={() => handleRenameConversation(c.id)}
                        className={`p-1 ${isActive ? 'text-white' : 'text-[#0A0A0A]'}`}
                      >
                        <Check className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => setRenamingConvId(null)}
                        className={`p-1 ${isActive ? 'text-neutral-300' : 'text-neutral-500'}`}
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-1.5">
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-semibold truncate">{c.title}</div>
                        <div
                          className={`text-[10px] font-mono mt-0.5 flex items-center gap-1.5 ${
                            isActive ? 'text-neutral-300' : 'text-neutral-500'
                          }`}
                        >
                          <span className="uppercase">{c.mode.replace('_', ' ')}</span>
                          <span>•</span>
                          <span>{c._count?.messages ?? 0} msgs</span>
                        </div>
                      </div>
                      <div
                        className="flex items-center gap-0.5 opacity-100 lg:opacity-0 lg:group-hover:opacity-100 transition-opacity shrink-0"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          onClick={() => {
                            setRenamingConvId(c.id);
                            setRenameText(c.title);
                          }}
                          title="Rename conversation"
                          aria-label="Rename conversation"
                          className={`min-h-[34px] min-w-[34px] inline-flex items-center justify-center rounded-lg ${isActive ? 'hover:text-neutral-300' : 'hover:text-[#0A0A0A]'}`}
                        >
                          <Edit2 className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => handleDeleteConversation(c.id)}
                          title="Delete conversation"
                          aria-label="Delete conversation"
                          className={`min-h-[34px] min-w-[34px] inline-flex items-center justify-center rounded-lg ${isActive ? 'hover:text-neutral-300' : 'hover:text-[#0A0A0A]'}`}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Security Notice Footer */}
        <div className="p-3 border-t border-neutral-200 bg-[#FAFAFA] text-[10px] font-mono text-neutral-600 flex items-center gap-2">
          <ShieldCheck className="w-3.5 h-3.5 text-[#0A0A0A] shrink-0" />
          <span>API keys stay server-side; documents indexed locally.</span>
        </div>
      </aside>

      {/* Main Chat Center Workspace */}
      <div className="flex-1 flex flex-col min-w-0 h-full">
        {/* Top Mode & Context Bar */}
        <div className="bg-white border-b border-neutral-200 px-3 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className="min-h-[40px] min-w-[40px] inline-flex items-center justify-center rounded-full bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] transition-colors shrink-0"
              title="Toggle conversation history"
              aria-label="Toggle conversation history"
            >
              <PanelLeft className="w-4 h-4" />
            </button>

            {/* Three Operating Modes */}
            <div className="flex items-center rounded-full border border-neutral-200 bg-[#FAFAFA] p-0.5 shrink-0">
              {(
                [
                  { id: 'general', label: 'General AI', icon: Sparkles },
                  { id: 'web_search', label: 'Web Search', icon: Globe },
                  { id: 'researchmate', label: 'ResearchMate', icon: FlaskConical },
                ] as const
              ).map((m) => {
                const Icon = m.icon;
                const active = mode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMode(m.id)}
                    title={m.label}
                    aria-label={m.label}
                    className={`min-h-[36px] flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11px] font-semibold transition-colors ${
                      active
                        ? 'bg-[#0A0A0A] text-white'
                        : 'text-neutral-600 hover:text-[#0A0A0A]'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5 shrink-0" />
                    <span className="hidden sm:inline">{m.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Active Project & Dataset Selectors */}
            <div className="flex flex-wrap items-center gap-1.5 min-w-0 max-w-full">
              <select
                value={selectedProjectId}
                onChange={(e) => setSelectedProjectId(e.target.value)}
                className="px-3 py-1.5 rounded-full bg-[#FAFAFA] border border-neutral-200 text-[11px] font-mono font-semibold max-w-[155px] sm:max-w-[180px] min-w-0 focus:outline-none focus:border-[#0A0A0A]"
                title="Active research project context"
                aria-label="Active research project"
              >
                <option value="">No Project (General)</option>
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    Project: {p.title}
                  </option>
                ))}
              </select>

              {activeProject?.datasets?.length > 0 && (
                <select
                  value={selectedDatasetId}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                  className="px-3 py-1.5 rounded-full bg-white border border-neutral-200 text-[11px] font-mono max-w-[140px] sm:max-w-[160px] min-w-0 focus:outline-none focus:border-[#0A0A0A]"
                  title="Active dataset"
                  aria-label="Active dataset"
                >
                  {activeProject.datasets.map((d: any) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.rowCount}×{d.columnCount})
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Uploaded Documents Toggle */}
            <button
              type="button"
              onClick={() => setDocsOpen((v) => !v)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11px] font-mono font-semibold border transition-colors ${
                docsOpen || documents.length > 0
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                  : 'bg-white text-neutral-700 border-neutral-200 hover:border-[#0A0A0A]'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Docs ({documents.length})</span>
              <ChevronDown className="w-3 h-3" />
            </button>

            {/* Clear chat */}
            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleClearConversation}
                className="px-3 py-1.5 rounded-full text-[11px] font-mono border border-neutral-200 bg-white hover:border-[#0A0A0A] text-neutral-600 hover:text-[#0A0A0A]"
                title="Clear messages in this conversation"
              >
                Clear
              </button>
            )}

            {/* Verified Model Indicator */}
            <div
              className={`hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11px] font-mono font-semibold border ${
                aiStatus?.active?.configured || aiStatus?.groq?.configured || aiStatus?.openai?.configured
                  ? 'bg-neutral-100 text-[#0A0A0A] border-neutral-300'
                  : 'bg-neutral-50 text-neutral-500 border-neutral-200'
              }`}
              title={`${String(activeProvider).toUpperCase()} AI Engine • Live Search & Tool Calling`}
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>{activeProvider === 'groq' ? `GROQ • ${verifiedModel}` : verifiedModel}</span>
            </div>

            <Link
              href="/settings"
              className="p-2 rounded-full bg-white border border-neutral-200 hover:border-[#0A0A0A] transition-colors"
              title="Configure Groq / AI API Key & Model"
            >
              <Settings className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>

        {/* Collapsible Document Intelligence Strip */}
        {docsOpen && (
          <div className="bg-[#FAFAFA] border-b border-neutral-200 px-4 py-3.5 space-y-2.5 shrink-0">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-[11px] font-mono font-semibold text-[#0A0A0A] flex items-center gap-2">
                <FileText className="w-3.5 h-3.5" />
                <span>Uploaded Document Search Engine (PDF, DOCX, DOC, TXT, MD, CSV, XLSX, XLS, JSON)</span>
              </div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadingDoc}
                className="px-3.5 py-1.5 rounded-full bg-[#0A0A0A] text-white text-[11px] font-semibold hover:bg-neutral-800 disabled:opacity-50"
              >
                {uploadingDoc ? 'Indexing...' : '+ Upload Document'}
              </button>
            </div>

            {docError && (
              <div className="p-2.5 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-[11px] font-mono text-[#0A0A0A] flex flex-wrap items-center justify-between gap-2">
                <span className="min-w-0 flex-1 break-words">{docError}</span>
                <button onClick={() => setDocError(null)} className="font-bold px-2 py-1 shrink-0" aria-label="Dismiss error">✕</button>
              </div>
            )}

            {documents.length > 0 ? (
              <div className="flex flex-wrap gap-2">
                {documents.map((doc) => (
                  <div
                    key={doc.id}
                    className="flex items-center gap-2 px-3 py-1 rounded-full bg-white border border-neutral-200 text-[11px] font-mono shadow-xs"
                  >
                    <span className="px-1.5 py-0.5 rounded-full bg-[#0A0A0A] text-white font-semibold uppercase text-[9px]">
                      {doc.fileType}
                    </span>
                    <span className="font-semibold truncate max-w-[180px]" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="text-neutral-500">
                      {doc.pageCount}p • {doc._count?.chunks ?? 0} chunks
                    </span>
                    <button
                      onClick={() => handleDeleteDocument(doc.id)}
                      className="text-neutral-400 hover:text-[#0A0A0A]"
                      title="Delete indexed document"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-[11px] font-mono text-neutral-500">
                No documents indexed yet. Upload a PDF report, Word doc, or spreadsheet to search by page, table, or semantic keywords.
              </div>
            )}
          </div>
        )}

        {/* Chat Feed Area */}
        <div className="flex-1 overflow-y-auto px-3 sm:px-6 py-6">
          <div className="max-w-4xl mx-auto space-y-5">
            {messages.length === 0 ? (
              <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-xs space-y-5 mt-2">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-neutral-200 pb-4">
                  <div>
                    <div className="text-[10px] font-mono font-semibold uppercase tracking-[0.18em] text-neutral-500">
                      Hybrid AI Search Engine • {verifiedModel.toUpperCase()}
                    </div>
                    <h2 className="text-xl font-bold text-[#0A0A0A] tracking-tight mt-1">
                      Ask anything — general knowledge, live internet research, uploaded reports, or datasets
                    </h2>
                  </div>
                  <span className="px-3 py-1 rounded-full bg-[#0A0A0A] text-white text-[10px] font-mono font-semibold self-start">
                    MODE: {mode.replace('_', ' ').toUpperCase()}
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {starterPrompts[mode].map((item, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => runStreamingQuery({ promptText: item.prompt })}
                      className="p-4 rounded-xl bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] hover:bg-white text-left transition-all"
                    >
                      <div className="text-[10px] font-mono font-semibold text-neutral-500 uppercase">
                        {item.label}
                      </div>
                      <div className="text-xs font-semibold text-[#0A0A0A] mt-1">{item.prompt}</div>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg, index) => {
                const isUser = msg.role === 'user';
                const isLastAssistant = !isUser && index === messages.length - 1;

                return (
                  <div
                    key={msg.id}
                    className={`w-full min-w-0 flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
                  >
                    <div className="flex flex-wrap items-center gap-2 mb-1.5 text-[10px] font-mono text-neutral-500">
                      <span className="font-semibold text-[#0A0A0A] uppercase">
                        {isUser ? 'You' : `ResearchMate (${msg.model || verifiedModel})`}
                      </span>
                      {msg.routeUsed && !isUser && (
                        <span className="px-2 py-0.5 rounded-full bg-neutral-100 text-[#0A0A0A] font-semibold border border-neutral-200 uppercase text-[9px]">
                          ROUTE: {msg.routeUsed.replace('_', ' ')}
                        </span>
                      )}
                      {msg.createdAt && <span>• {msg.createdAt}</span>}
                    </div>

                    <div
                      className={`p-3.5 sm:p-5 text-xs sm:text-[13px] rounded-2xl border select-text min-w-0 ${
                        isUser
                          ? 'bg-[#0A0A0A] text-white border-[#0A0A0A] shadow-sm max-w-[92%] sm:max-w-2xl'
                          : 'bg-white text-[#0A0A0A] border-neutral-200 shadow-xs w-full'
                      }`}
                    >
                      {editingMsgId === msg.id ? (
                        <div className="space-y-2 w-full max-w-full min-w-0 sm:min-w-[420px]">
                          <textarea
                            value={editingText}
                            onChange={(e) => setEditingText(e.target.value)}
                            rows={3}
                            className="w-full p-2.5 rounded-xl text-xs bg-white text-[#0A0A0A] border border-neutral-300 font-mono focus:outline-none"
                          />
                          <div className="flex justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setEditingMsgId(null)}
                              className="px-3 py-1 rounded-full text-[11px] bg-neutral-700 text-white"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                const text = editingText.trim();
                                setEditingMsgId(null);
                                if (text) {
                                  runStreamingQuery({ promptText: text, editFromMessageId: msg.id });
                                }
                              }}
                              className="px-3.5 py-1 rounded-full text-[11px] bg-white text-[#0A0A0A] font-semibold"
                            >
                              Save &amp; Resend
                            </button>
                          </div>
                        </div>
                      ) : isUser ? (
                        <div className="whitespace-pre-wrap leading-relaxed">{msg.content}</div>
                      ) : (
                        <>
                          {msg.errorNotice && (
                            <div className="mb-3 p-3.5 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs text-[#0A0A0A] space-y-1">
                              <div className="flex items-center gap-1.5 font-mono font-bold text-[#0A0A0A] uppercase">
                                <AlertTriangle className="w-4 h-4" />
                                <span>
                                  AI Service Error ({msg.errorNotice.status || msg.errorNotice.code || 'Error'})
                                </span>
                              </div>
                              <p className="font-mono text-[11px] text-neutral-700">{msg.errorNotice.message}</p>
                            </div>
                          )}

                          {msg.tools && msg.tools.length > 0 && (
                            <div className="mb-3 flex flex-wrap gap-1.5">
                              {msg.tools.map((t, i) => (
                                <span
                                  key={i}
                                  className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 text-[10px] font-mono font-semibold text-[#0A0A0A]"
                                >
                                  <Database className="w-3 h-3" />
                                  <span>Dataset Tool: {t.tool}</span>
                                </span>
                              ))}
                            </div>
                          )}

                          {msg.content ? (
                            <MarkdownMessage content={msg.content} />
                          ) : streaming && isLastAssistant && !msg.errorNotice ? (
                            <div className="flex items-center gap-2 font-mono text-xs text-neutral-500 animate-pulse">
                              <Bot className="w-4 h-4" />
                              <span>{liveStatus || 'Thinking...'}</span>
                            </div>
                          ) : null}

                          {/* Verified Sources & Citations Block */}
                          {msg.sources && msg.sources.length > 0 && (
                            <div className="mt-4 pt-3 border-t border-neutral-200 space-y-1.5">
                              <div className="text-[10px] font-mono font-bold uppercase text-neutral-500">
                                Verified Sources & Citations ({msg.sources.length})
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {msg.sources.map((src, idx) =>
                                  src.url ? (
                                    <a
                                      key={idx}
                                      href={src.url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FAFAFA] border border-neutral-200 hover:border-[#0A0A0A] text-[10px] font-mono transition-colors"
                                    >
                                      <Globe className="w-3 h-3 text-[#0A0A0A]" />
                                      <span className="font-semibold truncate max-w-[200px]">{src.title}</span>
                                      {src.publishedDate && (
                                        <span className="text-neutral-500">({src.publishedDate})</span>
                                      )}
                                      <ExternalLink className="w-2.5 h-2.5" />
                                    </a>
                                  ) : (
                                    <span
                                      key={idx}
                                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FAFAFA] border border-neutral-200 text-[10px] font-mono max-w-full min-w-0"
                                    >
                                      {src.kind === 'document' ? (
                                        <FileText className="w-3 h-3 text-[#0A0A0A] shrink-0" />
                                      ) : (
                                        <Database className="w-3 h-3 text-[#0A0A0A] shrink-0" />
                                      )}
                                      <span className="font-semibold truncate">{src.title}</span>
                                      {src.location && <span className="text-neutral-500 truncate">• {src.location}</span>}
                                    </span>
                                  )
                                )}
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </div>

                    {/* Message Action Toolbar */}
                    <div className="flex flex-wrap items-center gap-1.5 mt-1.5 px-1">
                      <button
                        type="button"
                        onClick={() => handleCopy(msg.id, msg.content)}
                        className="min-h-[34px] px-2.5 py-1 rounded-lg flex items-center gap-1 text-[10px] font-mono text-neutral-500 hover:text-[#0A0A0A] hover:bg-neutral-100"
                      >
                        {copiedId === msg.id ? (
                          <Check className="w-3 h-3 text-[#0A0A0A]" />
                        ) : (
                          <Copy className="w-3 h-3" />
                        )}
                        <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                      </button>

                      {isUser && !streaming && (
                        <button
                          type="button"
                          onClick={() => {
                            setEditingMsgId(msg.id);
                            setEditingText(msg.content);
                          }}
                          className="min-h-[34px] px-2.5 py-1 rounded-lg flex items-center gap-1 text-[10px] font-mono text-neutral-500 hover:text-[#0A0A0A] hover:bg-neutral-100"
                        >
                          <Edit2 className="w-3 h-3" />
                          <span>Edit</span>
                        </button>
                      )}

                      {isLastAssistant && !streaming && (
                        <button
                          type="button"
                          onClick={handleRegenerate}
                          className="min-h-[34px] px-2.5 py-1 rounded-lg flex items-center gap-1 text-[10px] font-mono text-neutral-500 hover:text-[#0A0A0A] hover:bg-neutral-100"
                        >
                          <RotateCcw className="w-3 h-3" />
                          <span>Regenerate</span>
                        </button>
                      )}
                    </div>
                  </div>
                );
              })
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Bottom Sticky Message Composer */}
        <div
          className="bg-white border-t border-neutral-200 px-3 sm:px-6 py-3.5 shrink-0"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f) handleDocumentUpload(f);
          }}
        >
          <div className="max-w-4xl mx-auto space-y-1.5">
            {streaming && liveStatus && (
              <div className="text-[10px] font-mono font-semibold text-neutral-600 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-[#0A0A0A] animate-ping" />
                <span>{liveStatus}</span>
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                runStreamingQuery({ promptText: inputPrompt });
              }}
              className="flex items-end gap-2 rounded-2xl bg-[#FAFAFA] border border-neutral-300 focus-within:border-[#0A0A0A] p-2 shadow-xs"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.docx,.doc,.txt,.md,.csv,.xlsx,.xls,.json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleDocumentUpload(f);
                  e.target.value = '';
                }}
              />

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadingDoc}
                title="Upload PDF, DOCX, DOC, TXT, MD, CSV, XLSX, XLS, or JSON"
                className="p-2 rounded-full bg-white border border-neutral-200 hover:border-[#0A0A0A] transition-colors shrink-0"
              >
                <Paperclip className="w-4 h-4" />
              </button>

              <textarea
                value={inputPrompt}
                onChange={(e) => setInputPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    runStreamingQuery({ promptText: inputPrompt });
                  }
                }}
                rows={1}
                placeholder={
                  mode === 'web_search'
                    ? `Search the live internet with ${activeProvider.toUpperCase()} AI...`
                    : mode === 'general'
                    ? 'Ask any general question or doubt (code, math, science, business, writing)...'
                    : 'Ask about your uploaded documents, dataset statistics, ML models, or literature...'
                }
                className="flex-1 min-w-0 bg-transparent px-2 py-2 text-sm font-sans resize-none max-h-40 focus:outline-none"
              />

              {streaming ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="px-4 py-2 rounded-full bg-[#262626] text-white font-semibold text-xs hover:bg-[#0A0A0A] flex items-center gap-1.5 shrink-0"
                >
                  <Square className="w-3.5 h-3.5 fill-white" />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!inputPrompt.trim()}
                  className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 transition-all disabled:opacity-40 flex items-center gap-1.5 shrink-0"
                >
                  <span>Send</span>
                  <Send className="w-3.5 h-3.5" />
                </button>
              )}
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
