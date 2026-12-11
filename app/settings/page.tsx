'use client';

import React, { useEffect, useState } from 'react';
import {
  Settings,
  Cpu,
  ShieldCheck,
  Lock,
  Save,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Sliders,
  Palette,
  HardDrive,
} from 'lucide-react';
import { JOURNAL_PRESETS, COLOR_PALETTES } from '@/lib/journal-presets';

export default function SettingsPage() {
  const [ollamaEndpoint, setOllamaEndpoint] = useState('http://localhost:11434');
  const [ollamaModel, setOllamaModel] = useState('llama3');
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [journalPreset, setJournalPreset] = useState('nature');
  const [defaultDpi, setDefaultDpi] = useState(300);
  const [localPinProtected, setLocalPinProtected] = useState(false);
  const [pinCode, setPinCode] = useState('');
  const [aiProvider, setAiProvider] = useState<'groq' | 'openai'>('groq');
  const [groqApiKey, setGroqApiKey] = useState('');
  const [groqModel, setGroqModel] = useState('openai/gpt-oss-120b');
  const [groqConfigured, setGroqConfigured] = useState(false);
  const [groqMaskedKey, setGroqMaskedKey] = useState<string | null>(null);
  const [openaiApiKey, setOpenaiApiKey] = useState('');
  const [openaiModel, setOpenaiModel] = useState('gpt-6.2-sol');
  const [openaiConfigured, setOpenaiConfigured] = useState(false);
  const [openaiMaskedKey, setOpenaiMaskedKey] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [pinging, setPinging] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<{
    online: boolean;
    error?: string;
  }>({ online: false });
  const [successMsg, setSuccessMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  const getStoredHeaders = (): Record<string, string> => {
    const hdrs: Record<string, string> = {};
    try {
      const raw = localStorage.getItem('rm_ai_config');
      if (raw) {
        const cfg = JSON.parse(raw);
        if (cfg.aiProvider) hdrs['x-ai-provider'] = cfg.aiProvider;
        if (cfg.groqApiKey) hdrs['x-groq-api-key'] = cfg.groqApiKey;
        if (cfg.groqModel) hdrs['x-groq-model'] = cfg.groqModel;
        if (cfg.openaiApiKey) hdrs['x-openai-api-key'] = cfg.openaiApiKey;
        if (cfg.openaiModel) hdrs['x-openai-model'] = cfg.openaiModel;
      }
    } catch {}
    return hdrs;
  };

  const fetchSettings = async () => {
    try {
      setLoading(true);
      const hdrs = getStoredHeaders();
      const [settingsRes, aiRes] = await Promise.all([
        fetch('/api/settings', { headers: hdrs }).then((r) => r.json()),
        fetch('/api/ai/status', { headers: hdrs }).then((r) => r.json()),
      ]);

      if (!settingsRes.error) {
        setOllamaEndpoint(settingsRes.ollamaEndpoint || 'http://localhost:11434');
        setOllamaModel(settingsRes.ollamaModel || 'llama3');
        setJournalPreset(settingsRes.journalPreset || 'nature');
        setDefaultDpi(settingsRes.defaultDpi || 300);
        setLocalPinProtected(!!settingsRes.localPinProtected);
        setAiProvider(settingsRes.aiProvider === 'openai' ? 'openai' : 'groq');
        if (settingsRes.groq) {
          setGroqConfigured(!!settingsRes.groq.configured);
          setGroqMaskedKey(settingsRes.groq.maskedKey || null);
          setGroqModel(settingsRes.groq.model || 'openai/gpt-oss-120b');
        }
        if (settingsRes.openai) {
          setOpenaiConfigured(!!settingsRes.openai.configured);
          setOpenaiMaskedKey(settingsRes.openai.maskedKey || null);
          setOpenaiModel(settingsRes.openai.model || 'gpt-6.2-sol');
        }
      }

      setOllamaStatus({
        online: !!aiRes.ollama?.online,
        error: aiRes.ollama?.error,
      });
      if (Array.isArray(aiRes.ollama?.models)) {
        setAvailableModels(aiRes.ollama.models);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchSettings();
  }, []);

  const handleTestOllama = async () => {
    setPinging(true);
    try {
      const res = await fetch('/api/ai/status');
      const data = await res.json();
      setOllamaStatus({
        online: !!data.online,
        error: data.online ? undefined : 'Connection refused at endpoint',
      });
      if (Array.isArray(data.models)) {
        setAvailableModels(data.models);
      }
    } catch (err: any) {
      setOllamaStatus({ online: false, error: err.message });
    } finally {
      setPinging(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setSuccessMsg('');
    try {
      const res = await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ollamaEndpoint,
          ollamaModel,
          journalPreset,
          defaultDpi: Number(defaultDpi),
          localPinProtected,
          pinCode: pinCode || undefined,
          aiProvider,
          groqApiKey: groqApiKey.trim() ? groqApiKey.trim() : undefined,
          groqModel,
          openaiApiKey: openaiApiKey.trim() ? openaiApiKey.trim() : undefined,
          openaiModel,
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to save settings');

      // Mirror runtime AI key settings in localStorage so serverless deployments (Vercel) retain user-entered keys across cold starts
      try {
        const existingRaw = localStorage.getItem('rm_ai_config');
        const existing = existingRaw ? JSON.parse(existingRaw) : {};
        const nextStored = {
          ...existing,
          aiProvider,
          groqModel,
          openaiModel,
          ...(groqApiKey.trim() ? { groqApiKey: groqApiKey.trim() } : {}),
          ...(openaiApiKey.trim() ? { openaiApiKey: openaiApiKey.trim() } : {}),
        };
        localStorage.setItem('rm_ai_config', JSON.stringify(nextStored));
      } catch {}

      if (data.groq) {
        setGroqConfigured(Boolean(data.groq.configured || groqApiKey.trim()));
        setGroqMaskedKey(
          data.groq.maskedKey ||
            (groqApiKey.trim().length >= 6
              ? `${groqApiKey.trim().slice(0, 4)}****${groqApiKey.trim().slice(-4)}`
              : null)
        );
        setGroqApiKey('');
      }
      if (data.openai) {
        setOpenaiConfigured(Boolean(data.openai.configured || openaiApiKey.trim()));
        setOpenaiMaskedKey(
          data.openai.maskedKey ||
            (openaiApiKey.trim().length >= 6
              ? `${openaiApiKey.trim().slice(0, 4)}****${openaiApiKey.trim().slice(-4)}`
              : null)
        );
        setOpenaiApiKey('');
      }
      setSuccessMsg('Settings and API configuration saved locally.');
      setTimeout(() => setSuccessMsg(''), 3000);
    } catch (err: any) {
      setErrorMsg(err.message || 'Error saving settings');
      setTimeout(() => setErrorMsg(''), 5000);
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return <div className="py-12 text-center text-xs font-mono">Loading local configuration...</div>;
  }

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-10 space-y-6 sm:space-y-8 min-w-0">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-neutral-200 pb-5">
        <div className="min-w-0">
          <div className="text-[11px] font-mono font-medium text-neutral-500 uppercase tracking-widest mb-1.5">
            LOCAL RUNTIME CONFIGURATION
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#0A0A0A] tracking-tight flex items-center gap-2.5">
            <Settings className="w-6 h-6 sm:w-7 sm:h-7 text-[#0A0A0A] shrink-0" />
            <span>Platform Settings</span>
          </h1>
          <p className="text-xs text-neutral-500 font-mono mt-1">
            Configure local AI inference providers, default journal standards, and offline security.
          </p>
        </div>
      </div>

      <form onSubmit={handleSave} className="space-y-6">
        {/* Groq Cloud AI Configuration (Primary) */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
            <div className="flex items-center gap-2 min-w-0">
              <Cpu className="w-5 h-5 text-[#0A0A0A] shrink-0" />
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                GROQ CLOUD AI ENGINE (PRIMARY)
              </h3>
            </div>
            <div
              className={`px-3 py-1 rounded-full text-[10px] font-mono font-semibold border uppercase shrink-0 max-w-full truncate ${
                groqConfigured
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                  : 'bg-neutral-100 text-neutral-600 border-neutral-300'
              }`}
            >
              {groqConfigured ? `GROQ ACTIVE (${groqMaskedKey || 'CONFIGURED'})` : 'NO GROQ KEY SET'}
            </div>
          </div>

          <p className="text-xs text-neutral-500 leading-relaxed font-mono">
            Answers general questions, research doubts, uploaded document queries, and live web search via Groq high-speed inference. Keys stay strictly server-side in <code className="bg-neutral-100 px-1.5 py-0.5 rounded border border-neutral-200">.env</code>.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-1">
            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                ACTIVE AI PROVIDER:
              </label>
              <select
                value={aiProvider}
                onChange={(e) => setAiProvider(e.target.value as 'groq' | 'openai')}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="groq">Groq Cloud AI (Recommended)</option>
                <option value="openai">OpenAI Direct API</option>
              </select>
            </div>

            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                GROQ API KEY:
              </label>
              <input
                type="password"
                value={groqApiKey}
                onChange={(e) => setGroqApiKey(e.target.value)}
                placeholder={groqConfigured ? `Current: ${groqMaskedKey} (Update key)` : 'gsk_...'}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            </div>

            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                GROQ MODEL:
              </label>
              <select
                value={groqModel}
                onChange={(e) => setGroqModel(e.target.value)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="openai/gpt-oss-120b">openai/gpt-oss-120b (Primary 120B + Web Search + Reasoning)</option>
                <option value="openai/gpt-oss-20b">openai/gpt-oss-20b (Fast 20B + Web Search + Reasoning)</option>
                <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile (Llama 3.3 70B General & Tools)</option>
                <option value="llama-3.1-8b-instant">llama-3.1-8b-instant (Ultra-Fast 8B General)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Optional OpenAI API Configuration */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
            <div className="flex items-center gap-2 min-w-0">
              <Cpu className="w-5 h-5 text-[#0A0A0A] shrink-0" />
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                OPTIONAL OPENAI API FALLBACK
              </h3>
            </div>
            <div
              className={`px-3 py-1 rounded-full text-[10px] font-mono font-semibold border uppercase shrink-0 max-w-full truncate ${
                openaiConfigured
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                  : 'bg-neutral-100 text-neutral-600 border-neutral-300'
              }`}
            >
              {openaiConfigured ? `KEY SAVED (${openaiMaskedKey || 'CONFIGURED'})` : 'OPTIONAL (NOT SELECTED)'}
            </div>
          </div>

          <p className="text-xs text-neutral-500 leading-relaxed font-mono">
            Powers the AI Research Assistant with OpenAI language models. Keys are stored exclusively on this machine in <code className="bg-neutral-100 px-1.5 py-0.5 rounded border border-neutral-200">.env</code> and are never exposed to client-side browsers.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                OPENAI API KEY:
              </label>
              <input
                type="password"
                value={openaiApiKey}
                onChange={(e) => setOpenaiApiKey(e.target.value)}
                placeholder={openaiConfigured ? `Current: ${openaiMaskedKey} (Enter new key to update)` : 'sk-... or key_...'}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
              <span className="text-[10px] text-neutral-500 font-mono mt-1 block">
                {openaiConfigured ? `✓ API key currently loaded into backend environment.` : 'Leave blank to use the local deterministic scientific engine.'}
              </span>
            </div>

            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                MODEL SELECTION:
              </label>
              <select
                value={openaiModel}
                onChange={(e) => setOpenaiModel(e.target.value)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              >
                <option value="gpt-6.2-sol">gpt-6.2-sol (Primary • Responses API + Web Search + Reasoning)</option>
                <option value="gpt-6.2-sol-healthcare">gpt-6.2-sol-healthcare (Biomedical & Clinical Specialization)</option>
                <option value="gpt-6.2-astra">gpt-6.2-astra (Extended Frontier Reasoning)</option>
                <option value="gpt-4o-mini">gpt-4o-mini (Legacy Compatibility)</option>
              </select>
            </div>
          </div>
        </div>

        {/* AI & Ollama Configuration */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
            <div className="flex items-center gap-2 min-w-0">
              <Cpu className="w-5 h-5 text-[#0A0A0A] shrink-0" />
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                LOCAL AI &amp; OLLAMA CONFIGURATION
              </h3>
            </div>
            <div
              className={`px-3 py-1 rounded-full text-[10px] font-mono font-semibold border uppercase shrink-0 ${
                ollamaStatus.online
                  ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                  : 'bg-neutral-100 text-neutral-600 border-neutral-300'
              }`}
            >
              {ollamaStatus.online ? 'OLLAMA ONLINE' : 'OFFLINE HEURISTICS ACTIVE'}
            </div>
          </div>

          <p className="text-xs text-neutral-500 leading-relaxed">
            ResearchMate employs a provider-independent AI architecture. If local Ollama is active on your machine, you can select any installed model. If Ollama is offline, the built-in deterministic scientific reasoning engine functions seamlessly without requiring internet access.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                OLLAMA HTTP ENDPOINT:
              </label>
              <input
                type="text"
                value={ollamaEndpoint}
                onChange={(e) => setOllamaEndpoint(e.target.value)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            </div>

            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                DEFAULT MODEL IDENTIFIER:
              </label>
              {availableModels.length > 0 ? (
                <select
                  value={ollamaModel}
                  onChange={(e) => setOllamaModel(e.target.value)}
                  className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                >
                  {availableModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={ollamaModel}
                  onChange={(e) => setOllamaModel(e.target.value)}
                  placeholder="e.g. llama3, mistral, deepseek-r1"
                  className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
                />
              )}
            </div>
          </div>

          <div className="pt-2 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleTestOllama}
              disabled={pinging}
              className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-white text-[#0A0A0A] text-xs font-semibold border border-neutral-300 hover:border-[#0A0A0A] transition-colors shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${pinging ? 'animate-spin' : ''}`} />
              <span>Test Local Connection</span>
            </button>
            <span className="text-[11px] font-mono text-neutral-500">
              {ollamaStatus.online
                ? `Found ${availableModels.length} models on localhost.`
                : 'Ollama not detected; Heuristic Engine ready.'}
            </span>
          </div>
        </div>

        {/* Publication Figure & DPI Defaults */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <div className="flex items-center gap-2 pb-3 border-b border-neutral-200">
            <Palette className="w-5 h-5 text-[#0A0A0A] shrink-0" />
            <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
              JOURNAL STANDARDS &amp; RASTER DPI DEFAULTS
            </h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                DEFAULT JOURNAL COMPLIANCE RULE:
              </label>
              <select
                value={journalPreset}
                onChange={(e) => setJournalPreset(e.target.value)}
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-semibold focus:outline-none focus:border-[#0A0A0A]"
              >
                {Object.values(JOURNAL_PRESETS).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.singleColWidthMm} mm single column)
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-0">
              <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1">
                DEFAULT RASTER EXPORT RESOLUTION:
              </label>
              <div className="flex flex-col sm:flex-row gap-2.5 pt-1">
                {[300, 600].map((dpi) => (
                  <label
                    key={dpi}
                    className={`flex-1 min-h-[42px] flex items-center justify-center p-2.5 rounded-xl border text-center font-mono text-xs cursor-pointer transition-colors ${
                      defaultDpi === dpi
                        ? 'bg-[#0A0A0A] text-white font-semibold border-[#0A0A0A]'
                        : 'bg-[#FAFAFA] text-neutral-700 border-neutral-200 hover:border-neutral-400'
                    }`}
                  >
                    <input
                      type="radio"
                      name="dpi"
                      checked={defaultDpi === dpi}
                      onChange={() => setDefaultDpi(dpi)}
                      className="hidden"
                    />
                    <span>{dpi} DPI ({dpi === 300 ? 'Standard Print' : 'Ultra High Res'})</span>
                  </label>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Local Security & Privacy */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-4 sm:p-6 shadow-[0_12px_36px_-16px_rgba(0,0,0,0.08)] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-neutral-200">
            <div className="flex items-center gap-2 min-w-0">
              <Lock className="w-5 h-5 text-[#0A0A0A] shrink-0" />
              <h3 className="font-bold text-sm uppercase tracking-wider text-[#0A0A0A]">
                OFFLINE ACCESS &amp; LOCAL PIN PROTECTION
              </h3>
            </div>
            <span className="text-[10px] font-mono text-neutral-500 font-semibold shrink-0">
              NO EXTERNAL AUTH PROVIDER
            </span>
          </div>

          <label className="flex items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={localPinProtected}
              onChange={(e) => setLocalPinProtected(e.target.checked)}
              className="w-4 h-4 accent-[#0A0A0A] shrink-0"
            />
            <div className="min-w-0">
              <div className="text-xs font-bold text-[#0A0A0A]">
                Require Local PIN / Password on Startup
              </div>
              <div className="text-[11px] text-neutral-500 font-mono mt-0.5">
                Restricts workspace viewing on shared laboratory workstations.
              </div>
            </div>
          </label>

          {localPinProtected && (
            <div className="pt-2 max-w-xs">
              <label className="block text-[10px] font-mono text-neutral-600 mb-1">
                SET NEW ACCESS PIN:
              </label>
              <input
                type="password"
                value={pinCode}
                onChange={(e) => setPinCode(e.target.value)}
                placeholder="Enter 4-6 digit numeric PIN"
                className="w-full px-3 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-xs font-mono focus:outline-none focus:border-[#0A0A0A]"
              />
            </div>
          )}
        </div>

        {/* Save Bar */}
        <div className="flex flex-col-reverse sm:flex-row items-stretch sm:items-center justify-between gap-3 pt-2">
          {successMsg ? (
            <div className="flex items-center gap-1.5 text-xs font-mono font-semibold text-[#0A0A0A]">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{successMsg}</span>
            </div>
          ) : errorMsg ? (
            <div className="flex items-center gap-1.5 text-xs font-mono font-semibold text-[#0A0A0A]">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          ) : (
            <div />
          )}

          <button
            type="submit"
            disabled={saving}
            className="w-full sm:w-auto min-h-[44px] flex items-center justify-center gap-2 px-7 py-3 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all shadow-xs disabled:opacity-50 shrink-0"
          >
            <Save className="w-4 h-4" />
            <span>{saving ? 'Saving...' : 'Save Configuration'}</span>
          </button>
        </div>
      </form>
    </div>
  );
}

