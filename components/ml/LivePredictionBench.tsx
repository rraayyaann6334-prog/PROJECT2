'use client';

import React, { useEffect, useState } from 'react';
import { Play, Sparkles, CheckCircle2, AlertCircle } from 'lucide-react';
import { parseJsonResponse } from '@/lib/http-response';

interface LivePredictionBenchProps {
  modelId: string;
  modelName: string;
  algorithm: string;
  taskType: string;
  features: string[];
}

export default function LivePredictionBench({
  modelId,
  modelName,
  algorithm,
  taskType,
  features,
}: LivePredictionBenchProps) {
  const [inputs, setInputs] = useState<Record<string, string>>(() => {
    const init: Record<string, string> = {};
    features.forEach((f) => (init[f] = '0'));
    return init;
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    prediction: any;
    confidence?: number;
    explanation?: string;
  } | null>(null);

  const featuresKey = features.join('|');
  useEffect(() => {
    const init: Record<string, string> = {};
    features.forEach((f) => (init[f] = '0'));
    setInputs(init);
    setResult(null);
    setError(null);
  }, [modelId, featuresKey]);

  const handleInputChange = (feat: string, val: string) => {
    setInputs((prev) => ({
      ...prev,
      [feat]: val,
    }));
  };

  const handleRunPredict = async () => {
    const parsedInputs: Record<string, any> = {};
    for (const f of features) {
      const raw = (inputs[f] ?? '').trim();
      if (raw === '') {
        setError(`Enter a value for feature "${f}".`);
        return;
      }
      const num = Number(raw);
      parsedInputs[f] = !Number.isNaN(num) ? num : raw;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch('/api/ml/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId, inputValues: parsedInputs }),
      });
      const data = await parseJsonResponse(res, 'Prediction failed');
      setResult(data);
    } catch (err: any) {
      setError(err.message || 'Inference error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white border border-neutral-200 rounded-2xl p-5 shadow-[0_10px_30px_-16px_rgba(0,0,0,0.08)]">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 mb-4 border-b border-neutral-200">
        <div className="min-w-0">
          <h3 className="font-bold text-sm text-[#0A0A0A] uppercase tracking-wider flex items-center gap-2">
            <Play className="w-4 h-4 text-[#0A0A0A] shrink-0" />
            <span>Interactive Live Inference Bench</span>
          </h3>
          <p className="text-[11px] text-neutral-500 font-mono mt-0.5">
            Model: {modelName} ({algorithm.toUpperCase()})
          </p>
        </div>
        <button
          onClick={handleRunPredict}
          disabled={loading}
          className="min-h-[40px] flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#0A0A0A] text-white font-semibold text-xs hover:bg-neutral-800 hover:-translate-y-0.5 transition-all disabled:opacity-50 shrink-0"
        >
          {loading ? 'Evaluating...' : 'Run Prediction'}
        </button>
      </div>

      {error && (
        <div className="mb-3 px-3 py-2 rounded-xl bg-neutral-100 border border-[#0A0A0A] text-xs font-mono font-semibold text-[#0A0A0A] flex flex-wrap items-center justify-between gap-2">
          <span className="min-w-0 break-words">{error}</span>
          <button onClick={() => setError(null)} className="text-[10px] text-neutral-600 hover:text-[#0A0A0A] shrink-0">
            DISMISS
          </button>
        </div>
      )}

      {/* Feature input grid */}
      <div className="grid grid-cols-1 min-[420px]:grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-3 mb-4">
        {features.map((feat) => (
          <div key={feat} className="p-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-200">
            <label className="block text-[10px] font-mono font-semibold text-neutral-600 uppercase truncate mb-1">
              {feat}
            </label>
            <input
              type="number"
              step="any"
              value={inputs[feat] ?? ''}
              onChange={(e) => handleInputChange(feat, e.target.value)}
              className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-neutral-300 text-xs font-mono font-semibold text-[#0A0A0A] focus:outline-none focus:border-[#0A0A0A]"
            />
          </div>
        ))}
      </div>

      {/* Prediction Output */}
      {result && (
        <div className="p-4 rounded-xl bg-[#0A0A0A] text-white flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
          <div>
            <div className="text-[10px] font-mono tracking-widest text-neutral-400 uppercase">
              PREDICTED OUTCOME ({taskType.toUpperCase()})
            </div>
            <div className="text-xl font-bold text-white mt-0.5 flex flex-wrap items-center gap-2">
              <span>{String(result.prediction)}</span>
              {result.confidence !== undefined && (
                <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-white text-[#0A0A0A] font-mono font-bold">
                  {(result.confidence * 100).toFixed(1)}% CONFIDENCE
                </span>
              )}
            </div>
            {result.explanation && (
              <p className="text-[11px] text-neutral-300 font-mono mt-1">
                {result.explanation}
              </p>
            )}
          </div>
          <div className="text-right shrink-0">
            <span className="text-[10px] font-mono text-neutral-300 flex items-center gap-1">
              <CheckCircle2 className="w-3.5 h-3.5 text-white" />
              <span>Verified Local Inference</span>
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

