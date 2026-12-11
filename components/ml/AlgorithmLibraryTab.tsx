'use client';

import React, { useMemo, useState } from 'react';
import { BookOpen, CheckCircle2, Columns, PlusCircle, Search, Sliders } from 'lucide-react';
import {
  AlgorithmMetadata,
  getCatalogAlgorithms,
  getCatalogCategories,
} from '@/lib/automl-catalog';

interface AlgorithmLibraryTabProps {
  capabilities: any;
  selectedForManual: string[];
  onToggleManualAlgorithm: (algoId: string) => void;
  onUseInManualMode: (algoId: string, preferredTask: string) => void;
}

const PROBLEM_LABELS: Record<string, string> = {
  all: 'All Tasks',
  classification: 'Classification',
  regression: 'Regression',
  clustering: 'Clustering',
  dimensionality_reduction: 'Dimensionality Reduction',
  anomaly_detection: 'Anomaly Detection',
  time_series: 'Time-Series Forecasting',
  association_rule_mining: 'Association Rule Mining',
};

export default function AlgorithmLibraryTab({
  capabilities,
  selectedForManual,
  onToggleManualAlgorithm,
  onUseInManualMode,
}: AlgorithmLibraryTabProps) {
  const categories = useMemo(() => getCatalogCategories(), []);
  const allAlgorithms = useMemo(() => getCatalogAlgorithms(), []);
  const libs = capabilities?.libraries || {};

  const [activeCategory, setActiveCategory] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [taskFilter, setTaskFilter] = useState('all');
  const [frameworkFilter, setFrameworkFilter] = useState('all');
  const [onlyAvailable, setOnlyAvailable] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [expandedId, setExpandedId] = useState<string | null>(allAlgorithms[0]?.id || null);

  const isAlgoAvailable = (a: AlgorithmMetadata) => {
    if (capabilities?.runtime === 'typescript-serverless') {
      return [
        'linear_regression', 'logistic_regression', 'ridge_regression',
        'decision_tree_classifier', 'decision_tree_regressor',
        'random_forest_classifier', 'random_forest_regressor',
        'naive_bayes', 'kmeans', 'minibatch_kmeans', 'pca', 'truncated_svd',
        'isolation_forest', 'exponential_smoothing', 'ts_gradient_boosting',
        'ts_random_forest', 'apriori', 'fp_growth', 'eclat',
      ].includes(a.id);
    }
    if (libs[a.library]?.installed) return true;
    if (['ts_gradient_boosting', 'ts_random_forest', 'hdbscan'].includes(a.id) && libs.sklearn?.installed) {
      return true;
    }
    return false;
  };

  const frameworks = useMemo(() => {
    const s = new Set(allAlgorithms.map((a) => a.library));
    return ['all', ...Array.from(s).sort()];
  }, [allAlgorithms]);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allAlgorithms.filter((a) => {
      if (activeCategory !== 'all' && a.categoryId !== activeCategory) return false;
      if (taskFilter !== 'all' && !a.supportedProblems.includes(taskFilter)) return false;
      if (frameworkFilter !== 'all' && a.library !== frameworkFilter) return false;
      if (onlyAvailable && !isAlgoAvailable(a)) return false;
      if (q) {
        const hay = `${a.name} ${a.category} ${a.description} ${a.library} ${a.supportedProblems.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [allAlgorithms, activeCategory, taskFilter, frameworkFilter, onlyAvailable, searchQuery, libs, capabilities]);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 4 ? [...prev, id] : [...prev.slice(1), id]
    );
  };

  const comparedAlgorithms = allAlgorithms.filter((a) => compareIds.includes(a.id));

  return (
    <div className="space-y-6">
      {/* Header & Search Controls */}
      <div className="bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-4 border-b border-neutral-200">
          <div>
            <span className="text-[10px] font-mono text-neutral-500 uppercase tracking-widest">
              13 CATEGORIES • {allAlgorithms.length} SCIENTIFIC ESTIMATORS
            </span>
            <h2 className="text-base font-bold text-[#0A0A0A] uppercase flex items-center gap-2">
              <BookOpen className="w-4 h-4" />
              <span>Comprehensive Machine Learning Algorithm Library</span>
            </h2>
          </div>
          <span className="px-3 py-1 rounded-full bg-neutral-100 border border-neutral-300 font-mono text-[10px] font-semibold text-[#0A0A0A] self-start">
            Showing {filtered.length} of {allAlgorithms.length} Algorithms
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-12 gap-3 font-mono text-xs">
          <div className="md:col-span-2 xl:col-span-5 relative min-w-0">
            <Search className="w-3.5 h-3.5 text-neutral-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search algorithm, library, or method..."
              className="w-full pl-9 pr-3 py-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 focus:outline-none focus:border-[#0A0A0A]"
            />
          </div>
          <div className="xl:col-span-3 min-w-0">
            <select
              value={taskFilter}
              onChange={(e) => setTaskFilter(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 font-semibold focus:outline-none focus:border-[#0A0A0A]"
              aria-label="Filter by ML Task"
            >
              {Object.entries(PROBLEM_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>
                  {lbl}
                </option>
              ))}
            </select>
          </div>
          <div className="xl:col-span-2 min-w-0">
            <select
              value={frameworkFilter}
              onChange={(e) => setFrameworkFilter(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl bg-[#FAFAFA] border border-neutral-300 font-semibold focus:outline-none focus:border-[#0A0A0A]"
              aria-label="Filter by Framework"
            >
              {frameworks.map((fw) => (
                <option key={fw} value={fw}>
                  {fw === 'all' ? 'All Frameworks' : fw}
                </option>
              ))}
            </select>
          </div>
          <label className="md:col-span-2 xl:col-span-2 min-h-[40px] flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-[#FAFAFA] border border-neutral-300 cursor-pointer select-none min-w-0">
            <input
              type="checkbox"
              checked={onlyAvailable}
              onChange={(e) => setOnlyAvailable(e.target.checked)}
              className="accent-[#0A0A0A]"
            />
            <span className="text-[11px] font-semibold">Runnable Only</span>
          </label>
        </div>
      </div>

      {/* Selected Side-by-Side Comparison Matrix */}
      {comparedAlgorithms.length >= 2 && (
        <div className="bg-white border-2 border-[#0A0A0A] rounded-2xl p-4 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 pb-3">
            <div className="flex items-center gap-2 font-bold text-xs uppercase text-[#0A0A0A]">
              <Columns className="w-4 h-4 shrink-0" />
              <span>Algorithm Side-by-Side Comparison ({comparedAlgorithms.length})</span>
            </div>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="min-h-[34px] px-3 py-1 rounded-full border border-neutral-300 hover:border-[#0A0A0A] text-[10px] font-mono shrink-0"
            >
              Clear Comparison
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#0A0A0A] text-white">
                <tr>
                  <th className="p-2.5">Property</th>
                  {comparedAlgorithms.map((a) => (
                    <th key={a.id} className="p-2.5">
                      {a.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-200">
                <tr>
                  <td className="p-2.5 font-bold">Category</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5">{a.category}</td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Problems</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5">{a.supportedProblems.join(', ')}</td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Library / Scaling</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5">
                      {a.library} • {a.requires_scaling ? 'Scaling Needed' : 'Scale Invariant'}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Complexity (Train / Mem)</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5">
                      {a.complexity.train} / {a.complexity.memory} ({a.complexity.level})
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Interpretable</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5">{a.interpretable ? 'White-Box' : 'Complex'}</td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Strengths</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5 text-[11px]">{a.advantages.slice(0, 2).join('; ')}</td>
                  ))}
                </tr>
                <tr>
                  <td className="p-2.5 font-bold">Limitations</td>
                  {comparedAlgorithms.map((a) => (
                    <td key={a.id} className="p-2.5 text-[11px]">{a.limitations.slice(0, 2).join('; ')}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 13-Category Sidebar + Algorithm Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-3 bg-white border border-neutral-200 rounded-2xl p-3 space-y-1">
          <div className="px-3 py-1.5 text-[10px] font-mono uppercase tracking-widest text-neutral-400">
            ALGORITHM CATEGORIES
          </div>
          <button
            type="button"
            onClick={() => setActiveCategory('all')}
            className={`w-full text-left px-3 py-2 rounded-xl text-xs font-mono flex items-center justify-between transition-colors ${
              activeCategory === 'all'
                ? 'bg-[#0A0A0A] text-white font-semibold'
                : 'text-neutral-700 hover:bg-neutral-100'
            }`}
          >
            <span>All 13 Categories</span>
            <span className="text-[10px] opacity-75">{allAlgorithms.length}</span>
          </button>
          {categories.map((cat) => {
            const count = allAlgorithms.filter((a) => a.categoryId === cat.id).length;
            const active = activeCategory === cat.id;
            return (
              <button
                key={cat.id}
                type="button"
                onClick={() => setActiveCategory(cat.id)}
                className={`w-full text-left px-3 py-2 rounded-xl text-xs font-mono flex items-center justify-between transition-colors ${
                  active ? 'bg-[#0A0A0A] text-white font-semibold' : 'text-neutral-700 hover:bg-neutral-100'
                }`}
              >
                <span className="truncate pr-2">{cat.order}. {cat.name}</span>
                <span className="text-[10px] opacity-75 shrink-0">{count}</span>
              </button>
            );
          })}
        </div>

        <div className="lg:col-span-9 space-y-3">
          {filtered.length === 0 ? (
            <div className="bg-white border border-neutral-200 rounded-2xl p-10 text-center text-xs font-mono text-neutral-500">
              No algorithms match the current category, task, framework, or search filters.
            </div>
          ) : (
            filtered.map((algo) => {
              const runnable = isAlgoAvailable(algo);
              const isExpanded = expandedId === algo.id;
              const isComparing = compareIds.includes(algo.id);
              const isQueued = selectedForManual.includes(algo.id);
              return (
                <div
                  key={algo.id}
                  className="bg-white border border-neutral-200 rounded-2xl p-5 space-y-3 transition-colors hover:border-neutral-400"
                >
                  <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-bold text-[#0A0A0A]">{algo.name}</h3>
                        <span className="px-2 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 text-[10px] font-mono text-neutral-700">
                          {algo.category}
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-neutral-100 border border-neutral-200 text-[10px] font-mono text-neutral-700">
                          {algo.library}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                            runnable
                              ? 'bg-[#0A0A0A] text-white'
                              : 'bg-neutral-100 text-neutral-500 border border-neutral-200'
                          }`}
                        >
                          {runnable ? 'Runnable Ready' : 'Requires Python Lib'}
                        </span>
                      </div>
                      <p className="text-xs font-mono text-neutral-600">{algo.description}</p>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 shrink-0 font-mono text-[10px]">
                      <button
                        type="button"
                        onClick={() => toggleCompare(algo.id)}
                        className={`px-2.5 py-1.5 rounded-full border transition-colors ${
                          isComparing
                            ? 'bg-[#0A0A0A] text-white border-[#0A0A0A]'
                            : 'bg-white text-neutral-700 border-neutral-300 hover:border-[#0A0A0A]'
                        }`}
                      >
                        {isComparing ? 'Comparing ✓' : 'Compare'}
                      </button>
                      {runnable && (
                        <button
                          type="button"
                          onClick={() => onUseInManualMode(algo.id, algo.supportedProblems[0] || 'classification')}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-full bg-[#0A0A0A] text-white hover:bg-neutral-800"
                        >
                          <PlusCircle className="w-3 h-3" />
                          <span>{isQueued ? 'Selected' : 'Manual Mode →'}</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setExpandedId(isExpanded ? null : algo.id)}
                        className="px-2.5 py-1.5 rounded-full border border-neutral-300 hover:border-[#0A0A0A]"
                      >
                        {isExpanded ? 'Hide Spec' : 'Details'}
                      </button>
                    </div>
                  </div>

                  {isExpanded && (
                    <div className="pt-3 border-t border-neutral-100 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                      <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                        <div className="font-bold uppercase text-[10px] text-[#0A0A0A]">
                          ADVANTAGES &amp; SUITABILITY CONDITIONS
                        </div>
                        {algo.advantages.map((adv, idx) => (
                          <div key={idx} className="text-neutral-700 flex items-start gap-1.5">
                            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#0A0A0A]" />
                            <span>{adv}</span>
                          </div>
                        ))}
                        <div className="pt-1 text-[11px] text-neutral-500">
                          Best When: {algo.suitabilityConditions.join(' • ')}
                        </div>
                      </div>

                      <div className="p-3 rounded-xl bg-[#FAFAFA] border border-neutral-200 space-y-1.5">
                        <div className="font-bold uppercase text-[10px] text-[#0A0A0A]">
                          LIMITATIONS, INPUTS &amp; COMPLEXITY
                        </div>
                        {algo.limitations.map((lim, idx) => (
                          <div key={idx} className="text-neutral-700">• {lim}</div>
                        ))}
                        <div className="pt-1 text-[11px] text-neutral-600">
                          Min Rows: N ≥ {algo.inputRequirements.minRows} • Scaling: {algo.requires_scaling ? 'Required' : 'No'} • Missing Native: {algo.inputRequirements.missingTolerant ? 'Yes' : 'Pipeline Imputed'}
                        </div>
                        <div className="text-[11px] text-neutral-600">
                          Complexity ({algo.complexity.level}): Train {algo.complexity.train} • Inference {algo.complexity.inference} • Memory {algo.complexity.memory}
                        </div>
                      </div>

                      {algo.hyperparameters.length > 0 && (
                        <div className="md:col-span-2 p-3 rounded-xl bg-white border border-neutral-200 space-y-1.5">
                          <div className="font-bold uppercase text-[10px] text-[#0A0A0A] flex items-center gap-1.5">
                            <Sliders className="w-3.5 h-3.5" />
                            <span>CONFIGURABLE HYPERPARAMETERS ({algo.hyperparameters.length})</span>
                          </div>
                          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                            {algo.hyperparameters.map((hp) => (
                              <div key={hp.name} className="p-2 rounded-lg bg-[#FAFAFA] border border-neutral-200">
                                <div className="font-bold text-[#0A0A0A]">{hp.label} ({hp.name})</div>
                                <div className="text-[10px] text-neutral-600">
                                  Default: {String(hp.default)}
                                  {hp.options ? ` • Options: ${hp.options.join(', ')}` : hp.min !== undefined ? ` • Range: ${hp.min}..${hp.max}` : ''}
                                </div>
                                <div className="text-[10px] text-neutral-500 mt-0.5">{hp.description}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
