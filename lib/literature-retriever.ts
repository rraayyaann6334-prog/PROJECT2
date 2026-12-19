import { ReferenceItem } from '@/lib/report-engine';

export interface VerifiedLiteraturePaper extends ReferenceItem {
  verificationSource: 'OpenAlex' | 'CrossRef' | 'Verified Methodological Reference';
  url?: string;
  citedByCount?: number;
}

export interface LiteratureRetrievalResult {
  externalPapers: VerifiedLiteraturePaper[];
  methodReferences: VerifiedLiteraturePaper[];
  allReferences: VerifiedLiteraturePaper[];
  needsSourceVerification: boolean;
  verificationNotice: string;
  queryUsed: string;
}

function normalizeDoi(raw?: string | null): string {
  if (!raw) return '';
  return String(raw)
    .replace(/^https?:\/\/(dx\.)?doi\.org\//i, '')
    .trim();
}

function buildDomainQuery(params: {
  domain: string;
  projectTitle: string;
  datasetName: string;
  targetVariable?: string | null;
  taskType?: string | null;
  searchTerms?: string[];
  columnNames?: string[];
}): { query: string; coreDomainTokens: string[] } {
  const stopWords = new Set([
    'csv',
    'xlsx',
    'xls',
    'json',
    'under',
    '4mb',
    'dataset',
    'data',
    'analysis',
    'research',
    'project',
    'report',
    'study',
    'using',
    'with',
    'from',
    'and',
    'the',
    'for',
    'new',
    'scientific',
    'general',
    'applied',
    'quantitative',
    'analytics',
    'machine',
    'learning',
    'predictive',
    'modeling',
    'model',
    'classification',
    'regression',
    'empirical',
  ]);

  const rawSourceText = [
    ...(Array.isArray(params.searchTerms) ? params.searchTerms : []),
    params.domain,
    params.projectTitle,
    params.datasetName,
    ...(Array.isArray(params.columnNames) ? params.columnNames.slice(0, 10) : []),
  ]
    .join(' ')
    .replace(/[_.\-]+/g, ' ')
    .toLowerCase();

  const tokens: string[] = [];
  for (const w of rawSourceText.split(/[^a-z0-9]+/)) {
    if (w.length >= 3 && !stopWords.has(w) && !/^\d+$/.test(w) && !tokens.includes(w)) {
      tokens.push(w);
      if (tokens.length >= 7) break;
    }
  }

  // Prefer column-semantic search phrases cleanly when available
  const preferredPhrase = Array.isArray(params.searchTerms) && params.searchTerms.length > 0
    ? params.searchTerms[0].trim()
    : tokens.slice(0, 4).join(' ');

  const queryParts = [
    preferredPhrase,
    params.taskType && params.taskType !== 'none' && params.taskType !== 'exploratory' && params.taskType !== 'descriptive_only'
      ? params.taskType
      : '',
  ].filter(Boolean);

  const query = queryParts.join(' ').trim() || tokens.slice(0, 4).join(' ') || 'predictive modeling tabular data';
  return {
    query,
    coreDomainTokens: tokens,
  };
}

async function fetchOpenAlexWorks(query: string, timeoutMs = 4200): Promise<VerifiedLiteraturePaper[]> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const url =
      `https://api.openalex.org/works?search=${encodeURIComponent(query)}` +
      `&per-page=5&filter=has_doi:true,type:article&sort=relevance_score:desc` +
      `&select=id,doi,title,publication_year,authorships,primary_location,cited_by_count`;
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        'User-Agent': 'ResearchMateScientificPlatform/2.0 (mailto:support@researchmate.local)',
      },
    });
    if (!res.ok) return [];
    const json = await res.json();
    const works = Array.isArray(json?.results) ? json.results : [];
    const out: VerifiedLiteraturePaper[] = [];

    for (const w of works) {
      const doi = normalizeDoi(w.doi);
      const title = String(w.title || '').replace(/<[^>]+>/g, '').trim();
      const yearNum = Number(w.publication_year);
      if (!doi || !title || !Number.isFinite(yearNum) || yearNum < 1980 || yearNum > new Date().getFullYear()) {
        continue;
      }
      const authorships = Array.isArray(w.authorships) ? w.authorships : [];
      const authorNames = authorships
        .slice(0, 4)
        .map((a: any) => String(a?.author?.display_name || '').trim())
        .filter(Boolean);
      if (authorNames.length === 0) continue;
      const authorsStr = authorships.length > 4 ? `${authorNames.join(', ')}, et al.` : authorNames.join(', ');
      const journal =
        String(w?.primary_location?.source?.display_name || '').trim() || 'Peer-Reviewed Journal';

      out.push({
        id: `oa-${doi.replace(/[^a-zA-Z0-9]+/g, '-')}`,
        authors: authorsStr,
        year: String(yearNum),
        title,
        journal,
        doi,
        url: `https://doi.org/${doi}`,
        citedByCount: typeof w.cited_by_count === 'number' ? w.cited_by_count : undefined,
        verificationSource: 'OpenAlex',
      });
    }
    return out;
  } catch {
    return [];
  } finally {
    clearTimeout(timer);
  }
}

async function fetchCrossRefWorks(query: string, timeoutMs = 4200): Promise<VerifiedLiteraturePaper[]> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const url =
      `https://api.crossref.org/works?query=${encodeURIComponent(query)}` +
      `&rows=5&filter=type:journal-article&select=DOI,title,author,published,container-title,is-referenced-by-count`;
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        'User-Agent': 'ResearchMateScientificPlatform/2.0 (mailto:support@researchmate.local)',
      },
    });
    if (!res.ok) return [];
    const json = await res.json();
    const items = Array.isArray(json?.message?.items) ? json.message.items : [];
    const out: VerifiedLiteraturePaper[] = [];

    for (const item of items) {
      const doi = normalizeDoi(item.DOI);
      const rawTitle = Array.isArray(item.title) ? item.title[0] : item.title;
      const title = String(rawTitle || '').replace(/<[^>]+>/g, '').trim();
      const yearNum = Number(item?.published?.['date-parts']?.[0]?.[0]);
      if (!doi || !title || !Number.isFinite(yearNum) || yearNum < 1980 || yearNum > new Date().getFullYear()) {
        continue;
      }
      const authors = Array.isArray(item.author) ? item.author : [];
      const authorNames = authors
        .slice(0, 4)
        .map((a: any) => [a.family, a.given ? `${String(a.given)[0]}.` : ''].filter(Boolean).join(', ').trim())
        .filter(Boolean);
      if (authorNames.length === 0) continue;
      const authorsStr = authors.length > 4 ? `${authorNames.join(', ')}, et al.` : authorNames.join(', ');
      const journalRaw = Array.isArray(item['container-title']) ? item['container-title'][0] : item['container-title'];
      const journal = String(journalRaw || '').trim() || 'Peer-Reviewed Journal';

      out.push({
        id: `cr-${doi.replace(/[^a-zA-Z0-9]+/g, '-')}`,
        authors: authorsStr,
        year: String(yearNum),
        title,
        journal,
        doi,
        url: `https://doi.org/${doi}`,
        citedByCount:
          typeof item['is-referenced-by-count'] === 'number' ? item['is-referenced-by-count'] : undefined,
        verificationSource: 'CrossRef',
      });
    }
    return out;
  } catch {
    return [];
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Curated foundational methodological citations — ONLY included when the corresponding
 * statistical or ML method was genuinely executed on the project's dataset.
 */
function buildMethodologicalCitations(params: {
  algorithmsUsed: string[];
  analysesUsed: string[];
  isImbalancedClassification: boolean;
}): VerifiedLiteraturePaper[] {
  const refs: VerifiedLiteraturePaper[] = [];
  const algosLower = new Set(params.algorithmsUsed.map((a) => String(a).toLowerCase()));
  const statLower = new Set(params.analysesUsed.map((a) => String(a).toLowerCase()));

  if (algosLower.size > 0) {
    refs.push({
      id: 'method-pedregosa-2011',
      authors: 'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., et al.',
      year: '2011',
      title: 'Scikit-learn: Machine Learning in Python',
      journal: 'Journal of Machine Learning Research',
      volume: '12',
      pages: '2825-2830',
      doi: '10.5555/1953048.2078195',
      verificationSource: 'Verified Methodological Reference',
    });
  }
  if ([...algosLower].some((a) => a.includes('random_forest') || a.includes('extra_trees'))) {
    refs.push({
      id: 'method-breiman-2001',
      authors: 'Breiman, L.',
      year: '2001',
      title: 'Random Forests',
      journal: 'Machine Learning',
      volume: '45(1)',
      pages: '5-32',
      doi: '10.1023/A:1010933404324',
      verificationSource: 'Verified Methodological Reference',
    });
  }
  if ([...algosLower].some((a) => a.includes('gradient_boosting') || a.includes('xgboost') || a.includes('hist_gradient'))) {
    refs.push({
      id: 'method-friedman-2001',
      authors: 'Friedman, J. H.',
      year: '2001',
      title: 'Greedy function approximation: A gradient boosting machine',
      journal: 'The Annals of Statistics',
      volume: '29(5)',
      pages: '1189-1232',
      doi: '10.1214/aos/1013203451',
      verificationSource: 'Verified Methodological Reference',
    });
  }
  if ([...algosLower].some((a) => a.includes('xgboost'))) {
    refs.push({
      id: 'method-chen-guestrin-2016',
      authors: 'Chen, T., & Guestrin, C.',
      year: '2016',
      title: 'XGBoost: A Scalable Tree Boosting System',
      journal: 'Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining',
      pages: '785-794',
      doi: '10.1145/2939672.2939785',
      verificationSource: 'Verified Methodological Reference',
    });
  }
  if (params.isImbalancedClassification && algosLower.size > 0) {
    refs.push({
      id: 'method-saito-rehmsmeier-2015',
      authors: 'Saito, T., & Rehmsmeier, M.',
      year: '2015',
      title: 'The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets',
      journal: 'PLOS ONE',
      volume: '10(3)',
      pages: 'e0118432',
      doi: '10.1371/journal.pone.0118432',
      verificationSource: 'Verified Methodological Reference',
    });
  }
  if ([...statLower].some((s) => s.includes('ttest') || s.includes('t-test'))) {
    refs.push({
      id: 'method-welch-1947',
      authors: 'Welch, B. L.',
      year: '1947',
      title: 'The generalization of "Student\'s" problem when several different population variances are involved',
      journal: 'Biometrika',
      volume: '34(1/2)',
      pages: '28-35',
      doi: '10.1093/biomet/34.1-2.28',
      verificationSource: 'Verified Methodological Reference',
    });
  }

  return refs;
}

/**
 * Retrieves real verified academic sources from OpenAlex / CrossRef without ever fabricating DOIs or authors.
 */
export async function retrieveVerifiedLiterature(params: {
  domain: string;
  projectTitle: string;
  datasetName: string;
  targetVariable?: string | null;
  taskType?: string | null;
  searchTerms?: string[];
  columnNames?: string[];
  algorithmsUsed: string[];
  analysesUsed: string[];
  isImbalancedClassification: boolean;
}): Promise<LiteratureRetrievalResult> {
  const { query: queryUsed, coreDomainTokens } = buildDomainQuery(params);

  const [oaPapers, crPapers] = await Promise.all([
    fetchOpenAlexWorks(queryUsed),
    fetchCrossRefWorks(queryUsed),
  ]);

  const domainRelevantScore = (paper: VerifiedLiteraturePaper) => {
    const hay = `${paper.title} ${paper.journal}`.toLowerCase();
    return coreDomainTokens.filter((t) => hay.includes(t)).length;
  };

  const seenDoi = new Set<string>();
  const scoredCandidates = [...oaPapers, ...crPapers]
    .map((p) => ({ paper: p, score: domainRelevantScore(p) }))
    // Require at least 1 domain token overlap when domain tokens exist so totally off-topic papers never leak in
    .filter((item) => coreDomainTokens.length === 0 || item.score >= 1)
    .sort((a, b) => b.score - a.score || (b.paper.citedByCount ?? 0) - (a.paper.citedByCount ?? 0));

  const externalPapers: VerifiedLiteraturePaper[] = [];
  for (const { paper: p } of scoredCandidates) {
    const k = String(p.doi || '').toLowerCase();
    if (!k || seenDoi.has(k)) continue;
    seenDoi.add(k);
    externalPapers.push(p);
    if (externalPapers.length >= 6) break;
  }

  const methodReferences = buildMethodologicalCitations({
    algorithmsUsed: params.algorithmsUsed,
    analysesUsed: params.analysesUsed,
    isImbalancedClassification: params.isImbalancedClassification,
  });

  const allReferences: VerifiedLiteraturePaper[] = [...externalPapers];
  for (const mRef of methodReferences) {
    const k = String(mRef.doi || '').toLowerCase();
    if (!k || !seenDoi.has(k)) {
      if (k) seenDoi.add(k);
      allReferences.push(mRef);
    }
  }

  const needsSourceVerification = externalPapers.length === 0;
  const verificationNotice = needsSourceVerification
    ? 'Live external bibliographic lookup (OpenAlex / CrossRef) returned no verified domain articles in this session. Methodological citations remain strictly factual; domain literature statements require independent scholarly verification prior to submission.'
    : `Verified ${externalPapers.length} domain peer-reviewed article(s) via live OpenAlex/CrossRef DOI lookup (${methodReferences.length} methodological reference(s) also linked to executed algorithms).`;

  return {
    externalPapers,
    methodReferences,
    allReferences,
    needsSourceVerification,
    verificationNotice,
    queryUsed,
  };
}
