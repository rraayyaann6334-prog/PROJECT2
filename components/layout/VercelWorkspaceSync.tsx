'use client';

import { useEffect } from 'react';

const DB_NAME = 'researchmate_vercel_vault';
const STORE_NAME = 'projects';
const DB_VERSION = 1;

let installed = false;
let initialHydratePromise: Promise<void> | null = null;

function openVault(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === 'undefined' || !window.indexedDB) {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = window.indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getAllBundles(): Promise<any[]> {
  try {
    const db = await openVault();
    return await new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
      req.onerror = () => resolve([]);
    });
  } catch {
    return [];
  }
}

async function putBundle(bundle: any): Promise<void> {
  if (!bundle?.id) return;
  try {
    const db = await openVault();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(bundle);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {}
}

async function deleteBundle(projectId: string): Promise<void> {
  if (!projectId) return;
  try {
    const db = await openVault();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(projectId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {}
}

function extractProjectIdFromPath(pathname: string): string | null {
  const m = pathname.match(/^\/projects\/([0-9a-fA-F-]{8,})/);
  if (m && m[1] !== 'new') return m[1];
  return null;
}

function extractProjectIdFromApi(urlStr: string, responseJson: any): string | null {
  const apiMatch = urlStr.match(/\/api\/projects\/([0-9a-fA-F-]{8,})/);
  if (apiMatch) return apiMatch[1];

  try {
    const u = new URL(urlStr, window.location.origin);
    const qp = u.searchParams.get('projectId');
    if (qp) return qp;
  } catch {}

  if (responseJson && typeof responseJson === 'object') {
    if (responseJson.projectId) return responseJson.projectId;
    if (responseJson.dataset?.projectId) return responseJson.dataset.projectId;
    if (responseJson.analysis?.projectId) return responseJson.analysis.projectId;
    if (responseJson.model?.projectId) return responseJson.model.projectId;
    if (urlStr.includes('/api/projects') && responseJson.id) return responseJson.id;
  }

  return extractProjectIdFromPath(window.location.pathname);
}

async function syncProjectBundle(nativeFetch: typeof window.fetch, projectId: string) {
  if (!projectId) return;
  try {
    const res = await nativeFetch(`/api/projects/${projectId}/export-bundle?compact=1`);
    if (!res.ok) return;
    const data = await res.json();
    if (data?.project?.id) {
      await putBundle(data.project);
    }
  } catch {}
}

async function hydrateMissingProjects(
  nativeFetch: typeof window.fetch,
  forceAll = false
): Promise<boolean> {
  const bundles = await getAllBundles();
  if (bundles.length === 0) return false;

  let toHydrate = bundles;
  if (!forceAll) {
    try {
      const checkRes = await nativeFetch('/api/workspace/hydrate');
      if (checkRes.ok) {
        const checkData = await checkRes.json();
        const serverIds = new Set<string>(checkData?.projectIds || []);
        toHydrate = bundles.filter((b) => !serverIds.has(b.id));
      }
    } catch {}
  }

  if (toHydrate.length === 0) return false;

  // Hydrate one project per request to stay well within Vercel's 4.5 MB payload limit
  let hydratedAny = false;
  for (const bundle of toHydrate) {
    try {
      const res = await nativeFetch('/api/workspace/hydrate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ projects: [bundle] }),
      });
      if (res.ok) hydratedAny = true;
    } catch {}
  }
  return hydratedAny;
}

function installFetchInterceptor() {
  if (typeof window === 'undefined' || installed) return;
  installed = true;

  const nativeFetch = window.fetch.bind(window);

  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const urlStr =
      typeof input === 'string'
        ? input
        : input instanceof URL
        ? input.toString()
        : input.url;

    // Pass through non-API calls and internal hydration calls untouched
    if (!urlStr.includes('/api/') || urlStr.includes('/api/workspace/hydrate') || urlStr.includes('export-bundle')) {
      return nativeFetch(input, init);
    }

    // Ensure initial cold-start check/rehydration runs before first API request
    if (!initialHydratePromise) {
      initialHydratePromise = hydrateMissingProjects(nativeFetch, false).then(() => undefined);
    }
    await initialHydratePromise;

    const method = (
      init?.method ||
      (typeof input !== 'string' && !(input instanceof URL) ? input.method : 'GET')
    ).toUpperCase();

    let res = await nativeFetch(input, init);

    // Retry once with forced hydration if Vercel container rotated / cold-started mid-session
    if (res.status >= 400) {
      let shouldRetry = false;
      try {
        const text = await res.clone().text();
        if (
          res.status === 404 ||
          text.includes('Foreign key') ||
          text.includes('not found') ||
          text.includes('empty or file not found') ||
          text.includes('no longer exists')
        ) {
          shouldRetry = true;
        }
      } catch {}

      if (shouldRetry) {
        const rehydrated = await hydrateMissingProjects(nativeFetch, true);
        if (rehydrated) {
          res = await nativeFetch(input, init);
        }
      }
    } else if (method === 'GET' && /\/api\/projects(\?|$)/.test(urlStr)) {
      try {
        const data = await res.clone().json();
        if (Array.isArray(data) && data.length === 0) {
          const rehydrated = await hydrateMissingProjects(nativeFetch, true);
          if (rehydrated) {
            res = await nativeFetch(input, init);
          }
        }
      } catch {}
    } else if (method === 'GET' && /\/api\/datasets\?projectId=/.test(urlStr)) {
      try {
        const data = await res.clone().json();
        const pid = extractProjectIdFromApi(urlStr, null);
        if (Array.isArray(data) && data.length === 0 && pid) {
          const bundle = (await getAllBundles()).find((b) => b.id === pid);
          if (bundle?.datasets?.length > 0) {
            const rehydrated = await hydrateMissingProjects(nativeFetch, true);
            if (rehydrated) {
              res = await nativeFetch(input, init);
            }
          }
        }
      } catch {}
    }

    // Persist mutations and newly seen projects back into browser IndexedDB
    if (res.ok) {
      if (method === 'DELETE' && /\/api\/projects\/[^/]+$/.test(urlStr)) {
        const delId = urlStr.split('/').pop();
        if (delId) await deleteBundle(delId);
      } else if (
        (method === 'POST' || method === 'PUT' || method === 'DELETE') &&
        (/\/api\/(projects|datasets|stats|figures|ml|reports)/.test(urlStr) &&
          !urlStr.includes('/report/docx') &&
          !urlStr.includes('/ml/predict'))
      ) {
        let parsed: any = null;
        try {
          parsed = await res.clone().json();
        } catch {}
        const pid = extractProjectIdFromApi(urlStr, parsed);
        if (pid) {
          await syncProjectBundle(nativeFetch, pid);
        }
      } else if (method === 'GET' && /\/api\/projects\/[0-9a-fA-F-]{8,}$/.test(urlStr)) {
        try {
          const proj = await res.clone().json();
          if (proj?.id) {
            const existing = (await getAllBundles()).find((b) => b.id === proj.id);
            if (!existing) {
              await syncProjectBundle(nativeFetch, proj.id);
            }
          }
        } catch {}
      }
    }

    return res;
  };
}

export default function VercelWorkspaceSync({ enabled }: { enabled: boolean }) {
  useEffect(() => {
    if (enabled) {
      installFetchInterceptor();
    }
  }, [enabled]);

  return null;
}
