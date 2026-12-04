import fs from 'fs';
import path from 'path';
import prisma from './db';

export function getDataDir(): string {
  if (process.env.VERCEL === '1') {
    return path.join(/*turbopackIgnore: true*/ '/tmp', 'researchmate-data');
  }
  return path.join(/*turbopackIgnore: true*/ process.cwd(), 'data');
}

export function getDatabaseFilePath(): string {
  if (process.env.VERCEL === '1') {
    return '/tmp/researchmate.db';
  }
  return path.join(getDataDir(), 'researchmate.db');
}

const DATA_DIR = getDataDir();
const DATASETS_DIR = path.join(DATA_DIR, 'datasets');
const FIGURES_DIR = path.join(DATA_DIR, 'figures');
const REPORTS_DIR = path.join(DATA_DIR, 'reports');
const EXPORTS_DIR = path.join(DATA_DIR, 'exports');

export function ensureDirectories() {
  [DATA_DIR, DATASETS_DIR, FIGURES_DIR, REPORTS_DIR, EXPORTS_DIR].forEach((dir) => {
    if (!fs.existsSync(/*turbopackIgnore: true*/ dir)) {
      fs.mkdirSync(/*turbopackIgnore: true*/ dir, { recursive: true });
    }
  });
}

function getDirSizeBytes(dirPath: string): number {
  if (!fs.existsSync(dirPath)) return 0;
  let total = 0;
  const files = fs.readdirSync(dirPath);
  for (const file of files) {
    const filePath = path.join(dirPath, file);
    try {
      const stat = fs.statSync(filePath);
      if (stat.isDirectory()) {
        total += getDirSizeBytes(filePath);
      } else {
        total += stat.size;
      }
    } catch {}
  }
  return total;
}

export function saveDatasetFile(datasetId: string, rows: Record<string, any>[]): string {
  ensureDirectories();
  const filePath = path.join(DATASETS_DIR, `${datasetId}.json`);
  const fd = fs.openSync(filePath, 'w');
  fs.writeSync(fd, '[\n');
  const len = rows.length;
  for (let i = 0; i < len; i++) {
    const isLast = i === len - 1;
    fs.writeSync(fd, JSON.stringify(rows[i]) + (isLast ? '\n' : ',\n'));
  }
  fs.writeSync(fd, ']\n');
  fs.closeSync(fd);
  return filePath;
}

import readline from 'readline';

// Safe streaming parser avoiding V8 string limit errors
export function readDatasetFile(
  datasetId: string,
  maxRows = 10000,
  maxCells = 500000
): Record<string, any>[] {
  const filePath = path.join(DATASETS_DIR, `${datasetId}.json`);
  if (!fs.existsSync(filePath)) return [];

  try {
    const stat = fs.statSync(filePath);
    // If file is small (< 15MB), standard JSON.parse is fast and safe
    if (stat.size < 15 * 1024 * 1024) {
      try {
        const content = fs.readFileSync(filePath, 'utf-8');
        const parsed = JSON.parse(content);
        if (Array.isArray(parsed) && parsed.length > 0) {
          const colCount = Math.max(1, Object.keys(parsed[0] || {}).length);
          const effectiveMax = Math.min(maxRows, Math.max(100, Math.floor(maxCells / colCount)));
          return parsed.length > effectiveMax ? parsed.slice(0, effectiveMax) : parsed;
        }
      } catch {}
    }
  } catch {}

  // Safe chunked parser with bounded buffer and strict string limits
  const rows: Record<string, any>[] = [];
  try {
    const fd = fs.openSync(filePath, 'r');
    const bufferSize = 64 * 1024;
    const buffer = Buffer.alloc(bufferSize);
    let remainder = '';
    let bytesRead = 0;
    let effectiveMaxRows = maxRows;

    while ((bytesRead = fs.readSync(fd, buffer, 0, bufferSize, null)) > 0 && rows.length < effectiveMaxRows) {
      // Guard against runaway string length in remainder
      if (remainder.length > 1024 * 1024) {
        remainder = '';
      }
      const chunk = remainder + buffer.toString('utf-8', 0, bytesRead);
      const lines = chunk.split('\n');
      remainder = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed === '[' || trimmed === ']' || !trimmed) continue;
        const clean = trimmed.endsWith(',') ? trimmed.slice(0, -1) : trimmed;
        try {
          const parsedRow = JSON.parse(clean);
          rows.push(parsedRow);
          // Compute safe cell-bounded cap as soon as we know column width
          if (rows.length === 1) {
            const colCount = Math.max(1, Object.keys(parsedRow).length);
            effectiveMaxRows = Math.min(maxRows, Math.max(100, Math.floor(maxCells / colCount)));
          }
          if (rows.length >= effectiveMaxRows) break;
        } catch {}
      }
    }
    fs.closeSync(fd);
  } catch (err) {
    console.error('Error reading dataset chunked:', err);
  }

  return rows;
}

export async function readDatasetRowsAsync(
  datasetId: string,
  options?: {
    offset?: number;
    limit?: number;
    maxRows?: number;
    search?: string;
  }
): Promise<{ rows: Record<string, any>[]; totalScanned: number }> {
  const filePath = path.join(DATASETS_DIR, `${datasetId}.json`);
  if (!fs.existsSync(filePath)) return { rows: [], totalScanned: 0 };

  const offset = options?.offset ?? 0;
  const limit = options?.limit ?? 50;
  const maxRows = options?.maxRows ?? 25000;
  const search = options?.search ? options.search.toLowerCase() : '';

  const fileStream = fs.createReadStream(filePath, { encoding: 'utf-8' });
  const rl = readline.createInterface({
    input: fileStream,
    crlfDelay: Infinity,
  });

  const rows: Record<string, any>[] = [];
  let totalScanned = 0;
  let matchingCount = 0;

  for await (const line of rl) {
    const trimmed = line.trim();
    if (trimmed === '[' || trimmed === ']' || !trimmed) continue;

    totalScanned++;
    const clean = trimmed.endsWith(',') ? trimmed.slice(0, -1) : trimmed;

    try {
      const row = JSON.parse(clean);
      let match = true;
      if (search) {
        match = Object.values(row).some((val) =>
          val !== null && val !== undefined && String(val).toLowerCase().includes(search)
        );
      }

      if (match) {
        if (matchingCount >= offset && rows.length < limit) {
          rows.push(row);
        }
        matchingCount++;
      }
    } catch {}

    if (rows.length >= limit && !search) {
      rl.close();
      fileStream.destroy();
      break;
    }

    if (totalScanned >= maxRows) {
      rl.close();
      fileStream.destroy();
      break;
    }
  }

  return { rows, totalScanned };
}

export function deleteDatasetFile(datasetId: string) {
  const filePath = path.join(DATASETS_DIR, `${datasetId}.json`);
  if (fs.existsSync(filePath)) {
    fs.unlinkSync(filePath);
  }
}

export async function getLocalStorageStats(): Promise<{
  databaseSizeBytes: number;
  datasetsSizeBytes: number;
  figuresSizeBytes: number;
  reportsSizeBytes: number;
  totalSizeBytes: number;
  counts: {
    projects: number;
    datasets: number;
    analyses: number;
    figures: number;
    mlModels: number;
    reports: number;
  };
  paths: {
    dataDir: string;
    databaseFile: string;
    datasetsDir: string;
  };
}> {
  ensureDirectories();
  const dbFile = getDatabaseFilePath();
  let dbSize = 0;
  if (fs.existsSync(dbFile)) {
    dbSize = fs.statSync(dbFile).size;
  }

  const datasetsSize = getDirSizeBytes(DATASETS_DIR);
  const figuresSize = getDirSizeBytes(FIGURES_DIR);
  const reportsSize = getDirSizeBytes(REPORTS_DIR);

  const [projectsCount, datasetsCount, analysesCount, figuresCount, mlModelsCount, reportsCount] =
    await Promise.all([
      prisma.project.count(),
      prisma.dataset.count(),
      prisma.statisticalAnalysis.count(),
      prisma.scientificFigure.count(),
      prisma.mlModel.count(),
      prisma.researchReport.count(),
    ]);

  return {
    databaseSizeBytes: dbSize,
    datasetsSizeBytes: datasetsSize,
    figuresSizeBytes: figuresSize,
    reportsSizeBytes: reportsSize,
    totalSizeBytes: dbSize + datasetsSize + figuresSize + reportsSize,
    counts: {
      projects: projectsCount,
      datasets: datasetsCount,
      analyses: analysesCount,
      figures: figuresCount,
      mlModels: mlModelsCount,
      reports: reportsCount,
    },
    paths: {
      dataDir: DATA_DIR,
      databaseFile: dbFile,
      datasetsDir: DATASETS_DIR,
    },
  };
}

export async function vacuumDatabase(): Promise<{ success: boolean; freedBytes?: number }> {
  try {
    await prisma.$executeRawUnsafe('VACUUM;');
    return { success: true };
  } catch (err: any) {
    return { success: false };
  }
}

