import fs from 'fs';
import path from 'path';
import { execFile, spawn } from 'child_process';
import { promisify } from 'util';
import { getDataDir } from '@/lib/local-storage';

const execFileAsync = promisify(execFile);

export function getAutoMlDirs() {
  const base = path.join(getDataDir(), 'automl');
  const jobsDir = path.join(base, 'jobs');
  const modelsDir = path.join(base, 'models');
  const predictionsDir = path.join(base, 'predictions');
  for (const dir of [base, jobsDir, modelsDir, predictionsDir]) {
    if (!fs.existsSync(/*turbopackIgnore: true*/ dir)) {
      fs.mkdirSync(/*turbopackIgnore: true*/ dir, { recursive: true });
    }
  }
  return { base, jobsDir, modelsDir, predictionsDir };
}

export function resolvePythonExecutable(): string | null {
  if (process.env.VERCEL === '1' || process.env.DISABLE_PYTHON_AUTOML === '1') {
    return null;
  }
  const candidates = [
    process.env.PYTHON_BIN,
    path.join(/*turbopackIgnore: true*/ process.cwd(), '.venv', 'bin', 'python'),
    path.join(/*turbopackIgnore: true*/ process.cwd(), '.venv', 'bin', 'python3'),
    '/opt/homebrew/bin/python3',
    '/usr/local/bin/python3',
    '/usr/bin/python3',
  ].filter(Boolean) as string[];

  for (const cand of candidates) {
    try {
      if (fs.existsSync(/*turbopackIgnore: true*/ cand)) {
        return cand;
      }
    } catch {}
  }
  return null;
}

export function isPythonAutoMlEnabled(): boolean {
  return resolvePythonExecutable() !== null;
}

export function isPythonRuntimeError(err: unknown): boolean {
  const msg = String((err as any)?.message || err || '');
  return (
    msg.includes('ENOENT') ||
    msg.includes('No module named') ||
    msg.includes('ModuleNotFoundError') ||
    msg.includes('Python executable not found')
  );
}

export function resolveDatasetStoragePath(datasetId: string, fallbackFilePath?: string | null): string {
  const jsonPath = path.join(getDataDir(), 'datasets', `${datasetId}.json`);
  if (fs.existsSync(/*turbopackIgnore: true*/ jsonPath)) {
    return jsonPath;
  }
  if (fallbackFilePath && fs.existsSync(/*turbopackIgnore: true*/ fallbackFilePath)) {
    return fallbackFilePath;
  }
  throw new Error(`Dataset file for '${datasetId}' not found on disk.`);
}

export async function runPythonAutoMlAction<T = any>(
  action: 'capabilities' | 'analyze' | 'predict',
  payload: Record<string, any> = {},
  timeoutMs = 120000
): Promise<T> {
  const { jobsDir } = getAutoMlDirs();
  const pythonBin = resolvePythonExecutable();
  if (!pythonBin) {
    throw new Error('Python executable not found (serverless fallback active).');
  }
  const token = `${action}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const inputPath = path.join(jobsDir, `${token}_in.json`);
  const outputPath = path.join(jobsDir, `${token}_out.json`);

  fs.writeFileSync(inputPath, JSON.stringify(payload), 'utf-8');

  try {
    await execFileAsync(
      pythonBin,
      ['-m', 'backend.api.runner', action, '--input', inputPath, '--output', outputPath],
      {
        cwd: process.cwd(),
        timeout: timeoutMs,
        maxBuffer: 25 * 1024 * 1024,
        env: {
          ...process.env,
          OMP_NUM_THREADS: '1',
          OPENBLAS_NUM_THREADS: '1',
          MKL_NUM_THREADS: '1',
          VECLIB_MAXIMUM_THREADS: '1',
        },
      }
    );

    if (!fs.existsSync(/*turbopackIgnore: true*/ outputPath)) {
      throw new Error(`Python AutoML '${action}' completed without producing output JSON.`);
    }
    const raw = fs.readFileSync(/*turbopackIgnore: true*/ outputPath, 'utf-8');
    return JSON.parse(raw) as T;
  } finally {
    for (const f of [inputPath, outputPath]) {
      try {
        if (fs.existsSync(/*turbopackIgnore: true*/ f)) fs.unlinkSync(f);
      } catch {}
    }
  }
}

export function launchBackgroundAutoMlJob(jobId: string, payload: Record<string, any>) {
  const { jobsDir, modelsDir } = getAutoMlDirs();
  const pythonBin = resolvePythonExecutable();
  if (!pythonBin) {
    throw new Error('Python executable not found (serverless fallback active).');
  }
  const inputPath = path.join(jobsDir, `${jobId}_input.json`);
  const progressFile = path.join(jobsDir, `${jobId}_progress.json`);
  const resultFile = path.join(jobsDir, `${jobId}_result.json`);
  const logFile = path.join(jobsDir, `${jobId}.log`);

  const fullPayload = {
    ...payload,
    jobId,
    progressFile,
    artifactDir: modelsDir,
  };

  fs.writeFileSync(inputPath, JSON.stringify(fullPayload), 'utf-8');
  fs.writeFileSync(
    progressFile,
    JSON.stringify({
      jobId,
      status: 'running',
      progressPct: 4,
      currentStage: 'Spawning Python AutoML engine',
      updatedAt: new Date().toISOString(),
    }),
    'utf-8'
  );

  const outFd = fs.openSync(logFile, 'a');
  const child = spawn(
    /*turbopackIgnore: true*/ pythonBin,
    ['-m', 'backend.api.runner', 'train', '--input', inputPath, '--output', resultFile],
    {
      cwd: /*turbopackIgnore: true*/ process.cwd(),
      detached: true,
      stdio: ['ignore', outFd, outFd],
      env: {
        ...process.env,
        OMP_NUM_THREADS: '1',
        OPENBLAS_NUM_THREADS: '1',
        MKL_NUM_THREADS: '1',
        VECLIB_MAXIMUM_THREADS: '1',
      },
    }
  );
  child.unref();
  try {
    fs.closeSync(outFd);
  } catch {}

  return { inputPath, progressFile, resultFile, logFile };
}

export function readAutoMlJobFiles(jobId: string): {
  progress: any | null;
  result: any | null;
} {
  const { jobsDir } = getAutoMlDirs();
  const progressPath = path.join(jobsDir, `${jobId}_progress.json`);
  const resultPath = path.join(jobsDir, `${jobId}_result.json`);

  let progress: any | null = null;
  let result: any | null = null;

  try {
    if (fs.existsSync(/*turbopackIgnore: true*/ progressPath)) {
      progress = JSON.parse(fs.readFileSync(progressPath, 'utf-8'));
    }
  } catch {}

  try {
    if (fs.existsSync(/*turbopackIgnore: true*/ resultPath)) {
      result = JSON.parse(fs.readFileSync(resultPath, 'utf-8'));
    }
  } catch {}

  return { progress, result };
}

export function cleanupAutoMlFiles(jobIds: string[], artifactPaths: string[] = []): number {
  const { base, jobsDir, modelsDir, predictionsDir } = getAutoMlDirs();
  const baseResolved = path.resolve(/*turbopackIgnore: true*/ base);
  let removed = 0;

  const tryUnlink = (filePath: string) => {
    try {
      const resolved = path.resolve(/*turbopackIgnore: true*/ filePath);
      if (!resolved.startsWith(baseResolved + path.sep)) return;
      if (fs.existsSync(/*turbopackIgnore: true*/ resolved)) {
        fs.unlinkSync(/*turbopackIgnore: true*/ resolved);
        removed++;
      }
    } catch {}
  };

  for (const ap of artifactPaths) {
    if (ap) tryUnlink(ap);
  }

  const jobIdSet = new Set(jobIds.filter(Boolean));
  if (jobIdSet.size > 0) {
    for (const dir of [jobsDir, modelsDir, predictionsDir]) {
      try {
        if (!fs.existsSync(/*turbopackIgnore: true*/ dir)) continue;
        const files = fs.readdirSync(/*turbopackIgnore: true*/ dir);
        for (const f of files) {
          for (const jid of jobIdSet) {
            if (f === `${jid}.log` || f.startsWith(`${jid}_`)) {
              tryUnlink(path.join(/*turbopackIgnore: true*/ dir, f));
              break;
            }
          }
        }
      } catch {}
    }
  }

  return removed;
}
