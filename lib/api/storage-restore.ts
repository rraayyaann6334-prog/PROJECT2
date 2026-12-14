import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { getDataDir, getDatabaseFilePath } from '@/lib/local-storage';

const SAFE_BACKUP_NAME_RE = /^[a-zA-Z0-9_-]{1,128}$/;
const SAFE_DATASET_FILE_RE = /^[a-zA-Z0-9_-]+\.json$/i;

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const rawBackupName = typeof body?.backupName === 'string' ? body.backupName.trim() : '';

    if (!rawBackupName) {
      return NextResponse.json({ error: 'backupName is required' }, { status: 400 });
    }
    if (!SAFE_BACKUP_NAME_RE.test(rawBackupName)) {
      return NextResponse.json({ error: 'Invalid backupName format' }, { status: 400 });
    }

    const dataDir = getDataDir();
    const backupsRoot = path.resolve(dataDir, 'backups');
    const backupFolder = path.resolve(backupsRoot, rawBackupName);
    if (!backupFolder.startsWith(backupsRoot + path.sep)) {
      return NextResponse.json({ error: 'Invalid backup path' }, { status: 400 });
    }

    if (!fs.existsSync(backupFolder)) {
      return NextResponse.json({ error: 'Backup folder not found' }, { status: 404 });
    }

    // Restore database
    const backupDb = path.resolve(backupFolder, 'researchmate.db');
    if (backupDb.startsWith(backupFolder + path.sep) && fs.existsSync(backupDb)) {
      fs.copyFileSync(backupDb, getDatabaseFilePath());
    }

    // Restore datasets
    const backupDatasets = path.resolve(backupFolder, 'datasets');
    let restoredFiles = 0;
    if (backupDatasets.startsWith(backupFolder + path.sep) && fs.existsSync(backupDatasets)) {
      const destDatasets = path.resolve(dataDir, 'datasets');
      if (!fs.existsSync(destDatasets)) {
        fs.mkdirSync(destDatasets, { recursive: true });
      }
      const files = fs.readdirSync(backupDatasets);
      for (const file of files) {
        if (!SAFE_DATASET_FILE_RE.test(file)) continue;
        const srcFile = path.resolve(backupDatasets, file);
        const dstFile = path.resolve(destDatasets, file);
        if (!srcFile.startsWith(backupDatasets + path.sep) || !dstFile.startsWith(destDatasets + path.sep)) {
          continue;
        }
        fs.copyFileSync(srcFile, dstFile);
        restoredFiles++;
      }
    }

    return NextResponse.json({
      success: true,
      message: `Successfully restored backup "${rawBackupName}". Database and ${restoredFiles} datasets recovered.`,
    });
  } catch (error: any) {
    console.error('Restore error:', error);
    return NextResponse.json({ error: error.message || 'Restore failed' }, { status: 500 });
  }
}

