import { NextRequest, NextResponse } from 'next/server';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import prisma from '@/lib/db';
import { getOpenAIConfig } from '@/lib/scientific-inference';

function sanitizeEnvValue(raw: unknown): string {
  return String(raw ?? '')
    .replace(/[\r\n\0]/g, '')
    .trim();
}

function hashPin(pinCode: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(pinCode, salt, 32).toString('hex');
  return `scrypt:${salt}:${derived}`;
}

function checkPinMatch(pinCode: string, storedHash: string | null | undefined): boolean {
  if (!storedHash || !pinCode) return false;
  if (storedHash.startsWith('scrypt:')) {
    const parts = storedHash.split(':');
    if (parts.length !== 3) return false;
    const [, salt, expectedHex] = parts;
    const actual = crypto.scryptSync(pinCode, salt, 32);
    const expected = Buffer.from(expectedHex, 'hex');
    if (actual.length !== expected.length) return false;
    return crypto.timingSafeEqual(actual, expected);
  }
  const legacyB64 = Buffer.from(pinCode).toString('base64');
  const a = Buffer.from(legacyB64);
  const b = Buffer.from(storedHash);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

function upsertEnvVar(envContent: string, key: string, value: string): string {
  const cleaned = sanitizeEnvValue(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  const re = new RegExp(`^${key}=.*$`, 'gm');
  const line = `${key}="${cleaned}"`;
  if (re.test(envContent)) {
    return envContent.replace(re, line);
  }
  return `${envContent.trim()}\n${line}`;
}

export async function GET(req: NextRequest) {
  try {
    let settings = await prisma.systemSettings.findUnique({
      where: { id: 'system_settings' },
    });

    if (!settings) {
      settings = await prisma.systemSettings.create({
        data: {
          id: 'system_settings',
          ollamaEndpoint: 'http://localhost:11434',
          ollamaModel: 'llama3',
          journalPreset: 'nature',
          defaultDpi: 300,
          localPinProtected: false,
          autoSaveIntervalSec: 30,
        },
      });
    }

    const aiConfig = getOpenAIConfig();

    return NextResponse.json({
      ...settings,
      pinHash: settings.pinHash ? '******' : null,
      aiProvider: aiConfig.provider,
      groq: aiConfig.groq,
      openai: aiConfig.openai,
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

export async function PUT(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      ollamaEndpoint,
      ollamaModel,
      journalPreset,
      defaultDpi,
      localPinProtected,
      pinCode,
      autoSaveIntervalSec,
      aiProvider,
      groqApiKey,
      groqModel,
      openaiApiKey,
      openaiModel,
    } = body;

    if (
      aiProvider !== undefined ||
      groqApiKey !== undefined ||
      groqModel !== undefined ||
      openaiApiKey !== undefined ||
      openaiModel !== undefined
    ) {
      try {
        const envPath = path.join(process.cwd(), '.env');
        let envContent = fs.existsSync(envPath) ? fs.readFileSync(envPath, 'utf-8') : '';

        if (aiProvider !== undefined) {
          const val = sanitizeEnvValue(aiProvider).toLowerCase();
          if (val === 'groq' || val === 'openai' || val === '') {
            process.env.AI_PROVIDER = val;
            envContent = upsertEnvVar(envContent, 'AI_PROVIDER', val);
          }
        }

        if (groqApiKey !== undefined) {
          const val = sanitizeEnvValue(groqApiKey);
          process.env.GROQ_API_KEY = val;
          envContent = upsertEnvVar(envContent, 'GROQ_API_KEY', val);
        }

        if (groqModel !== undefined) {
          const val = sanitizeEnvValue(groqModel);
          process.env.GROQ_MODEL = val;
          envContent = upsertEnvVar(envContent, 'GROQ_MODEL', val);
        }

        if (openaiApiKey !== undefined) {
          const val = sanitizeEnvValue(openaiApiKey);
          process.env.OPENAI_API_KEY = val;
          envContent = upsertEnvVar(envContent, 'OPENAI_API_KEY', val);
        }

        if (openaiModel !== undefined) {
          const val = sanitizeEnvValue(openaiModel);
          process.env.OPENAI_MODEL = val;
          envContent = upsertEnvVar(envContent, 'OPENAI_MODEL', val);
        }

        fs.writeFileSync(envPath, envContent.trim() + '\n', 'utf-8');
      } catch (e) {
        console.warn('Failed to persist .env:', e);
      }
    }

    const existingSettings = await prisma.systemSettings.findUnique({
      where: { id: 'system_settings' },
    });

    let pinHash: string | null | undefined = undefined;
    const cleanPin = typeof pinCode === 'string' ? pinCode.trim() : '';
    if (cleanPin) {
      if (cleanPin.length < 4) {
        return NextResponse.json({ error: 'Access PIN must be at least 4 characters.' }, { status: 400 });
      }
      pinHash = hashPin(cleanPin);
    } else if (localPinProtected === true && !existingSettings?.pinHash) {
      return NextResponse.json(
        { error: 'Please set a 4+ character PIN when enabling local PIN protection.' },
        { status: 400 }
      );
    } else if (localPinProtected === false) {
      pinHash = null;
    }

    const updated = await prisma.systemSettings.upsert({
      where: { id: 'system_settings' },
      update: {
        ollamaEndpoint: ollamaEndpoint ?? undefined,
        ollamaModel: ollamaModel ?? undefined,
        journalPreset: journalPreset ?? undefined,
        defaultDpi: defaultDpi !== undefined ? Number(defaultDpi) : undefined,
        localPinProtected: localPinProtected ?? undefined,
        pinHash,
        autoSaveIntervalSec: autoSaveIntervalSec !== undefined ? Number(autoSaveIntervalSec) : undefined,
      },
      create: {
        id: 'system_settings',
        ollamaEndpoint: ollamaEndpoint || 'http://localhost:11434',
        ollamaModel: ollamaModel || 'llama3',
        journalPreset: journalPreset || 'nature',
        defaultDpi: defaultDpi ? Number(defaultDpi) : 300,
        localPinProtected: !!localPinProtected,
        pinHash,
        autoSaveIntervalSec: autoSaveIntervalSec ? Number(autoSaveIntervalSec) : 30,
      },
    });

    const aiConfig = getOpenAIConfig();

    return NextResponse.json({
      ...updated,
      pinHash: updated.pinHash ? '******' : null,
      aiProvider: aiConfig.provider,
      groq: aiConfig.groq,
      openai: aiConfig.openai,
    });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

export async function verifyPin(req: NextRequest) {
  try {
    const body = await req.json().catch(() => ({}));
    const pinCode = typeof body?.pinCode === 'string' ? body.pinCode.trim() : '';
    const settings = await prisma.systemSettings.findUnique({
      where: { id: 'system_settings' },
    });
    if (!settings?.localPinProtected || !settings?.pinHash) {
      return NextResponse.json({ valid: true, protected: false });
    }
    const valid = checkPinMatch(pinCode, settings.pinHash);
    if (!valid) {
      return NextResponse.json({ valid: false, error: 'Incorrect PIN.' }, { status: 401 });
    }
    return NextResponse.json({ valid: true, protected: true });
  } catch (error: any) {
    return NextResponse.json({ error: error.message || 'PIN verification failed' }, { status: 500 });
  }
}
