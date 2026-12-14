'use client';

import React, { useEffect, useState } from 'react';
import { Lock, ShieldCheck, KeyRound, AlertTriangle } from 'lucide-react';

const SESSION_UNLOCK_KEY = 'rm_pin_unlocked_v1';

export default function WorkspacePinGate({ children }: { children: React.ReactNode }) {
  const [checking, setChecking] = useState(true);
  const [locked, setLocked] = useState(false);
  const [pinInput, setPinInput] = useState('');
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    const checkLock = async () => {
      try {
        if (typeof window !== 'undefined' && sessionStorage.getItem(SESSION_UNLOCK_KEY) === '1') {
          if (active) setChecking(false);
          return;
        }
        const res = await fetch('/api/settings');
        const data = await res.json();
        if (active && res.ok && data?.localPinProtected) {
          setLocked(true);
        }
      } catch {
      } finally {
        if (active) setChecking(false);
      }
    };
    checkLock();
    return () => {
      active = false;
    };
  }, []);

  const handleUnlock = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pinInput.trim()) return;
    setVerifying(true);
    setError('');
    try {
      const res = await fetch('/api/settings/verify-pin', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pinCode: pinInput.trim() }),
      });
      const data = await res.json();
      if (!res.ok || !data?.valid) {
        setError(data?.error || 'Incorrect access PIN.');
        return;
      }
      try {
        sessionStorage.setItem(SESSION_UNLOCK_KEY, '1');
      } catch {}
      setLocked(false);
      setPinInput('');
    } catch {
      setError('Unable to verify PIN. Check local server status.');
    } finally {
      setVerifying(false);
    }
  };

  if (!checking && !locked) {
    return <>{children}</>;
  }

  if (checking) {
    return <>{children}</>;
  }

  return (
    <div className="fixed inset-0 z-50 bg-[#FAFAFA] flex items-center justify-center p-4">
      <div className="w-full max-w-md bg-white border border-neutral-200 rounded-2xl p-6 sm:p-8 shadow-xl space-y-5">
        <div className="flex items-center justify-between pb-3 border-b border-neutral-200">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-[#0A0A0A] text-white flex items-center justify-center">
              <Lock className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
                ResearchMate Security Gate
              </div>
              <h2 className="text-base font-extrabold text-[#0A0A0A]">
                Workspace Locked
              </h2>
            </div>
          </div>
          <ShieldCheck className="w-5 h-5 text-[#0A0A0A]" />
        </div>

        <p className="text-xs text-neutral-600 leading-relaxed">
          Local PIN protection is enabled for this workstation. Enter your configured workspace access PIN to continue.
        </p>

        <form onSubmit={handleUnlock} className="space-y-4">
          <div>
            <label className="block text-[10px] font-mono font-semibold text-neutral-600 mb-1.5">
              WORKSPACE ACCESS PIN
            </label>
            <input
              type="password"
              value={pinInput}
              onChange={(e) => setPinInput(e.target.value)}
              placeholder="Enter PIN..."
              autoFocus
              className="w-full px-3.5 py-2.5 rounded-lg bg-[#FAFAFA] border border-neutral-300 text-sm font-mono focus:outline-none focus:border-[#0A0A0A]"
            />
          </div>

          {error && (
            <div className="p-2.5 rounded-lg bg-neutral-100 border border-[#0A0A0A] text-xs font-mono text-[#0A0A0A] flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={verifying || !pinInput.trim()}
            className="w-full min-h-[42px] flex items-center justify-center gap-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold hover:bg-neutral-800 disabled:opacity-50"
          >
            <KeyRound className="w-3.5 h-3.5" />
            <span>{verifying ? 'Verifying...' : 'Unlock Workspace'}</span>
          </button>
        </form>
      </div>
    </div>
  );
}
