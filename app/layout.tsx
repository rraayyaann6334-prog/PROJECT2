import type { Metadata, Viewport } from 'next';
import './globals.css';
import AppNavbar from '@/components/layout/AppNavbar';
import AppShell from '@/components/layout/AppShell';
import VercelWorkspaceSync from '@/components/layout/VercelWorkspaceSync';
import WorkspacePinGate from '@/components/layout/WorkspacePinGate';
import { Suspense } from 'react';

export const metadata: Metadata = {
  title: 'ResearchMate | Local Scientific Visualization & Figure Platform',
  description:
    'Local AI-powered research visualization, scientific figure generation, machine learning evaluation, and statistical analysis platform.',
};

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  viewportFit: 'cover',
  themeColor: '#FAFAFA',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const isVercelServerless = process.env.VERCEL === '1';

  return (
    <html lang="en">
      <body className="min-h-screen bg-[#FAFAFA] text-[#0A0A0A] antialiased overflow-x-clip selection:bg-[#0A0A0A] selection:text-white">
        <VercelWorkspaceSync enabled={isVercelServerless} />
        <Suspense fallback={<div className="h-16 bg-white border-b border-neutral-200" />}>
          <AppNavbar />
        </Suspense>
        <Suspense fallback={<div className="p-8 text-center text-xs font-mono text-neutral-500">Loading workspace...</div>}>
          <WorkspacePinGate>
            <AppShell>{children}</AppShell>
          </WorkspacePinGate>
        </Suspense>
      </body>
    </html>
  );
}
