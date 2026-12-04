'use client';

import React, { Component } from 'react';
import { useParams } from 'next/navigation';
import Link from 'next/link';
import ReportStudioView from '@/components/reports/ReportStudioView';

class ReportPageErrorBoundary extends Component<
  { projectId: string; children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { projectId: string; children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Unexpected rendering error' };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="max-w-xl mx-auto py-20 text-center space-y-4">
          <h2 className="text-xl font-bold text-[#0A0A0A]">Report Generator Encountered an Issue</h2>
          <p className="text-xs font-mono text-neutral-600">{this.state.message}</p>
          <div className="flex justify-center gap-3">
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 rounded-full bg-[#0A0A0A] text-white text-xs font-semibold"
            >
              Retry Report Studio
            </button>
            <Link
              href={`/projects/${this.props.projectId}`}
              className="px-4 py-2 rounded-full bg-white border border-neutral-300 text-xs font-semibold"
            >
              Back to Project
            </Link>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function ReportGeneratorPage() {
  const params = useParams();
  const projectId = params?.id as string;

  return (
    <ReportPageErrorBoundary projectId={projectId}>
      <ReportStudioView projectId={projectId} />
    </ReportPageErrorBoundary>
  );
}
