'use client';

import React, { useCallback, useEffect, useState, Suspense } from 'react';
import { useParams, usePathname } from 'next/navigation';
import ProjectSidebar from '@/components/layout/ProjectSidebar';
import { ProjectProvider } from '@/lib/project-context';

function ProjectLayoutInner({ children }: { children: React.ReactNode }) {
  const params = useParams();
  const pathname = usePathname();
  const id = params?.id as string;
  const isAiWorkspace = pathname?.endsWith('/ai');
  const [project, setProject] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const refreshProject = useCallback(async () => {
    if (!id) return null;
    try {
      const res = await fetch(`/api/projects/${id}`);
      const data = await res.json();
      if (!data.error) {
        setProject(data);
        return data;
      }
    } catch (err) {
      console.error(err);
    }
    return null;
  }, [id]);

  useEffect(() => {
    if (!id) return;
    refreshProject().finally(() => setLoading(false));
  }, [id, refreshProject]);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[calc(100dvh-3.5rem)] text-xs font-mono text-neutral-500">
        Loading local project workspace...
      </div>
    );
  }

  if (!project) {
    return (
      <div className="max-w-xl mx-auto py-16 text-center space-y-3">
        <h2 className="text-xl font-bold">Project not found</h2>
        <p className="text-xs text-neutral-600">
          The requested local research project does not exist in the SQLite database.
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col lg:flex-row min-h-[calc(100dvh-3.5rem)] sm:min-h-[calc(100vh-4rem)] min-w-0">
      <ProjectSidebar
        projectId={project.id}
        projectTitle={project.title}
        targetJournal={project.targetJournal}
        fieldOfStudy={project.fieldOfStudy}
      />
      <div
        className={`flex-1 min-w-0 w-full overflow-x-clip bg-[#FAFAFA] ${
          isAiWorkspace ? 'p-0' : 'p-4 sm:p-6 lg:p-10 pb-24 md:pb-8 lg:pb-10'
        }`}
      >
        <ProjectProvider value={{ project, setProject, refreshProject }}>
          {children}
        </ProjectProvider>
      </div>
    </div>
  );
}

export default function ProjectLayout({ children }: { children: React.ReactNode }) {
  return (
    <Suspense fallback={<div className="p-8 text-center text-xs font-mono">Initializing project workspace...</div>}>
      <ProjectLayoutInner>{children}</ProjectLayoutInner>
    </Suspense>
  );
}
