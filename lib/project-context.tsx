'use client';

import React, { createContext, useContext } from 'react';

export interface ProjectContextValue {
  project: any | null;
  setProject: React.Dispatch<React.SetStateAction<any | null>>;
  refreshProject: () => Promise<any | null>;
}

const ProjectContext = createContext<ProjectContextValue | null>(null);

export function ProjectProvider({
  value,
  children,
}: {
  value: ProjectContextValue;
  children: React.ReactNode;
}) {
  return <ProjectContext.Provider value={value}>{children}</ProjectContext.Provider>;
}

export function useProjectContext(): ProjectContextValue | null {
  return useContext(ProjectContext);
}
