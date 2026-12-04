'use client';

import React from 'react';
import { useParams } from 'next/navigation';
import FigureStudioView from '@/components/figures/FigureStudioView';

export default function ProjectFigureStudioPage() {
  const params = useParams();
  const projectId = params?.id as string;
  return <FigureStudioView initialProjectId={projectId} />;
}
