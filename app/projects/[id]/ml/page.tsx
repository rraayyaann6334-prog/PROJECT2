'use client';

import React from 'react';
import { useParams } from 'next/navigation';
import AutoMlStudioView from '@/components/ml/AutoMlStudioView';

export default function MachineLearningLabPage() {
  const params = useParams();
  const projectId = params?.id as string;

  return <AutoMlStudioView initialProjectId={projectId} />;
}
