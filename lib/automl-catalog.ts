import rawCatalog from '@/backend/automl/algorithms_catalog.json';

export interface HyperparameterSpec {
  name: string;
  label: string;
  type: 'number' | 'integer' | 'boolean' | 'select';
  default: number | boolean | string;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  description: string;
}

export interface AlgorithmCategoryMeta {
  id: string;
  name: string;
  description: string;
  order: number;
}

export interface AlgorithmMetadata {
  id: string;
  name: string;
  categoryId: string;
  category: string;
  description: string;
  supportedProblems: string[];
  inputRequirements: {
    minRows: number;
    numericRequired: boolean;
    scalingRequired: boolean;
    missingTolerant: boolean;
    categoricalHandling: string;
    sequenceOrderRequired?: boolean;
    transactionalBaskets?: boolean;
  };
  advantages: string[];
  limitations: string[];
  complexity: {
    train: string;
    inference: string;
    memory: string;
    level: 'Low' | 'Moderate' | 'High' | 'Very High';
  };
  library: string;
  interpretable: boolean;
  requires_scaling: boolean;
  tierBias: 'best' | 'alternative' | 'advanced';
  tsSupported: boolean;
  hyperparameters: HyperparameterSpec[];
  suitabilityConditions: string[];
}

const typedCatalog = rawCatalog as {
  categories: AlgorithmCategoryMeta[];
  algorithms: AlgorithmMetadata[];
};

export function getCatalogCategories(): AlgorithmCategoryMeta[] {
  return typedCatalog.categories;
}

export function getCatalogAlgorithms(): AlgorithmMetadata[] {
  return typedCatalog.algorithms;
}

export function getCatalogAlgorithmsForTask(task: string): AlgorithmMetadata[] {
  const norm = task === 'forecasting' ? 'time_series' : task;
  return typedCatalog.algorithms.filter((a) => a.supportedProblems.includes(norm));
}

export function getCatalogAlgorithmById(id: string): AlgorithmMetadata | undefined {
  const mapped =
    id === 'ml_lag_forecasting'
      ? 'ts_gradient_boosting'
      : id === 'hierarchical_clustering'
      ? 'agglomerative_clustering'
      : id;
  return typedCatalog.algorithms.find((a) => a.id === mapped);
}
