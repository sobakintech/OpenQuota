import type {
  MetricDefinition,
  ProviderCatalog,
  ProviderDefinition,
  ProviderSnapshot,
} from './types';

export class ProviderCatalogIndex {
  readonly providers: ProviderDefinition[];
  readonly #providersById: Map<string, ProviderDefinition>;
  readonly #metricsById: Map<string, MetricDefinition>;
  readonly #apiKeyProviderIds: Set<string>;

  constructor(catalog: ProviderCatalog) {
    this.providers = catalog.providers;
    this.#providersById = new Map();
    this.#metricsById = new Map();
    this.#apiKeyProviderIds = new Set(catalog.apiKeyProviderIds ?? []);

    for (const provider of catalog.providers) {
      if (this.#providersById.has(provider.id)) {
        throw new Error(`Duplicate provider definition: ${provider.id}`);
      }
      this.#providersById.set(provider.id, provider);
      for (const metric of provider.metrics) {
        if (this.#metricsById.has(metric.id)) {
          throw new Error(`Duplicate metric definition: ${metric.id}`);
        }
        this.#metricsById.set(metric.id, metric);
      }
    }
  }

  provider(id: string) {
    return this.#providersById.get(id);
  }

  metric(id: string) {
    return this.#metricsById.get(id);
  }

  displayName(id: string, providerNames?: Record<string, string>) {
    const customName = providerNames?.[id]?.trim();
    if (customName) return customName;
    return this.provider(id)?.displayName ?? id;
  }

  supportsSpend(id: string) {
    return this.provider(id)?.metrics.some((metric) => metric.source.kind === 'usage') ?? false;
  }

  supportsApiKeyConfiguration(id: string) {
    return this.#apiKeyProviderIds.has(id);
  }

  localUsageSourceNote(id: string) {
    const provider = this.provider(id);
    return (
      provider?.localUsageSourceNote ?? `From your ${provider?.displayName ?? id} usage history`
    );
  }
}

export function usageSourceNote(catalog: ProviderCatalogIndex, snapshot: ProviderSnapshot) {
  return (
    snapshot.usage.last30Days?.modelBreakdown?.sourceNote ??
    snapshot.usage.today?.modelBreakdown?.sourceNote ??
    snapshot.usage.yesterday?.modelBreakdown?.sourceNote ??
    catalog.localUsageSourceNote(snapshot.providerId)
  );
}

export function metricHiddenWhenEmpty(
  definition: MetricDefinition | undefined,
  snapshot: ProviderSnapshot,
) {
  if (!definition?.hideWhenEmpty) return false;
  const source = definition.source;
  switch (source.kind) {
    case 'quota':
      return !snapshot.quotas.some((item) => item.id === source.sourceId);
    case 'value':
      return !snapshot.valueMetrics.some((item) => item.id === source.sourceId);
    case 'quotaOrValue':
      return (
        !snapshot.quotas.some((item) => item.id === source.sourceId) &&
        !snapshot.valueMetrics.some((item) => item.id === source.sourceId)
      );
    case 'status':
      return !snapshot.statusMetrics.some((item) => item.id === source.sourceId);
    default:
      return false;
  }
}

export const emptyProviderCatalog = new ProviderCatalogIndex({ providers: [] });
