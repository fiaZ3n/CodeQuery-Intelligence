import { useEffect, useState } from 'react';
import { apiClient, ApiError } from '../api/client';
import { GlassCard } from '../components/GlassCard';
import { StateBanner } from '../components/StateBanner';
import type { HealthResponse, MetricsResponse, PageId } from '../types/api';

interface OverviewPageProps {
  health: HealthResponse | null;
  onNavigate: (page: PageId) => void;
}

export function OverviewPage({ health, onNavigate }: OverviewPageProps) {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadOverview = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getMetrics();
      setMetrics(data);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Unable to reach backend metrics endpoint.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadOverview();
  }, []);

  const overview = metrics?.overview;
  const maxCatCount = Math.max(
    1,
    ...(overview?.category_distribution.map((c) => c.count) ?? [1]),
  );

  return (
    <div className="page-stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">System Overview</h1>
          <p className="page-subtitle">
            Live repository, dataset, classification, and similarity retrieval status from the backend API.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
          <button type="button" className="btn btn-secondary" onClick={loadOverview} disabled={loading}>
            Refresh Status
          </button>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('analyze')}>
            Analyze Code
          </button>
        </div>
      </div>

      {loading ? (
        <StateBanner variant="loading" title="Loading system overview..." />
      ) : error ? (
        <StateBanner
          variant="error"
          title="Backend metrics unavailable"
          description={error}
          action={
            <button type="button" className="btn btn-secondary" onClick={loadOverview}>
              Retry
            </button>
          }
        />
      ) : overview ? (
        <>
          <div className="grid-metrics">
            <GlassCard>
              <div className="metric-label">Indexed Questions</div>
              <div className="metric-value mono">{overview.indexed_questions.toLocaleString()}</div>
              <div className="metric-meta">Dataset: {overview.dataset_status || 'Not available'}</div>
            </GlassCard>

            <GlassCard>
              <div className="metric-label">Supported Categories</div>
              <div className="metric-value mono">{overview.supported_categories.length}</div>
              <div className="metric-meta">Multi-class programming taxonomy</div>
            </GlassCard>

            <GlassCard>
              <div className="metric-label">Verified Duplicates</div>
              <div className="metric-value mono">
                {overview.verified_duplicate_relationships.toLocaleString()}
              </div>
              <div className="metric-meta">Ground-truth duplicate links</div>
            </GlassCard>

            <GlassCard>
              <div className="metric-label">Active Classifier</div>
              <div className="metric-value" style={{ fontSize: '1.1rem', lineHeight: 1.35 }}>
                {overview.active_classification_model ?? 'Not available'}
              </div>
              <div className="metric-meta">
                Version: {overview.active_model_version ?? 'Not available'} · {overview.model_status}
              </div>
            </GlassCard>
          </div>

          <div className="grid-2">
            <GlassCard>
              <h2 className="section-heading">Category Distribution</h2>
              <p className="field-hint" style={{ marginTop: '0.25rem', marginBottom: '1rem' }}>
                Counts across indexed real programming questions.
              </p>

              {overview.category_distribution.length === 0 ? (
                <StateBanner
                  variant="empty"
                  title="No category distribution available"
                  description="Import and process a real Stack Exchange dataset to view category counts."
                />
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
                  {overview.category_distribution.map((item) => (
                    <div key={item.category} className="bar-row">
                      <span style={{ color: 'var(--text-pearl-white)' }}>{item.category}</span>
                      <div className="bar-track" aria-hidden="true">
                        <div
                          className="bar-fill"
                          style={{ width: `${Math.round((item.count / maxCatCount) * 100)}%` }}
                        />
                      </div>
                      <span className="mono">{item.count.toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              )}
            </GlassCard>

            <GlassCard>
              <h2 className="section-heading">Code Algorithm Model Summary</h2>
              <p className="field-hint" style={{ marginTop: '0.25rem', marginBottom: '1rem' }}>
                Held-out test metrics for code-only Algorithms &amp; Techniques classifiers.
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {(metrics.code_algorithm_experiments ?? []).map((exp) => (
                  <div
                    key={exp.model_key}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: '0.75rem',
                      padding: '0.65rem 0.85rem',
                      borderRadius: '10px',
                      backgroundColor: 'var(--bg-obsidian)',
                      border: '1px solid var(--border-glass)',
                    }}
                  >
                    <div>
                      <div style={{ color: 'var(--text-pearl-white)', fontWeight: 500, fontSize: '0.88rem' }}>
                        {exp.model_name}
                      </div>
                      <div className="metric-meta">
                        {exp.status === 'evaluated'
                          ? `Hamming Loss: ${
                              exp.hamming_loss !== null ? exp.hamming_loss.toFixed(4) : 'N/A'
                            } · Exact Match: ${
                              exp.exact_match_ratio !== null
                                ? `${(exp.exact_match_ratio * 100).toFixed(2)}%`
                                : 'N/A'
                            }`
                          : 'Not evaluated'}
                      </div>
                    </div>
                    <span className={`badge ${exp.is_selected ? 'badge--lavender' : ''}`}>
                      {exp.status === 'evaluated' && exp.micro_f1 !== null
                        ? `Micro F1 ${(exp.micro_f1 * 100).toFixed(1)}%`
                        : 'Not evaluated'}
                    </span>
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>

          <GlassCard>
            <div className="page-header" style={{ marginBottom: '0.9rem' }}>
              <div>
                <h2 className="section-heading">Recent Question Analyses</h2>
                <p className="field-hint">Submitted questions persisted in SQLite analysis history.</p>
              </div>
              <span className="badge mono">
                Health: {health?.status ?? 'unknown'}
              </span>
            </div>

            {overview.recent_analyses.length === 0 ? (
              <StateBanner
                variant="empty"
                title="No analyses recorded yet"
                description="Submit source code in Analyze Code once trained models are loaded."
              />
            ) : (
              <div className="table-wrapper" tabIndex={0} role="region" aria-label="Recent question analyses">
                <table className="data-table data-table--stackable">
                  <thead>
                    <tr>
                      <th>Question Title</th>
                      <th>Predicted Category</th>
                      <th>Model</th>
                      <th>Top Similarity</th>
                      <th>Timestamp</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overview.recent_analyses.map((item) => (
                      <tr key={item.analysis_id}>
                        <td data-label="Title" style={{ color: 'var(--text-pearl-white)' }}>
                          {item.title}
                        </td>
                        <td data-label="Category">
                          <span className="badge badge--lavender">{item.predicted_category}</span>
                        </td>
                        <td data-label="Model">{item.model_name}</td>
                        <td data-label="Top Similarity" className="mono">
                          {item.top_similarity_score !== null
                            ? item.top_similarity_score.toFixed(4)
                            : 'Not available'}
                        </td>
                        <td data-label="Timestamp" className="mono">
                          {new Date(item.created_at).toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </GlassCard>
        </>
      ) : null}
    </div>
  );
}
