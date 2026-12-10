import { CheckCircle2, Code2, Send, Tags, ThumbsDown, ThumbsUp } from 'lucide-react';
import { useState } from 'react';
import type { FormEvent } from 'react';
import { apiClient, ApiError } from '../api/client';
import { GlassCard } from '../components/GlassCard';
import { StateBanner } from '../components/StateBanner';
import type { AnalyzeCodeResponse, FeedbackRequest, HealthResponse } from '../types/api';

interface AnalyzeQuestionPageProps {
  health: HealthResponse | null;
}

const LANGUAGE_OPTIONS = [
  '',
  'Python',
  'C++',
  'C#',
  'Java',
  'JavaScript',
  'TypeScript',
  'Go',
  'Rust',
  'Other',
];

export function AnalyzeQuestionPage({ health }: AnalyzeQuestionPageProps) {
  const [code, setCode] = useState('');
  const [programmingLanguage, setProgrammingLanguage] = useState('Python');

  const [touchedSubmit, setTouchedSubmit] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeCodeResponse | null>(null);
  const [feedbackStatus, setFeedbackStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');

  const codeTrimmed = code.trim();
  const codeInvalid = touchedSubmit && codeTrimmed.length < 20;

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setTouchedSubmit(true);
    setError(null);

    if (codeTrimmed.length < 20) {
      return;
    }

    setSubmitting(true);
    try {
      const response = await apiClient.analyzeCode({
        code: codeTrimmed,
        programming_language: programmingLanguage || null,
      });
      setResult(response);
      setFeedbackStatus('idle');
    } catch (err) {
      setResult(null);
      setError(
        err instanceof ApiError
          ? err.detail
          : 'Failed to analyze code. Check that the backend API is running.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleFeedback = async (payload: Omit<FeedbackRequest, 'analysis_id'>) => {
    if (!result) return;
    setFeedbackStatus('saving');
    try {
      await apiClient.submitFeedback({
        analysis_id: result.analysis_id,
        ...payload,
      });
      setFeedbackStatus('saved');
    } catch {
      setFeedbackStatus('error');
    }
  };

  return (
    <div className="page-stack">
      <div className="page-header">
        <div>
          <h1 className="page-title">Analyze Code</h1>
          <p className="page-subtitle">
            Predict Algorithms &amp; Techniques purely from source code (comments stripped; code is never executed).
          </p>
        </div>
      </div>

      {health && !health.code_model_loaded ? (
        <StateBanner
          variant="warning"
          title="Code-only algorithm model is not loaded on the backend"
          description={
            health.detail ??
            'Run the code submissions dataset and training pipelines before analyzing code.'
          }
        />
      ) : null}

      <div className="grid-2" style={{ alignItems: 'start' }}>
        <GlassCard>
          <form onSubmit={handleSubmit} noValidate className="page-stack">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Code2 size={17} style={{ color: 'var(--accent-lavender)' }} aria-hidden="true" />
              <h2 className="section-heading">Source Code Input</h2>
            </div>

            <div className="field">
              <label htmlFor="source-code-input" className="field-label">
                Source Code *
              </label>
              <span id="source-code-hint" className="field-hint">
                Paste solution code (20–20,000 characters). Comments are stripped so predictions come strictly from code tokens and structure.
              </span>
              <textarea
                id="source-code-input"
                name="code"
                className={`textarea mono${codeInvalid ? ' user-invalid-fallback' : ''}`}
                style={{ minHeight: '280px', fontSize: '0.84rem' }}
                required
                minLength={20}
                maxLength={20000}
                value={code}
                onChange={(e) => setCode(e.target.value)}
                placeholder={`def solve(a, x, k):\n    lo, hi = 0, 10**18\n    while lo < hi:\n        mid = (lo + hi) // 2\n        ...`}
                aria-describedby="source-code-hint"
                aria-invalid={codeInvalid}
              />
              <div className={`field-error${codeInvalid ? ' is-visible' : ''}`}>
                Please paste at least 20 characters of source code.
              </div>
            </div>

            <div className="field">
              <label htmlFor="code-language" className="field-label">
                Programming Language (Optional)
              </label>
              <select
                id="code-language"
                className="select"
                value={programmingLanguage}
                onChange={(e) => setProgrammingLanguage(e.target.value)}
              >
                <option value="">Unspecified</option>
                {LANGUAGE_OPTIONS.filter(Boolean).map((lang) => (
                  <option key={lang} value={lang}>
                    {lang}
                  </option>
                ))}
              </select>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '0.65rem' }}>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setCode('');
                  setTouchedSubmit(false);
                  setError(null);
                  setResult(null);
                  setFeedbackStatus('idle');
                }}
              >
                Clear
              </button>
              <button type="submit" className="btn btn-primary" disabled={submitting}>
                <Send size={15} aria-hidden="true" />
                {submitting ? 'Analyzing Code...' : 'Predict Algorithms & Techniques'}
              </button>
            </div>
          </form>
        </GlassCard>

        <div className="page-stack">
          {submitting ? (
            <StateBanner
              variant="loading"
              title="Preprocessing source code and predicting Algorithms & Techniques..."
            />
          ) : error ? (
            <StateBanner variant="error" title="Code analysis failed" description={error} />
          ) : !result ? (
            <StateBanner
              variant="empty"
              title="No code submitted yet"
              description="Paste source code on the left and submit to predict Algorithms & Techniques from code patterns."
            />
          ) : (
            <GlassCard>
              <div className="page-header" style={{ marginBottom: '0.85rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <Tags size={17} style={{ color: 'var(--accent-lavender)' }} aria-hidden="true" />
                  <h2 className="section-heading">Predicted Algorithms &amp; Techniques</h2>
                </div>
                <span className="badge mono">Analysis #{result.analysis_id}</span>
              </div>

              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: '0.45rem',
                  marginBottom: '0.9rem',
                }}
              >
                <span className="badge badge--lavender">{result.model_name}</span>
                <span className="badge mono">v{result.model_version}</span>
                <span className="badge mono">Threshold: {result.threshold.toFixed(2)}</span>
              </div>

              {result.predicted_algorithms.length > 0 ? (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '1rem' }}>
                  {result.predicted_algorithms.map((t) => (
                    <span
                      key={t.tag}
                      className="badge badge--lavender"
                      style={{ fontSize: '0.84rem', padding: '0.32rem 0.75rem' }}
                    >
                      <span>{t.tag}</span>
                      {t.confidence_supported && t.confidence_score !== null ? (
                        <span className="mono">{(t.confidence_score * 100).toFixed(0)}%</span>
                      ) : null}
                    </span>
                  ))}
                </div>
              ) : (
                <div style={{ marginBottom: '1rem' }}>
                  <StateBanner
                    variant="info"
                    title="No tags crossed the validated decision threshold"
                    description={result.note ?? undefined}
                  />
                </div>
              )}

              {result.candidate_algorithms.length > 0 ? (
                <div style={{ marginBottom: '1rem' }}>
                  <div className="metric-label" style={{ marginBottom: '0.4rem' }}>
                    Top Ranked Candidate Techniques (Below Threshold)
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                    {result.candidate_algorithms.map((t) => (
                      <span key={t.tag} className="badge">
                        <span>{t.tag}</span>
                        {t.confidence_supported && t.confidence_score !== null ? (
                          <span className="mono">{(t.confidence_score * 100).toFixed(0)}%</span>
                        ) : null}
                      </span>
                    ))}
                  </div>
                </div>
              ) : null}

              <div>
                <div className="metric-label" style={{ marginBottom: '0.35rem' }}>
                  Preprocessed Code Tokens (Comments Stripped)
                </div>
                <div className="code-block" style={{ maxHeight: '140px', overflowY: 'auto' }}>
                  {result.preprocessed_preview}
                </div>
              </div>

              <div
                style={{
                  marginTop: '1rem',
                  paddingTop: '0.85rem',
                  borderTop: '1px solid var(--border-glass)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                }}
              >
                <span className="field-hint">Were the predicted techniques accurate for this code?</span>
                <div style={{ display: 'flex', gap: '0.45rem' }}>
                  {feedbackStatus === 'saved' ? (
                    <span className="badge badge--success">
                      <CheckCircle2 size={13} aria-hidden="true" /> Feedback recorded
                    </span>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ height: '32px', fontSize: '0.8rem' }}
                        disabled={feedbackStatus === 'saving'}
                        onClick={() =>
                          handleFeedback({
                            rating: 'helpful',
                            predicted_category_correct: true,
                          })
                        }
                      >
                        <ThumbsUp size={13} aria-hidden="true" /> Accurate
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ height: '32px', fontSize: '0.8rem' }}
                        disabled={feedbackStatus === 'saving'}
                        onClick={() =>
                          handleFeedback({
                            rating: 'not_helpful',
                            predicted_category_correct: false,
                          })
                        }
                      >
                        <ThumbsDown size={13} aria-hidden="true" /> Off-target
                      </button>
                    </>
                  )}
                </div>
              </div>
            </GlassCard>
          )}
        </div>
      </div>
    </div>
  );
}
