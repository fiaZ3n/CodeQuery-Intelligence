import assert from 'node:assert/strict';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import { userEvent } from '@testing-library/user-event';
import App from '../App';

const originalFetch = globalThis.fetch;

const mockHealth = {
  status: 'ok' as const,
  database_connected: true,
  classification_model_loaded: true,
  retrieval_index_loaded: true,
  multilabel_model_loaded: true,
  code_model_loaded: true,
  active_model_name: 'Logistic Regression',
  active_model_version: '1.0.0',
  active_code_model_name: 'Code TF-IDF + One-vs-Rest Linear SVM',
  active_code_model_version: '1.0.0',
  dataset_version: 'so-test-v1',
  indexed_question_count: 42,
  detail: null,
};

const mockMetrics = {
  overview: {
    indexed_questions: 42,
    supported_categories: ['Debugging & Runtime Errors', 'Data Structures'],
    verified_duplicate_relationships: 10,
    active_classification_model: 'Logistic Regression',
    active_model_version: '1.0.0',
    recent_analyses: [],
    category_distribution: [
      { category: 'Debugging & Runtime Errors', count: 25 },
      { category: 'Data Structures', count: 17 },
    ],
    dataset_status: 'ready',
    model_status: 'loaded',
  },
  classification_experiments: [
    {
      model_key: 'nb',
      model_name: 'Multinomial Naive Bayes',
      status: 'not_evaluated' as const,
      accuracy: null,
      macro_precision: null,
      macro_recall: null,
      macro_f1: null,
      weighted_f1: null,
      confusion_matrix: null,
      labels: [],
      split_evaluated: null,
      is_selected: false,
      model_version: null,
      evaluated_at: null,
    },
    {
      model_key: 'logreg',
      model_name: 'Logistic Regression',
      status: 'evaluated' as const,
      accuracy: 0.85,
      macro_precision: 0.84,
      macro_recall: 0.83,
      macro_f1: 0.835,
      weighted_f1: 0.848,
      confusion_matrix: [
        [10, 2],
        [1, 9],
      ],
      labels: ['Debugging & Runtime Errors', 'Data Structures'],
      split_evaluated: 'test',
      is_selected: true,
      model_version: '1.0.0',
      evaluated_at: '2026-12-10T10:00:00Z',
    },
  ],
  duplicate_experiments: [
    {
      method_key: 'tfidf',
      method_name: 'TF-IDF + Cosine Similarity',
      representation: 'TF-IDF',
      status: 'evaluated' as const,
      k: 5,
      precision_at_k: 0.72,
      recall_at_k: 0.8,
      f1_at_threshold: 0.75,
      validated_threshold: 0.35,
      avg_retrieval_latency_ms: 4.2,
      notes: 'Evaluated on verified duplicates',
      evaluated_at: '2026-12-10T10:00:00Z',
    },
  ],
  code_algorithm_experiments: [
    {
      model_key: 'code_ovr_linear_svm',
      model_name: 'Code TF-IDF + One-vs-Rest Linear SVM',
      status: 'evaluated' as const,
      micro_precision: 0.5215,
      micro_recall: 0.5886,
      micro_f1: 0.553,
      macro_precision: 0.2921,
      macro_recall: 0.3333,
      macro_f1: 0.3108,
      hamming_loss: 0.1264,
      exact_match_ratio: 0.207,
      validated_threshold: -0.1,
      tag_count: 12,
      is_selected: true,
      model_version: '1.0.0',
      evaluated_at: '2026-12-10T10:00:00Z',
    },
  ],
};

function getSidebarNav() {
  return screen.getByRole('navigation', { name: 'Primary Navigation' });
}

describe('CodeQuery Intelligence Frontend (pure Node.js)', () => {
  beforeEach(() => {
    globalThis.fetch = originalFetch;
  });

  afterEach(() => {
    cleanup();
    globalThis.fetch = originalFetch;
  });

  it('renders Analyze Code by default and navigates to Overview', async () => {
    globalThis.fetch = async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
      if (url.endsWith('/metrics')) {
        return new Response(JSON.stringify(mockMetrics), { status: 200 });
      }
      return new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 });
    };

    const user = userEvent.setup();
    render(<App />);

    assert.ok(
      await screen.findByRole('heading', { level: 1, name: 'Analyze Code' }),
    );
    assert.ok(await screen.findByText('Models Ready'));

    const nav = getSidebarNav();
    assert.equal(within(nav).queryByRole('button', { name: 'Question Library' }), null);
    assert.equal(within(nav).queryByRole('button', { name: 'Model Lab' }), null);
    assert.equal(within(nav).queryByRole('button', { name: 'Dataset & Pipeline' }), null);

    await user.click(within(nav).getByRole('button', { name: 'Overview' }));
    assert.ok(await screen.findByText('System Overview'));
    assert.ok(await screen.findByText('42'));
    assert.ok(await screen.findByText('Micro F1 55.3%'));
  });

  it('validates Analyze Code form and renders real code-only algorithm predictions', async () => {
    globalThis.fetch = async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
      if (url.endsWith('/metrics')) {
        return new Response(JSON.stringify(mockMetrics), { status: 200 });
      }
      if (url.endsWith('/analyze-code')) {
        return new Response(
          JSON.stringify({
            analysis_id: 7,
            predicted_algorithms: [
              {
                tag: 'binary search',
                group: 'Algorithms & Techniques',
                above_threshold: true,
                confidence_supported: false,
                confidence_score: null,
              },
              {
                tag: 'greedy',
                group: 'Algorithms & Techniques',
                above_threshold: true,
                confidence_supported: false,
                confidence_score: null,
              },
            ],
            candidate_algorithms: [
              {
                tag: 'two pointers',
                group: 'Algorithms & Techniques',
                above_threshold: false,
                confidence_supported: false,
                confidence_score: null,
              },
            ],
            model_name: 'Code TF-IDF + One-vs-Rest Linear SVM',
            model_version: '1.0.0',
            threshold: -0.1,
            confidence_supported: false,
            note: null,
            preprocessed_preview: 'lo, hi = 0, 10**18 while lo < hi: mid = (lo + hi) // 2',
            created_at: '2026-12-10T10:05:00Z',
          }),
          { status: 200 },
        );
      }
      if (url.endsWith('/feedback')) {
        return new Response(
          JSON.stringify({ feedback_id: 1, status: 'saved', created_at: '2026-12-10T10:06:00Z' }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    };

    const user = userEvent.setup();
    render(<App />);

    assert.ok(
      await screen.findByRole('heading', { level: 1, name: 'Analyze Code' }),
    );

    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));
    assert.ok(screen.getByText(/at least 20 characters/i));

    await user.type(
      screen.getByLabelText(/Source Code/i),
      'lo, hi = 0, 10**18\nwhile lo < hi:\n    mid = (lo + hi) // 2',
    );
    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));

    await waitFor(() => {
      assert.ok(screen.getByText('Analysis #7'));
    });
    assert.ok(screen.getByText('binary search'));
    assert.ok(screen.getByText('greedy'));
    assert.ok(screen.getByText('two pointers'));

    await user.click(screen.getByRole('button', { name: /Accurate/i }));
    assert.ok(await screen.findByText('Feedback recorded'));
  });

  it('displays clear error state when backend returns 503 code model unavailable', async () => {
    globalThis.fetch = async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(
          JSON.stringify({
            ...mockHealth,
            status: 'degraded',
            code_model_loaded: false,
            active_code_model_name: null,
            active_code_model_version: null,
            detail: 'Code model artifacts are not present.',
          }),
          { status: 200 },
        );
      }
      if (url.endsWith('/metrics')) {
        return new Response(JSON.stringify(mockMetrics), { status: 200 });
      }
      if (url.endsWith('/analyze-code')) {
        return new Response(
          JSON.stringify({ detail: 'Code-only algorithm model artifacts are unavailable.' }),
          { status: 503 },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    };

    const user = userEvent.setup();
    render(<App />);

    assert.ok(
      await screen.findByText('Code-only algorithm model is not loaded on the backend'),
    );

    await user.type(
      screen.getByLabelText(/Source Code/i),
      'def solve(a): return sorted(a)',
    );
    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));

    assert.ok(await screen.findByText('Code analysis failed'));
    assert.ok(
      screen.getByText('Code-only algorithm model artifacts are unavailable.'),
    );
  });
});
