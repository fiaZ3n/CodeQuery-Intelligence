import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';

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
    {
      method_key: 'sbert',
      method_name: 'Sentence-BERT + Cosine Similarity',
      representation: 'Sentence-BERT',
      status: 'not_evaluated' as const,
      k: null,
      precision_at_k: null,
      recall_at_k: null,
      f1_at_threshold: null,
      validated_threshold: null,
      avg_retrieval_latency_ms: null,
      notes: null,
      evaluated_at: null,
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

describe('CodeQuery Intelligence Frontend', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders Analyze Code by default and navigates to Overview', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
      if (url.endsWith('/metrics')) {
        return new Response(JSON.stringify(mockMetrics), { status: 200 });
      }
      return new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const user = userEvent.setup();
    render(<App />);

    // Starts on Analyze Code
    expect(
      await screen.findByRole('heading', { level: 1, name: 'Analyze Code' }),
    ).toBeInTheDocument();
    expect(await screen.findByText('Models Ready')).toBeInTheDocument();

    // Only Analyze Code and Overview exist in sidebar
    const nav = getSidebarNav();
    expect(within(nav).queryByRole('button', { name: 'Question Library' })).not.toBeInTheDocument();
    expect(within(nav).queryByRole('button', { name: 'Model Lab' })).not.toBeInTheDocument();
    expect(within(nav).queryByRole('button', { name: 'Dataset & Pipeline' })).not.toBeInTheDocument();

    // Overview
    await user.click(within(nav).getByRole('button', { name: 'Overview' }));
    expect(await screen.findByText('System Overview')).toBeInTheDocument();
    expect(await screen.findByText('42')).toBeInTheDocument();
    expect(await screen.findByText('Micro F1 55.3%')).toBeInTheDocument();
  });

  it('validates Analyze Code form and renders real code-only algorithm predictions', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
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
    });
    vi.stubGlobal('fetch', fetchMock);

    const user = userEvent.setup();
    render(<App />);

    expect(
      await screen.findByRole('heading', { level: 1, name: 'Analyze Code' }),
    ).toBeInTheDocument();

    // Submit empty -> validation message shown
    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));
    expect(screen.getByText(/at least 20 characters/i)).toBeInTheDocument();

    // Fill valid source code
    await user.type(
      screen.getByLabelText(/Source Code/i),
      'lo, hi = 0, 10**18\nwhile lo < hi:\n    mid = (lo + hi) // 2',
    );
    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));

    await waitFor(() => {
      expect(screen.getByText('Analysis #7')).toBeInTheDocument();
    });
    expect(screen.getByText('binary search')).toBeInTheDocument();
    expect(screen.getByText('greedy')).toBeInTheDocument();
    expect(screen.getByText('two pointers')).toBeInTheDocument();

    // Submit feedback
    await user.click(screen.getByRole('button', { name: /Accurate/i }));
    expect(await screen.findByText('Feedback recorded')).toBeInTheDocument();
  });

  it('displays clear error state when backend returns 503 code model unavailable', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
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
    });
    vi.stubGlobal('fetch', fetchMock);

    const user = userEvent.setup();
    render(<App />);

    expect(
      await screen.findByText('Code-only algorithm model is not loaded on the backend'),
    ).toBeInTheDocument();

    await user.type(
      screen.getByLabelText(/Source Code/i),
      'def solve(a): return sorted(a)',
    );
    await user.click(screen.getByRole('button', { name: /Predict Algorithms & Techniques/i }));

    expect(await screen.findByText('Code analysis failed')).toBeInTheDocument();
    expect(
      screen.getByText('Code-only algorithm model artifacts are unavailable.'),
    ).toBeInTheDocument();
  });
});
