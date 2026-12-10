export type PageId = 'overview' | 'analyze';

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'unavailable';
  database_connected: boolean;
  classification_model_loaded: boolean;
  retrieval_index_loaded: boolean;
  multilabel_model_loaded?: boolean;
  code_model_loaded?: boolean;
  active_model_name: string | null;
  active_model_version: string | null;
  active_tag_model_name?: string | null;
  active_tag_model_version?: string | null;
  active_code_model_name?: string | null;
  active_code_model_version?: string | null;
  dataset_version: string | null;
  indexed_question_count: number;
  detail: string | null;
}

export interface PredictedTagItem {
  tag: string;
  group: string;
  above_threshold: boolean;
  confidence_supported: boolean;
  confidence_score: number | null;
}

export interface AnalyzeCodeRequest {
  code: string;
  programming_language?: string | null;
}

export interface AnalyzeCodeResponse {
  analysis_id: number;
  predicted_algorithms: PredictedTagItem[];
  candidate_algorithms: PredictedTagItem[];
  model_name: string;
  model_version: string;
  threshold: number;
  confidence_supported: boolean;
  note: string | null;
  preprocessed_preview: string;
  created_at: string;
}

export interface AnalyzeRequest {
  title: string;
  description: string;
  programming_language?: string | null;
  tags?: string[];
}

export interface SimilarQuestion {
  question_id: number;
  title: string;
  category: string | null;
  tags: string[];
  programming_language: string | null;
  similarity_score: number;
  match_label: string;
  is_verified_duplicate: boolean;
  source_url: string | null;
  snippet: string;
}

export interface AnalyzeResponse {
  analysis_id: number;
  predicted_category: string;
  category_id: number | null;
  model_name: string;
  model_version: string;
  confidence_supported: boolean;
  confidence_score: number | null;
  confidence_note: string | null;
  predicted_tags?: PredictedTagItem[];
  candidate_tags?: PredictedTagItem[];
  tag_model_name?: string | null;
  tag_model_version?: string | null;
  tag_prediction_note?: string | null;
  preprocessed_preview: string;
  similar_questions: SimilarQuestion[];
  retrieval_method: string;
  similarity_threshold: number | null;
  threshold_note: string;
  created_at: string;
}

export interface QuestionSummary {
  question_id: number;
  title: string;
  category: string | null;
  programming_language: string | null;
  tags: string[];
  source_url: string | null;
  creation_date: string | null;
  duplicate_count: number;
}

export interface QuestionListResponse {
  items: QuestionSummary[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  available_categories: string[];
  available_languages: string[];
}

export interface DuplicateLinkItem {
  related_question_id: number;
  title: string | null;
  source_url: string | null;
  link_type: string;
}

export interface QuestionDetail {
  question_id: number;
  title: string;
  body_raw: string;
  body_clean: string;
  category: string | null;
  tags: string[];
  programming_language: string | null;
  source_url: string | null;
  creation_date: string | null;
  duplicate_links: DuplicateLinkItem[];
}

export interface RecentAnalysis {
  analysis_id: number;
  title: string;
  predicted_category: string;
  model_name: string;
  top_similarity_score: number | null;
  created_at: string;
}

export interface CategoryCount {
  category: string;
  count: number;
}

export interface ClassificationExperiment {
  model_key: string;
  model_name: string;
  status: 'evaluated' | 'not_evaluated';
  accuracy: number | null;
  macro_precision: number | null;
  macro_recall: number | null;
  macro_f1: number | null;
  weighted_f1: number | null;
  confusion_matrix: number[][] | null;
  labels: string[];
  split_evaluated: string | null;
  is_selected: boolean;
  model_version: string | null;
  evaluated_at: string | null;
}

export interface DuplicateExperiment {
  method_key: string;
  method_name: string;
  representation: string;
  status: 'evaluated' | 'not_evaluated';
  k: number | null;
  precision_at_k: number | null;
  recall_at_k: number | null;
  f1_at_threshold: number | null;
  validated_threshold: number | null;
  avg_retrieval_latency_ms: number | null;
  notes: string | null;
  evaluated_at: string | null;
}

export interface MultiLabelExperiment {
  model_key: string;
  model_name: string;
  status: 'evaluated' | 'not_evaluated';
  micro_precision: number | null;
  micro_recall: number | null;
  micro_f1: number | null;
  macro_precision: number | null;
  macro_recall: number | null;
  macro_f1: number | null;
  hamming_loss: number | null;
  exact_match_ratio: number | null;
  validated_threshold: number | null;
  tag_count: number | null;
  is_selected: boolean;
  model_version: string | null;
  evaluated_at: string | null;
}

export interface MetricsResponse {
  overview: {
    indexed_questions: number;
    supported_categories: string[];
    verified_duplicate_relationships: number;
    active_classification_model: string | null;
    active_model_version: string | null;
    recent_analyses: RecentAnalysis[];
    category_distribution: CategoryCount[];
    dataset_status: string;
    model_status: string;
  };
  classification_experiments: ClassificationExperiment[];
  duplicate_experiments: DuplicateExperiment[];
  multilabel_experiments?: MultiLabelExperiment[];
  code_algorithm_experiments?: MultiLabelExperiment[];
  supported_tags?: string[];
}

export interface DatasetStatusResponse {
  dataset_source: string | null;
  dataset_version: string | null;
  imported_question_count: number;
  processed_question_count: number;
  invalid_record_count: number;
  missing_values_summary: Record<string, number>;
  category_distribution: CategoryCount[];
  duplicate_relationship_count: number;
  preprocessing_status: string;
  active_model_version: string | null;
  latest_training_status: string;
  split_summary: {
    train: number;
    validation: number;
    test: number;
  } | null;
  last_updated_at: string | null;
}

export interface FeedbackRequest {
  analysis_id: number;
  target_question_id?: number | null;
  rating: 'helpful' | 'not_helpful' | 'confirmed_duplicate' | 'not_duplicate';
  predicted_category_correct?: boolean | null;
  comment?: string | null;
}

export interface FeedbackResponse {
  feedback_id: number;
  status: string;
  created_at: string;
}
