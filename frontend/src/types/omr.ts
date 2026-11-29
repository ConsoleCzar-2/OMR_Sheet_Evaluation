export interface NormalizedBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface FiducialSpec {
  enabled: boolean;
  expected_corners: number;
  quadrant_search_fraction: number;
  min_area_ratio: number;
  max_area_ratio: number;
  aspect_ratio_min: number;
  aspect_ratio_max: number;
  target_box?: NormalizedBox | null;
  fallback_to_page_contour: boolean;
  fallback_to_hough_deskew: boolean;
}

export interface CodeRegionSpec {
  enabled: boolean;
  mode: "bubble_grid" | "qr" | "barcode" | "auto";
  box: NormalizedBox;
  qr_box?: NormalizedBox | null;
  num_columns: number;
  rows_per_column: number;
  alphabet: string;
  column_major: boolean;
  bubble_radius_ratio: number;
  code_prefix: string;
}

export interface SetRegionSpec {
  enabled: boolean;
  source: "bubble" | "code_mapping" | "default";
  box?: NormalizedBox | null;
  sets: string[];
  default_set: string;
  bubble_radius_ratio: number;
  orientation: "horizontal" | "vertical";
}

export interface QuestionBlockSpec {
  name: string;
  start_question: number;
  num_questions: number;
  options: string[];
  box: NormalizedBox;
  bubble_radius_ratio: number;
  orientation: "row_per_question" | "col_per_question";
}

export interface TemplateConfig {
  name: string;
  description: string;
  canonical_width: number;
  canonical_height: number;
  fiducials: FiducialSpec;
  code_region: CodeRegionSpec;
  set_region: SetRegionSpec;
  question_blocks: QuestionBlockSpec[];
}

export interface AnswerKeyConfig {
  name: string;
  default_set: string;
  sets: Record<string, Record<string, string>>;
  dropped_questions: number[];
  bonus_questions: number[];
}

export interface ScoringConfig {
  correct_marks: number;
  negative_marks: number;
  unattempted_marks: number;
  multi_marked_marks: number;
  dropped_policy: "award_all" | "ignore";
  bonus_marks: number;
}

export interface DIPParamsConfig {
  denoise_method: "gaussian" | "median" | "bilateral" | "none";
  denoise_ksize: number;
  illumination_norm: boolean;
  illumination_kernel_factor: number;
  apply_clahe: boolean;
  clahe_clip_limit: number;
  adaptive_method: "gaussian" | "mean" | "sauvola" | "otsu_block";
  adaptive_block_size: number;
  adaptive_c: number;
  inner_mask_shrink: number;
  annulus_inner_ratio: number;
  annulus_outer_ratio: number;
  weight_fill_ratio: number;
  weight_intensity_drop: number;
  t_low: number;
  t_mid: number;
  t_high: number;
  delta_margin: number;
  delta_faint: number;
  enable_hybrid_refinement: boolean;
  enable_lattice_recovery: boolean;
  enable_registration: boolean;
  refinement_max_shift_ratio: number;
}

export interface CodeMappingEntry {
  sheet_code: string;
  roll_no: string;
  candidate_name: string;
  booklet_set?: string | null;
}

export interface PresetBundle {
  id: string;
  label: string;
  description: string;
  template: TemplateConfig;
  answer_key: AnswerKeyConfig;
  scoring: ScoringConfig;
  dip_params: DIPParamsConfig;
  mapping_entries: CodeMappingEntry[];
  mapping_csv: string;
}

export interface ConfigValidationError {
  section: string;
  loc: string;
  message: string;
}

export interface ConfigValidationResponse {
  valid: boolean;
  errors: ConfigValidationError[];
  normalized: Record<string, unknown>;
}

export interface SampleSheetItem {
  id: string;
  label: string;
  dataset: string;
  recommended_preset: string;
  notes: string;
}

export interface SampleBatchPreset {
  id: string;
  label: string;
  recommended_preset: string;
  count: number;
  description: string;
}

export type ClassifierMode = "dip" | "tiny_cnn" | "rbf_svm";

export interface QuestionOutcome {
  question_number: number;
  selected: string[];
  correct_answer?: string | null;
  outcome: string;
  marks_awarded: number;
  low_contrast: boolean;
  max_mark_score: number;
  option_scores: Record<string, number>;
}

export interface SheetEvaluation {
  sheet_id: string;
  classifier_mode: ClassifierMode;
  embedded_code?: string | null;
  decode_mode: string;
  code_status: string;
  roll_no?: string | null;
  candidate_name: string;
  booklet_set: string;
  set_source: string;
  total_score: number;
  max_possible_score: float;
  percentage: number;
  correct_count: number;
  wrong_count: number;
  unattempted_count: number;
  multi_marked_count: number;
  low_contrast_count: number;
  registration_method: string;
  skew_angle_deg: number;
  alignment_confidence: number;
  review_required: boolean;
  flags: string[];
  stage_timings_ms: Record<string, number>;
  questions: QuestionOutcome[];
  annotated_url?: string | null;
}

type float = number;

export interface EvaluateSingleResponse {
  evaluation: SheetEvaluation;
  stages: Record<string, string>;
}

export interface ItemStat {
  question_number: number;
  total_sheets: number;
  correct: number;
  wrong: number;
  unattempted: number;
  multi_marked: number;
  accuracy_pct: number;
}

export interface BatchSummary {
  run_id: string;
  total_sheets: number;
  flagged_count: number;
  mean_score: number;
  mean_percentage: number;
  mean_total_ms: number;
  p95_total_ms: number;
  artifacts: Record<string, string>;
}

export interface EvaluateBatchResponse {
  summary: BatchSummary;
  results: SheetEvaluation[];
  review_queue: SheetEvaluation[];
  item_analysis: ItemStat[];
}

export interface BenchmarkFigureItem {
  name: string;
  title: string;
  url: string;
}

export interface BenchmarkSummaryResponse {
  available: boolean;
  summary: Record<string, unknown> | null;
  figures: BenchmarkFigureItem[];
}
