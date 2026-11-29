import {
  AnswerKeyConfig,
  BenchmarkSummaryResponse,
  ClassifierMode,
  CodeMappingEntry,
  ConfigValidationResponse,
  DIPParamsConfig,
  EvaluateBatchResponse,
  EvaluateSingleResponse,
  PresetBundle,
  SampleBatchPreset,
  SampleSheetItem,
  ScoringConfig,
  TemplateConfig,
} from "../types/omr";

async function checkOk<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const cloned = res.clone();
      try {
        const data = await cloned.json();
        if (data?.detail) msg = String(data.detail);
      } catch {
        msg = await res.text();
      }
    } catch {
      // fallback if body is already consumed or cannot be read
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<{
  status: string;
  version: string;
  models_available: Record<string, boolean>;
}> {
  return checkOk(await fetch("/api/health"));
}

export async function fetchPresets(): Promise<PresetBundle[]> {
  const data = await checkOk<{ presets: PresetBundle[] }>(await fetch("/api/configs/presets"));
  return data.presets;
}

export async function fetchSamples(): Promise<{
  samples: SampleSheetItem[];
  batch_presets: SampleBatchPreset[];
}> {
  return checkOk(await fetch("/api/samples"));
}

export async function validateAllConfigs(payload: {
  template?: TemplateConfig;
  answer_key?: AnswerKeyConfig;
  scoring?: ScoringConfig;
  dip_params?: DIPParamsConfig;
  mapping_entries?: CodeMappingEntry[];
}): Promise<ConfigValidationResponse> {
  return checkOk(
    await fetch("/api/configs/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function parseMappingCsv(csvText: string): Promise<{
  count: number;
  entries: CodeMappingEntry[];
  csv_text: string;
}> {
  return checkOk(
    await fetch("/api/configs/parse-mapping-csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csv_text: csvText }),
    })
  );
}

export interface RuntimeConfigPayload {
  template: TemplateConfig;
  answerKey: AnswerKeyConfig;
  scoring: ScoringConfig;
  dipParams: DIPParamsConfig;
  mappingEntries: CodeMappingEntry[];
}

export async function evaluateSingleSheet(params: {
  file?: File | null;
  sampleId?: string | null;
  configs: RuntimeConfigPayload;
  classifierMode: ClassifierMode;
  includeStages?: boolean;
}): Promise<EvaluateSingleResponse> {
  const form = new FormData();
  if (params.file) {
    form.append("file", params.file);
  } else if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  }
  form.append("template_json", JSON.stringify(params.configs.template));
  form.append("answer_key_json", JSON.stringify(params.configs.answerKey));
  form.append("scoring_json", JSON.stringify(params.configs.scoring));
  form.append("dip_params_json", JSON.stringify(params.configs.dipParams));
  form.append("mapping_json", JSON.stringify(params.configs.mappingEntries));
  form.append("classifier_mode", params.classifierMode);
  form.append("include_stages", String(params.includeStages ?? true));

  return checkOk(await fetch("/api/evaluate", { method: "POST", body: form }));
}

export async function evaluateBatchSheets(params: {
  files?: File[];
  sampleBatchId?: string | null;
  configs: RuntimeConfigPayload;
  classifierMode: ClassifierMode;
}): Promise<EvaluateBatchResponse> {
  const form = new FormData();
  if (params.files && params.files.length > 0) {
    for (const f of params.files) {
      form.append("files", f);
    }
  } else if (params.sampleBatchId) {
    form.append("sample_batch_id", params.sampleBatchId);
  }
  form.append("template_json", JSON.stringify(params.configs.template));
  form.append("answer_key_json", JSON.stringify(params.configs.answerKey));
  form.append("scoring_json", JSON.stringify(params.configs.scoring));
  form.append("dip_params_json", JSON.stringify(params.configs.dipParams));
  form.append("mapping_json", JSON.stringify(params.configs.mappingEntries));
  form.append("classifier_mode", params.classifierMode);

  return checkOk(await fetch("/api/evaluate-batch", { method: "POST", body: form }));
}

export async function fetchBenchmarks(): Promise<BenchmarkSummaryResponse> {
  return checkOk(await fetch("/api/benchmarks/summary"));
}

export async function refreshBenchmarks(): Promise<BenchmarkSummaryResponse> {
  return checkOk(await fetch("/api/benchmarks/run", { method: "POST" }));
}
