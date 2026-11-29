import { useEffect, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  FileSpreadsheet,
  ScanLine,
  Sliders,
} from "lucide-react";
import {
  evaluateBatchSheets,
  evaluateSingleSheet,
  fetchBenchmarks,
  fetchHealth,
  fetchPresets,
  fetchSamples,
  refreshBenchmarks,
} from "./api/client";
import { BenchmarkPanel } from "./components/BenchmarkPanel";
import { ConfigWorkbench } from "./components/ConfigWorkbench";
import { PresetDropdown } from "./components/PresetDropdown";
import { ResultsDashboard } from "./components/ResultsDashboard";
import { StageInspector } from "./components/StageInspector";
import { UploadPanel } from "./components/UploadPanel";
import {
  AnswerKeyConfig,
  BenchmarkSummaryResponse,
  ClassifierMode,
  CodeMappingEntry,
  DIPParamsConfig,
  EvaluateBatchResponse,
  EvaluateSingleResponse,
  PresetBundle,
  SampleBatchPreset,
  SampleSheetItem,
  ScoringConfig,
  TemplateConfig,
} from "./types/omr";

type MainTab = "evaluate" | "configs" | "batch" | "benchmarks";

export default function App() {
  const [activeTab, setActiveTab] = useState<MainTab>("evaluate");
  const [online, setOnline] = useState<boolean>(false);
  const [modelsAvailable, setModelsAvailable] = useState<Record<string, boolean>>({});
  const [presets, setPresets] = useState<PresetBundle[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>("default");

  const [template, setTemplate] = useState<TemplateConfig | null>(null);
  const [answerKey, setAnswerKey] = useState<AnswerKeyConfig | null>(null);
  const [scoring, setScoring] = useState<ScoringConfig | null>(null);
  const [dipParams, setDipParams] = useState<DIPParamsConfig | null>(null);
  const [mappingEntries, setMappingEntries] = useState<CodeMappingEntry[]>([]);

  const [samples, setSamples] = useState<SampleSheetItem[]>([]);
  const [batchPresets, setBatchPresets] = useState<SampleBatchPreset[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [classifierMode, setClassifierMode] = useState<ClassifierMode>("dip");

  const [singleResult, setSingleResult] = useState<EvaluateSingleResponse | null>(null);
  const [batchResult, setBatchResult] = useState<EvaluateBatchResponse | null>(null);
  const [benchData, setBenchData] = useState<BenchmarkSummaryResponse | null>(null);

  const [loadingEval, setLoadingEval] = useState<boolean>(false);
  const [loadingBench, setLoadingBench] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const applyPreset = (bundle: PresetBundle) => {
    setActivePresetId(bundle.id);
    setTemplate(bundle.template);
    setAnswerKey(bundle.answer_key);
    setScoring(bundle.scoring);
    setDipParams(bundle.dip_params);
    setMappingEntries(bundle.mapping_entries);
  };

  useEffect(() => {
    (async () => {
      try {
        const [healthRes, presetsRes, samplesRes, benchRes] = await Promise.all([
          fetchHealth(),
          fetchPresets(),
          fetchSamples(),
          fetchBenchmarks(),
        ]);
        setOnline(healthRes.status === "ok");
        setModelsAvailable(healthRes.models_available);
        setPresets(presetsRes);
        if (presetsRes.length > 0) {
          applyPreset(presetsRes[0]);
        }
        setSamples(samplesRes.samples);
        setBatchPresets(samplesRes.batch_presets);
        const preferred =
          samplesRes.samples.find((s) => s.id === "synthetic_qr_C1003") || samplesRes.samples[0];
        if (preferred) setSelectedSampleId(preferred.id);
        setBenchData(benchRes);
      } catch (err) {
        setOnline(false);
        setErrorBanner(
          `Backend API unreachable at :8000. Start it via "uvicorn app.main:app --reload" (${
            err instanceof Error ? err.message : String(err)
          }).`
        );
      }
    })();
  }, []);

  const handlePresetSelect = (pid: string) => {
    const found = presets.find((p) => p.id === pid);
    if (found) applyPreset(found);
  };

  const handleSelectSample = (sample: SampleSheetItem) => {
    setUploadedFiles([]);
    setSelectedSampleId(sample.id);
    const matching = presets.find((p) => p.id === sample.recommended_preset);
    if (matching && matching.id !== activePresetId) {
      applyPreset(matching);
    }
  };

  const handleRunSingle = async () => {
    if (!template || !answerKey || !scoring || !dipParams) return;
    setErrorBanner(null);
    setLoadingEval(true);
    try {
      const res = await evaluateSingleSheet({
        file: uploadedFiles[0] || null,
        sampleId: uploadedFiles.length === 0 ? selectedSampleId : null,
        configs: { template, answerKey, scoring, dipParams, mappingEntries },
        classifierMode,
        includeStages: true,
      });
      setSingleResult(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingEval(false);
    }
  };

  const handleRunBatchFiles = async () => {
    if (!template || !answerKey || !scoring || !dipParams || uploadedFiles.length === 0) return;
    setErrorBanner(null);
    setLoadingEval(true);
    try {
      const res = await evaluateBatchSheets({
        files: uploadedFiles,
        configs: { template, answerKey, scoring, dipParams, mappingEntries },
        classifierMode,
      });
      setBatchResult(res);
      setActiveTab("batch");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingEval(false);
    }
  };

  const handleRunBatchPreset = async (bp: SampleBatchPreset) => {
    if (!answerKey || !scoring || !dipParams) return;
    const presetBundle = presets.find((p) => p.id === bp.recommended_preset);
    const activeTpl = presetBundle ? presetBundle.template : template;
    const activeMap = presetBundle ? presetBundle.mapping_entries : mappingEntries;
    if (presetBundle && presetBundle.id !== activePresetId) {
      applyPreset(presetBundle);
    }
    if (!activeTpl) return;

    setErrorBanner(null);
    setLoadingEval(true);
    try {
      const res = await evaluateBatchSheets({
        sampleBatchId: bp.id,
        configs: {
          template: activeTpl,
          answerKey,
          scoring,
          dipParams,
          mappingEntries: activeMap,
        },
        classifierMode,
      });
      setBatchResult(res);
      setActiveTab("batch");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingEval(false);
    }
  };

  const handleRefreshBenchmarks = async () => {
    setErrorBanner(null);
    setLoadingBench(true);
    try {
      const res = await refreshBenchmarks();
      setBenchData(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingBench(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <ScanLine size={16} strokeWidth={1.6} />
          </div>
          <div>
            <div className="brand-title">OMR Evaluation Studio</div>
            <div className="brand-sub">DIP + Code Mapping + ML Workbench</div>
          </div>
        </div>

        <nav className="nav-tabs">
          <button
            type="button"
            className={`nav-tab ${activeTab === "evaluate" ? "active" : ""}`}
            onClick={() => setActiveTab("evaluate")}
          >
            <ScanLine size={14} strokeWidth={1.6} />
            Evaluate & Inspect
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "configs" ? "active" : ""}`}
            onClick={() => setActiveTab("configs")}
          >
            <Sliders size={14} strokeWidth={1.6} />
            Config Workbench
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "batch" ? "active" : ""}`}
            onClick={() => setActiveTab("batch")}
          >
            <FileSpreadsheet size={14} strokeWidth={1.6} />
            Batch & Review Queue
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "benchmarks" ? "active" : ""}`}
            onClick={() => setActiveTab("benchmarks")}
          >
            <BarChart3 size={14} strokeWidth={1.6} />
            Benchmarks & ML
          </button>
        </nav>

        <div className="topbar-meta">
          <div className="preset-select-wrap">
            <span className="micro-label">Preset</span>
            <PresetDropdown
              presets={presets}
              activePresetId={activePresetId}
              onSelect={handlePresetSelect}
            />
          </div>
          <div className="status-indicator">
            <span className={`status-dot ${online ? "" : "offline"}`} />
            {online ? "API Online" : "Offline"}
          </div>
        </div>
      </header>

      <main className="workspace stack">
        {errorBanner && (
          <div className="alert-bar">
            <AlertCircle size={15} />
            <span>{errorBanner}</span>
          </div>
        )}

        {activeTab === "evaluate" && (
          <div className="split-grid">
            <UploadPanel
              samples={samples}
              batchPresets={batchPresets}
              selectedSampleId={selectedSampleId}
              uploadedFiles={uploadedFiles}
              classifierMode={classifierMode}
              modelsAvailable={modelsAvailable}
              loading={loadingEval}
              onSelectSample={handleSelectSample}
              onSelectFiles={(files) => {
                setUploadedFiles(files);
                setSelectedSampleId(null);
              }}
              onClassifierChange={setClassifierMode}
              onRunSingle={handleRunSingle}
              onRunBatchFiles={handleRunBatchFiles}
              onRunBatchPreset={handleRunBatchPreset}
            />
            <StageInspector result={singleResult} />
          </div>
        )}

        {activeTab === "configs" && template && answerKey && scoring && dipParams && (
          <ConfigWorkbench
            template={template}
            answerKey={answerKey}
            scoring={scoring}
            dipParams={dipParams}
            mappingEntries={mappingEntries}
            onTemplateChange={setTemplate}
            onAnswerKeyChange={setAnswerKey}
            onScoringChange={setScoring}
            onDipChange={setDipParams}
            onMappingChange={setMappingEntries}
          />
        )}

        {activeTab === "batch" && <ResultsDashboard batchResult={batchResult} />}

        {activeTab === "benchmarks" && (
          <BenchmarkPanel
            data={benchData}
            loading={loadingBench}
            onRefresh={handleRefreshBenchmarks}
          />
        )}
      </main>
    </div>
  );
}
