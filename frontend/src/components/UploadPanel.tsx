import React, { useRef, useState } from "react";
import { Cpu, FileSpreadsheet, Layers, Play, Upload } from "lucide-react";
import { ClassifierMode, SampleBatchPreset, SampleSheetItem } from "../types/omr";

interface UploadPanelProps {
  samples: SampleSheetItem[];
  batchPresets: SampleBatchPreset[];
  selectedSampleId: string | null;
  uploadedFiles: File[];
  classifierMode: ClassifierMode;
  modelsAvailable: Record<string, boolean>;
  loading: boolean;
  onSelectSample: (sample: SampleSheetItem) => void;
  onSelectFiles: (files: File[]) => void;
  onClassifierChange: (mode: ClassifierMode) => void;
  onRunSingle: () => void;
  onRunBatchFiles: () => void;
  onRunBatchPreset: (preset: SampleBatchPreset) => void;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  samples,
  batchPresets,
  selectedSampleId,
  uploadedFiles,
  classifierMode,
  modelsAvailable,
  loading,
  onSelectSample,
  onSelectFiles,
  onClassifierChange,
  onRunSingle,
  onRunBatchFiles,
  onRunBatchPreset,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files || []).filter((f) =>
      /\.(jpe?g|png|bmp|tiff?)$/i.test(f.name)
    );
    if (files.length > 0) {
      onSelectFiles(files);
    }
  };

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <Upload size={14} strokeWidth={1.6} />
          Input & Classifier
        </span>
        <span className="micro-label">Single / Batch</span>
      </div>

      <div className="panel-body stack">
        {/* Dropzone */}
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff"
            style={{ display: "none" }}
            onChange={(e) => {
              const files = Array.from(e.target.files || []);
              if (files.length > 0) onSelectFiles(files);
            }}
          />
          <div className="stack" style={{ gap: 6, alignItems: "center" }}>
            <Upload size={18} strokeWidth={1.5} color="var(--accent)" />
            <div style={{ fontWeight: 500 }}>
              {uploadedFiles.length > 0
                ? `${uploadedFiles.length} local file(s) staged`
                : "Drop scanned OMR image(s) or click to browse"}
            </div>
            <div className="sample-meta">
              {uploadedFiles.length > 0
                ? uploadedFiles.map((f) => f.name).slice(0, 3).join(", ")
                : "Supports JPG, PNG, BMP, TIFF"}
            </div>
          </div>
        </div>

        {/* Built-in Sample Picker */}
        <div className="stack" style={{ gap: 8 }}>
          <div className="row-between">
            <span className="micro-label">Curated Sample Sheets</span>
            <span className="micro-label">{samples.length} ready</span>
          </div>
          <div className="sample-list">
            {samples.map((s) => {
              const active = uploadedFiles.length === 0 && selectedSampleId === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`sample-item ${active ? "active" : ""}`}
                  onClick={() => onSelectSample(s)}
                >
                  <div className="row-between" style={{ width: "100%" }}>
                    <span className="sample-title">{s.label}</span>
                    <span className="tag">{s.dataset}</span>
                  </div>
                  <span className="sample-meta">{s.notes}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Classifier Mode */}
        <div className="stack" style={{ gap: 8 }}>
          <span className="micro-label">
            <Cpu size={11} style={{ verticalAlign: "middle", marginRight: 5 }} />
            Bubble Classification Engine
          </span>
          <div className="segmented" style={{ width: "100%" }}>
            <button
              type="button"
              style={{ flex: 1, fontSize: 10, padding: "8px 4px" }}
              className={classifierMode === "dip" ? "active" : ""}
              onClick={() => onClassifierChange("dip")}
            >
              Classical DIP
            </button>
            <button
              type="button"
              style={{ flex: 1, fontSize: 10, padding: "8px 4px" }}
              disabled={modelsAvailable.tiny_cnn_binary === false}
              className={classifierMode === "tiny_cnn" ? "active" : ""}
              onClick={() => onClassifierChange("tiny_cnn")}
            >
              TinyOMRCNN
            </button>
            <button
              type="button"
              style={{ flex: 1, fontSize: 10, padding: "8px 4px" }}
              disabled={modelsAvailable.svm_bubble_binary === false}
              className={classifierMode === "rbf_svm" ? "active" : ""}
              onClick={() => onClassifierChange("rbf_svm")}
            >
              RBF-SVM
            </button>
          </div>
        </div>

        {/* Primary Action Buttons */}
        <div className="stack" style={{ gap: 8 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={loading || (uploadedFiles.length === 0 && !selectedSampleId)}
            onClick={onRunSingle}
          >
            <Play size={14} strokeWidth={1.8} />
            {loading ? "Processing Sheet..." : "Evaluate Sheet & Inspect Stages"}
          </button>

          {uploadedFiles.length > 1 && (
            <button
              type="button"
              className="btn btn-accent"
              disabled={loading}
              onClick={onRunBatchFiles}
            >
              <Layers size={14} strokeWidth={1.6} />
              Run Batch Evaluation ({uploadedFiles.length} Files)
            </button>
          )}
        </div>

        {/* Quick Batch Presets */}
        <div className="stack" style={{ gap: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
          <span className="micro-label">Dataset Batch Runs</span>
          {batchPresets.map((bp) => (
            <button
              key={bp.id}
              type="button"
              className="btn btn-sm"
              style={{ justifyContent: "space-between" }}
              disabled={loading}
              onClick={() => onRunBatchPreset(bp)}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <FileSpreadsheet size={13} strokeWidth={1.5} />
                {bp.label}
              </span>
              <span className="micro-label">{bp.count} sheets</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
