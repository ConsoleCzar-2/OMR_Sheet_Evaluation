import React, { useState } from "react";
import { BarChart3, Image, Maximize2, RefreshCw } from "lucide-react";
import { BenchmarkSummaryResponse } from "../types/omr";
import { ImageLightboxModal, LightboxItem } from "./ImageLightboxModal";

interface BenchmarkPanelProps {
  data: BenchmarkSummaryResponse | null;
  loading: boolean;
  onRefresh: () => void;
}

export const BenchmarkPanel: React.FC<BenchmarkPanelProps> = ({ data, loading, onRefresh }) => {
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  const summary = data?.summary as Record<string, any> | null;
  const ablation = (summary?.ablation as Array<Record<string, any>>) || [];
  const cross = summary?.cross_dataset_comparison as Record<string, Array<Record<string, any>>> | undefined;
  const mlBase = summary?.ml_baselines as Record<string, Array<Record<string, any>>> | undefined;
  const figures = data?.figures || [];

  const lightboxItems: LightboxItem[] = figures.map((fig) => ({
    id: fig.name,
    title: fig.title,
    subtitle: fig.name,
    url: fig.url,
  }));

  return (
    <div className="stack">
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <BarChart3 size={14} strokeWidth={1.6} />
            Quantitative DIP, ML/CNN & Stress Benchmarks
          </span>
          <div className="row">
            {figures.length > 0 && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setLightboxIdx(0)}
              >
                <Image size={12} />
                View Result Graphs ({figures.length})
              </button>
            )}
            <button type="button" className="btn btn-sm btn-accent" disabled={loading} onClick={onRefresh}>
              <RefreshCw size={12} />
              {loading ? "Refreshing..." : "Re-Run Suite (Cached Weights)"}
            </button>
          </div>
        </div>

        <div className="panel-body stack">
          {!data?.available && (
            <div className="sample-meta">
              No cached benchmark JSON found yet. Click Re-Run Suite above or execute{" "}
              <span className="mono">python scripts/run_benchmarks.py</span>.
            </div>
          )}

          {mlBase?.patch_test_binary && (
            <div className="stack" style={{ gap: 8 }}>
              <span className="micro-label">Kaggle Bubble Patch Binary & 4-Class Test Splits</span>
              <div className="table-wrap">
                <table className="grid-table">
                  <thead>
                    <tr>
                      <th>Task</th>
                      <th>Model</th>
                      <th>Samples</th>
                      <th>Accuracy</th>
                      <th>Macro F1</th>
                      <th>Latency / Patch</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...(mlBase.patch_test_4class || []), ...(mlBase.patch_test_binary || [])].map(
                      (row, i) => (
                        <tr key={i}>
                          <td>{row.task}</td>
                          <td style={{ fontWeight: 500 }}>{row.model_name}</td>
                          <td className="tabular">{row.num_samples}</td>
                          <td className="tabular">{(row.accuracy * 100).toFixed(2)}%</td>
                          <td className="tabular">{row.macro_f1.toFixed(4)}</td>
                          <td className="tabular">{row.latency_ms_per_patch} ms</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {ablation.length > 0 && (
            <div className="stack" style={{ gap: 8 }}>
              <span className="micro-label">4-Stage Pipeline Ablation</span>
              <div className="table-wrap">
                <table className="grid-table">
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th>Synth Stress Q-Acc</th>
                      <th>Synth Bubble F1</th>
                      <th>Kaggle 10 Real Q-Acc</th>
                      <th>Kaggle Bubble F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ablation.map((row, idx) => (
                      <tr key={idx}>
                        <td style={{ fontWeight: 500 }}>{row.config}</td>
                        <td className="tabular">
                          {(row.synthetic_stress.question_exact_accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="tabular">{row.synthetic_stress.bubble_f1.toFixed(4)}</td>
                        <td
                          className="tabular"
                          style={{ color: idx === ablation.length - 1 ? "var(--accent)" : undefined }}
                        >
                          {(row.kaggle_10sheets_real.question_exact_accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="tabular">{row.kaggle_10sheets_real.bubble_f1.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {cross?.kaggle_real_10sheets && (
            <div className="stack" style={{ gap: 8 }}>
              <span className="micro-label">Zero-Shot Real Full-Sheet Cross-Evaluation</span>
              <div className="table-wrap">
                <table className="grid-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Model</th>
                      <th>Question Acc</th>
                      <th>Bubble F1</th>
                      <th>Mean ms / Sheet</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cross.kaggle_real_10sheets.map((r, i) => (
                      <tr key={`k-${i}`}>
                        <td>Kaggle Real 10 Sheets (200 Qs)</td>
                        <td style={{ fontWeight: 500 }}>{r.model}</td>
                        <td className="tabular">{(r.question_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="tabular">{r.bubble_f1.toFixed(4)}</td>
                        <td className="tabular">{r.mean_ms_per_sheet} ms</td>
                      </tr>
                    ))}
                    {(cross.omrchecker_sample4_framed || []).map((r, i) => (
                      <tr key={`s4-${i}`}>
                        <td>OMRChecker Sample4 (Framed Shot)</td>
                        <td style={{ fontWeight: 500 }}>{r.model}</td>
                        <td className="tabular">{(r.question_exact_accuracy * 100).toFixed(2)}%</td>
                        <td className="tabular">{r.bubble_f1.toFixed(4)}</td>
                        <td className="tabular">{r.mean_ms_per_sheet} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Compact Click-to-Inspect Result Graphs Section */}
      {figures.length > 0 && (
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Image size={14} strokeWidth={1.6} />
              Result Graphs & Figures ({figures.length})
            </span>
            <button
              type="button"
              className="btn btn-sm btn-accent"
              onClick={() => setLightboxIdx(0)}
            >
              <Maximize2 size={12} />
              Open Interactive Carousel
            </button>
          </div>
          <div className="panel-body">
            <div className="graph-index-grid">
              {figures.map((fig, idx) => (
                <button
                  key={fig.name}
                  type="button"
                  className="graph-index-card"
                  onClick={() => setLightboxIdx(idx)}
                >
                  <div className="graph-thumb-wrap">
                    <img src={fig.url} alt={fig.title} loading="lazy" />
                  </div>
                  <div className="row-between" style={{ width: "100%", alignItems: "flex-start" }}>
                    <div style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                      <span style={{ fontSize: 12, fontWeight: 500, color: "var(--text)" }}>
                        {fig.title}
                      </span>
                      <span className="mono" style={{ fontSize: 10.5, color: "var(--muted)" }}>
                        {fig.name}
                      </span>
                    </div>
                    <Maximize2 size={12} color="var(--accent)" style={{ flexShrink: 0, marginTop: 2 }} />
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      <ImageLightboxModal
        items={lightboxItems}
        activeIndex={lightboxIdx}
        onClose={() => setLightboxIdx(null)}
        onNavigate={(nextIdx) => setLightboxIdx(nextIdx)}
      />
    </div>
  );
};
