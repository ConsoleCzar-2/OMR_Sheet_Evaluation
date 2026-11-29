import React, { useState } from "react";
import { Download, FileSpreadsheet, Filter, Maximize2 } from "lucide-react";
import { EvaluateBatchResponse, SheetEvaluation } from "../types/omr";
import { formatFlagLabel } from "../utils/flags";
import { FlagBadge } from "./FlagBadge";
import { ImageLightboxModal, LightboxItem } from "./ImageLightboxModal";

interface ResultsDashboardProps {
  batchResult: EvaluateBatchResponse | null;
}

export const ResultsDashboard: React.FC<ResultsDashboardProps> = ({ batchResult }) => {
  const [viewMode, setViewMode] = useState<"all" | "review">("all");
  const [selectedFlagFilter, setSelectedFlagFilter] = useState<string>("ALL");
  const [previewSheet, setPreviewSheet] = useState<SheetEvaluation | null>(null);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  if (!batchResult) {
    return (
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <FileSpreadsheet size={14} strokeWidth={1.6} />
            Batch Scorecards & Human Review Queue
          </span>
        </div>
        <div className="panel-body">
          <div className="sample-meta">
            No batch evaluated yet. Launch a dataset batch run or stage multiple files in the Evaluate
            workspace to generate candidate scorecards, flagged review triage, and item analysis.
          </div>
        </div>
      </div>
    );
  }

  const { summary, results, review_queue, item_analysis } = batchResult;
  const activeRows = (viewMode === "review" ? review_queue : results).filter((r) => {
    if (selectedFlagFilter === "ALL") return true;
    return r.flags.includes(selectedFlagFilter);
  });

  const uniqueFlags = Array.from(new Set(results.flatMap((r) => r.flags)));

  const lightboxRows = activeRows.filter((r) => Boolean(r.annotated_url));
  const lightboxItems: LightboxItem[] = lightboxRows.map((r) => ({
    id: r.sheet_id,
    title: `${r.sheet_id} — ${r.roll_no || "Unmapped"}`,
    subtitle: `Score: ${r.total_score}/${r.max_possible_score} (${r.percentage}%) · Set ${r.booklet_set}`,
    url: r.annotated_url as string,
  }));

  return (
    <div className="stack">
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <FileSpreadsheet size={14} strokeWidth={1.6} />
            Batch Summary — Run {summary.run_id}
          </span>
          <div className="row">
            {Object.entries(summary.artifacts).map(([k, url]) => (
              <a key={k} className="btn btn-sm" href={url} download>
                <Download size={12} />
                {k.replace(/_/g, " ")}
              </a>
            ))}
          </div>
        </div>

        <div className="kpi-grid">
          <div className="kpi-cell">
            <span className="micro-label">Total Evaluated</span>
            <span className="kpi-val">{summary.total_sheets}</span>
            <span className="sample-meta">sheets processed</span>
          </div>
          <div className="kpi-cell">
            <span className="micro-label">Flagged for Review</span>
            <span className="kpi-val" style={{ color: summary.flagged_count > 0 ? "var(--warn)" : "var(--ok)" }}>
              {summary.flagged_count}
            </span>
            <span className="sample-meta">grading preserved</span>
          </div>
          <div className="kpi-cell">
            <span className="micro-label">Mean Score</span>
            <span className="kpi-val accent">{summary.mean_score}</span>
            <span className="sample-meta">{summary.mean_percentage}% avg</span>
          </div>
          <div className="kpi-cell">
            <span className="micro-label">Mean / p95 Latency</span>
            <span className="kpi-val">{summary.mean_total_ms} ms</span>
            <span className="sample-meta">p95: {summary.p95_total_ms} ms/sheet</span>
          </div>
        </div>

        <div className="panel-body stack">
          <div className="row-between">
            <div className="segmented">
              <button
                type="button"
                className={viewMode === "all" ? "active" : ""}
                onClick={() => setViewMode("all")}
              >
                All Scorecards ({results.length})
              </button>
              <button
                type="button"
                className={viewMode === "review" ? "active" : ""}
                onClick={() => setViewMode("review")}
              >
                Review Queue ({review_queue.length})
              </button>
            </div>

            <div className="row">
              <span className="micro-label">
                <Filter size={11} style={{ verticalAlign: "middle", marginRight: 4 }} />
                Flag Filter:
              </span>
              <select
                style={{ width: 220 }}
                value={selectedFlagFilter}
                onChange={(e) => setSelectedFlagFilter(e.target.value)}
              >
                <option value="ALL">All Flags</option>
                {uniqueFlags.map((fl) => (
                  <option key={fl} value={fl}>
                    {formatFlagLabel(fl)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="table-wrap">
            <table className="grid-table">
              <thead>
                <tr>
                  <th>Sheet ID</th>
                  <th>Code</th>
                  <th>Roll No</th>
                  <th>Set</th>
                  <th>Score</th>
                  <th>%</th>
                  <th>C / W / U / M</th>
                  <th>Align</th>
                  <th>Review Flags</th>
                </tr>
              </thead>
              <tbody>
                {activeRows.map((row) => (
                  <tr
                    key={row.sheet_id}
                    className="clickable"
                    onClick={() => setPreviewSheet(row)}
                  >
                    <td style={{ fontWeight: 500 }}>{row.sheet_id}</td>
                    <td className="mono">{row.embedded_code || "NONE"}</td>
                    <td className="tabular" style={{ color: row.roll_no ? "var(--text)" : "var(--err)" }}>
                      {row.roll_no || "Unmapped"}
                    </td>
                    <td>{row.booklet_set}</td>
                    <td className="tabular">
                      {row.total_score}/{row.max_possible_score}
                    </td>
                    <td className="tabular">{row.percentage}%</td>
                    <td className="tabular">
                      {row.correct_count}/{row.wrong_count}/{row.unattempted_count}/{row.multi_marked_count}
                    </td>
                    <td>{row.registration_method}</td>
                    <td>
                      {row.flags.length === 0 ? (
                        <FlagBadge flag="VERIFIED" />
                      ) : (
                        <div className="row" style={{ gap: 4 }}>
                          {row.flags.map((f) => (
                            <FlagBadge key={f} flag={f} />
                          ))}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {previewSheet && previewSheet.annotated_url && (
            <div className="panel" style={{ background: "var(--bg)" }}>
              <div className="panel-header">
                <span className="panel-title">
                  Graded Sheet Overlay — {previewSheet.sheet_id} ({previewSheet.roll_no || "Unmapped"})
                </span>
                <div className="row">
                  <button
                    type="button"
                    className="btn btn-sm btn-accent"
                    onClick={() => {
                      const foundIdx = lightboxRows.findIndex((r) => r.sheet_id === previewSheet.sheet_id);
                      setLightboxIdx(foundIdx >= 0 ? foundIdx : 0);
                    }}
                  >
                    <Maximize2 size={12} />
                    View Larger Carousel
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setPreviewSheet(null)}
                  >
                    Close Preview
                  </button>
                </div>
              </div>
              <div className="stage-viewport">
                <img
                  src={previewSheet.annotated_url}
                  alt={previewSheet.sheet_id}
                  style={{ cursor: "zoom-in" }}
                  onClick={() => {
                    const foundIdx = lightboxRows.findIndex((r) => r.sheet_id === previewSheet.sheet_id);
                    setLightboxIdx(foundIdx >= 0 ? foundIdx : 0);
                  }}
                />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Item Analysis Summary */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">Question-Level Item Analysis</span>
          <span className="micro-label">{item_analysis.length} questions</span>
        </div>
        <div className="panel-body">
          <div className="table-wrap" style={{ maxHeight: 320, overflowY: "auto" }}>
            <table className="grid-table">
              <thead>
                <tr>
                  <th>Question</th>
                  <th>Correct</th>
                  <th>Wrong</th>
                  <th>Unattempted</th>
                  <th>Multi-Marked</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {item_analysis.map((it) => (
                  <tr key={it.question_number}>
                    <td className="tabular">Q{it.question_number}</td>
                    <td className="tabular">{it.correct}</td>
                    <td className="tabular">{it.wrong}</td>
                    <td className="tabular">{it.unattempted}</td>
                    <td className="tabular">{it.multi_marked}</td>
                    <td style={{ width: 220 }}>
                      <div className="row" style={{ gap: 8 }}>
                        <div
                          style={{
                            flex: 1,
                            height: 6,
                            background: "var(--bg)",
                            border: "1px solid var(--border)",
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.min(100, it.accuracy_pct)}%`,
                              height: "100%",
                              background: "var(--accent)",
                            }}
                          />
                        </div>
                        <span className="tabular" style={{ width: 46, textAlign: "right" }}>
                          {it.accuracy_pct}%
                        </span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <ImageLightboxModal
        items={lightboxItems}
        activeIndex={lightboxIdx}
        onClose={() => setLightboxIdx(null)}
        onNavigate={(nextIdx) => {
          setLightboxIdx(nextIdx);
          if (lightboxRows[nextIdx]) {
            setPreviewSheet(lightboxRows[nextIdx]);
          }
        }}
      />
    </div>
  );
};
