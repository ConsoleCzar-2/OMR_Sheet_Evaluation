import React, { useState } from "react";
import { Eye, Maximize2, Minimize2, ScanLine } from "lucide-react";
import { EvaluateSingleResponse } from "../types/omr";
import { formatOutcomeLabel } from "../utils/flags";
import { FlagBadge } from "./FlagBadge";
import { ImageLightboxModal, LightboxItem } from "./ImageLightboxModal";

interface StageInspectorProps {
  result: EvaluateSingleResponse | null;
}

const STAGE_ORDER: Array<{ key: string; label: string; desc: string }> = [
  { key: "original", label: "00 Raw Scan", desc: "Unprocessed input scan / mobile photo" },
  { key: "normalized", label: "01 Illum Normalized", desc: "Background morphological shadow flattening + CLAHE" },
  { key: "aligned", label: "02 Aligned Canonical", desc: "3-Tier perspective & rotation deskewed canvas" },
  { key: "grid_overlay", label: "03 Hybrid Grid & ROIs", desc: "2D affine lattice & snap-refined ROI projections" },
  { key: "binary_mask", label: "04 Adaptive Mask", desc: "Foreground ink/graphite segmentation mask" },
  { key: "annotated", label: "05 Graded Output", desc: "Final scored sheet with mark outcomes & roll header" },
];

export const StageInspector: React.FC<StageInspectorProps> = ({ result }) => {
  const [activeStage, setActiveStage] = useState<string>("annotated");
  const [zoomed, setZoomed] = useState<boolean>(false);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  if (!result) {
    return (
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <Eye size={14} strokeWidth={1.6} />
            Pipeline Stage Inspector
          </span>
        </div>
        <div className="stage-viewport">
          <div className="stack" style={{ alignItems: "center", gap: 10, maxWidth: 420, textAlign: "center" }}>
            <ScanLine size={28} strokeWidth={1.3} color="var(--accent)" />
            <div style={{ fontSize: 14, fontWeight: 500 }}>No Sheet Evaluated Yet</div>
            <div className="sample-meta">
              Select a curated sample sheet or drop a scanned OMR image on the left, then run
              evaluation to inspect all 6 DIP intermediate stages, code resolution, and per-question scores.
            </div>
          </div>
        </div>
      </div>
    );
  }

  const ev = result.evaluation;
  const availableStages = STAGE_ORDER.filter((s) => Boolean(result.stages[s.key]));
  const currentKey = result.stages[activeStage]
    ? activeStage
    : availableStages[availableStages.length - 1]?.key || "annotated";
  const currentIdx = Math.max(
    0,
    availableStages.findIndex((s) => s.key === currentKey)
  );
  const currentImg = result.stages[currentKey];

  const lightboxItems: LightboxItem[] = availableStages.map((st) => ({
    id: st.key,
    title: `${st.label} — ${ev.sheet_id}`,
    subtitle: st.desc,
    url: result.stages[st.key],
  }));

  const outcomeTagClass = (outcome: string): string => {
    if (outcome === "CORRECT" || outcome === "BONUS" || outcome === "DROPPED_AWARDED") {
      return "tag ok";
    }
    if (outcome === "WRONG") return "tag err";
    if (outcome === "MULTI_MARKED") return "tag warn";
    return "tag info";
  };

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <Eye size={14} strokeWidth={1.6} />
          Inspection: {ev.sheet_id}
        </span>
        <div className="row">
          {ev.review_required ? (
            <FlagBadge flag={ev.code_status === "VERIFIED" ? "Review Required" : ev.code_status} />
          ) : (
            <FlagBadge flag="VERIFIED" />
          )}
          {ev.flags
            .filter((f) => f !== ev.code_status)
            .map((f) => (
              <FlagBadge key={f} flag={f} />
            ))}
        </div>
      </div>

      {/* Candidate KPI Strip */}
      <div className="kpi-grid">
        <div className="kpi-cell">
          <span className="micro-label">Embedded Code</span>
          <span className="kpi-val">{ev.embedded_code || "NONE"}</span>
          <span className="sample-meta">
            <FlagBadge flag={ev.code_status} showIcon={false} />{" "}
            <span style={{ marginLeft: 4 }}>({ev.decode_mode})</span>
          </span>
        </div>
        <div className="kpi-cell">
          <span className="micro-label">Resolved Roll No</span>
          <span className="kpi-val accent">{ev.roll_no || "UNMAPPED"}</span>
          <span className="sample-meta">{ev.candidate_name || "No roster record"}</span>
        </div>
        <div className="kpi-cell">
          <span className="micro-label">Booklet Set</span>
          <span className="kpi-val">{ev.booklet_set}</span>
          <span className="sample-meta">source: {ev.set_source}</span>
        </div>
        <div className="kpi-cell">
          <span className="micro-label">Final Score</span>
          <span className="kpi-val">
            {ev.total_score} / {ev.max_possible_score}
          </span>
          <span className="sample-meta">
            {ev.percentage}% | C:{ev.correct_count} W:{ev.wrong_count} U:{ev.unattempted_count} M:{ev.multi_marked_count}
          </span>
        </div>
        <div className="kpi-cell">
          <span className="micro-label">Alignment & Engine</span>
          <span className="kpi-val" style={{ fontSize: 15 }}>
            {ev.registration_method}
          </span>
          <span className="sample-meta">
            skew {ev.skew_angle_deg}° | {ev.stage_timings_ms.total_ms ?? 0} ms ({ev.classifier_mode})
          </span>
        </div>
      </div>

      {/* Stage Selector Tabs (Chronological 00 -> 05, Graded Output 05 active by default) */}
      <div className="stage-tabs">
        {availableStages.map((s) => (
          <button
            key={s.key}
            type="button"
            className={`stage-tab ${currentKey === s.key ? "active" : ""}`}
            onClick={() => setActiveStage(s.key)}
            title={s.desc}
          >
            {s.label}
          </button>
        ))}
      </div>

      {/* Image Viewport — Action buttons anchored at top-right of photo box */}
      <div className="stage-viewport-wrap">
        <div className="viewport-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setZoomed((z) => !z)}
            title="Toggle inline width fit"
          >
            {zoomed ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
            {zoomed ? "Fit" : "Fit Width"}
          </button>
          <button
            type="button"
            className="btn btn-sm btn-accent"
            onClick={() => setLightboxIdx(currentIdx)}
            title="Open hazy overlay viewer to zoom & scroll stages"
          >
            <Maximize2 size={12} />
            View Larger
          </button>
        </div>
        <div className={`stage-viewport ${zoomed ? "zoomed" : ""}`}>
          {currentImg ? (
            <img
              src={currentImg}
              alt={`DIP Stage ${currentKey}`}
              style={{ cursor: "zoom-in" }}
              title="Click to open large overlay viewer & scroll across stages"
              onClick={() => setLightboxIdx(currentIdx)}
            />
          ) : (
            <span className="sample-meta">Stage preview unavailable</span>
          )}
        </div>
      </div>

      {/* Timing Strip */}
      <div className="panel-body stack">
        <div className="row-between">
          <span className="micro-label">Per-Stage Latency Breakdown (ms)</span>
          <div className="row">
            {Object.entries(ev.stage_timings_ms).map(([k, v]) => (
              <span key={k} className="tag tabular">
                {k.replace("_ms", "")}: {v} ms
              </span>
            ))}
          </div>
        </div>

        {/* Question-by-Question Table */}
        <div className="table-wrap" style={{ maxHeight: 310, overflowY: "auto" }}>
          <table className="grid-table">
            <thead>
              <tr>
                <th>Q#</th>
                <th>Selected</th>
                <th>Key ({ev.booklet_set})</th>
                <th>Outcome</th>
                <th>Marks</th>
                <th>Option Scores</th>
              </tr>
            </thead>
            <tbody>
              {ev.questions.map((q) => (
                <tr key={q.question_number}>
                  <td className="tabular">{q.question_number}</td>
                  <td className="tabular">{q.selected.length > 0 ? q.selected.join(", ") : "-"}</td>
                  <td className="tabular">{q.correct_answer || "-"}</td>
                  <td>
                    <span className={outcomeTagClass(q.outcome)}>
                      {formatOutcomeLabel(q.outcome)}
                    </span>
                    {q.low_contrast && (
                      <span
                        className="tag warn"
                        style={{ marginLeft: 6 }}
                        title="Faint stroke recovered via hysteresis T_low"
                      >
                        Faint
                      </span>
                    )}
                  </td>
                  <td className="tabular">{q.marks_awarded}</td>
                  <td className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                    {Object.entries(q.option_scores)
                      .map(([opt, sc]) => `${opt}:${sc.toFixed(2)}`)
                      .join("  ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <ImageLightboxModal
        items={lightboxItems}
        activeIndex={lightboxIdx}
        onClose={() => setLightboxIdx(null)}
        onNavigate={(nextIdx) => {
          setLightboxIdx(nextIdx);
          if (availableStages[nextIdx]) {
            setActiveStage(availableStages[nextIdx].key);
          }
        }}
      />
    </div>
  );
};
