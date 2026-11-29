import React from "react";
import { Plus, Trash2 } from "lucide-react";
import { CodeMappingEntry, DIPParamsConfig, ScoringConfig } from "../types/omr";
import { NumericSliderField } from "./NumericSliderField";

interface ScoringEditorProps {
  section: "scoring" | "dip" | "mapping";
  scoring: ScoringConfig;
  dipParams: DIPParamsConfig;
  mappingEntries: CodeMappingEntry[];
  onScoringChange: (next: ScoringConfig) => void;
  onDipChange: (next: DIPParamsConfig) => void;
  onMappingChange: (next: CodeMappingEntry[]) => void;
}

export const ScoringEditor: React.FC<ScoringEditorProps> = ({
  section,
  scoring,
  dipParams,
  mappingEntries,
  onScoringChange,
  onDipChange,
  onMappingChange,
}) => {
  if (section === "scoring") {
    return (
      <div className="form-grid-3">
        <NumericSliderField
          label="Correct Marks (+)"
          value={scoring.correct_marks}
          min={0}
          max={20}
          sliderMax={10}
          step={0.5}
          onChange={(val) => onScoringChange({ ...scoring, correct_marks: val })}
        />
        <NumericSliderField
          label="Negative Marks (<= 0)"
          value={scoring.negative_marks}
          min={-10}
          max={0}
          sliderMin={-5}
          sliderMax={0}
          step={0.25}
          onChange={(val) => onScoringChange({ ...scoring, negative_marks: val })}
        />
        <NumericSliderField
          label="Unattempted Marks"
          value={scoring.unattempted_marks}
          min={-5}
          max={5}
          step={0.25}
          onChange={(val) => onScoringChange({ ...scoring, unattempted_marks: val })}
        />
        <NumericSliderField
          label="Multi-Marked Marks"
          value={scoring.multi_marked_marks}
          min={-10}
          max={5}
          sliderMin={-5}
          sliderMax={0}
          step={0.25}
          onChange={(val) => onScoringChange({ ...scoring, multi_marked_marks: val })}
        />
        <NumericSliderField
          label="Bonus Marks"
          value={scoring.bonus_marks}
          min={0}
          max={20}
          sliderMax={10}
          step={0.5}
          onChange={(val) => onScoringChange({ ...scoring, bonus_marks: val })}
        />
        <label className="field">
          <span className="micro-label">Dropped Question Policy</span>
          <select
            value={scoring.dropped_policy}
            onChange={(e) =>
              onScoringChange({
                ...scoring,
                dropped_policy: e.target.value as ScoringConfig["dropped_policy"],
              })
            }
          >
            <option value="award_all">Award Full Marks to All</option>
            <option value="ignore">Exclude from Total</option>
          </select>
        </label>
      </div>
    );
  }

  if (section === "dip") {
    return (
      <div className="stack">
        <div className="form-grid-4">
          <label className="field">
            <span className="micro-label">Denoise Filter</span>
            <select
              value={dipParams.denoise_method}
              onChange={(e) =>
                onDipChange({
                  ...dipParams,
                  denoise_method: e.target.value as DIPParamsConfig["denoise_method"],
                })
              }
            >
              <option value="gaussian">Gaussian</option>
              <option value="median">Median</option>
              <option value="bilateral">Bilateral</option>
              <option value="none">None</option>
            </select>
          </label>
          <label className="field">
            <span className="micro-label">Adaptive Binarization</span>
            <select
              value={dipParams.adaptive_method}
              onChange={(e) =>
                onDipChange({
                  ...dipParams,
                  adaptive_method: e.target.value as DIPParamsConfig["adaptive_method"],
                })
              }
            >
              <option value="gaussian">Adaptive Gaussian</option>
              <option value="mean">Adaptive Mean</option>
              <option value="sauvola">Sauvola Local</option>
              <option value="otsu_block">Block Otsu</option>
            </select>
          </label>
          <NumericSliderField
            label="Inner Mask Shrink (r)"
            value={dipParams.inner_mask_shrink}
            min={0.3}
            max={0.95}
            step={0.02}
            onChange={(val) => onDipChange({ ...dipParams, inner_mask_shrink: val })}
          />
          <NumericSliderField
            label="Adaptive C Offset"
            value={dipParams.adaptive_c}
            min={0}
            max={40}
            step={1}
            onChange={(val) => onDipChange({ ...dipParams, adaptive_c: val })}
          />
        </div>

        <div className="form-grid-4">
          <NumericSliderField
            label="T_low (Faint Floor)"
            value={dipParams.t_low}
            min={0.02}
            max={0.6}
            step={0.01}
            onChange={(val) => onDipChange({ ...dipParams, t_low: val })}
          />
          <NumericSliderField
            label="T_mid (Multi Margin)"
            value={dipParams.t_mid}
            min={0.05}
            max={0.8}
            step={0.01}
            onChange={(val) => onDipChange({ ...dipParams, t_mid: val })}
          />
          <NumericSliderField
            label="T_high (Clean Mark)"
            value={dipParams.t_high}
            min={0.1}
            max={0.9}
            step={0.01}
            onChange={(val) => onDipChange({ ...dipParams, t_high: val })}
          />
          <NumericSliderField
            label="Delta Faint Margin"
            value={dipParams.delta_faint}
            min={0.01}
            max={0.5}
            step={0.01}
            onChange={(val) => onDipChange({ ...dipParams, delta_faint: val })}
          />
        </div>

        <div className="row" style={{ gap: 20 }}>
          {(
            [
              ["illumination_norm", "Illumination Normalization"],
              ["enable_registration", "3-Tier Registration"],
              ["enable_hybrid_refinement", "Hybrid Grid Refinement"],
              ["enable_lattice_recovery", "2D Affine Lattice Recovery"],
              ["apply_clahe", "Contrast CLAHE"],
            ] as const
          ).map(([fieldKey, label]) => (
            <label key={fieldKey} className="row" style={{ cursor: "pointer", gap: 6 }}>
              <input
                type="checkbox"
                checked={Boolean(dipParams[fieldKey])}
                onChange={(e) => onDipChange({ ...dipParams, [fieldKey]: e.target.checked })}
              />
              <span className="micro-label">{label}</span>
            </label>
          ))}
        </div>
      </div>
    );
  }

  // Code Mapping Table Interactive Editor
  const updateEntry = (idx: number, patch: Partial<CodeMappingEntry>) => {
    onMappingChange(mappingEntries.map((r, i) => (i === idx ? { ...r, ...patch } : r)));
  };

  return (
    <div className="stack">
      <div className="row-between">
        <span className="micro-label">Code-to-Roll-Number Roster ({mappingEntries.length} rows)</span>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() =>
            onMappingChange([
              ...mappingEntries,
              {
                sheet_code: `C${1001 + mappingEntries.length}`,
                roll_no: `2023CSB${String(mappingEntries.length + 1).padStart(3, "0")}`,
                candidate_name: `Candidate ${mappingEntries.length + 1}`,
                booklet_set: "A",
              },
            ])
          }
        >
          <Plus size={12} />
          Add Mapping Row
        </button>
      </div>
      <div className="table-wrap" style={{ maxHeight: 380, overflowY: "auto" }}>
        <table className="grid-table">
          <thead>
            <tr>
              <th>Embedded Sheet Code</th>
              <th>Roll Number</th>
              <th>Candidate Name</th>
              <th>Set</th>
              <th style={{ width: 52 }}>Action</th>
            </tr>
          </thead>
          <tbody>
            {mappingEntries.map((row, idx) => (
              <tr key={idx}>
                <td>
                  <input
                    type="text"
                    value={row.sheet_code}
                    onChange={(e) => updateEntry(idx, { sheet_code: e.target.value })}
                  />
                </td>
                <td>
                  <input
                    type="text"
                    value={row.roll_no}
                    onChange={(e) => updateEntry(idx, { roll_no: e.target.value })}
                  />
                </td>
                <td>
                  <input
                    type="text"
                    value={row.candidate_name}
                    onChange={(e) => updateEntry(idx, { candidate_name: e.target.value })}
                  />
                </td>
                <td>
                  <input
                    type="text"
                    style={{ width: 56 }}
                    value={row.booklet_set || ""}
                    onChange={(e) => updateEntry(idx, { booklet_set: e.target.value || null })}
                  />
                </td>
                <td>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onMappingChange(mappingEntries.filter((_, i) => i !== idx))}
                  >
                    <Trash2 size={12} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
