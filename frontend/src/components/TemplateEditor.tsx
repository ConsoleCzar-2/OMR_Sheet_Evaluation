import React from "react";
import { Plus, Trash2 } from "lucide-react";
import { QuestionBlockSpec, TemplateConfig } from "../types/omr";
import { NumericSliderField } from "./NumericSliderField";

interface TemplateEditorProps {
  template: TemplateConfig;
  onChange: (next: TemplateConfig) => void;
}

export const TemplateEditor: React.FC<TemplateEditorProps> = ({ template, onChange }) => {
  const updateBlock = (idx: number, patch: Partial<QuestionBlockSpec>) => {
    const blocks = template.question_blocks.map((b, i) => (i === idx ? { ...b, ...patch } : b));
    onChange({ ...template, question_blocks: blocks });
  };

  const addBlock = () => {
    const last = template.question_blocks[template.question_blocks.length - 1];
    const nextStart = last ? last.start_question + last.num_questions : 1;
    onChange({
      ...template,
      question_blocks: [
        ...template.question_blocks,
        {
          name: `Block_${nextStart}`,
          start_question: nextStart,
          num_questions: 10,
          options: ["A", "B", "C", "D"],
          box: { x: 0.12, y: 0.45, w: 0.34, h: 0.45 },
          bubble_radius_ratio: 0.014,
          orientation: "row_per_question",
        },
      ],
    });
  };

  const removeBlock = (idx: number) => {
    if (template.question_blocks.length <= 1) return;
    onChange({
      ...template,
      question_blocks: template.question_blocks.filter((_, i) => i !== idx),
    });
  };

  const svgW = 300;
  const svgH = Math.round((template.canonical_height / Math.max(template.canonical_width, 1)) * svgW);

  return (
    <div className="form-grid-2" style={{ alignItems: "start" }}>
      <div className="stack">
        <div className="form-grid-3">
          <label className="field">
            <span className="micro-label">Template Name</span>
            <input
              type="text"
              value={template.name}
              onChange={(e) => onChange({ ...template, name: e.target.value })}
            />
          </label>
          <NumericSliderField
            label="Canonical Width"
            unit="px"
            value={template.canonical_width}
            min={200}
            max={5000}
            sliderMin={600}
            sliderMax={3600}
            step={50}
            onChange={(val) => onChange({ ...template, canonical_width: Math.round(val) })}
          />
          <NumericSliderField
            label="Canonical Height"
            unit="px"
            value={template.canonical_height}
            min={200}
            max={6000}
            sliderMin={600}
            sliderMax={4200}
            step={50}
            onChange={(val) => onChange({ ...template, canonical_height: Math.round(val) })}
          />
        </div>

        {/* Registration & Fiducials */}
        <div className="panel" style={{ background: "var(--bg)" }}>
          <div className="panel-header">
            <span className="panel-title">Registration & Fiducials</span>
            <label className="row" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={template.fiducials.enabled}
                onChange={(e) =>
                  onChange({
                    ...template,
                    fiducials: { ...template.fiducials, enabled: e.target.checked },
                  })
                }
              />
              <span className="micro-label">Corner Markers</span>
            </label>
          </div>
          <div className="panel-body form-grid-3">
            <NumericSliderField
              label="Quadrant Fraction"
              value={template.fiducials.quadrant_search_fraction}
              min={0.05}
              max={0.45}
              step={0.01}
              onChange={(val) =>
                onChange({
                  ...template,
                  fiducials: { ...template.fiducials, quadrant_search_fraction: val },
                })
              }
            />
            <label className="field">
              <span className="micro-label">Fallback Page Contour</span>
              <select
                value={String(template.fiducials.fallback_to_page_contour)}
                onChange={(e) =>
                  onChange({
                    ...template,
                    fiducials: {
                      ...template.fiducials,
                      fallback_to_page_contour: e.target.value === "true",
                    },
                  })
                }
              >
                <option value="true">Enabled</option>
                <option value="false">Disabled</option>
              </select>
            </label>
            <label className="field">
              <span className="micro-label">Fallback Hough Deskew</span>
              <select
                value={String(template.fiducials.fallback_to_hough_deskew)}
                onChange={(e) =>
                  onChange({
                    ...template,
                    fiducials: {
                      ...template.fiducials,
                      fallback_to_hough_deskew: e.target.value === "true",
                    },
                  })
                }
              >
                <option value="true">Enabled</option>
                <option value="false">Disabled</option>
              </select>
            </label>
          </div>
        </div>

        {/* Embedded Code & Set */}
        <div className="form-grid-2">
          <div className="panel" style={{ background: "var(--bg)" }}>
            <div className="panel-header">
              <span className="panel-title">Embedded Code ROI</span>
              <input
                type="checkbox"
                checked={template.code_region.enabled}
                onChange={(e) =>
                  onChange({
                    ...template,
                    code_region: { ...template.code_region, enabled: e.target.checked },
                  })
                }
              />
            </div>
            <div className="panel-body stack" style={{ gap: 10 }}>
              <label className="field">
                <span className="micro-label">Decode Mode</span>
                <select
                  value={template.code_region.mode}
                  onChange={(e) =>
                    onChange({
                      ...template,
                      code_region: {
                        ...template.code_region,
                        mode: e.target.value as TemplateConfig["code_region"]["mode"],
                      },
                    })
                  }
                >
                  <option value="auto">Auto (QR/Barcode + Bubble Grid)</option>
                  <option value="bubble_grid">Bubble ID Grid</option>
                  <option value="qr">QR Code</option>
                  <option value="barcode">1D Barcode</option>
                </select>
              </label>
              <div className="form-grid-2">
                <NumericSliderField
                  label="Columns"
                  value={template.code_region.num_columns}
                  min={1}
                  max={12}
                  step={1}
                  onChange={(val) =>
                    onChange({
                      ...template,
                      code_region: { ...template.code_region, num_columns: Math.round(val) },
                    })
                  }
                />
                <label className="field">
                  <span className="micro-label">Code Prefix</span>
                  <input
                    type="text"
                    value={template.code_region.code_prefix}
                    onChange={(e) =>
                      onChange({
                        ...template,
                        code_region: { ...template.code_region, code_prefix: e.target.value },
                      })
                    }
                  />
                </label>
              </div>
            </div>
          </div>

          <div className="panel" style={{ background: "var(--bg)" }}>
            <div className="panel-header">
              <span className="panel-title">Booklet Set ROI</span>
              <input
                type="checkbox"
                checked={template.set_region.enabled}
                onChange={(e) =>
                  onChange({
                    ...template,
                    set_region: { ...template.set_region, enabled: e.target.checked },
                  })
                }
              />
            </div>
            <div className="panel-body stack" style={{ gap: 10 }}>
              <label className="field">
                <span className="micro-label">Set Source</span>
                <select
                  value={template.set_region.source}
                  onChange={(e) =>
                    onChange({
                      ...template,
                      set_region: {
                        ...template.set_region,
                        source: e.target.value as TemplateConfig["set_region"]["source"],
                      },
                    })
                  }
                >
                  <option value="bubble">Sheet Bubble Selector</option>
                  <option value="code_mapping">Roster Mapping Lookup</option>
                  <option value="default">Fixed Default Set</option>
                </select>
              </label>
              <label className="field">
                <span className="micro-label">Default Set</span>
                <input
                  type="text"
                  value={template.set_region.default_set}
                  onChange={(e) =>
                    onChange({
                      ...template,
                      set_region: {
                        ...template.set_region,
                        default_set: e.target.value.toUpperCase(),
                      },
                    })
                  }
                />
              </label>
            </div>
          </div>
        </div>

        {/* Question Blocks */}
        <div className="panel" style={{ background: "var(--bg)" }}>
          <div className="panel-header">
            <span className="panel-title">Question Blocks ({template.question_blocks.length})</span>
            <button type="button" className="btn btn-sm" onClick={addBlock}>
              <Plus size={12} />
              Add Block
            </button>
          </div>
          <div className="panel-body stack" style={{ gap: 12 }}>
            {template.question_blocks.map((blk, i) => (
              <div
                key={i}
                style={{
                  border: "1px solid var(--border)",
                  padding: 12,
                  background: "var(--surface)",
                }}
                className="stack"
              >
                <div className="row-between">
                  <span className="micro-label" style={{ color: "var(--accent)" }}>
                    {blk.name} (Q{blk.start_question}..Q{blk.start_question + blk.num_questions - 1})
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={template.question_blocks.length <= 1}
                    onClick={() => removeBlock(i)}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
                <div className="form-grid-4">
                  <NumericSliderField
                    label="Start Q"
                    value={blk.start_question}
                    min={1}
                    max={200}
                    sliderMax={100}
                    step={1}
                    onChange={(val) => updateBlock(i, { start_question: Math.round(val) })}
                  />
                  <NumericSliderField
                    label="Count"
                    value={blk.num_questions}
                    min={1}
                    max={100}
                    sliderMax={50}
                    step={1}
                    onChange={(val) => updateBlock(i, { num_questions: Math.round(val) })}
                  />
                  <NumericSliderField
                    label="Radius Ratio"
                    value={blk.bubble_radius_ratio}
                    min={0.003}
                    max={0.05}
                    sliderMin={0.005}
                    sliderMax={0.035}
                    step={0.0005}
                    onChange={(val) => updateBlock(i, { bubble_radius_ratio: val })}
                  />
                  <label className="field">
                    <span className="micro-label">Options</span>
                    <input
                      type="text"
                      value={blk.options.join(",")}
                      onChange={(e) =>
                        updateBlock(i, {
                          options: e.target.value
                            .split(",")
                            .map((s) => s.trim().toUpperCase())
                            .filter(Boolean),
                        })
                      }
                    />
                  </label>
                </div>
                <div className="form-grid-4">
                  {(["x", "y", "w", "h"] as const).map((coord) => (
                    <NumericSliderField
                      key={coord}
                      label={`Box.${coord}`}
                      value={blk.box[coord]}
                      min={0}
                      max={1}
                      step={0.005}
                      onChange={(val) =>
                        updateBlock(i, {
                          box: {
                            ...blk.box,
                            [coord]: val,
                          },
                        })
                      }
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Live Structural SVG ROI Layout Preview */}
      <div className="roi-canvas-box" style={{ position: "sticky", top: 76 }}>
        <div className="row-between" style={{ width: "100%" }}>
          <span className="micro-label">Live Template Geometry Blueprint</span>
          <span className="micro-label tabular">
            {template.canonical_width} x {template.canonical_height} px
          </span>
        </div>
        <svg
          width={svgW}
          height={svgH}
          viewBox={`0 0 ${svgW} ${svgH}`}
          style={{ border: "1px solid var(--border-strong)", background: "#0e1014" }}
        >
          {template.fiducials.enabled &&
            [
              [0.03, 0.03],
              [0.97, 0.03],
              [0.97, 0.97],
              [0.03, 0.97],
            ].map(([fx, fy], idx) => (
              <rect
                key={idx}
                x={fx * svgW - 4}
                y={fy * svgH - 4}
                width={8}
                height={8}
                fill="#d6b37c"
              />
            ))}

          {template.code_region.enabled && (
            <>
              <rect
                x={template.code_region.box.x * svgW}
                y={template.code_region.box.y * svgH}
                width={template.code_region.box.w * svgW}
                height={template.code_region.box.h * svgH}
                fill="none"
                stroke="#7da8e0"
                strokeWidth={1.2}
              />
              {template.code_region.qr_box && (
                <rect
                  x={template.code_region.qr_box.x * svgW}
                  y={template.code_region.qr_box.y * svgH}
                  width={template.code_region.qr_box.w * svgW}
                  height={template.code_region.qr_box.h * svgH}
                  fill="none"
                  stroke="#d6b37c"
                  strokeDasharray="3 2"
                  strokeWidth={1.2}
                />
              )}
            </>
          )}

          {template.set_region.enabled && template.set_region.box && (
            <rect
              x={template.set_region.box.x * svgW}
              y={template.set_region.box.y * svgH}
              width={template.set_region.box.w * svgW}
              height={template.set_region.box.h * svgH}
              fill="none"
              stroke="#d6b37c"
              strokeWidth={1.2}
            />
          )}

          {template.question_blocks.map((blk, i) => {
            const bx = blk.box.x * svgW;
            const by = blk.box.y * svgH;
            const bw = blk.box.w * svgW;
            const bh = blk.box.h * svgH;
            const cw = bw / Math.max(blk.options.length, 1);
            const ch = bh / Math.max(blk.num_questions, 1);
            return (
              <g key={i}>
                <rect x={bx} y={by} width={bw} height={bh} fill="none" stroke="#34c77b" strokeWidth={1.2} />
                {Array.from({ length: blk.num_questions }).map((_, rIdx) =>
                  blk.options.map((__, cIdx) => (
                    <circle
                      key={`${rIdx}-${cIdx}`}
                      cx={bx + (cIdx + 0.5) * cw}
                      cy={by + (rIdx + 0.5) * ch}
                      r={Math.max(1.5, blk.bubble_radius_ratio * svgW * 0.85)}
                      fill="none"
                      stroke="#555c6b"
                      strokeWidth={0.7}
                    />
                  ))
                )}
              </g>
            );
          })}
        </svg>
        <div className="row" style={{ gap: 14 }}>
          <span className="micro-label" style={{ color: "#d6b37c" }}>
            Fiducials / Set / QR
          </span>
          <span className="micro-label" style={{ color: "#7da8e0" }}>
            Bubble ID
          </span>
          <span className="micro-label" style={{ color: "#34c77b" }}>
            Question Blocks
          </span>
        </div>
      </div>
    </div>
  );
};
