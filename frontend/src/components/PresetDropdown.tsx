import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";
import { PresetBundle } from "../types/omr";

interface PresetDropdownProps {
  presets: PresetBundle[];
  activePresetId: string;
  onSelect: (presetId: string) => void;
}

export const PresetDropdown: React.FC<PresetDropdownProps> = ({
  presets,
  activePresetId,
  onSelect,
}) => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  const active = presets.find((p) => p.id === activePresetId) || presets[0];

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", handleOutside);
    window.addEventListener("keydown", handleEsc);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      window.removeEventListener("keydown", handleEsc);
    };
  }, []);

  return (
    <div className="preset-dropdown" ref={wrapRef}>
      <button
        type="button"
        className={`preset-trigger ${open ? "open" : ""}`}
        onClick={() => setOpen((prev) => !prev)}
        title={active ? active.label : "Select preset"}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span className="preset-trigger-text">
          {active ? active.label : "Loading presets..."}
        </span>
        <ChevronDown
          size={13}
          strokeWidth={1.8}
          className={`preset-chevron ${open ? "rotated" : ""}`}
        />
      </button>

      {open && presets.length > 0 && (
        <div className="preset-menu" role="listbox">
          {presets.map((p) => {
            const isSelected = p.id === activePresetId;
            return (
              <button
                key={p.id}
                type="button"
                role="option"
                aria-selected={isSelected}
                className={`preset-option ${isSelected ? "selected" : ""}`}
                onClick={() => {
                  onSelect(p.id);
                  setOpen(false);
                }}
              >
                <div className="preset-option-main">
                  <span className="preset-option-title">{p.label}</span>
                  <span className="preset-option-sub">
                    {p.template.canonical_width}×{p.template.canonical_height} px ·{" "}
                    {p.template.question_blocks.reduce((acc, b) => acc + b.num_questions, 0)} Qs ·{" "}
                    {p.template.code_region.enabled ? p.template.code_region.mode : "no-code"}
                  </span>
                </div>
                {isSelected && <Check size={13} strokeWidth={2} color="var(--accent)" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
