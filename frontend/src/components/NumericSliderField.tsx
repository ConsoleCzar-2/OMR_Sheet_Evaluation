import React, { useEffect, useState } from "react";

interface NumericSliderFieldProps {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  sliderMin?: number;
  sliderMax?: number;
  sliderStep?: number;
  showSlider?: boolean;
  unit?: string;
  onChange: (next: number) => void;
}

export const NumericSliderField: React.FC<NumericSliderFieldProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  sliderMin,
  sliderMax,
  sliderStep,
  showSlider = true,
  unit,
  onChange,
}) => {
  const [draft, setDraft] = useState<string>(String(value));
  const [focused, setFocused] = useState<boolean>(false);

  useEffect(() => {
    if (!focused) {
      setDraft(String(value));
    }
  }, [value, focused]);

  const clampValue = (num: number): number => {
    let out = num;
    if (typeof min === "number") out = Math.max(min, out);
    if (typeof max === "number") out = Math.min(max, out);
    return out;
  };

  const commitDraft = () => {
    const trimmed = draft.trim();
    if (trimmed === "" || trimmed === "-" || trimmed === "." || trimmed === "-.") {
      setDraft(String(value));
      return;
    }
    const parsed = Number(trimmed);
    if (Number.isNaN(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = clampValue(parsed);
    onChange(clamped);
    setDraft(String(clamped));
  };

  const handleTextChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const nextText = e.target.value;
    setDraft(nextText);
    // Commit cleanly only if it is a complete valid number inside bounds,
    // without snapping mid-typing when erasing digits below min!
    if (nextText !== "" && !nextText.endsWith(".") && nextText !== "-") {
      const parsed = Number(nextText);
      if (!Number.isNaN(parsed)) {
        const withinMin = typeof min !== "number" || parsed >= min;
        const withinMax = typeof max !== "number" || parsed <= max;
        if (withinMin && withinMax) {
          onChange(parsed);
        }
      }
    }
  };

  const effectiveSMin = sliderMin ?? min ?? 0;
  const effectiveSMax = sliderMax ?? max ?? 100;
  const effectiveSStep = sliderStep ?? step;
  const sliderVal = Math.min(effectiveSMax, Math.max(effectiveSMin, value));

  return (
    <label className="field">
      <div className="row-between" style={{ gap: 6 }}>
        <span className="micro-label">{label}</span>
        {unit && (
          <span className="sample-meta tabular" style={{ fontSize: 10 }}>
            {unit}
          </span>
        )}
      </div>
      <input
        type="number"
        step={step}
        value={draft}
        onFocus={() => setFocused(true)}
        onChange={handleTextChange}
        onBlur={() => {
          setFocused(false);
          commitDraft();
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            commitDraft();
            (e.target as HTMLInputElement).blur();
          }
        }}
      />
      {showSlider && (
        <input
          type="range"
          className="range-slider"
          min={effectiveSMin}
          max={effectiveSMax}
          step={effectiveSStep}
          value={sliderVal}
          onChange={(e) => {
            const v = Number(e.target.value);
            setDraft(String(v));
            onChange(v);
          }}
        />
      )}
    </label>
  );
};
