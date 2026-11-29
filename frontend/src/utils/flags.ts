export interface FlagMetadata {
  label: string;
  description: string;
}

const FLAG_META: Record<string, FlagMetadata> = {
  VERIFIED: {
    label: "Verified",
    description:
      "Embedded sheet code decoded cleanly and matched a unique roll number in the active roster CSV.",
  },
  UNMAPPED_CODE: {
    label: "Unmapped Code",
    description:
      "Embedded sheet code was decoded, but no matching roll number exists in the code-to-roll mapping table. Grading is preserved for manual linking.",
  },
  AMBIGUOUS_ID: {
    label: "Ambiguous ID",
    description:
      "One or more digits in the embedded bubble ID grid showed multiple marks or faint strokes. Candidate ID requires human review.",
  },
  UNREADABLE_CODE: {
    label: "Unreadable Code",
    description:
      "Embedded ID region (QR code, barcode, or bubble grid) could not be read or appeared blank/damaged. Sheet grading is still recorded.",
  },
  AMBIGUOUS_SET: {
    label: "Ambiguous Set",
    description:
      "Booklet set bubble selector was blank or multi-marked; evaluation fell back to the configured default booklet set.",
  },
  ALIGNMENT_LOW_CONFIDENCE: {
    label: "Low Alignment Confidence",
    description:
      "Corner fiducial markers or page contours had weak geometric confidence (< 0.60). Inspect Stage 02 Aligned Canonical.",
  },
  LOW_CONTRAST_MARKS: {
    label: "Low Contrast Marks",
    description:
      "One or more response bubbles had light or faint pencil/pen strokes recovered via dual-threshold hysteresis.",
  },
  DISABLED: {
    label: "Disabled",
    description: "Embedded ID decoding is disabled in the active template configuration.",
  },
  "REVIEW REQUIRED": {
    label: "Review Required",
    description:
      "At least one diagnostic flag was raised; sheet scores are preserved and queued for human review.",
  },
  OK: {
    label: "OK",
    description: "Operation completed cleanly without anomalies.",
  },
  NONE: {
    label: "None",
    description: "No embedded code detected on the sheet.",
  },
};

function toTitleWords(raw: string): string {
  return raw
    .toLowerCase()
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function formatFlagLabel(flag: string): string {
  const key = flag.trim().toUpperCase();
  return FLAG_META[key]?.label ?? toTitleWords(flag);
}

export function getFlagDescription(flag: string): string {
  const key = flag.trim().toUpperCase();
  return (
    FLAG_META[key]?.description ??
    `Pipeline diagnostic flag: ${toTitleWords(flag)}. Inspect the sheet overlay for details.`
  );
}

export function formatOutcomeLabel(outcome: string): string {
  return toTitleWords(outcome);
}
