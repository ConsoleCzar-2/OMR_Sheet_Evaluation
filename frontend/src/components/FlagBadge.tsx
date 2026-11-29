import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { formatFlagLabel, getFlagDescription } from "../utils/flags";

interface FlagBadgeProps {
  flag: string;
  showIcon?: boolean;
}

export const FlagBadge: React.FC<FlagBadgeProps> = ({ flag, showIcon = true }) => {
  const upper = flag.trim().toUpperCase();
  const label = formatFlagLabel(flag);
  const desc = getFlagDescription(flag);

  let variant = "err";
  if (upper === "VERIFIED" || upper === "OK") {
    variant = "ok";
  } else if (upper === "LOW_CONTRAST_MARKS" || upper === "AMBIGUOUS_SET") {
    variant = "warn";
  } else if (upper === "DISABLED") {
    variant = "info";
  }

  return (
    <span className="tooltip-anchor">
      <span className={`tag ${variant}`}>
        {showIcon &&
          (variant === "ok" ? <CheckCircle2 size={10} /> : <AlertTriangle size={10} />)}
        {label}
      </span>
      <span className="tooltip-popover" role="tooltip">
        <span className="tooltip-title">{label}</span>
        <span className="tooltip-desc">{desc}</span>
      </span>
    </span>
  );
};
