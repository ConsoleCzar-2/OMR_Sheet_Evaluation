import React, { useState } from "react";
import { AnswerKeyConfig } from "../types/omr";

interface AnswerKeyEditorProps {
  answerKey: AnswerKeyConfig;
  questionNumbers: number[];
  options: string[];
  onChange: (next: AnswerKeyConfig) => void;
}

export const AnswerKeyEditor: React.FC<AnswerKeyEditorProps> = ({
  answerKey,
  questionNumbers,
  options,
  onChange,
}) => {
  const setKeys = Object.keys(answerKey.sets);
  const [activeSet, setActiveSet] = useState<string>(answerKey.default_set || setKeys[0] || "A");
  const currentSet = answerKey.sets[activeSet] ? activeSet : setKeys[0];
  const currentSetMap = answerKey.sets[currentSet] || {};

  const handlePickOption = (qNum: number, opt: string) => {
    const nextSetMap = { ...currentSetMap, [String(qNum)]: opt };
    onChange({
      ...answerKey,
      sets: { ...answerKey.sets, [currentSet]: nextSetMap },
    });
  };

  const parseIntList = (txt: string): number[] =>
    txt
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => !Number.isNaN(n) && n > 0);

  const optionCounts: Record<string, number> = {};
  options.forEach((opt) => {
    optionCounts[opt] = 0;
  });
  let mappedCount = 0;
  questionNumbers.forEach((q) => {
    const ans = currentSetMap[String(q)];
    if (ans) {
      mappedCount += 1;
      optionCounts[ans] = (optionCounts[ans] || 0) + 1;
    }
  });

  return (
    <div className="stack">
      <div className="row-between">
        <div className="row">
          <div className="segmented">
            {setKeys.map((sid) => (
              <button
                key={sid}
                type="button"
                className={currentSet === sid ? "active" : ""}
                onClick={() => setActiveSet(sid)}
              >
                Set {sid}
              </button>
            ))}
          </div>

          <div className="row" style={{ gap: 6 }}>
            <span className="tag tabular">
              {mappedCount}/{questionNumbers.length} Mapped
            </span>
            {options.map((opt) => (
              <span key={opt} className="tag tabular">
                {opt}: {optionCounts[opt] || 0}
              </span>
            ))}
          </div>
        </div>

        <label className="row" style={{ gap: 8 }}>
          <span className="micro-label">Default Set</span>
          <select
            style={{ width: 88 }}
            value={answerKey.default_set}
            onChange={(e) => onChange({ ...answerKey, default_set: e.target.value })}
          >
            {setKeys.map((sid) => (
              <option key={sid} value={sid}>
                {sid}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="form-grid-2">
        <label className="field">
          <span className="micro-label">Dropped Questions (comma-separated Q#)</span>
          <input
            type="text"
            placeholder="e.g. 5, 19"
            value={answerKey.dropped_questions.join(", ")}
            onChange={(e) => onChange({ ...answerKey, dropped_questions: parseIntList(e.target.value) })}
          />
        </label>
        <label className="field">
          <span className="micro-label">Bonus Questions (comma-separated Q#)</span>
          <input
            type="text"
            placeholder="e.g. 12"
            value={answerKey.bonus_questions.join(", ")}
            onChange={(e) => onChange({ ...answerKey, bonus_questions: parseIntList(e.target.value) })}
          />
        </label>
      </div>

      {/* Dense Multi-Column Answer Key Grid */}
      <div className="answer-key-grid">
        {questionNumbers.map((qNum) => {
          const currAns = currentSetMap[String(qNum)] || "";
          const isDropped = answerKey.dropped_questions.includes(qNum);
          const isBonus = answerKey.bonus_questions.includes(qNum);

          return (
            <div key={qNum} className="answer-key-cell">
              <div className="answer-key-qlabel">
                <span className="tabular" style={{ fontWeight: 600, fontSize: 12 }}>
                  Q{qNum}
                </span>
                {isDropped && (
                  <span style={{ fontSize: 9, color: "var(--err)", letterSpacing: "0.06em" }}>
                    DROP
                  </span>
                )}
                {isBonus && (
                  <span style={{ fontSize: 9, color: "var(--ok)", letterSpacing: "0.06em" }}>
                    BONUS
                  </span>
                )}
              </div>
              <div className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
                {options.map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className={`key-option-btn ${currAns === opt ? "selected" : ""}`}
                    onClick={() => handlePickOption(qNum, opt)}
                  >
                    {opt}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
