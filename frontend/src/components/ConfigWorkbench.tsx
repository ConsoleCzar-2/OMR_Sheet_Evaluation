import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Code2, Download, Sliders, Upload } from "lucide-react";
import { parseMappingCsv, validateAllConfigs } from "../api/client";
import {
  AnswerKeyConfig,
  CodeMappingEntry,
  ConfigValidationError,
  DIPParamsConfig,
  ScoringConfig,
  TemplateConfig,
} from "../types/omr";
import { AnswerKeyEditor } from "./AnswerKeyEditor";
import { ScoringEditor } from "./ScoringEditor";
import { TemplateEditor } from "./TemplateEditor";

type DomainTab = "template" | "answer_key" | "scoring" | "mapping" | "dip";

interface ConfigWorkbenchProps {
  template: TemplateConfig;
  answerKey: AnswerKeyConfig;
  scoring: ScoringConfig;
  dipParams: DIPParamsConfig;
  mappingEntries: CodeMappingEntry[];
  onTemplateChange: (next: TemplateConfig) => void;
  onAnswerKeyChange: (next: AnswerKeyConfig) => void;
  onScoringChange: (next: ScoringConfig) => void;
  onDipChange: (next: DIPParamsConfig) => void;
  onMappingChange: (next: CodeMappingEntry[]) => void;
}

export const ConfigWorkbench: React.FC<ConfigWorkbenchProps> = ({
  template,
  answerKey,
  scoring,
  dipParams,
  mappingEntries,
  onTemplateChange,
  onAnswerKeyChange,
  onScoringChange,
  onDipChange,
  onMappingChange,
}) => {
  const [domain, setDomain] = useState<DomainTab>("template");
  const [editMode, setEditMode] = useState<"interactive" | "json">("interactive");
  const [rawText, setRawText] = useState<string>("");
  const [validationErrors, setValidationErrors] = useState<ConfigValidationError[]>([]);
  const [validStatus, setValidStatus] = useState<"valid" | "invalid">("valid");
  const [parseMessage, setParseMessage] = useState<string | null>(null);

  const getActivePayloadObject = (d: DomainTab): unknown => {
    if (d === "template") return template;
    if (d === "answer_key") return answerKey;
    if (d === "scoring") return scoring;
    if (d === "dip") return dipParams;
    return mappingEntries;
  };

  useEffect(() => {
    setRawText(JSON.stringify(getActivePayloadObject(domain), null, 2));
    setParseMessage(null);
  }, [domain, editMode, template, answerKey, scoring, dipParams, mappingEntries]);

  const handleValidateCurrent = async () => {
    try {
      const res = await validateAllConfigs({
        template,
        answer_key: answerKey,
        scoring,
        dip_params: dipParams,
        mapping_entries: mappingEntries,
      });
      setValidStatus(res.valid ? "valid" : "invalid");
      setValidationErrors(res.errors);
    } catch (e) {
      setValidStatus("invalid");
      setParseMessage(String(e));
    }
  };

  const handleApplyRawText = async () => {
    try {
      if (domain === "mapping" && rawText.trim().startsWith("sheet_code")) {
        const parsed = await parseMappingCsv(rawText);
        onMappingChange(parsed.entries);
        setValidStatus("valid");
        setValidationErrors([]);
        setParseMessage(`Parsed ${parsed.count} CSV rows.`);
        return;
      }

      const obj = JSON.parse(rawText);
      const valPayload: Record<string, unknown> = {};
      if (domain === "template") valPayload.template = obj;
      else if (domain === "answer_key") valPayload.answer_key = obj;
      else if (domain === "scoring") valPayload.scoring = obj;
      else if (domain === "dip") valPayload.dip_params = obj;
      else valPayload.mapping_entries = obj;

      const res = await validateAllConfigs(valPayload as Parameters<typeof validateAllConfigs>[0]);
      if (!res.valid) {
        setValidStatus("invalid");
        setValidationErrors(res.errors);
        setParseMessage("Schema validation failed.");
        return;
      }

      if (domain === "template") onTemplateChange(obj as TemplateConfig);
      else if (domain === "answer_key") onAnswerKeyChange(obj as AnswerKeyConfig);
      else if (domain === "scoring") onScoringChange(obj as ScoringConfig);
      else if (domain === "dip") onDipChange(obj as DIPParamsConfig);
      else onMappingChange(obj as CodeMappingEntry[]);

      setValidStatus("valid");
      setValidationErrors([]);
      setParseMessage("Applied and synced with Interactive Mode.");
    } catch (err) {
      setValidStatus("invalid");
      setParseMessage(`Parse error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDownloadJson = () => {
    const content = JSON.stringify(getActivePayloadObject(domain), null, 2);
    const blob = new Blob([content], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${domain}_config.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleUploadConfigFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      const txt = String(reader.result || "");
      setRawText(txt);
      setEditMode("json");
      setParseMessage(`Loaded ${f.name}. Click Apply & Validate to activate.`);
    };
    reader.readAsText(f);
  };

  const questionNumbers = Array.from(
    new Set(
      template.question_blocks.flatMap((b) =>
        Array.from({ length: b.num_questions }, (_, idx) => b.start_question + idx)
      )
    )
  ).sort((a, b) => a - b);
  const options = template.question_blocks[0]?.options || ["A", "B", "C", "D"];

  return (
    <div className="config-layout">
      <div className="config-subnav">
        <div className="stage-tabs" style={{ borderBottom: "none" }}>
          {(
            [
              ["template", "Template Layout"],
              ["answer_key", "Answer Key (Sets)"],
              ["scoring", "Scoring Policy"],
              ["mapping", "Code -> Roll Mapping"],
              ["dip", "DIP Parameters"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`stage-tab ${domain === id ? "active" : ""}`}
              onClick={() => setDomain(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="row">
          <div className="segmented">
            <button
              type="button"
              className={editMode === "interactive" ? "active" : ""}
              onClick={() => setEditMode("interactive")}
            >
              <Sliders size={12} />
              Interactive
            </button>
            <button
              type="button"
              className={editMode === "json" ? "active" : ""}
              onClick={() => setEditMode("json")}
            >
              <Code2 size={12} />
              Raw JSON
            </button>
          </div>

          <label className="btn btn-sm" style={{ cursor: "pointer" }}>
            <Upload size={12} />
            Import
            <input
              type="file"
              accept=".json,.csv"
              style={{ display: "none" }}
              onChange={handleUploadConfigFile}
            />
          </label>

          <button type="button" className="btn btn-sm" onClick={handleDownloadJson}>
            <Download size={12} />
            Export JSON
          </button>

          <button type="button" className="btn btn-sm btn-accent" onClick={handleValidateCurrent}>
            {validStatus === "valid" ? <CheckCircle2 size={12} /> : <AlertCircle size={12} />}
            Validate All
          </button>
        </div>
      </div>

      {validationErrors.length > 0 && (
        <div className="alert-bar">
          <AlertCircle size={14} />
          <span>
            {validationErrors.map((er) => `[${er.section}] ${er.loc}: ${er.message}`).join(" | ")}
          </span>
        </div>
      )}

      <div className="panel-body">
        {editMode === "json" ? (
          <div className="stack">
            <div className="row-between">
              <span className="micro-label">
                Editing {domain} ({domain === "mapping" ? "JSON array or CSV text" : "Pydantic JSON"})
              </span>
              <div className="row">
                {parseMessage && <span className="sample-meta">{parseMessage}</span>}
                <button type="button" className="btn btn-primary btn-sm" onClick={handleApplyRawText}>
                  Apply & Validate JSON
                </button>
              </div>
            </div>
            <textarea
              className="json-editor"
              spellCheck={false}
              value={rawText}
              onChange={(e) => setRawText(e.target.value)}
            />
          </div>
        ) : (
          <>
            {domain === "template" && (
              <TemplateEditor template={template} onChange={onTemplateChange} />
            )}
            {domain === "answer_key" && (
              <AnswerKeyEditor
                answerKey={answerKey}
                questionNumbers={questionNumbers}
                options={options}
                onChange={onAnswerKeyChange}
              />
            )}
            {(domain === "scoring" || domain === "dip" || domain === "mapping") && (
              <ScoringEditor
                section={domain}
                scoring={scoring}
                dipParams={dipParams}
                mappingEntries={mappingEntries}
                onScoringChange={onScoringChange}
                onDipChange={onDipChange}
                onMappingChange={onMappingChange}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
};
