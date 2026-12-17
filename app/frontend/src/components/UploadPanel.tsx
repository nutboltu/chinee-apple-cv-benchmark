import { useEffect, useState } from "react";
import type { ModelsResponse, Season } from "../api";

export interface Settings {
  season: Season;
  threshold: number;
  minSize: number;
}

interface Props {
  models: ModelsResponse | null;
  busy: boolean;
  status: { text: string; error: boolean };
  needsKey: boolean;
  keyValue: string;
  onKey: (k: string) => void;
  onDetect: (file: File, s: Settings) => void;
}

const SEASONS: { value: Season; label: string }[] = [
  { value: "wet", label: "Wet season (green ground)" },
  { value: "dry", label: "Dry season (dry grass)" },
];

export default function UploadPanel({ models, busy, status, needsKey, keyValue, onKey, onDetect }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [season, setSeason] = useState<Season>("wet");
  const [threshold, setThreshold] = useState(0.68);
  const [minSize, setMinSize] = useState(8);

  // The threshold defaults to the chosen season's training threshold, at full precision,
  // so an untouched slider gives exactly the API's default result. Only the label rounds.
  useEffect(() => {
    const t = models?.models[season]?.thresh;
    if (t !== undefined) setThreshold(t);
  }, [models, season]);

  useEffect(() => {
    if (!file || file.size > 25 * 2 ** 20 || file.type === "image/tiff") {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const pick = (f: File | undefined) => f && setFile(f);

  return (
    <section className="panel controls">
      {needsKey && (
        <label className="field">
          Access key
          <input
            type="password"
            autoComplete="off"
            placeholder="paste the key you were given"
            value={keyValue}
            onChange={(e) => onKey(e.target.value)}
          />
        </label>
      )}

      <label
        className={`drop${over ? " over" : ""}`}
        onDragEnter={(e) => (e.preventDefault(), setOver(true))}
        onDragOver={(e) => (e.preventDefault(), setOver(true))}
        onDragLeave={(e) => (e.preventDefault(), setOver(false))}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          pick(e.dataTransfer.files[0]);
        }}
      >
        <input
          type="file"
          accept="image/jpeg,image/png,image/tiff,image/webp"
          onChange={(e) => pick(e.target.files?.[0])}
        />
        <span>{file ? `${file.name} (${(file.size / 2 ** 20).toFixed(1)} MB)` : "Choose an image or drop it here"}</span>
        {preview && <img src={preview} alt="" />}
      </label>

      <fieldset>
        <legend>Season model</legend>
        {SEASONS.map((s) => (
          <label key={s.value}>
            <input
              type="radio"
              name="season"
              value={s.value}
              checked={season === s.value}
              onChange={() => setSeason(s.value)}
            />{" "}
            {s.label}
          </label>
        ))}
      </fieldset>

      <label className="field">
        Threshold <output>{threshold.toFixed(2)}</output>
        <input
          type="range"
          min={0.05}
          max={0.95}
          step={0.01}
          value={threshold}
          onChange={(e) => setThreshold(Number(e.target.value))}
        />
        <small>Higher means fewer, surer detections. The default comes from the training data.</small>
      </label>

      <label className="field">
        Smallest plant kept <output>{minSize}</output> cells
        <input type="range" min={1} max={40} step={1} value={minSize} onChange={(e) => setMinSize(Number(e.target.value))} />
        <small>One cell is about 36&nbsp;px of the original image.</small>
      </label>

      <button
        id="go"
        type="button"
        disabled={!file || busy}
        onClick={() => file && onDetect(file, { season, threshold, minSize })}
      >
        {busy ? "Working…" : "Detect"}
      </button>
      <p id="status" role="status" className={status.error ? "error" : ""}>
        {status.text}
      </p>
    </section>
  );
}
