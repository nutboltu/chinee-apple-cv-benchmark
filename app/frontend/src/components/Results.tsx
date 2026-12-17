import { useEffect, useMemo, useState } from "react";
import type { Detection } from "../api";
import PlantsTable from "./PlantsTable";

type Tab = "overlay" | "probability" | "table";
const TABS: { id: Tab; label: string }[] = [
  { id: "overlay", label: "Detections" },
  { id: "probability", label: "Probability map" },
  { id: "table", label: "Plants table" },
];

function toCsv(d: Detection) {
  const head = "plant,area_px,area_pct,centre_x,centre_y,bbox_x0,bbox_y0,bbox_x1,bbox_y1,mean_score";
  const rows = d.plants.map((p) =>
    [p.id, p.area_px, p.area_pct, p.centre_x, p.centre_y, ...p.bbox, p.mean_score].join(","),
  );
  return [head, ...rows].join("\n");
}

export default function Results({ d }: { d: Detection }) {
  const [tab, setTab] = useState<Tab>("overlay");
  const csvUrl = useMemo(() => URL.createObjectURL(new Blob([toCsv(d)], { type: "text/csv" })), [d]);
  useEffect(() => () => URL.revokeObjectURL(csvUrl), [csvUrl]);

  return (
    <section className="panel results">
      <h2>
        {d.count} chinee apple plant{d.count === 1 ? "" : "s"} found
      </h2>
      <ul className="facts">
        <li>Weed covers about {d.coverage_pct.toFixed(1)}% of the image</li>
        <li>
          {d.season === "wet" ? "Wet" : "Dry"} season model, threshold {d.threshold.toFixed(2)}
        </li>
        <li>
          Image {d.width} × {d.height} px, read as {d.tiles} tile{d.tiles === 1 ? "" : "s"} in {d.seconds.toFixed(1)} s
        </li>
      </ul>

      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === "overlay" && <img className="result" src={d.overlay} alt="Image with detected plants outlined and numbered" />}
      {tab === "probability" && (
        <img className="result" src={d.probability} alt="Weed probability per cell, bright means likely" />
      )}
      {tab === "table" && <PlantsTable plants={d.plants} />}

      <p className="downloads">
        <a href={csvUrl} download="plants.csv">
          Download plants (CSV)
        </a>{" "}
        ·{" "}
        <a href={d.overlay} download="detections.jpg">
          Download detections image
        </a>
      </p>
    </section>
  );
}
