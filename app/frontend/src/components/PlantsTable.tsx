import type { Plant } from "../api";

export default function PlantsTable({ plants }: { plants: Plant[] }) {
  if (plants.length === 0) return <p>No plants found at this threshold.</p>;
  return (
    <table>
      <thead>
        <tr>
          <th>Plant</th>
          <th>Area (px)</th>
          <th>Area (% of image)</th>
          <th>Centre x</th>
          <th>Centre y</th>
          <th>Mean score</th>
        </tr>
      </thead>
      <tbody>
        {plants.map((p) => (
          <tr key={p.id}>
            <td>{p.id}</td>
            <td>{p.area_px.toLocaleString()}</td>
            <td>{p.area_pct.toFixed(2)}</td>
            <td>{p.centre_x}</td>
            <td>{p.centre_y}</td>
            <td>{p.mean_score.toFixed(3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
