import type { ModelsResponse } from "../api";

export default function About({ models }: { models: ModelsResponse | null }) {
  const acc = models
    ? `wet season ${models.models.wet.paper_held_out}; dry season ${models.models.dry.paper_held_out}`
    : "the held-out-site scores reported in the paper";
  return (
    <details className="about">
      <summary>About the model and its limits</summary>
      <p>
        <strong>What the model is.</strong> A frozen DINOv3 ViT-B/16 backbone with a linear probe on its patch tokens,
        trained only from plant annotations. Each season has its own probe. Pick the season that matches the ground in
        your photo.
      </p>
      <p>
        <strong>How accurate to expect.</strong> On a site it never saw, the paper measures {acc}. Expect worse on
        imagery unlike the training data: it was trained on DJI stills from 30&nbsp;m, so other altitudes, cameras or
        regions are outside what it has seen.
      </p>
      <p>
        <strong>Reading the result.</strong> The model scores 36&nbsp;px cells, so outlines are blocky and touching
        plants can merge into one numbered region. White marker boards were removed from the training labels.
      </p>
      <p>
        <strong>Your images.</strong> Uploads are processed in memory and are not stored.
      </p>
    </details>
  );
}
