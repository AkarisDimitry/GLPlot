# Which lines do two pixels share?

A dense band can appear continuous even when entirely different records contribute at separate positions. Equal pixel counts alone do not determine the shared identities.

![Counterexample explaining the ambiguity of pixel counts.](../assets/media/counterexample.webp)

## Explore the identity query

Choose a small square in each view. Lavender lines intersect the first square, teal lines intersect the second, and peach lines intersect both. The counter reports the exact identities shared by the two squares in this synthetic browser illustration.

<div class="gp-tool" data-linked-query>
  <div class="gp-query-grid">
    <div><strong>A · First selection</strong><canvas tabindex="0" aria-label="First selection. Click or use arrow keys to move the query square."></canvas></div>
    <div><strong>B · Second selection</strong><canvas tabindex="0" aria-label="Second selection. Click or use arrow keys to move the query square."></canvas></div>
  </div>
  <div class="gp-tool-info"><span data-query-count aria-live="polite"></span><button type="button" data-reset-query>Reset selections</button></div>
</div>

The 900-record browser illustration evaluates each line against a square directly. The paper studies a compact rank-based selection for static affine lines with repeated slopes, a common finite domain and uniform stroke width.

## Why it matters

- Determine whether candidates remain eligible as a scientific parameter changes.
- Map where records from one selection reappear in another view.
- Distinguish continuous visual density from persistent membership.

Read the [manuscript and supplementary material](../research/publications.md) for the proof, experimental conditions and limitations.
