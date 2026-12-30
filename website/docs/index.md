---
template: home.html
title: Home
hide:
  - navigation
  - toc
---

<div class="gp-section-heading" markdown="1">

## Find a runnable example.

[Browse all tutorials →](tutorials/index.md)

</div>

<div class="gp-catalog" data-catalog>
  <div class="gp-filter-bar">
    <input type="search" data-catalog-search placeholder="Find an example…" aria-label="Find an example">
    <div class="gp-filters" role="group" aria-label="Example category">
      <button data-filter="all" aria-pressed="true">All</button>
      <button data-filter="2d" aria-pressed="false">2D</button>
      <button data-filter="density" aria-pressed="false">Density</button>
      <button data-filter="3d" aria-pressed="false">3D</button>
      <button data-filter="appearance" aria-pressed="false">Styles</button>
    </div>
  </div>
  <div class="gp-gallery" markdown="1">

  <a href="tutorials/2d/" class="gp-gallery-card" data-category="2d"><img src="assets/media/signals.webp" alt="Oscillator ensemble" loading="lazy">
  <span class="gp-card-tag">2D · Signals</span>
  <strong>10,072 oscillator channels</strong>
  <span>Explore overlapping time traces.</span>
  </a>

  <a href="tutorials/density/" class="gp-gallery-card" data-category="density"><img src="assets/media/density.webp" alt="Affine line families" loading="lazy">
  <span class="gp-card-tag">Density · Affine lines</span>
  <strong>20 million trajectories</strong>
  <span>Render four dense line ensembles.</span>
  </a>

  <a href="science/workloads/" class="gp-gallery-card" data-category="density"><img src="assets/media/detector.webp" alt="Detector hit density" loading="lazy">
  <span class="gp-card-tag">Density · Particle physics</span>
  <strong>10 million detector hits</strong>
  <span>Reveal structure in a scattering distribution.</span>
  </a>

  <a href="tutorials/3d/" class="gp-gallery-card" data-category="3d"><img src="assets/media/surface.webp" alt="Membrane interference surface" loading="lazy">
  <span class="gp-card-tag">3D · Fields</span>
  <strong>Standing-wave interference</strong>
  <span>Combine surfaces, wireframes and projections.</span>
  </a>

  <a href="tutorials/3d/#point-clouds" class="gp-gallery-card" data-category="3d"><img src="assets/media/nebula.webp" alt="Volumetric nebula" loading="lazy">
  <span class="gp-card-tag">3D · Point clouds</span>
  <strong>Volumetric structures</strong>
  <span>Explore a spatial point distribution.</span>
  </a>

  <a href="tutorials/styles/" class="gp-gallery-card" data-category="appearance"><img src="assets/media/styles.webp" alt="GLPlot styles" loading="lazy">
  <span class="gp-card-tag">Styles · Appearance</span>
  <strong>Make data legible</strong>
  <span>Adapt color, background and presentation.</span>
  </a>

  </div>
  <p data-empty hidden>No matching examples. Try a different query.</p>
</div>

<div class="gp-section-heading" markdown="1">

## Scientific questions.

[Explore the science →](science/index.md)

</div>

<div class="gp-feature-grid" markdown="1">

  <a class="gp-feature" href="science/linked-density/">
  <img src="assets/media/counterexample.webp" alt="Linked density counterexample" loading="lazy">
  <strong>Which records do two pixels share?</strong>
  <span>Explore why equal density can hide different underlying records.</span>
  </a>

  <a class="gp-feature" href="science/workloads/">
  <img src="assets/media/cu111-persistence.webp" alt="Cu(111) case study" loading="lazy">
  <strong>Follow candidates across conditions</strong>
  <span>Investigate chemical potentials and stability in a surface ensemble.</span>
  </a>

  <a class="gp-feature" href="research/evaluation/">
  <img src="assets/media/visibility-comparison.webp" alt="Performance comparison" loading="lazy">
  <strong>Measure interactive performance</strong>
  <span>Compare density queries and redraws across workloads.</span>
  </a>

</div>

<div class="gp-section-heading" markdown="1">

## Research and software.

[Publications →](research/publications.md)

</div>

<div class="gp-research-grid" markdown="1">

- <strong>GLPlot</strong>

    GPU-accelerated interactive scientific visualization with a Matplotlib-like interface.

    [ChemRxiv · 2026 ↗](https://doi.org/10.26434/chemrxiv.15007777/v1)

- <strong>Which Lines Do Two Pixels Share?</strong>

    Linked density for affine line ensembles. Interactive analysis of shared contributors.

    [Manuscript and supplement →](research/publications.md)

- <strong>Build with GLPlot</strong>

    Python plotting, native GPU windows, export, scientific examples and MCP integration.

    [API →](api/index.md) · [GitHub ↗](https://github.com/AkarisDimitry/GLPlot)

</div>
