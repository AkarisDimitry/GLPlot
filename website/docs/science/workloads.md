# Scientific workloads

## Surface thermodynamics

![Copper surface persistence analysis.](../assets/media/cu111-persistence.webp)

Affine free-energy lines encode candidates across oxygen chemical potential. The manuscript reports that all 324 candidates from one sample remained eligible at a second condition. Pooling two samples and recomputing the minimum yielded disjoint shortlists. Tracking membership exposes changes that an aggregate count alone cannot resolve.

## Taxi records

![Taxi query figure from the manuscript.](../assets/media/nyc-taxi-query.webp)

Taxi records provide a separate workload for testing the cost of shared-line queries. In two fixed fare views, CPU pixel lists with setup excluded were fastest. Sparse zooms favored visible-line redraw in the measured case, with some missed single hits. See the [evaluation](../research/evaluation.md) for the scope of those results.

## Particle detection

![Ten million simulated detector hits.](../assets/media/detector.webp)

A synthetic multiple-scattering distribution demonstrates a 2D histogram of ten million particle hits.

[Run the detector example ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/10_massive_hist2d_density.py)

## Fields and energy landscapes

![Potential energy surface](../assets/media/energy.webp)

Plot surfaces, wireframes, and spatial vector fields using the [3D tutorial](../tutorials/3d.md).
