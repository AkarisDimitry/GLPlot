# Evaluation

The linked-density manuscript measures correctness and query performance across synthetic and scientific workloads. The results depend on the view, data distribution and rendering method.

![Visibility and redraw comparison from the manuscript.](../assets/media/visibility-comparison.webp)

## Main observations

- On two graphics processors, a restricted search returned the same counts as intersecting after search and reduced median query time at all 112 replay positions.
- In two fixed taxi fare views, precomputed CPU pixel lists were fastest when setup costs were excluded.
- Redrawing visible lines was faster during a sparse zoom in the measured workload, but missed some single hits.

These results motivate selecting a query method based on the workload and the required accuracy.

The [main manuscript and supplement](publications.md) document timing definitions, hardware, data and quantitative results.
