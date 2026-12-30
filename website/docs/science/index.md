# Science behind the pixels

Large scientific datasets often contain overlapping observations. A plot becomes useful when it preserves enough information to interrogate those observations interactively, even as density changes across the view.

<div class="gp-map" markdown="1">

[**Linked density**<span>Retrieve shared records beneath dense affine line plots.</span>](linked-density.md)

[**Scientific workloads**<span>Surface thermodynamics, trajectories and detector events.</span>](workloads.md)

[**Evaluation**<span>Compare query and redraw behavior across devices.</span>](../research/evaluation.md)

[**Reproduce the examples**<span>Run the Python gallery on your own machine.</span>](../tutorials/index.md)

</div>

## Density is a starting point

![Four simulated affine line families, each containing 20 million trajectories.](../assets/media/density.webp)

A density image summarizes how many line strokes intersect each location. Many applications also need to know **which** records contribute to two separated locations. This motivates linked density for affine line ensembles, studied in the manuscript [Which Lines Do Two Pixels Share?](../research/publications.md).

## Explore at changing scales

GLPlot uses GPU rendering for its native interactive window. Its familiar plotting interface makes it possible to build figures, inspect the view, and export results from the same Python workflow. The manuscript's specialized affine-line query method has its own stated assumptions and evaluation.
