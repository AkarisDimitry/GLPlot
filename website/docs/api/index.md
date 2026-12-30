# Inside the API

The public `glplot.pyplot` interface follows familiar plotting conventions. Make a figure, add data layers, configure their appearance, and open a native window or export an image.

<div class="gp-map" markdown="1">

[**Figures and layout**<span>figure, subplots, labels, limits, axes and colorbars.</span>](figures.md)

[**Plotting and density**<span>Lines, scatter, images, histograms and contours.</span>](plotting.md)

[**Three-dimensional plots**<span>Point clouds, surfaces, wireframes and vectors.</span>](3d.md)

[**Controls and output**<span>Sliders, styles, display, export and animation.</span>](controls.md)

</div>

## Typical workflow

```python
import glplot.pyplot as plt

plt.figure("Experiment")
plt.plot([0, 1, 2], [1, 3, 2], label="Observation")
plt.xlabel("Time")
plt.ylabel("Response")
plt.legend()
plt.show()
```

The following pages list source-derived signatures and descriptions for common functions. For all parameters, consult the [complete Python implementation ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py).
