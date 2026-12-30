# Dense ensembles

Use slope and intercept arrays to represent a large family of straight lines compactly.

```python
import numpy as np
import glplot.pyplot as plt

rng = np.random.default_rng(11)
n = 1_000_000
a = rng.normal(0, .7, n).astype(np.float32)
b = rng.normal(0, 1, n).astype(np.float32)

plt.figure("Ballistic trajectories")
plt.plot_lines(a, b, x_range=(-3, 3))
plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.show(density=True)
```

![Four 20-million-line synthetic ensembles.](../assets/media/density.webp)

[Full 20-million-line gallery example ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/04_line_family_density.py)

## Binned point density

```python
rng = np.random.default_rng(123)
x = rng.normal(size=1_000_000)
y = .5*x + rng.normal(size=x.size)
plt.figure("Detector density")
plt.hist2d(x, y, bins=150, cmap="plasma")
plt.xlabel("x")
plt.ylabel("y")
plt.show()
```

![Simulated ten-million-hit detector density.](../assets/media/detector.webp)

[Detector recipe ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/10_massive_hist2d_density.py)

[Linked density research →](../science/linked-density.md)
