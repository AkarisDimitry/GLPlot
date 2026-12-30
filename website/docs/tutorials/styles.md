# Styles and export

Set a visual style before drawing a figure. Use labels and color maps to keep scientific quantities interpretable.

```python
import numpy as np
import glplot.pyplot as plt

x = np.linspace(0, 10, 1000)
plt.figure("Signal")
plt.plot_style("dark")
plt.plot(x, np.sin(x), label="sin(x)")
plt.xlabel("x")
plt.ylabel("Signal")
plt.legend()
plt.savefig("signal.png", dpi=180)
```

![A gallery of GLPlot plotting styles.](../assets/media/styles.webp)

List the available presets with `plt.plot_styles()`. Headless output uses Matplotlib-based reconstruction when a native GL window has not been created.

[Styles gallery source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/31_borrowed_looks.py)

## Insets and composition

![Examples of inset axes.](../assets/media/insets.webp)

[Inset axes recipe ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/27_inset_axes_image.py) · [Figure and layout API →](../api/figures.md)
