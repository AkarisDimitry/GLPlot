# Your first GLPlot figure

Install GLPlot in a Python 3.11+ environment.

```bash
pip install glplot
```

## Draw a curve

```python
import numpy as np
import glplot.pyplot as plt

x = np.linspace(0, 10, 1000)
plt.figure("My first figure", figsize=(8, 5))
plt.plot(x, np.sin(x), label="sin(x)", lw=2)
plt.scatter(x[::40], np.sin(x[::40]), s=25)
plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.legend()
plt.show()
```

The native window supports interactive inspection. Close it to continue executing your script.

## Save an image

Use the same figure-building commands, then call `plt.savefig("signal.png")` in place of `plt.show()` for an image file. This supports headless output through GLPlot's export path.

[Next: curves and scatter →](2d.md)
