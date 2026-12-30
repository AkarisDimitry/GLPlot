# Animation

GLPlot's animation interface supports evolving data and camera motion. Use a frame callback to update the figure, then save the result.

```python
import numpy as np
import glplot.pyplot as plt
from glplot.animation import FuncAnimation

x = np.linspace(0, 2*np.pi, 300)
fig = plt.figure("Traveling wave")

def update(frame):
    plt.cla()
    plt.plot(x, np.sin(x - frame*.15), color="purple")
    plt.ylim(-1.2, 1.2)
    plt.xlabel("x")
    plt.ylabel("Amplitude")
    return []

animation = FuncAnimation(fig, update, frames=40, interval=50)
animation.save("wave.gif", fps=20)
```

## Camera motion

![A synthetic spiral galaxy rendered by GLPlot.](../assets/media/galaxy.webp)

The galaxy example keeps the positions fixed and updates elevation and azimuth with every frame.

[Rotating spiral galaxy ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/examples/gallery/animations/09_rotating_3d_starfield.py) · [Animation gallery ↗](https://github.com/AkarisDimitry/GLPlot/tree/main/examples/gallery/animations)
