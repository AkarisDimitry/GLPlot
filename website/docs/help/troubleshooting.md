# Troubleshooting

## Native window does not open

Check that your Python environment can import GLPlot and your graphics drivers support OpenGL. On a remote/headless environment, choose file export or a supported graphical context.

```python
import glplot.pyplot as plt

plt.plot([0, 1, 2], [0, 1, 4])
plt.savefig("test.png")
```

## Dependency conflicts

Create a fresh virtual environment if another package requires a newer Matplotlib version. GLPlot's package metadata declares the compatible range.

## MCP connection

Run `glplot-mcp doctor`, then check the client's command path and the allowed data root.

## Report a reproducible problem

Include a small Python example, Python and GLPlot versions, operating system, GPU, and the full error.

[Open an issue ↗](https://github.com/AkarisDimitry/GLPlot/issues)
