# Installation

GLPlot requires Python 3.11 or newer. The interactive native window requires a working OpenGL environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install glplot
```

On Windows activate the environment with `.venv\Scripts\activate`.

## Install from source

```bash
git clone https://github.com/AkarisDimitry/GLPlot.git
cd GLPlot
python -m pip install -e .
```

Core dependencies include NumPy, SciPy, Matplotlib, GLFW, PyOpenGL and imgui-bundle. The package currently pins Matplotlib to versions from 3.6 through 3.9 for compatibility.

[PyPI ↗](https://pypi.org/project/glplot/) · [First plot →](../tutorials/quickstart.md)
