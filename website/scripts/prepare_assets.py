"""Prepare compact, reproducible web assets from the GLPlot gallery."""
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "website/docs/assets/media"
GALLERY = ROOT / "examples/gallery/results"
MEDIA.mkdir(parents=True, exist_ok=True)

images = {
    "signals": "01_line_plot.png",
    "density": "04_line_family_density.png",
    "detector": "10_massive_hist2d_density.png",
    "surface": "12_surface_wireframe_bar3d.png",
    "nebula": "13_volumetric_nebula.png",
    "vectors": "19_turbulent_vector_field_3d.png",
    "energy": "30_low_poly_potential_energy_surface.png",
    "styles": "31_borrowed_looks.png",
    "insets": "27_inset_axes_image.png",
}
for name, source in images.items():
    with Image.open(GALLERY / source) as image:
        image.thumbnail((1100, 800))
        image.convert("RGB").save(MEDIA / f"{name}.webp", quality=86)

# The paper's public manuscript is tracked in the repository. Its figure sources
# can also be supplied from the local manuscript directory when available.
figures = ROOT / "paper/tvcg/56-submission/final/figures"
for name in ("counterexample", "nyc-taxi-query", "cu111-persistence", "visibility-comparison"):
    source = figures / f"{name}.pdf"
    if source.exists():
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "figure"
            subprocess.run(
                ["pdftoppm", "-scale-to", "1150", "-singlefile", "-png", str(source), str(output)],
                check=True,
            )
            with Image.open(output.with_suffix(".png")) as image:
                image.convert("RGB").save(MEDIA / f"{name}.webp", quality=90)

galaxy = ROOT / "examples/gallery/animations/results/09_rotating_3d_starfield.gif"
with Image.open(galaxy) as image:
    image.seek(12)
    image.thumbnail((900, 800))
    image.convert("RGB").save(MEDIA / "galaxy.webp", quality=88)
# The exact seeded coordinates from the galaxy example, for the web explorer.
# Execute only the data-generation portion of the source, before figure setup.
source = (ROOT / "examples/gallery/animations/09_rotating_3d_starfield.py").read_text()
namespace = {"np": np}
exec(source[source.index("rng = np.random"):source.index("FRAMES =")], namespace)
points = np.column_stack([namespace[axis] for axis in ("x", "y", "z")])
(MEDIA / "galaxy.json").write_text(json.dumps(points.astype(float).round(4).tolist(), separators=(",", ":")))
