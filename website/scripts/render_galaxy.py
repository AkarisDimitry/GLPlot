"""Render the gallery galaxy with a clean camera-only presentation for the site."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

import glplot.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "website/docs/assets/media"
source = (ROOT / "examples/gallery/animations/09_rotating_3d_starfield.py").read_text()
data = {"np": np}
exec(source[source.index("rng = np.random"):source.index("FRAMES =")], data)
x, y, z = (data[key] for key in ("x", "y", "z"))
radius, brightness = (data[key] for key in ("radius", "brightness"))

cmap = LinearSegmentedColormap.from_list(
    "website_galaxy", ["#fff5d9", "#ffbd9e", "#eb99c5", "#b9a5ff", "#777bd6"]
)
plt.register_cmap(cmap=cmap)
plt.figure("", figsize=(8, 5.5))
plt.plot_style("dark")

with tempfile.TemporaryDirectory() as directory:
    frames = Path(directory)
    for frame in range(60):
        t = frame / 60
        plt.cla()
        plt.scatter3d(
            x, y, z, c=radius, cmap="website_galaxy", vmin=0, vmax=8,
            s=1.1 + 3.4 * brightness, alpha=.83,
            elev=34 + 17 * np.sin(2 * np.pi * t + .35), azim=-60 + 360 * t,
        )
        plt.set_axis_off()
        plt.title("")
        plt.set_box_aspect((1, 1, .36))
        target = frames / f"frame-{frame:03d}.png"
        plt.savefig(str(target), scale=1)
        with Image.open(target) as image:
            w, h = image.size
            # A constant crop leaves the rotating model centered at every camera angle.
            crop = image.crop((w//2-300, h//2-205, w//2+300, h//2+205)).convert("RGB")
        crop.save(target)
        if frame == 0:
            crop.save(MEDIA / "galaxy-clean.webp", quality=92)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", "15",
        "-i", str(frames / "frame-%03d.png"), "-c:v", "libx264", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(MEDIA / "galaxy-clean.mp4"),
    ], check=True)
