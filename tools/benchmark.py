"""Time how long GLPlot takes to build and to export typical figures, and fingerprint the result.

    python tools/benchmark.py --save before.json          # on the code as it is
    python tools/benchmark.py --against before.json       # after a change

The comparison prints both times and says whether the exported pixels are still the same, so a
change is only an optimisation when every line reads ``same``. ``--only bar,errorbar`` runs a
few of them. Headless: the live window's frame time is what the HUD profiler (F3) shows.
"""

import argparse
import gc
import hashlib
import json
import time
import warnings

import numpy as np

import glplot.pyplot as gplt
from glplot.utils.preview import render_preview_array

REPEATS = 3

_rng = np.random.default_rng(0)
_X = np.linspace(0, 100, 1_000_000)
_NOISY = np.sin(_X) + _rng.normal(0, 0.1, _X.size)
_A, _B, _C = _rng.normal(size=_X.size), _rng.normal(size=_X.size), _rng.random(_X.size)
_AXIS = np.linspace(-3, 3, 300)
_GX, _GY = np.meshgrid(_AXIS, _AXIS)
_FIELD = np.sin(_GX**2 + _GY) * np.cos(_GY)


def many_lines():
    x = np.linspace(0, 10, 200)
    for i in range(500):
        gplt.plot(x, np.sin(x + i * 0.01))


def spans():
    for i in range(300):
        gplt.axvspan(i, i + 0.5, alpha=0.3)


def subplots():
    _, axes = gplt.subplots(4, 4)
    for i, ax in enumerate(np.ravel(axes)):
        ax.plot(_X[:2000], _NOISY[:2000] * i)
        ax.set_title(str(i))


def bar3d():
    x, y = (side.ravel() for side in np.meshgrid(np.arange(25), np.arange(25)))
    gplt.bar3d(x, y, np.zeros(x.size), 0.8, 0.8, np.abs(_A[: x.size]))


def streamplot():
    axis = _AXIS[::5]
    x, y = np.meshgrid(axis, axis)
    gplt.streamplot(axis, axis, -1 - x**2 + y, 1 + x - y**2)


CASES = {
    "plot 1M points": lambda: gplt.plot(_X, _NOISY),
    "scatter 100k coloured": lambda: gplt.scatter(_A[:100_000], _B[:100_000], c=_C[:100_000], s=3),
    "scatter 1M coloured": lambda: gplt.scatter(_A, _B, c=_C),
    "hist 1M samples": lambda: gplt.hist(_A, bins=500),
    "bar 3k": lambda: gplt.bar(np.arange(3000), np.abs(_A[:3000])),
    "errorbar 2k": lambda: gplt.errorbar(_X[:2000], _NOISY[:2000], yerr=0.1, capsize=2),
    "stem 2k": lambda: gplt.stem(np.arange(2000), _A[:2000]),
    "acorr 100k": lambda: gplt.acorr(_NOISY[:100_000], maxlags=100),
    "fill_between 100k": lambda: gplt.fill_between(
        _X[:100_000], _NOISY[:100_000], _NOISY[:100_000] + 1, alpha=0.4
    ),
    "specgram": lambda: gplt.specgram(_NOISY[:100_000], NFFT=512, Fs=100),
    "pcolormesh 300x300": lambda: gplt.pcolormesh(_GX, _GY, _FIELD),
    "surface 150x150": lambda: gplt.plot_surface(_GX[::2, ::2], _GY[::2, ::2], _FIELD[::2, ::2]),
    "bar3d 625": bar3d,
    "streamplot": streamplot,
    "500 lines": many_lines,
    "300 spans": spans,
    "subplots 4x4": subplots,
}


def measure(draw):
    build, export, pixels = [], [], None
    for _ in range(REPEATS):
        gplt._cleanup_pyplot_state()
        gc.collect()
        start = time.perf_counter()
        draw()
        built = time.perf_counter()
        gplt.title("Benchmark")  # placing a title is part of what an export costs
        ready = time.perf_counter()
        image = render_preview_array(gplt.gcf())
        export.append(time.perf_counter() - ready)
        build.append(built - start)
        pixels = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]
    return {"build_ms": min(build) * 1e3, "export_ms": min(export) * 1e3, "pixels": pixels}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--save", metavar="FILE", help="write the results as JSON")
    parser.add_argument("--against", metavar="FILE", help="compare with results saved earlier")
    parser.add_argument("--only", default="", help="comma-separated parts of case names")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    wanted = [part.strip() for part in args.only.split(",") if part.strip()]
    before = {}
    if args.against:
        with open(args.against) as handle:
            before = json.load(handle)

    results, changed = {}, []
    for name, draw in CASES.items():
        if wanted and not any(part in name for part in wanted):
            continue
        now = results[name] = measure(draw)
        line = f"{name:24s} build {now['build_ms']:8.1f} ms   export {now['export_ms']:8.1f} ms"
        old = before.get(name)
        if old:
            same = old["pixels"] == now["pixels"]
            if not same:
                changed.append(name)
            line += (
                f"   was {old['build_ms']:8.1f} / {old['export_ms']:8.1f}"
                f"   {'same' if same else 'PICTURE CHANGED'}"
            )
        print(line, flush=True)
    if args.save:
        with open(args.save, "w") as handle:
            json.dump(results, handle, indent=1)
    if changed:
        raise SystemExit("The picture changed: " + ", ".join(changed))


if __name__ == "__main__":
    main()
