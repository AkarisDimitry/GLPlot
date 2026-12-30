# GLPlot website

The static documentation site uses MkDocs Material and self-hosted Geist and Doto fonts. It is independent of the existing Sphinx documentation.

From the repository root:

```bash
python -m pip install -r website/requirements.txt
python -m mkdocs build --strict --config-file website/mkdocs.yml
python -m mkdocs serve --config-file website/mkdocs.yml
```

The static output is in `website/site/`. To publish, configure a static host to serve that directory after the build.

The gallery media is derived from GLPlot's existing examples. Regenerate assets with NumPy, Pillow, ffmpeg, and optionally Poppler installed:

```bash
python website/scripts/prepare_assets.py
python -m website.scripts.render_galaxy
python website/scripts/generate_api.py
```

Paper illustration assets are generated from the corresponding local manuscript figure sources when available. The checked-in WebP copies allow the site to build without them. See the font licenses under `docs/assets/fonts/`.
