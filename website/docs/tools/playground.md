# Plot playground

Change the representation and sample size. The browser preview is implemented in JavaScript. The Python code creates an equivalent synthetic scenario with NumPy and GLPlot.

## Interactive preview

<div class="gp-tool" data-playground>
  <div class="gp-tool-controls">
    <label>Plot <select data-kind><option value="scatter">Scatter</option><option value="lines">Affine lines</option><option value="density">Density</option></select></label>
    <label>Samples <input type="range" data-samples min="100" max="10000" value="2000" step="100"><output data-number>2,000</output></label>
    <label>Seed <input data-seed type="number" min="1" max="9999" value="42" style="width:76px"></label>
  </div>
  <canvas aria-label="Preview of synthetic data in the selected representation"></canvas>
  <div class="gp-tool-info"><span>Python · GLPlot</span><button type="button" data-copy-code>Copy Python</button></div>
  <pre data-code></pre>
</div>

[Install GLPlot →](../tutorials/quickstart.md)
