# Plotting and density

Add data layers to the current figure.

## `plot`

```python
plot(*args: Any, **kwargs: Any)
```

Plot one or more connected polylines with optional markers.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L5824)

## `scatter`

```python
scatter(*args: Any, **kwargs: Any)
```

Create a scatter plot; 2D by default, ``Axes3D.scatter`` on 3D axes.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L6983)

## `plot_lines`

```python
plot_lines(
    a: Sequence[float],
    b: Sequence[float],
    x_range: Tuple[float, float],
    colors: Optional[np.ndarray] = None,
    cmap: str = 'magma',
)
```

Backward-compatible alias for line family plotting.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L5708)

## `hist`

```python
hist(
    x: Sequence[float],
    bins: Union[int, Sequence[float], str] = 10,
    range: Optional[Tuple[float, float]] = None,
    density: bool = False,
    weights: Optional[ArrayLike] = None,
    cumulative: bool = False,
    bottom: Optional[Union[float, ArrayLike]] = None,
    histtype: str = 'bar',
    align: str = 'mid',
    orientation: str = 'vertical',
    rwidth: Optional[float] = None,
    log: bool = False,
    stacked: bool = False,
    *,
    color: Optional[ColorLike] = None,
    alpha: Optional[float] = None,
    label: Optional[str] = None,
    data: Optional[Any] = None,
    edgecolor: Optional[ColorLike] = None,
    linewidth: Optional[float] = None,
    ec: Optional[ColorLike] = None,
    lw: Optional[float] = None,
    facecolor: Optional[ColorLike] = None,
    fc: Optional[ColorLike] = None,
    hatch: Optional[str] = None,
)
```

Create a histogram from data values.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L8258)

## `hist2d`

```python
hist2d(
    x,
    y,
    bins = 100,
    range = None,
    density: bool = False,
    weights: Optional[ArrayLike] = None,
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
    *,
    cmap: Optional[str] = None,
    s: Optional[float] = None,
    label: Optional[str] = None,
    data: Optional[Any] = None,
)
```

Create a 2D histogram heatmap of bivariate data.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L8909)

## `bar`

```python
bar(
    x: Sequence[float],
    height: Sequence[float],
    width: float = 0.8,
    bottom: Union[float, Sequence[float]] = 0,
    *,
    align: str = 'center',
    color: Optional[ColorLike] = None,
    alpha: Optional[float] = None,
    label: Optional[str] = None,
    yerr: Optional[ArrayLike] = None,
    xerr: Optional[ArrayLike] = None,
    ecolor: Optional[ColorLike] = None,
    capsize: Optional[float] = None,
    error_kw: Optional[dict] = None,
    data: Optional[Any] = None,
    edgecolor: Optional[ColorLike] = None,
    linewidth: Optional[float] = None,
    ec: Optional[ColorLike] = None,
    lw: Optional[float] = None,
    hatch: Optional[str] = None,
    tick_label: Optional[Sequence[str]] = None,
    log: bool = False,
)
```

Create a bar chart.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L7983)

## `imshow`

```python
imshow(
    X: ArrayLike,
    cmap: Optional[str] = None,
    norm: Optional[Any] = None,
    aspect: Optional[str] = None,
    interpolation: Optional[str] = None,
    origin: str = 'upper',
    extent: Optional[Tuple[float, float, float, float]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: Optional[float] = None,
    label: Optional[str] = None,
    *,
    filternorm: Optional[bool] = None,
    filterrad: Optional[float] = None,
    resample: Optional[bool] = None,
    interpolation_stage: Optional[str] = None,
    url: Optional[str] = None,
    data: Optional[Any] = None,
    **kwargs: Any,
)
```

Display a 2D array as an image with colormap, or an RGB(A) array as a true-color image.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L9247)

## `contour`

```python
contour(
    X,
    Y = None,
    Z = None,
    levels = 10,
    *,
    colors: Optional[ColorLike] = None,
    cmap: str = 'viridis',
    norm: Optional[Any] = None,
    linewidths: float = 1.0,
    label: Optional[str] = None,
    zdir: str = 'z',
    offset: Optional[float] = None,
    **kwargs,
)
```

Draw contour lines for a 2D field.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L9467)

## `contourf`

```python
contourf(
    X,
    Y = None,
    Z = None,
    levels = 10,
    *,
    cmap: Optional[str] = None,
    norm: Optional[Any] = None,
    alpha: Optional[float] = None,
    label: Optional[str] = None,
    **kwargs,
)
```

Draw filled contours for a 2D field.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L9668)

## `quiver`

```python
quiver(
    x: ArrayLike,
    y: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    *,
    color: Optional[ColorLike] = None,
    scale: float = 1.0,
    width: float = 1.0,
    head_width: float = 0.08,
    head_length: float = 0.12,
    label: Optional[str] = None,
    **kwargs: Any,
)
```

Create a 2D vector field plot.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L12174)
