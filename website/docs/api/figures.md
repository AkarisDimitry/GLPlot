# Figures and layout

Create figures and arrange axes, labels and scales.

## `figure`

```python
figure(
    num: Optional[Union[int, str]] = None,
    title: str = 'GLPlot',
    width: int = 1280,
    height: int = 800,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[float] = None,
    *,
    facecolor: Optional[ColorLike] = None,
    edgecolor: Optional[ColorLike] = None,
    frameon: Optional[bool] = None,
    clear: bool = False,
    FigureClass: Optional[type] = None,
    hud: bool = False,
    density: bool = False,
    blending: BlendMode = 'auto',
    lod: bool = True,
    budget: int = 8,
    multisample: bool = False,
    cache: bool = True,
    clipping: bool = True,
    ssao: bool = False,
    projection: Optional[str] = None,
    **kwargs: Any,
)
```

Create a new figure and set it as current.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L1536)

## `subplots`

```python
subplots(
    nrows: int = 1,
    ncols: int = 1,
    *,
    sharex: bool = False,
    sharey: bool = False,
    squeeze: bool = True,
    title: str = 'GLPlot',
    width: int = 1280,
    height: int = 800,
    wspace: Optional[float] = None,
    hspace: Optional[float] = None,
    **kwargs: Any,
)
```

Create a figure and a grid of ``nrows`` x ``ncols`` panels (matplotlib-style).

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L2595)

## `subplot`

```python
subplot(*args: Any, **kwargs: Any)
```

Add (or select) a panel in an ``nrows`` x ``ncols`` grid and return it.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L3724)

## `title`

```python
title(
    label: Optional[str] = None,
    fontdict: Optional[dict] = None,
    loc: Optional[str] = None,
    pad: Optional[float] = None,
    *,
    y: Optional[float] = None,
    fontsize: Optional[float] = None,
    color: Optional[ColorLike] = None,
    s: Optional[str] = None,
)
```

Set the figure title.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L13819)

## `xlabel`

```python
xlabel(
    xlabel: Optional[str] = None,
    fontdict: Optional[dict] = None,
    labelpad: Optional[float] = None,
    *,
    loc: Optional[str] = None,
    fontsize: Optional[float] = None,
    color: Optional[ColorLike] = None,
    s: Optional[str] = None,
)
```

Set the x-axis label.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L13937)

## `ylabel`

```python
ylabel(
    ylabel: Optional[str] = None,
    fontdict: Optional[dict] = None,
    labelpad: Optional[float] = None,
    *,
    loc: Optional[str] = None,
    fontsize: Optional[float] = None,
    color: Optional[ColorLike] = None,
    s: Optional[str] = None,
)
```

Set the y-axis label.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14000)

## `zlabel`

```python
zlabel(s: Optional[str]=None, **kwargs: Any)
```

Set the z-axis label for 3D plots.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14359)

## `xlim`

```python
xlim(left: Optional[float]=None, right: Optional[float]=None)
```

Get or set the x-axis limits.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14841)

## `ylim`

```python
ylim(bottom: Optional[float]=None, top: Optional[float]=None)
```

Get or set the y-axis limits.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14893)

## `grid`

```python
grid(visible: bool=True, which: str='major', axis: str='both', **kwargs)
```

Show or hide the background grid.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14401)

## `legend`

```python
legend(*args, max_items: Optional[int]=None, **kwargs)
```

Display a legend showing labeled layers.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L14763)

## `colorbar`

```python
colorbar(
    mappable: Optional[Any] = None,
    *,
    cax: Optional[Any] = None,
    ax: Optional['AxesProxy'] = None,
    location: Optional[str] = None,
    orientation: Optional[str] = None,
    fraction: float = 0.15,
    pad: float = 0.05,
    shrink: float = 1.0,
    aspect: float = 20.0,
    ticks: Optional[Sequence[float]] = None,
    format: Optional[Any] = None,
    label: Optional[str] = None,
    inset: bool = False,
    **kwargs: Any,
)
```

Add a colorbar for ``mappable`` beside an axes (matplotlib's ``pyplot.colorbar``).

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4112)
