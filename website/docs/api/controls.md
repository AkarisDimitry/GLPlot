# Controls and output

Configure the interactive view, controls and saved output.

## `plot_style`

```python
plot_style(name: Optional[str]=None, *, layers: bool=True, colormap: bool=True)
```

Apply a global style preset, or return the current one's key when ``name`` is None.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L6512)

## `plot_styles`

```python
plot_styles()
```

The global style presets, as ``(key, name, description)`` triples.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L6496)

## `slider`

```python
slider(
    label: str,
    min: float = 0.0,
    max: float = 1.0,
    value: Optional[float] = None,
    step: Optional[float] = None,
    **kwargs: Any,
)
```

Add a slider to the current figure's Controls panel and return it.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4789)

## `range_slider`

```python
range_slider(
    label: str,
    min: float = 0.0,
    max: float = 1.0,
    value: Optional[Sequence[float]] = None,
    step: Optional[float] = None,
    **kwargs: Any,
)
```

Add a two-handled slider selecting an interval ``(low, high)``.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4823)

## `checkbox`

```python
checkbox(label: str, value: bool=False, **kwargs: Any)
```

Add an on/off checkbox.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4842)

## `dropdown`

```python
dropdown(label: str, options: Any, value: Any=None, **kwargs: Any)
```

Add a drop-down menu choosing one of ``options``.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4854)

## `show`

```python
show(density: Optional[bool]=None, block: Optional[bool]=None, *, test_mode: bool=False)
```

Display the current figure in an interactive window.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L15540)

## `savefig`

```python
savefig(
    filename: str,
    density: Optional[bool] = None,
    scale: float = 2.0,
    *,
    dpi: Optional[float] = None,
    bbox_inches: Optional[Any] = None,
    transparent: Optional[bool] = None,
    facecolor: Optional[ColorLike] = None,
    edgecolor: Optional[ColorLike] = None,
    pad_inches: Optional[float] = None,
    format: Optional[str] = None,
    **kwargs: Any,
)
```

Save the current figure to a PNG file.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L15428)

## `cla`

```python
cla()
```

Alias for clf() in this single-axes backend.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4570)

## `close`

```python
close(fig: Any=None)
```

Close a figure, as matplotlib's ``plt.close`` does.

[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L4498)

## Animation

See the [animation tutorial](../tutorials/animation.md) and [animation module ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/animation.py).
