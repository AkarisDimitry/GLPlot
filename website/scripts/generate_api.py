"""Generate a compact API reference directly from pyplot's source."""
from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "glplot/pyplot.py"
DOCS = ROOT / "website/docs/api"
functions = {
    node.name: node
    for node in ast.parse(SOURCE.read_text()).body
    if isinstance(node, ast.FunctionDef)
}
pages = {
    "figures": ("Figures and layout", "Create figures and arrange axes, labels and scales.",
                "figure subplots subplot title xlabel ylabel zlabel xlim ylim grid legend colorbar"),
    "plotting": ("Plotting and density", "Add data layers to the current figure.",
                 "plot scatter plot_lines hist hist2d bar imshow contour contourf quiver"),
    "3d": ("Three-dimensional plots", "Render spatial data with camera and per-layer controls.",
           "scatter3d plot3d plot_surface plot_wireframe bar3d quiver3d grid3d"),
    "controls": ("Controls and output", "Configure the interactive view, controls and saved output.",
                 "plot_style plot_styles slider range_slider checkbox dropdown show savefig cla close"),
}
def format_signature(name, args):
    inline = f"{name}({ast.unparse(args)})"
    if len(inline) <= 94:
        return inline

    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    parameters = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        parameter = ast.unparse(arg)
        if default is not None:
            parameter += " = " + ast.unparse(default)
        parameters.append(parameter)
        if args.posonlyargs and index + 1 == len(args.posonlyargs):
            parameters.append("/")
    if args.vararg is not None:
        parameters.append("*" + ast.unparse(args.vararg))
    elif args.kwonlyargs:
        parameters.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        parameter = ast.unparse(arg)
        if default is not None:
            parameter += " = " + ast.unparse(default)
        parameters.append(parameter)
    if args.kwarg is not None:
        parameters.append("**" + ast.unparse(args.kwarg))
    return name + "(\n" + "".join(f"    {item},\n" for item in parameters) + ")"


for page, (title, introduction, names) in pages.items():
    result = [f"# {title}", "", introduction, ""]
    for name in names.split():
        node = functions[name]
        signature = format_signature(name, node.args)
        doc = ast.get_docstring(node) or ""
        description = doc.split("\n\n", 1)[0].replace("\n", " ")
        result += [
            f"## `{name}`", "", "```python", signature, "```", "",
            description, "",
            f"[Source ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/pyplot.py#L{node.lineno})", "",
        ]
    if page == "controls":
        result += ["## Animation", "", "See the [animation tutorial](../tutorials/animation.md) and [animation module ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/glplot/animation.py).", ""]
    (DOCS / f"{page}.md").write_text("\n".join(result))
