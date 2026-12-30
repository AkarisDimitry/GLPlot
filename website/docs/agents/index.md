# AI & agents

GLPlot provides a native Model Context Protocol (MCP) server. A compatible client can construct figures, inspect data, build animations, and export reusable Python scripts using structured tools.

<div class="gp-map" markdown="1">

[**Configure MCP**<span>Connect your client and select permitted data directories.</span>](mcp.md)

[**Plot playground**<span>Explore data representations before generating a Python figure.</span>](../tools/playground.md)

</div>

## What the server can do

| Task | Tool examples |
| --- | --- |
| Create figures and data | `create_figure`, `create_dataset`, `load_dataset` |
| Analyze data | `analyze_dataset`, `simulate` |
| Add layers and fields | `add_plot`, `add_function`, `add_field` |
| Review and export | `render_figure`, `save_figure`, `export_script` |
| Animate | `animate`, `compose_video` |

[Server documentation ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/docs/source/guide/mcp-server.rst)
