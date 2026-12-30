# Connect GLPlot to an MCP client

```bash
pip install glplot
glplot-mcp doctor
glplot-mcp config --root ~/data
```

The configuration command prints client-specific settings. Choose the relevant configuration for your MCP client. The directory passed to `--root` restricts the data and output paths exposed to the server.

## Claude Desktop example

```bash
glplot-mcp config --client claude-desktop --root ~/data
```

For other compatible clients use their configuration interface with the command shown by `glplot-mcp config`.

## Optional transport

```bash
pip install "glplot[mcp]"
```

The optional MCP SDK supports the HTTP transport alongside stdio.

[Full MCP documentation ↗](https://github.com/AkarisDimitry/GLPlot/blob/main/docs/source/guide/mcp-server.rst)
