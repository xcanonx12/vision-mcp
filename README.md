# Vision MCP Server

A computer-vision [MCP](https://modelcontextprotocol.io) server: 10 image tools
(manipulation + VLM OCR) exposed over stdio or streamable HTTP, ready to drop
into any MCP-compatible client (Claude Desktop, Claude Code, Continue, etc.).

> This is a personal project. I built it to explore the
> Model Context Protocol and what agentic workflows look like when the model,
> the tools, and the host all run on a local network. Code is reasonably
> hardened (SSRF guard, MIME/size/dimension validation, deterministic OCR) but
> it is not a polished product. If it is useful to you, great.

## What it does

- **Image manipulation** — resize, grayscale, format conversion, base64
  encode/decode, directory listing — backed by OpenCV + Pillow.
- **OCR → markdown** — sends the image to an OpenAI-compatible vision endpoint
  (designed for `llama.cpp` serving a Qwen-VL-class model) and returns
  Markdown.
- **One transport, two modes** — stdio for desktop clients, streamable HTTP
  (default port `5005`) for containerised deployments and remote hosts.

## Quick install (Linux, only Python pre-installed)

These steps assume a fresh Linux box with `python3` installed and `sudo`
available. Tested on Ubuntu 24.04.

### 1. Install Docker

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
# log out + log back in so the group change takes effect
```

### 2. Install `uv` (Python project manager)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL          # reload shell so 'uv' is on PATH
```

### 3. Clone and configure

```bash
git clone https://github.com/<your-fork>/vision-mcp.git
cd vision-mcp
cp .env.example .env
```

Open `.env` and set the OCR provider. The server talks to an
**OpenAI-compatible chat completions endpoint** — anything that exposes
`/v1/chat/completions` in the OpenAI shape will work (llama.cpp, vLLM,
LM Studio, OpenAI, Together, Groq, etc.):

```env
LLAMA_CPP_URL=http://<your-provider-host>:<port>
MODEL_NAME=<your-vision-capable-model-id>
```

> ⚠ **The provider URL must serve the OpenAI Chat Completions API.**
> Endpoints that only expose the legacy `/completions` route or a proprietary
> JSON shape will not work.
> ⚠ **OCR needs a vision-capable model.** Image manipulation tools work with
> no provider configured; only the `ocr_*` tools need a model that accepts
> images (e.g. Qwen2.5-VL, MiniCPM-V, LLaVA, etc.).

If your provider needs an API key, export it before launching the container:

```bash
echo "OPENAI_API_KEY=sk-..." >> .env
```
(Add the variable to `core/inference.py` only if your provider rejects empty
credentials; `llama.cpp` ignores it.)

### 4. Build and run

```bash
docker compose up -d --build
docker ps --filter name=vision-mcp
# Status should be "(healthy)" on port 5005.
```

Sanity check the transport:

```bash
curl -X POST http://localhost:5005/mcp
# HTTP 406 — correct. The MCP transport is alive and is rejecting a bare POST.
```

Tail logs while you exercise the server:

```bash
docker compose logs -f
```

Stop with `docker compose down`.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_CPP_URL` | `http://localhost:8080` | OpenAI-compatible chat endpoint base URL |
| `MODEL_NAME` | `your-vision-model` | Model id sent in chat requests |
| `MAX_IMAGE_SIZE_MB` | `20` | Reject decoded images larger than this |
| `MAX_DIMENSION` | `4096` | Downscale before sending to the model |
| `REQUEST_TIMEOUT` | `120` | Seconds before bailing on the model |
| `DEFAULT_MAX_TOKENS` | `4096` | Cap on model output |
| `MCP_TRANSPORT` | `http` (in container) | `stdio` or `http` |
| `MCP_HOST` / `MCP_PORT` | `0.0.0.0` / `5005` | Bind for streamable HTTP |

## Tools

| Tool | Returns | Needs model? |
|---|---|---|
| `health` | model + endpoint status | yes |
| `ocr_from_path` | markdown of a local image | yes (vision model) |
| `ocr_from_base64` | markdown of a base64 image | yes (vision model) |
| `ocr_from_url` | markdown of a public image (SSRF-guarded) | yes (vision model) |
| `resize` | base64 of the resized image | no |
| `grayscale` | base64 of the grayscale image | no |
| `convert_format` | base64 in target format (png/jpeg/webp/bmp/tiff) | no |
| `encode_base64` | base64 from a file path | no |
| `decode_base64` | writes a base64 blob to a file path | no |
| `list_directory_images` | image files in a directory | no |

OCR is deterministic (`temperature=0.0`, `top_p=0.1`).
Security: SSRF blocking on `ocr_from_url`, MIME sniffing via `libmagic`, size
+ dimension limits enforced before decode, strict base64 validation.

## Adding the server to your MCP client

### Streamable HTTP (Claude Code / Continue / generic)

Most modern clients accept a remote MCP server by URL. After `docker compose
up -d`, point the client at:

```
http://<host-running-docker>:5005/mcp
```

In Claude Code, register it with:

```bash
claude mcp add --transport http vision http://localhost:5005/mcp
```

(Substitute the host's IP if the server is on a different machine on your
LAN.)

### stdio (Claude Desktop or any stdio-only client)

Run the server without Docker, in stdio mode, and let the client spawn it:

```jsonc
// ~/.config/Claude/claude_desktop_config.json (or platform equivalent)
{
  "mcpServers": {
    "vision": {
      "command": "uv",
      "args": ["run", "python", "-m", "vision_mcp.server"],
      "cwd": "/absolute/path/to/vision-mcp",
      "env": {
        "MCP_TRANSPORT": "stdio",
        "LLAMA_CPP_URL": "http://<host>:<port>",
        "MODEL_NAME": "<your-model>"
      }
    }
  }
}
```

Restart the client. The 10 tools should appear in its tool list.

## Tests

```bash
uv sync                                # install runtime deps
uv pip install pytest                  # if not already on PATH
pytest -m "not integration"            # 73 unit tests, no network
pytest -m integration                  # requires a reachable model
```

## TODO

- [ ] **MCP client (Gradio + LangGraph)** — _in progress-.
- [ ] PDF OCR (multi-page).
- [ ] Batched OCR over a directory.
- [ ] Optional streaming for OCR responses.
- [ ] Better table reconstruction in OCR markdown.

## Layout

```text
src/vision_mcp/
├── core/        # validation, image_io, preprocessing, encoding, inference, ssrf
├── tools/       # thin MCP wrappers (image_ops, ocr, list_images, health)
├── schemas/     # response models + OpenAI tool schemas
├── runtime.py   # transport + bind resolution
└── server.py    # FastMCP entrypoint
```

## License

MIT-ish — see `LICENSE` if present, otherwise treat as "do what you want, no
warranty".
