"""Live tool-call harness: drives the vision MCP tools through the local Qwen model.

Run directly:  python tests/tool_call/test_tool_calls.py /path/to/image.png
"""
import json
import sys

from openai import OpenAI

from vision_mcp.config import load_config
from vision_mcp.schemas.tool_schemas import TOOL_SCHEMAS
from vision_mcp.tools import image_ops, ocr
from vision_mcp.tools.list_images import list_images
from vision_mcp.tools.health import health_check

CFG = load_config()

DISPATCH = {
    "ocr_from_path": lambda a: ocr.ocr_from_path(cfg=CFG, **a),
    "ocr_from_base64": lambda a: ocr.ocr_from_base64(cfg=CFG, **a),
    "ocr_from_url": lambda a: ocr.ocr_from_url(cfg=CFG, **a),
    "resize": lambda a: image_ops.resize_tool(cfg=CFG, **a),
    "grayscale": lambda a: image_ops.grayscale_tool(cfg=CFG, **a),
    "convert_format": lambda a: image_ops.convert_format_tool(cfg=CFG, **a),
    "encode_base64": lambda a: image_ops.encode_base64_tool(cfg=CFG, **a),
    "decode_base64": lambda a: image_ops.decode_base64_tool(cfg=CFG, **a),
    "list_directory_images": lambda a: list_images(**a),
    "health": lambda a: health_check(CFG),
}


def run(image_path: str) -> None:
    client = OpenAI(base_url=CFG.llama_cpp_url, api_key="not-needed-for-llama-cpp")
    messages = [
        {"role": "system", "content": "You are an assistant with vision tools. "
                                       "Use a tool when the user asks about an image."},
        {"role": "user", "content": f"Extract all text from the image at {image_path} "
                                     f"and return it as markdown."},
    ]
    resp = client.chat.completions.create(
        model=CFG.model_name, messages=messages, tools=TOOL_SCHEMAS,
        tool_choice="auto", temperature=0.1,
    )
    msg = resp.choices[0].message
    if not msg.tool_calls:
        print("No tool call. Model said:\n", msg.content)
        return
    messages.append(msg)
    for tc in msg.tool_calls:
        name = tc.function.name
        args = json.loads(tc.function.arguments)
        print(f"[TOOL] {name}({args})")
        result = DISPATCH[name](args)
        messages.append({"tool_call_id": tc.id, "role": "tool",
                         "name": name, "content": json.dumps(result)[:8000]})
    final = client.chat.completions.create(model=CFG.model_name, messages=messages)
    print("\n[FINAL]\n", final.choices[0].message.content)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "assets/sample.png"
    run(path)
