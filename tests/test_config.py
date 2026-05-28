import importlib
from vision_mcp import config as cfgmod


def test_defaults(monkeypatch):
    for var in ["LLAMA_CPP_URL", "MODEL_NAME", "MAX_IMAGE_SIZE_MB",
                "MAX_DIMENSION", "REQUEST_TIMEOUT", "DEFAULT_MAX_TOKENS"]:
        monkeypatch.delenv(var, raising=False)
    c = cfgmod.load_config()
    assert c.llama_cpp_url == "http://192.168.1.81:7000"
    assert c.model_name == "unsloth/Qwen3.5-9B-MTP-GGUF:Q8_0"
    assert c.max_image_size_mb == 20.0
    assert c.max_dimension == 4096
    assert c.request_timeout == 120.0
    assert c.default_max_tokens == 4096


def test_env_override(monkeypatch):
    monkeypatch.setenv("LLAMA_CPP_URL", "http://localhost:9000")
    monkeypatch.setenv("MAX_DIMENSION", "2048")
    c = cfgmod.load_config()
    assert c.llama_cpp_url == "http://localhost:9000"
    assert c.max_dimension == 2048
