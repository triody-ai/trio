"""The qwen-vl pipeline on a small hybrid decoder and a real vision tower."""

import base64
import io
import json

from PIL import Image
from starlette.testclient import TestClient

from support.qwen35 import vision
from support.serving import make_tokenizer
from trio_engine.api import create_app
from trio_engine.server import Server


def test_image_url_thinking_and_refusals(tmp_path):
    vision(tmp_path)
    make_tokenizer(tmp_path)
    template = """
        {% for part in messages[0].content %}
        {% if part.type == 'image' %} t125 t124 t126 {% else %} {{part.text}} {% endif %}
        {% endfor %}
        {% if enable_thinking is not false %} t55 {% endif %}
    """
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    png = io.BytesIO()
    Image.new("RGB", (24, 16), "red").save(png, "PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "t15 t41"}]
    body = {"messages": [{"role": "user", "content": parts}], "max_tokens": 3, "temperature": 0}
    route = "/v1/chat/completions"
    server = Server(str(tmp_path), device="cpu", memory=32 << 20, pipeline="qwen-vl")
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            assert client.get("/v1/models").json()["data"][0]["inputs"] == ["text", "image"]
            for options, tokens in (({}, 11), ({"enable_thinking": False}, 10)):
                response = client.post(route, json={**body, "chat_template_kwargs": options})
                assert response.status_code == 200, response.text
                # Six image positions, two markers, two text tokens and the optional thinking prompt.
                assert response.json()["usage"]["prompt_tokens"] == tokens
            assert (
                client.post(route, json={**body, "chat_template_kwargs": {"enable_thinking": "false"}}).status_code
                == 400
            )
            parts[0] = {"type": "input_audio"}
            denied = client.post(route, json=body)
            assert denied.status_code == 400 and "takes no audio" in denied.text
    finally:
        server.close()


def test_generation_spans_in_chat_history(tmp_path):
    """Qwen3.8 marks previous answers, including their whitespace, with a training-only Jinja tag."""
    from trio_engine.tokenizer import Tokenizer

    make_tokenizer(tmp_path)
    template = """
        {%- for m in messages %}
        {%- if m.role == "assistant" %}
        {%- generation %}{{ m.content }}!{% endgeneration %}
        {%- else %}{{ m.content }}:{% endif %}
        {%- endfor %}
    """
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    assert (
        Tokenizer(tmp_path)
        .chat(
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
        )
        .strip()
        == "a:b!c:"
    )
