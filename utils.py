import os
import re
import html
import base64
import mimetypes
import traceback
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
load_dotenv()

client = genai.Client(api_key = os.getenv('GOOGLE_API_KEY'))


def load_and_prepare_data(filepath:str)->pd.DataFrame:
    df = pd.read_csv(filepath)
    return df

def get_response(model: str, prompt: str) -> str:
    """Send prompt to the specified model and return raw text output."""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text or ""


def image_gemini_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """Send a prompt and base64-encoded image to a Gemini model and return raw text."""
    image_part = types.Part.from_bytes(
        data=base64.b64decode(b64),
        mime_type=media_type,
    )
    response = client.models.generate_content(
        model=model_name,
        contents=[prompt, image_part],
    )
    return response.text or ""


def ensure_execute_python_tags(code: str) -> str:
    """Wrap code in <execute_python> tags if not already wrapped."""
    stripped = code.strip()
    if not stripped:
        return ""
    if "<execute_python>" in stripped and "</execute_python>" in stripped:
        return stripped
    return f"<execute_python>\n{stripped}\n</execute_python>"


def encode_image_b64(path: str) -> tuple[str, str]:
    """Return (media_type, base64_string) for the given image file path."""
    mime_type, _ = mimetypes.guess_type(path)
    media_type = mime_type or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return media_type, b64


def print_html(content, title: str = "", is_image: bool = False) -> None:
    """Display text, a DataFrame, or an image as styled HTML in Jupyter."""
    from IPython.display import HTML, display

    header = f"<h3>{html.escape(title)}</h3>" if title else ""
    is_img_path = is_image or (
        isinstance(content, str)
        and "\n" not in content
        and content.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".svg"))
        and os.path.isfile(content)
    )
    if is_img_path:
        path = str(content)
        if os.path.isfile(path):
            media_type, b64 = encode_image_b64(path)
            src = f"data:{media_type};base64,{b64}"
        else:
            src = html.escape(path)
        body = f'<img src="{src}" style="max-width:100%; border:1px solid #d0d7de;"/>'
    elif isinstance(content, pd.DataFrame):
        body = content.to_html()
    else:
        escaped = html.escape(str(content))
        body = (
            '<pre style="white-space:pre-wrap; background:#f6f8fa; '
            'color:#1f2328; padding:12px; border-radius:6px; '
            f'border:1px solid #d0d7de;">{escaped}</pre>'
        )
    display(HTML(f"<div>{header}{body}</div>"))


def _extract_code(text: str) -> str:
    match = re.search(r"<execute_python>(.*?)</execute_python>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return re.sub(r"^```(?:python)?\s*|\s*```$", "", text.strip()).strip()


def run_generated_code(
    code: str,
    df: pd.DataFrame,
    model: str = "gemini-2.5-flash",
) -> str:
    """Execute generated code against df; if it fails, ask the model to fix it and retry once."""
    exec_env = {"df": df, "pd": pd, "np": np}
    try:
        exec(code, exec_env)
        return code
    except Exception:
        err_trace = traceback.format_exc()
        print(f"Execution failed:\n{err_trace}\nAsking {model} to fix the code...")

        fix_prompt = f"""The following Python matplotlib code failed when executed on DataFrame `df`.

Actual `df` columns: {df.columns.tolist()}
Sample rows:
{df.head(3).to_string()}

Failing code:
<execute_python>
{code}
</execute_python>

Error traceback:
{err_trace}

Fix the code so it runs cleanly on the actual DataFrame `df`.
Return ONLY the corrected code wrapped in <execute_python>...</execute_python> tags.
"""
        fixed_response = get_response(model, fix_prompt)
        fixed_code = _extract_code(fixed_response)
        exec(fixed_code, {"df": df, "pd": pd, "np": np})
        return fixed_code


