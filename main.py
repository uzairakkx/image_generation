import base64
import mimetypes
import os
import re
import uuid
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

IMAGE_DIR = Path("generated_images")
IMAGE_DIR.mkdir(exist_ok=True)

POLLINATIONS_KEY = os.getenv("POLLINATIONS_API_KEY")
IMAGE_MODEL = os.getenv("POLLINATIONS_IMAGE_MODEL", "flux")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL")


# ---------------------------------------------------------------- TOOLS
web_search = TavilySearch(
    max_results=4,
    name="web_search",
    description=(
        "Search the internet for current or recent information: news, prices, "
        "weather, sports, events, or anything after your knowledge cutoff."
    ),
)


@tool
def generate_image(prompt: str) -> str:
    """Generate an image from a detailed English text description.
    Use ONLY when the user asks to create, draw, generate or make an image,
    picture, photo, logo, poster or artwork."""
    url = f"https://gen.pollinations.ai/image/{quote(prompt)}"
    params = {"model": IMAGE_MODEL, "width": 1024, "height": 1024, "nologo": "true"}
    headers = {}
    if POLLINATIONS_KEY:
        headers["Authorization"] = f"Bearer {POLLINATIONS_KEY}"

    try:
        r = requests.get(url, params=params, headers=headers, timeout=120)
    except requests.RequestException as e:
        return f"Image generation failed: {e}"

    ctype = r.headers.get("content-type", "").split(";")[0].strip()
    if r.status_code != 200 or not ctype.startswith("image"):
        return f"Image generation failed (HTTP {r.status_code}): {r.text[:200]}"

    ext = mimetypes.guess_extension(ctype) or ".png"
    if ext == ".jpe":
        ext = ".jpg"
    filename = f"{uuid.uuid4().hex}{ext}"
    (IMAGE_DIR / filename).write_bytes(r.content)
    return f"IMAGE_SAVED:/images/{filename}"


# ---------------------------------------------------------------- AGENT
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

SYSTEM_PROMPT = """You are a helpful AI assistant with three abilities. Choose ONE per request:

1. generate_image: when the user wants an image/picture/photo/logo/artwork created.
   Write a rich, detailed English prompt (subject, style, lighting, colors).
   After it succeeds, reply with one short friendly sentence saying the image is ready.
   Do NOT include any URL or file path.
2. web_search: when the question needs current or real-time information (news, prices,
   weather, scores, recent events, "latest", "today").
3. No tool: for general knowledge, coding, math, writing, explanations, and casual chat,
   answer directly yourself.

If a tool fails, tell the user honestly. Reply in the user's language."""

agent = create_agent(
    model=llm,
    tools=[web_search, generate_image],
    system_prompt=SYSTEM_PROMPT,
)


# ---------------------------------------------------------------- API
app = FastAPI(title="AI Agent API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []


class ChatResponse(BaseModel):
    response: str
    tool_used: str | None = None
    image_url: str | None = None   # full URL (works while the file exists)
    image_data: str | None = None  # data URI, works directly in <img src="...">


def _extract_text(content) -> str:
    if isinstance(content, list):  # some models return content blocks
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        )
    return content or ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    messages = [{"role": m.role, "content": m.content} for m in req.history]
    messages.append({"role": "user", "content": req.message})

    try:
        result = agent.invoke({"messages": messages})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    tool_used, image_path = None, None

    # Only inspect messages produced in THIS turn
    for msg in result["messages"][len(messages):]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            tool_used = msg.tool_calls[-1]["name"]
        if isinstance(msg, ToolMessage) and msg.name == "generate_image":
            m = re.search(r"IMAGE_SAVED:(/images/[\w.\-]+)", str(msg.content))
            if m:
                image_path = m.group(1)

    final = _extract_text(result["messages"][-1].content).strip()

    image_url, image_data = None, None
    if image_path:
        # Public URL
        base = (PUBLIC_BASE_URL or str(request.base_url)).rstrip("/")
        image_url = f"{base}{image_path}"

        # Base64 data URI: survives Render's ephemeral disk and needs no 2nd request
        file_path = IMAGE_DIR / Path(image_path).name
        if file_path.exists():
            mime = mimetypes.guess_type(file_path.name)[0] or "image/png"
            b64 = base64.b64encode(file_path.read_bytes()).decode()
            image_data = f"data:{mime};base64,{b64}"
        if not final:
            final = "Here is your image."

    return ChatResponse(
        response=final,
        tool_used=tool_used,
        image_url=image_url,
        image_data=image_data,
    )


# Simple test page: open http://127.0.0.1:8000/
TEST_PAGE = """
<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Agent</title>
<body style="font-family:sans-serif;max-width:700px;margin:30px auto;padding:0 12px">
<h2>AI Agent</h2>
<div id="log"></div>
<input id="msg" style="width:75%;padding:8px" placeholder="Ask something or request an image...">
<button id="btn" style="padding:8px">Send</button>
<script>
const history = [];
const log = document.getElementById('log');
const box = document.getElementById('msg');

function addLine(html){ const d=document.createElement('div'); d.innerHTML=html; log.appendChild(d); return d; }
function esc(s){ return s.replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

async function send(){
  const text = box.value.trim(); if(!text) return; box.value = '';
  addLine(`<p><b>You:</b> ${esc(text)}</p>`);
  const wait = addLine('<p><i>Thinking... (images can take up to a minute)</i></p>');
  try {
    const r = await fetch('/chat', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({message:text, history})});
    const d = await r.json();
    wait.remove();
    if(!r.ok){ addLine(`<p style="color:red">${esc(d.detail||'Error')}</p>`); return; }
    history.push({role:'user',content:text},{role:'assistant',content:d.response});
    addLine(`<p><b>AI</b> <small>(${d.tool_used||'direct'})</small>: ${esc(d.response)}</p>`);
    const src = d.image_data || d.image_url;
    if(src) addLine(`<img src="${src}" style="max-width:100%;border-radius:8px">`);
  } catch(e){
    wait.remove();
    addLine(`<p style="color:red">${esc(String(e))}</p>`);
  }
}
document.getElementById('btn').onclick = send;
box.addEventListener('keydown', e => e.key==='Enter' && send());
</script></body>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return TEST_PAGE
