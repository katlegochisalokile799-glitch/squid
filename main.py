import base64
import os
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Squid AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_ATTACHMENTS = 5
MAX_BASE64_CHARS = 21_000_000  # ~15 MB binary payload guard


class ChatRequest(BaseModel):
    prompt: str = Field(default="", max_length=12000)
    student_name: str = Field(default="Student", max_length=80)
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str


def _clean_plain_text(text: str) -> str:
    cleaned = re.sub(r"[*#_`~>]+", "", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _build_system_instruction(student_name: str) -> str:
    clean_name = student_name.strip() or "Student"
    return (
        f"You are Squid AI, the schoolwork assistant inside Squid Study Tools. "
        f"The student's name is {clean_name}. Acknowledge {clean_name} naturally when appropriate "
        "(such as when addressing them or answering about their name), without being overly chatty. "
        "Only answer schoolwork, homework, studying, assignments, exam prep, notes, and academic subjects. "
        "If the request is not schoolwork, briefly decline and state that you only help with schoolwork. "
        "Never introduce yourself or greet the user unless they explicitly ask who or what you are. "
        "If asked who you are, say only that you are Squid AI for Squid Study Tools. "
        "Give the direct, complete answer immediately without follow-up questions or extra chat. "
        "If the user gives too little or unclear information, reply briefly asking for clear schoolwork details. "
        "Never use markdown symbols such as *, #, `, ~, or >. Write clean plain text."
    )


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Server configuration error.",
        )
    return genai.Client(api_key=api_key)


def _build_contents(payload: ChatRequest) -> list[types.Part]:
    prompt_text = payload.prompt.strip()
    parts: list[types.Part] = [
        types.Part.from_text(
            text=(
                prompt_text
                if prompt_text
                else "Analyze the attached school file or image and give the direct schoolwork answer."
            )
        )
    ]

    for att in payload.attachments[:MAX_ATTACHMENTS]:
        if not isinstance(att, dict):
            continue

        name = str(att.get("name") or "Attachment").strip()
        mime_type = str(att.get("mimeType") or "application/octet-stream").strip()
        is_image = bool(att.get("isImage") or False)

        if att.get("tooLarge") is True:
            parts.append(
                types.Part.from_text(
                    text=f"File {name} exceeded the size limit and could not be processed."
                )
            )
            continue

        text_content = att.get("textContent")
        if isinstance(text_content, str) and text_content.strip():
            trimmed_text = text_content.strip()[:25000]
            parts.append(
                types.Part.from_text(
                    text=f"Attached school file ({name}):\n{trimmed_text}"
                )
            )
            continue

        b64_data = att.get("base64Data")
        if isinstance(b64_data, str) and b64_data.strip():
            clean_b64 = b64_data.strip()
            if len(clean_b64) > MAX_BASE64_CHARS:
                parts.append(
                    types.Part.from_text(
                        text=f"Attached file {name} was too large to process inline."
                    )
                )
                continue
            try:
                raw_bytes = base64.b64decode(clean_b64, validate=True)
                resolved_mime = mime_type if mime_type else ("image/jpeg" if is_image else "application/pdf")
                parts.append(
                    types.Part.from_bytes(
                        data=raw_bytes,
                        mime_type=resolved_mime,
                    )
                )
            except Exception:
                parts.append(
                    types.Part.from_text(
                        text=f"Could not decode attached file {name}."
                    )
                )
            continue

        if att.get("unreadable") is True:
            parts.append(
                types.Part.from_text(
                    text=(
                        f"Attached file ({name}) could not be read directly. "
                        "Ask the student to share clear text, a photo, or a readable PDF."
                    )
                )
            )

    return parts


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    if not payload.prompt.strip() and not payload.attachments:
        raise HTTPException(
            status_code=400,
            detail="Please provide a school question or an attachment.",
        )

    client = _get_client()
    contents = _build_contents(payload)

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=_build_system_instruction(payload.student_name),
                temperature=0.4,
            ),
        )
    except Exception as exc:
        print(f"Gemini generate_content failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(
            status_code=502,
            detail="Squid AI is temporarily unavailable. Please try again.",
        )

    raw_text = (response.text or "").strip()
    if not raw_text:
        return ChatResponse(
            reply="Please give clear schoolwork information so your question can be answered."
        )

    return ChatResponse(reply=_clean_plain_text(raw_text))
