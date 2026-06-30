"""Build and run RAG: retrieve from FAISS indexes, call Gemini directly."""
import base64
import os
from typing import Dict, Any, List, Optional

import google.generativeai as genai
from dotenv import load_dotenv
from langchain_core.documents import Document

from core.intent_classifier import classify_intent
from core.retriever import get_ensemble_retriever
from core.prompt_builder import build_system_prompt
from core.memory_manager import get_memory, update_memory

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))


def _format_history(history: List[Dict[str, str]]) -> str:
    lines = []
    for turn in history:
        role = turn.get("role", "user")
        text = turn.get("text", "")
        label = "User" if role == "user" else "Coach"
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def _safe_text(response) -> str:
    try:
        return response.text
    except (ValueError, AttributeError):
        return ""


def _get_model(max_tokens: Optional[int] = None):
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY not found")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        LLM_MODEL,
        generation_config=genai.types.GenerationConfig(
            temperature=LLM_TEMPERATURE,
            max_output_tokens=max_tokens or LLM_MAX_TOKENS,
        ),
    )


def _build_prompt_content(
    prompt_text: str,
    image_base64: Optional[str] = None,
) -> List:
    """Build the content list for Gemini, optionally including an inline image."""
    if not image_base64:
        return [prompt_text]

    try:
        image_bytes = base64.b64decode(image_base64)
    except Exception:
        return [prompt_text]

    return [
        prompt_text,
        {"inline_data": {"mime_type": "image/jpeg", "data": image_bytes}},
    ]


def build_and_run_chain(request) -> Dict[str, Any]:
    intent, weights = classify_intent(request.message)

    # For greetings without image, skip RAG entirely
    if intent == "greeting" and not request.image:
        system_prompt = build_system_prompt(request.user_context)
        full_prompt = f"""{system_prompt}

=== USER QUESTION ===
{request.message}

=== COACH RESPONSE ===
(Respond in 1-2 short, warm sentences. No lists, no data.)"""
        model = _get_model(256)
        response = model.generate_content(full_prompt)
        answer = _safe_text(response)
        update_memory(request.user_id, request.session_id, request.message, answer)
        return {"answer": answer or "Hey! Ready to help — what can I do for you today?", "sources": [], "intent": intent}

    context_str = "(no relevant knowledge found)"
    sources = []

    if not request.image:
        retriever = get_ensemble_retriever(weights)
        if retriever is not None:
            try:
                retrieved_docs: List[Document] = retriever.get_relevant_documents(request.message)
                context_parts = []
                for d in retrieved_docs:
                    meta = d.metadata or {}
                    src = meta.get("source", "")
                    if src and src not in sources:
                        sources.append(src)
                    context_parts.append(d.page_content)
                if context_parts:
                    context_str = "\n\n---\n\n".join(context_parts)
            except Exception as exc:
                print(f"Warning: retrieval failed: {exc}")

    system_prompt = build_system_prompt(request.user_context)

    history = get_memory(request.user_id, request.session_id)
    history_str = _format_history(history)

    has_image = bool(request.image)

    if has_image:
        prompt_text = f"""{system_prompt}

The user has shared an image. Analyze it in context of their stats and conversation.

=== CONVERSATION HISTORY ===
{history_str}

=== USER SAYS ===
{request.message if request.message else "Analyze this image and give me the macros."}

=== COACH RESPONSE ===
"""
    else:
        prompt_text = f"""{system_prompt}

=== RETRIEVED WELLNESS KNOWLEDGE ===
{context_str}

=== CONVERSATION HISTORY ===
{history_str}

=== USER QUESTION ===
{request.message}

=== COACH RESPONSE ===
"""

    try:
        model = _get_model()
        contents = _build_prompt_content(prompt_text, request.image)
        response = model.generate_content(contents)
        answer = _safe_text(response)
    except Exception as exc:
        answer = f"I'm having trouble processing that. Please try again. ({exc})"

    update_memory(request.user_id, request.session_id, request.message, answer)

    intent_label = "nutrition" if has_image else intent
    return {"answer": answer or "I'm not sure how to answer that. Could you rephrase?", "sources": sources, "intent": intent_label}
