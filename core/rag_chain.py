"""Build and run the LangChain ConversationalRetrievalChain for a request."""
import os
from typing import Dict, Any
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from models.request import ChatRequest
from core.intent_classifier import classify_intent
from core.retriever import get_ensemble_retriever
from core.prompt_builder import build_system_prompt
from core.memory_manager import get_memory

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))


def build_and_run_chain(request: ChatRequest) -> Dict[str, Any]:
    intent, weights = classify_intent(request.message)

    retriever = get_ensemble_retriever(weights)

    system_prompt = build_system_prompt(request.user_context)

    memory = get_memory(request.user_id, request.session_id, k=int(os.getenv("MEMORY_WINDOW_SIZE", "10")))

    qa_prompt = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=f"""
{system_prompt}

=== RETRIEVED WELLNESS KNOWLEDGE ===
{{context}}

=== CONVERSATION HISTORY ===
{{chat_history}}

=== COACH RESPONSE ===
""",
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_output_tokens=LLM_MAX_TOKENS)

    chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory, combine_docs_chain_kwargs={"prompt": qa_prompt}, return_source_documents=True)

    result = chain.invoke({"question": request.message})

    sources = []
    for d in result.get("source_documents", []):
        meta = d.metadata or {}
        if meta.get("source"):
            sources.append(meta.get("source"))

    return {"answer": result.get("answer", ""), "sources": sources, "intent": intent}
