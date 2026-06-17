"""Per-user in-memory conversation memory manager (LangChain).
"""
from typing import Dict
from langchain.memory import ConversationBufferWindowMemory

_sessions: Dict[str, ConversationBufferWindowMemory] = {}


def get_memory(user_id: str, session_id: str, k: int = 10) -> ConversationBufferWindowMemory:
    key = f"{user_id}:{session_id}"
    if key not in _sessions:
        _sessions[key] = ConversationBufferWindowMemory(k=k, memory_key="chat_history", return_messages=True, output_key="answer")
    return _sessions[key]


def clear_memory(user_id: str, session_id: str) -> None:
    key = f"{user_id}:{session_id}"
    if key in _sessions:
        del _sessions[key]
