"""Per-user in-memory conversation memory manager (simple list-based)."""
from typing import Dict, List

_sessions: Dict[str, List[Dict[str, str]]] = {}


def get_memory(user_id: str, session_id: str) -> List[Dict[str, str]]:
    key = f"{user_id}:{session_id}"
    if key not in _sessions:
        _sessions[key] = []
    return _sessions[key]


def update_memory(user_id: str, session_id: str, user_msg: str, coach_msg: str) -> None:
    key = f"{user_id}:{session_id}"
    if key not in _sessions:
        _sessions[key] = []
    _sessions[key].append({"role": "user", "text": user_msg})
    _sessions[key].append({"role": "coach", "text": coach_msg})
    if len(_sessions[key]) > 20:
        _sessions[key] = _sessions[key][-20:]


def clear_memory(user_id: str, session_id: str) -> None:
    key = f"{user_id}:{session_id}"
    _sessions.pop(key, None)
