"""Simple keyword-based intent classifier and index weight resolver."""
from typing import Dict, Tuple


_GREETING_KW = [
    "hello", "hi", "hey", "good morning", "good evening", "good afternoon",
    "how are you", "whats up", "sup", "yo",
]


def _is_greeting(q: str) -> bool:
    words = q.split()
    first = words[0] if words else ""
    for g in _GREETING_KW:
        if g == first or g == q:
            return True
        if g.startswith("good ") and q.startswith(g):
            return True
    return False


def classify_intent(query: str) -> Tuple[str, Dict[str, float]]:
    q = query.lower().strip()

    if _is_greeting(q):
        return "greeting", {}

    nutrition_kw = ["meal","eat","food","calorie","protein","carb","fat","diet","breakfast","lunch","dinner","snack","macro","supplement"]
    workout_kw = ["exercise","workout","training","gym","rep","set","muscle","cardio","strength","squat","bench","deadlift","run"]
    progress_kw = ["weight","progress","plateau","losing","gaining","stuck","not working","results"]
    motivation_kw = ["motivation","tired","give up","hard","struggle","feel","mood","energy","sleep"]
    health_kw = ["heart","blood pressure","bmi","pain","injury","recover","soreness","doctor"]
    help_kw = ["i need your help", "help me", "can you help", "what can you do", "what do you do", "how can you help"]

    if any(k in q for k in help_kw):
        return "greeting", {}

    if any(k in q for k in nutrition_kw):
        return "nutrition", {"nutrition": 0.4, "meals": 0.35, "health": 0.15, "exercise": 0.1}

    if any(k in q for k in workout_kw):
        return "workout", {"exercise": 0.5, "health": 0.3, "nutrition": 0.15, "meals": 0.05}

    if any(k in q for k in progress_kw):
        return "progress", {"health": 0.4, "nutrition": 0.35, "exercise": 0.15, "meals": 0.1}

    if any(k in q for k in motivation_kw):
        return "motivation", {"nutrition": 0.25, "exercise": 0.25, "health": 0.25, "meals": 0.25}

    if any(k in q for k in health_kw):
        return "health", {"health": 0.5, "nutrition": 0.2, "exercise": 0.2, "meals": 0.1}

    return "general", {"nutrition": 0.3, "exercise": 0.3, "health": 0.25, "meals": 0.15}
