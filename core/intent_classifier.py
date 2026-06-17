"""Simple keyword-based intent classifier and index weight resolver."""
from typing import Dict, Tuple


def classify_intent(query: str) -> Tuple[str, Dict[str, float]]:
    q = query.lower()
    nutrition_kw = ["meal","eat","food","calorie","protein","carb","fat","diet","breakfast","lunch","dinner","snack","macro","supplement"]
    workout_kw = ["exercise","workout","training","gym","rep","set","muscle","cardio","strength","squat","bench","deadlift","run"]
    progress_kw = ["weight","progress","plateau","losing","gaining","stuck","not working","results"]
    motivation_kw = ["motivation","tired","give up","hard","struggle","feel","mood","energy","sleep"]
    health_kw = ["heart","blood pressure","bmi","pain","injury","recover","soreness","doctor"]

    if any(k in q for k in nutrition_kw):
        intent = "nutrition"
        weights = {"nutrition": 0.4, "meals": 0.35, "health": 0.15, "exercise": 0.1}
    elif any(k in q for k in workout_kw):
        intent = "workout"
        weights = {"exercise": 0.5, "health": 0.3, "nutrition": 0.15, "meals": 0.05}
    elif any(k in q for k in progress_kw):
        intent = "progress"
        weights = {"health": 0.4, "nutrition": 0.35, "exercise": 0.15, "meals": 0.1}
    elif any(k in q for k in motivation_kw):
        intent = "motivation"
        weights = {"nutrition": 0.25, "exercise": 0.25, "health": 0.25, "meals": 0.25}
    elif any(k in q for k in health_kw):
        intent = "health"
        weights = {"health": 0.5, "nutrition": 0.2, "exercise": 0.2, "meals": 0.1}
    else:
        intent = "general"
        weights = {"nutrition": 0.3, "exercise": 0.3, "health": 0.25, "meals": 0.15}

    return intent, weights
