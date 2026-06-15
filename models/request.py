"""Pydantic models for RAG service requests and responses.
"""
from typing import List, Optional
from pydantic import BaseModel


class UserContextModel(BaseModel):
    name: str
    age: int
    gender: str
    height_cm: float
    weight_kg: float
    goal_weight_kg: Optional[float] = None
    fitness_goal: str
    activity_level: str
    allergies: List[str] = []
    diet_preference: str
    calories_today: float = 0.0
    calorie_target: float = 0.0
    protein_today: float = 0.0
    protein_target: float = 0.0
    carbs_today: float = 0.0
    fat_today: float = 0.0
    steps_today: int = 0
    last_workout_name: Optional[str] = None
    last_workout_date: Optional[str] = None
    workouts_this_week: int = 0
    avg_calories_week: float = 0.0
    weight_7d_ago: Optional[float] = None


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    message: str
    user_context: UserContextModel


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: str
