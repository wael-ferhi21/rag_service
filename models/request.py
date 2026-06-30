"""Pydantic models for RAG service requests and responses."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class UserContextModel(BaseModel):
    name: str = "User"
    age: int = 0
    gender: str = "unknown"
    height_cm: float = 0.0
    weight_kg: float = 0.0
    goal_weight_kg: Optional[float] = None
    fitness_goal: str = "maintenance"
    activity_level: str = "moderate"
    allergies: List[str] = Field(default_factory=list)
    diet_preference: str = "none"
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
    image: Optional[str] = None
    # Optional: Node.js can send it directly; otherwise FastAPI will try MongoDB.
    user_context: Optional[UserContextModel] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    session_id: str
