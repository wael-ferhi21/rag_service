"""Fetch user context from MongoDB and compute calorie/protein targets."""
import os
from typing import Optional
import math
from motor.motor_asyncio import AsyncIOMotorClient
from models.request import UserContextModel
from datetime import datetime, timedelta

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGODB_DB_NAME", "fit_in")


def _activity_multiplier(level: str) -> float:
    return {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "very_active": 1.9,
    }.get(level, 1.2)


def _mifflin_st_jeor_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    # weight in kg, height in cm
    if gender.lower().startswith("f"):
        return 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    else:
        return 10 * weight_kg + 6.25 * height_cm - 5 * age + 5


async def get_user_context(user_id: str) -> UserContextModel:
    client = AsyncIOMotorClient(MONGO_URI)
    db = client[MONGO_DB]

    user = await db.users.find_one({"_id": user_id}) or {}

    # latest health metric
    metrics = await db.healthmetrics.find_one({"userId": user_id}, sort=[("date", -1)]) or {}

    today = datetime.utcnow().date()
    meals_cursor = db.meals.find({"userId": user_id, "date": {"$eq": str(today)}})
    meals = [m async for m in meals_cursor]

    calories_today = sum(m.get("calories", 0) for m in meals)
    protein_today = sum(m.get("protein", 0) for m in meals)
    carbs_today = sum(m.get("carbs", 0) for m in meals)
    fat_today = sum(m.get("fat", 0) for m in meals)

    last_workout = await db.workoutsessions.find_one({"userId": user_id}, sort=[("date", -1)]) or {}

    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    recent_metrics = [m async for m in db.healthmetrics.find({"userId": user_id, "date": {"$gte": seven_days_ago.isoformat()}})]
    avg_calories_week = 0.0
    if recent_metrics:
        avg_calories_week = sum(m.get("calories", 0) for m in recent_metrics) / max(1, len(recent_metrics))

    weight_7d_ago = None
    if recent_metrics and len(recent_metrics) >= 1:
        weight_7d_ago = recent_metrics[-1].get("weight")

    # compute calorie target
    weight = metrics.get("weight") or user.get("weight") or 70.0
    height = user.get("height_cm") or metrics.get("height_cm") or 170.0
    age = user.get("age") or 30
    gender = user.get("gender") or "male"

    bmr = _mifflin_st_jeor_bmr(weight, height, age, gender)
    multiplier = _activity_multiplier(user.get("activity_level") or "sedentary")
    tdee = bmr * multiplier
    fitness_goal = user.get("fitness_goal") or "maintenance"
    if fitness_goal == "weight_loss":
        calorie_target = tdee * 0.8
    elif fitness_goal == "muscle_gain":
        calorie_target = tdee * 1.1
    else:
        calorie_target = tdee

    protein_target = weight * (1.6 if fitness_goal == "muscle_gain" else 1.2)

    uc = UserContextModel(
        name=user.get("name", "User"),
        age=int(age),
        gender=gender,
        height_cm=float(height),
        weight_kg=float(weight),
        goal_weight_kg=user.get("goal_weight"),
        fitness_goal=fitness_goal,
        activity_level=user.get("activity_level", "sedentary"),
        allergies=user.get("allergies", []),
        diet_preference=user.get("diet_preference", "none"),
        calories_today=calories_today or 0.0,
        calorie_target=float(calorie_target),
        protein_today=protein_today or 0.0,
        protein_target=float(protein_target),
        carbs_today=carbs_today or 0.0,
        fat_today=fat_today or 0.0,
        steps_today=metrics.get("steps", 0),
        last_workout_name=last_workout.get("name") if last_workout else None,
        last_workout_date=str(last_workout.get("date")) if last_workout else None,
        workouts_this_week=len([1 for m in recent_metrics if m.get("workout")]) if recent_metrics else 0,
        avg_calories_week=float(avg_calories_week),
        weight_7d_ago=weight_7d_ago,
    )

    client.close()
    return uc
