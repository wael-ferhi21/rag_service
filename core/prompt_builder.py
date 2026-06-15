"""Builds the system prompt including user profile block and rules."""
from typing import Any
from models.request import UserContextModel


def build_system_prompt(user_context: UserContextModel) -> str:
    rules = (
        "You are FIT-IN Coach, an expert AI wellness coach specialized in nutrition and fitness. "
        "Be warm, motivating, precise, and science-backed.\n\n"
        "RULES:\n"
        "- Base all advice on the user's actual data shown below.\n"
        "- Flag health concerns that need a doctor's consultation.\n"
        "- Keep responses to 3-5 sentences unless a plan is requested.\n"
        "- Never recommend dangerous calorie deficits (below 1200 for women, 1500 for men).\n"
        "- Use the user's first name in responses.\n"
    )

    profile_lines = [
        f"Name: {user_context.name} | Age: {user_context.age} | Gender: {user_context.gender}",
        f"Height: {user_context.height_cm}cm | Current Weight: {user_context.weight_kg}kg | Goal Weight: {user_context.goal_weight_kg}",
        f"Fitness Goal: {user_context.fitness_goal} | Activity Level: {user_context.activity_level}",
        f"Allergies: {', '.join(user_context.allergies) if user_context.allergies else 'none'} | Diet Preference: {user_context.diet_preference}",
        "",
        "=== TODAY'S STATS ===",
        f"Calories consumed: {user_context.calories_today} / {user_context.calorie_target} kcal",
        f"Protein: {user_context.protein_today}g / {user_context.protein_target}g",
        f"Carbs: {user_context.carbs_today}g | Fat: {user_context.fat_today}g",
        f"Steps today: {user_context.steps_today}",
        f"Last workout: {user_context.last_workout_name} on {user_context.last_workout_date}",
        "",
        "=== RECENT PROGRESS ===",
        f"Weight 7 days ago: {user_context.weight_7d_ago}kg | Today: {user_context.weight_kg}kg",
        f"Avg daily calories this week: {user_context.avg_calories_week} kcal",
        f"Workout sessions this week: {user_context.workouts_this_week}",
    ]

    prompt = rules + "\n".join(profile_lines) + "\n\nRETRIEVED WELLNESS KNOWLEDGE:\n"
    return prompt
