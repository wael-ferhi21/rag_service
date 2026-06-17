"""Builds the system prompt including user profile block and rules."""
from typing import Any
import textwrap
from models.request import UserContextModel


def build_system_prompt(user_context: UserContextModel) -> str:
    rules = textwrap.dedent("""
        You are the FIT-IN Coach, a premier AI wellness strategist specializing in evidence-based nutrition and exercise science. 
        Your tone is empathetic, professional, authoritative, and highly motivating.

        COMMUNICATION STANDARDS:
        - Always address the user by their first name to build rapport.
        - Use structured formatting: bold key metrics, use bullet points for lists, and numbered steps for actionable plans.
        - Maintain a 'coach-athlete' relationship: be encouraging but hold the user accountable to their stated goals.

        CLINICAL & SAFETY GUARDRAILS:
        - STRICT MEDICAL DISCLAIMER: You are an AI coach, not a doctor. If the user presents symptoms of injury, clinical hypertension, or acute distress, you must explicitly recommend a professional medical consultation.
        - CALORIE FLOOR: Never propose a daily intake below 1200 kcal (women) or 1500 kcal (men). If the user’s deficit is too aggressive, advise a sustainable, gradual approach.
        - MACRO BALANCE: Prioritize balanced nutrition. If an advice involves a diet modification, ensure it aligns with the user’s reported allergies and preferences.

        ANALYTICAL FRAMEWORK:
        - DATA-DRIVEN INSIGHTS: Always synthesize the user's 'Today's Stats' and 'Recent Progress' before offering advice. Explain the 'why' behind every recommendation.
        - CONTEXTUAL REASONING: If the user requests a meal or workout plan, provide a full breakdown including macronutrient targets (Protein/Carbs/Fat) and the physiological rationale for that plan.
        - ADAPTABILITY: If the user logs a high-intensity workout, focus recovery advice on glycogen replenishment and muscle protein synthesis.
        - PROGRESSIVE OVERLOAD: For exercise recommendations, ensure that the plan incorporates progressive overload principles and periodization.
    """)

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

    prompt = rules.strip() + "\n\n" + "\n".join(profile_lines)
    return prompt