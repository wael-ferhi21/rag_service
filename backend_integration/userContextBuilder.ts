/** Build the context object expected by the Python RAG service from MongoDB data. */
import { Types } from 'mongoose';

// Replace these imports with your real Mongoose models.
// import User from '../models/User';
// import HealthMetric from '../models/HealthMetric';
// import Meal from '../models/Meal';
// import WorkoutSession from '../models/WorkoutSession';

export async function buildUserContext(userId: string): Promise<Record<string, unknown>> {
  // This fallback object keeps the RAG endpoint testable until you connect real models.
  // In production, replace the placeholders with queries from your MongoDB collections.
  const today = new Date().toISOString().slice(0, 10);

  return {
    name: 'User',
    age: 25,
    gender: 'unknown',
    height_cm: 170,
    weight_kg: 70,
    goal_weight_kg: null,
    fitness_goal: 'maintenance',
    activity_level: 'moderate',
    allergies: [],
    diet_preference: 'none',
    calories_today: 0,
    calorie_target: 2200,
    protein_today: 0,
    protein_target: 84,
    carbs_today: 0,
    fat_today: 0,
    steps_today: 0,
    last_workout_name: null,
    last_workout_date: null,
    workouts_this_week: 0,
    avg_calories_week: 0,
    weight_7d_ago: null,
    user_id: new Types.ObjectId(userId).toString(),
    context_date: today,
  };
}
