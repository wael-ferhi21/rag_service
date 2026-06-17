from core.prompt_builder import build_system_prompt
from models.request import UserContextModel


def test_prompt_contains_user_context_and_rules():
    ctx = UserContextModel(
        name='Sarah',
        age=26,
        gender='female',
        height_cm=168,
        weight_kg=68,
        fitness_goal='weight_loss',
        activity_level='moderate',
        diet_preference='none',
        calories_today=1900,
        calorie_target=1600,
        protein_today=80,
        protein_target=90,
        carbs_today=210,
        fat_today=60,
    )
    prompt = build_system_prompt(ctx)
    assert 'Sarah' in prompt
    assert '1900' in prompt
    assert 'RETRIEVED WELLNESS KNOWLEDGE' in prompt
    assert 'dangerous calorie deficits' in prompt
