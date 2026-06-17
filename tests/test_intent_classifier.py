from core.intent_classifier import classify_intent


def test_nutrition_intent():
    intent, weights = classify_intent('suggest a high protein breakfast')
    assert intent == 'nutrition'
    assert weights['nutrition'] > weights['exercise']


def test_workout_intent():
    intent, weights = classify_intent('give me a squat workout')
    assert intent == 'workout'
    assert weights['exercise'] > weights['meals']


def test_progress_intent():
    intent, weights = classify_intent('my weight is stuck')
    assert intent == 'progress'
    assert weights['health'] >= weights['exercise']
