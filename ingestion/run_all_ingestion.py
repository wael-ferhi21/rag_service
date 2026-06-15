"""Run all ingestion scripts in sequence and report counts."""
from ingestion import ingest_nutrition, ingest_exercise, ingest_health, ingest_meals


def run_all():
    try:
        ingest_nutrition.run()
    except Exception as e:
        print(f"Nutrition ingestion failed: {e}")
    try:
        ingest_exercise.run()
    except Exception as e:
        print(f"Exercise ingestion failed: {e}")
    try:
        ingest_health.run()
    except Exception as e:
        print(f"Health ingestion failed: {e}")
    try:
        ingest_meals.run()
    except Exception as e:
        print(f"Meals ingestion failed: {e}")


if __name__ == "__main__":
    run_all()
