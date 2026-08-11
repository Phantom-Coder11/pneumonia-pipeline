"""Run the whole pipeline in one go:

    python main.py

Great for beginners: no DVC, no MLflow setup required. It just trains and
evaluates, then leaves model.keras and metrics.json in the artifacts/ folder.
"""
from src.config import load_config
from src.train import train
from src.evaluate import evaluate


def run():
    cfg = load_config()
    print("STEP 1/2  Training the model ...")
    train(cfg)
    print("STEP 2/2  Evaluating on the test set ...")
    evaluate(cfg)
    print("Done. Look in the artifacts/ folder for model.keras and metrics.json")


if __name__ == "__main__":
    run()
