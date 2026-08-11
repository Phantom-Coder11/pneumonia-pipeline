# Pneumonia X-Ray Classifier - End-to-End Pipeline

A complete, free, beginner-friendly deep-learning project: train a model that
tells NORMAL chest X-rays from PNEUMONIA ones, then put it online as a web app.

There are two tracks. Do Track A first - it is the guaranteed-success path.

## Track A - the cake walk (100% free, almost no Python pain)

1. Train the model on Kaggle's free GPU using `notebooks/kaggle_train.py`.
   Download the resulting `model.keras`.
2. Deploy it as a web app on Hugging Face Spaces using the files in `space/`.
   You get a public link anyone can use.

That's it. No local setup, no Docker, no servers.

## Track B - the professional version (still free, for when you are ready)

Run the same project as a real pipeline on your own machine:

```bash
pip install -r requirements.txt

# put the dataset in data/chest_xray/  (train/ test/ val/ folders)
python main.py                 # trains AND evaluates in one command

# optional extras:
mlflow ui                      # see your experiments (after: pip install mlflow)
dvc repro                      # run the pipeline with data/versioning (pip install dvc)
uvicorn app_fastapi:app --reload   # serve the model as an API at /docs
docker build -t pneumonia .    # containerise the API
```

## Project structure

```
pneumonia-pipeline/
├── params.yaml              # ALL settings live here
├── main.py                  # one command runs the whole pipeline
├── src/
│   ├── config.py            # reads params.yaml
│   ├── data.py              # loads images, augmentation, class weights
│   ├── model.py             # MobileNetV2 + classifier head
│   ├── train.py             # two-phase training (+ optional MLflow)
│   ├── evaluate.py          # metrics.json + confusion matrix
│   └── predict.py           # predict on one image
├── notebooks/kaggle_train.py  # paste into Kaggle to train on a free GPU
├── space/                   # Track A: Hugging Face Space (app.py, requirements, README)
├── app_fastapi.py           # Track B: API serving
├── Dockerfile               # Track B: container
├── dvc.yaml                 # Track B: optional pipeline definition
├── tests/test_smoke.py      # fast tests that run in CI
└── .github/workflows/ci.yml # automatic tests on every push
```

## What each metric means

- recall: of all real pneumonia cases, how many we caught (most important here).
- precision: of all the times we said pneumonia, how many were right.
- f1: balance of precision and recall.
- roc_auc: overall quality, independent of the 0.5 threshold.

This is a learning project. It is not a medical device and must not be used for
real diagnosis.
