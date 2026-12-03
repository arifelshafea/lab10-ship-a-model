# Stationwatch — Operations Handover Report

## Model and purpose

Stationwatch predicts the probability that a Lakeshore Bike Share station will run out of bikes within the next hour. The shipping model is logistic regression, version `v0002`. It helps operations staff prioritize stations for possible restocking.

Start the application from the repository root:

```bash
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve
```

## Model selection

I selected F1-score because it balances precision and recall. Approximately 25% of the records represent empty stations. The majority-class baseline achieved 74.83% validation accuracy but an F1-score of 0.0000 because it detected no empty stations.

Six candidate models were compared using validation data. The random forest with depth 10 achieved a mean F1-score of 0.6532, compared with 0.6476 for logistic regression. Their difference of 0.0056 was within the practical tie tolerance of 0.01. I selected logistic regression because it is simpler and produced consistent results across the tested seeds.

## Results

Across seeds 42, 123 and 2026, logistic regression achieved a mean validation F1-score of 0.6476, with a minimum and maximum of 0.6476 and a range of 0.0000.

After selection, the held-out test records were scored once. The model achieved 85.50% accuracy, 76.23% precision, 61.59% recall, an F1-score of 0.6813 and ROC-AUC of 0.9148.

The confusion matrix contained 840 true negatives, 58 false positives, 116 false negatives and 186 true positives. Accuracy alone hides an important limitation: the model missed 38.41% of actual empty stations.

## Traceability and reproducibility

Model settings, training data fingerprint, Git commit, library versions and model hash are recorded in `registry/v0002/metadata.json`. Experiment results are stored in `reports/`.

Reproduce the experiment without overwriting the official artifacts:

```bash
python -m stationwatch.ship reproduce \
  --config configs/base.yaml \
  --runs-dir runs/reproduction \
  --reports-dir runs/reproduction/reports \
  --registry-dir runs/reproduction/registry
```

Versions `v0001` and `v0002` contain the same fitted model with different evaluation evidence.

## Operational limitations

The model was trained on synthetic data and has not been tested on real stations, unusual weather or future operating conditions. Its probabilities have not been independently validated for calibration.

Missed empty stations may leave customers without bikes, while the 58 false alarms could cause unnecessary van dispatches. The 50% warning threshold has not been optimized using real dispatch costs.

I recommend using Stationwatch as a decision-support tool with human oversight until it has been validated using real operational data.