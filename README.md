# Energy Market Risk Engine

A reproducible, AI-assisted portfolio prototype for next-hour electricity price risk alerts. Initial implementation: December 10, 2026.

## Problem

Estimate whether the next hourly price exceeds a predefined threshold of 115 synthetic price units. The alert policy targets high recall on validation data, prioritizing missed-event reduction over false alarms.

## Method

- Generate 6,000 reproducible synthetic hourly observations with demand seasonality, stochastic supply stress and price noise.
- Derive nine causal features, including reserve margin, trailing price statistics, price change and cyclical time encodings.
- Fit a standardized logistic regression model using expanding training windows.
- Select thresholds on separate validation blocks and evaluate on subsequent disjoint test blocks. Purge one observation at boundaries to avoid next-hour label overlap.
- Compare against a persistence baseline that predicts a high price when the current price is already above the threshold.

## Reproduce

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python risk_engine.py --output demo_report.json
```

## Demonstration results

On the fixed synthetic dataset (seed 42), five chronological test folds yielded mean precision of 28.36% and mean recall of 90.10%. Five unit tests passed locally. The complete per-fold metrics, thresholds, false alarms, missed events and baseline results are in `demo_report.json`.

High recall comes at the cost of substantial alert fatigue. The validation recall target is not a guarantee of future performance. The target includes sustained high-price periods, not only new spike onsets.

## Limitations

This prototype uses invented data, not live or historical market observations. It assumes current hourly inputs are available at prediction time. No economic cost model, production feed, trading strategy, probability calibration or external validation is implemented. The synthetic process is intentionally simplified and may favor the selected features. The reported results cannot establish real-world predictive ability. Future work: historical market data, onset-based event labels, alert deduplication, calibrated probabilities, and cost-sensitive evaluation.

This is a research and portfolio demonstration, not investment advice or a production risk system.
