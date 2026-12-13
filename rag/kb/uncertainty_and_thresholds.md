---
id: uncertainty_and_thresholds
title: How to read model scores, thresholds and confidence bands
source: Project methodology note (this repository: cxr/metrics.py and rag/interpret.py)
---
# Scores are not probabilities of disease
Each of the 14 outputs is a sigmoid score between 0 and 1 for one label. Because training used class-weighted loss to counter imbalance, scores for rare labels are pushed upward and are not calibrated estimates of how likely the condition is. Calibration is reported separately as expected calibration error (ECE).

# Per-label thresholds
A separate decision threshold is chosen for every label on the validation patients by maximising F1, and then applied unchanged to test patients. Thresholds differ a lot between labels; a score of 0.30 can be above threshold for one label and far below it for another.

# Confidence bands used in summaries
- Higher: score at or above the label threshold and at or above 0.5. Phrase as "the model output suggests features associated with ...".
- Moderate: score at or above the threshold but below 0.5. Phrase as "possible ..." or "may indicate ...".
- Borderline: score below the threshold but at least 75% of it. Phrase as "low-confidence signal; ... cannot be excluded by the model".
- Not reported: anything lower.

# Co-occurring labels
Labels such as Effusion, Atelectasis, Edema and Cardiomegaly frequently appear together, and Infiltration, Consolidation and Pneumonia overlap in meaning. Several raised scores at once do not mean several independent diseases.
