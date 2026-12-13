---
id: label_pneumothorax
title: Pneumothorax
label: Pneumothorax
source: Curated project note from general radiology reference knowledge; chest-drain caveat discussed in Oakden-Rayner L., "Exploring large-scale public medical image datasets", Academic Radiology 2020
---
# Definition
A pneumothorax is air in the pleural space, causing partial or complete collapse of the lung. A large or tension pneumothorax can be an emergency.

# Radiographic appearance
On an upright radiograph, a thin visceral pleural line with no lung markings beyond it, usually at the apex. On supine radiographs air collects anteriorly and inferiorly and may show as a deep, lucent costophrenic angle (deep sulcus sign).

# Confounders and mimics
Skin folds, clothing edges, bullae and the medial border of the scapula can mimic a pleural line. Small pneumothoraces are easy to miss.

# Notes for this dataset and model
Many ChestX-ray14 images labelled Pneumothorax already show a chest drain, meaning the pneumothorax had been detected and treated. A model can learn the drain as a shortcut, so its performance on untreated pneumothorax may be lower than test metrics suggest. Grad-CAM attention on a tube rather than the pleural line is a warning sign. Because pneumothorax can be urgent, the model output for it should only be used to prioritise prompt human review.
