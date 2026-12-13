---
id: label_nodule
title: Nodule
label: Nodule
source: Fleischner Society Glossary of Terms for Thoracic Imaging (Hansell et al., Radiology 2008) for the size definition; remaining text is a curated project note
---
# Definition
A pulmonary nodule is a rounded or irregular opacity, well or poorly defined, measuring up to 3 cm in diameter.

# Radiographic appearance
A small focal opacity within the lung. Many small nodules are hard to see on a frontal radiograph because ribs, vessels and the heart overlap them.

# Confounders and mimics
Nipple shadows, bone islands, healed rib fractures, vessels seen end-on, skin lesions and external objects (ECG electrodes, buttons) can mimic nodules.

# Notes for this dataset and model
Nodule detection at 224 x 224 input resolution is difficult because downsampling from 1024 px removes fine detail; models usually score lower AUROC on Nodule than on large-pattern findings such as Effusion or Cardiomegaly. Missed small nodules are an expected failure mode.
