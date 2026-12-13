---
id: label_infiltration
title: Infiltration
label: Infiltration
source: Curated project note; the Fleischner Society Glossary (Hansell et al., Radiology 2008) discusses "infiltrate" as a controversial, non-specific term
---
# Definition
"Infiltration" (or "infiltrate") is a non-specific descriptive term for an ill-defined area of increased lung opacity. Thoracic imaging glossaries discourage it because it does not say what fills the lung (fluid, pus, cells, blood) and is used inconsistently.

# Radiographic appearance
Patchy or hazy opacity of variable extent without a specific pattern.

# Confounders and mimics
Infiltration overlaps heavily with Consolidation, Pneumonia, Edema and Atelectasis, which may all be described as "infiltrate" in reports.

# Notes for this dataset and model
Infiltration is the most frequent positive label in ChestX-ray14 but is regarded as one of the noisiest, because it depends on report wording. Models typically reach their lowest or near-lowest AUROC on it. A high Infiltration score should be read as "non-specific opacity pattern", not as a specific disease.
