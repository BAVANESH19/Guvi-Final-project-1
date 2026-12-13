---
id: dataset_caveats
title: NIH ChestX-ray14 dataset facts and caveats
source: Wang X. et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks", CVPR 2017; NIH Clinical Center dataset README (2017); Oakden-Rayner L., "Exploring large-scale public medical image datasets", Academic Radiology 2020
---
# What the dataset contains
NIH ChestX-ray14 contains 112,120 frontal chest radiographs from 30,805 unique patients, released by the NIH Clinical Center. Images are provided as 1024 x 1024 8-bit PNG files with metadata (age, sex, view position, follow-up number).

# How labels were made
The 14 disease labels were not drawn by radiologists on the images. They were text-mined from the radiology reports using natural language processing. The dataset authors estimated label accuracy above 90%, but labels still contain errors and uncertainty, and "No Finding" means only that none of the 14 terms was extracted, not that the image is normal.

# Independent review of label quality
An independent visual review by a radiologist (Oakden-Rayner) reported that for several classes the labels agreed with the images less well than the headline estimate suggested, and that some classes are dominated by images with treatment devices, such as chest drains in Pneumothorax images. Models trained on these labels can therefore learn report and device patterns rather than the disease itself.

# Patients with many images
Many patients have several follow-up radiographs. Splitting by image instead of by patient leaks the same patient into training and test sets and inflates scores. This project splits by patient.

# Population and acquisition
Images come from one hospital system and include both PA and AP (often portable, sicker patients) views. Performance can drop on data from other hospitals, scanners or patient populations (distribution shift).
