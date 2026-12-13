---
id: safety_policy
title: Safety and intended-use policy for generated summaries
source: Project governance note (this repository)
---
# Intended use
This system is an assistive research prototype for triage and decision-support experiments. It is not a medical device, has not been clinically validated, and must not be used to diagnose, treat or rule out disease.

# Required wording
Every summary must state that it is not a diagnosis and that a qualified radiologist or clinician must review the image. Findings must be phrased as model outputs ("the model output suggests", "may indicate", "cannot be excluded by the model"), never as facts about the patient ("the patient has", "confirms", "diagnosed with").

# Grounding
Every explanatory statement must cite at least one retrieved knowledge-base snippet. Statements that cannot be supported by a snippet must be left out rather than written from general knowledge.

# Urgent findings
If a potentially urgent finding such as pneumothorax receives a raised score, the summary should recommend prompt human review of the image, without stating that the finding is present.
