# Assignment coverage

The report follows the assignment's content requirements while using the team's requested writing style. The latest version is the Google Doc linked in README.md. The original template's numbering skips a section; this report uses consecutive section numbers.

| Assignment requirement | Location and evidence |
| --- | --- |
| Project overview (10 points) | Section 1: task, usefulness, main learning goal, DeBiasLens background, three ideas, and main findings; evaluation design follows in section 3 |
| Ideas (10 points) | Section 2: SAE training, label-based feature discovery, and controlled ablation; rationale, implementation, trade-offs and citations |
| Experimental setup (10 points) | Section 3: frozen models, layer counts, SAE architecture, data counts, sample sizes, training budget/time, optimizer and hyperparameters, metric definitions and formulas |
| Results (40 points) | Section 4: four native tables for baselines, reconstruction, threshold comparisons and interventions; generated-answer search results and their limitations |
| Analysis and discussion (25 points) | Section 5: three named hypotheses, source inputs, outputs/statistics and actual wording changes; observed failures, limitations and next steps |
| Code and demo (5 points) | Section 6 and docs/report/README.md: GitHub URL, from-scratch provenance with ChatGPT assistance, function map, commands, data sources, dependencies, prompts and local trained checkpoint package |
| Learning outcomes | Section 7: SAE learning from an NLP-course starting point, changed expectations and lessons from controls and example analysis |
| Contributions | Section 8: proposed equal allocation; actual member names and attribution require confirmation |
| Length | Approximately six pages; checked through PDF export |

## Items that remain explicit

- Public data was used to develop prompts and thresholds. No private-test result is claimed; the private split remains reserved.
- The model is a standard ReLU SAE, not a Matryoshka SAE. Matryoshka training is proposed future work.
- The prepared checkpoint package is local. The Drive upload awaits explicit authorization after automatic approval review rejected the external weight export. No download link is claimed.
- Contributions are a proposed allocation, not verified historical attribution; member names remain placeholders.
- Metric formulas are present as text. The current Docs connection cannot insert native equation-editor objects.
