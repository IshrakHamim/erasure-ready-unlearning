# Reference-model MIA (src/audit_lira.py)

AUC, members = 1000 training images of the deleted class, non-members = its 1000 test images; mean +- 95% CI over requests. 'global' = max-probability threshold (the paper's attack, no calibration); 'reference' = per-image calibrated against models trained without the class at the other two seeds.

| target | references | n | global AUC | reference AUC | directed reference AUC |
|---|---|---|---|---|---|
| S0full | oracle (other seeds) | 30 | 0.552 ± 0.008 | 0.537 ± 0.008 | 0.535 ± 0.009 |
| oracle | oracle (other seeds) | 30 | 0.501 ± 0.006 | 0.500 ± 0.005 | 0.490 ± 0.003 |
| S6 | oracle (other seeds) | 30 | 0.461 ± 0.007 | 0.459 ± 0.006 | 0.541 ± 0.006 |
| S3 | S3 (other seeds) | 30 | 0.505 ± 0.006 | 0.500 ± 0.005 | 0.489 ± 0.004 |
| S4 | S3 (other seeds) | 30 | 0.506 ± 0.005 | 0.501 ± 0.005 | 0.495 ± 0.005 |

Paired S6 − oracle (directed reference AUC): +0.051, higher in 30/30

Paired S4 − S3 (directed reference AUC): +0.007, higher in 26/30

Paired S0full − oracle (directed reference AUC): +0.046, higher in 27/30
