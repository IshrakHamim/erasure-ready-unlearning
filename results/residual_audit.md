# Residual audit (src/audit_summary.py): 30 requests, seeds [0, 1, 2]

Mean over requests (± 95% CI). MIA = attack AUC, members = training images of the deleted class, non-members = its test images. relearn:k = test accuracy on the deleted class after fitting a fresh head on k labelled images of it (+100 per retained class) on the frozen representation.

| system | mia:maxprob | mia:neg_entropy | mia:sorted_prob_lr | mia:emb_lr | relearn:10 | relearn:100 |
|---|---|---|---|---|---|---|
| S0full (n=30) | 0.552 ± 0.008 | 0.552 ± 0.008 | 0.541 ± 0.007 | 0.547 ± 0.009 | 0.766 ± 0.045 | 0.894 ± 0.019 |
| oracle (n=30) | 0.501 ± 0.006 | 0.501 ± 0.006 | 0.498 ± 0.005 | 0.500 ± 0.006 | 0.040 ± 0.012 | 0.520 ± 0.027 |
| S6 (n=30) | 0.461 ± 0.007 | 0.458 ± 0.007 | 0.537 ± 0.009 | 0.540 ± 0.010 | 0.665 ± 0.058 | 0.865 ± 0.021 |
| S3 (n=30) | 0.505 ± 0.006 | 0.506 ± 0.005 | 0.494 ± 0.005 | 0.496 ± 0.006 | 0.019 ± 0.007 | 0.488 ± 0.024 |
| S3scr (n=14) | 0.506 ± 0.011 | 0.507 ± 0.010 | 0.498 ± 0.007 | 0.499 ± 0.010 | 0.015 ± 0.009 | 0.484 ± 0.037 |
| gate_S4 (n=30) | – | – | – | 0.514 ± 0.008 | 0.001 ± 0.002 | 0.381 ± 0.051 |
| gate_S3 (n=30) | – | – | – | 0.499 ± 0.006 | 0.002 ± 0.001 | 0.336 ± 0.038 |

## Paired difference vs the exact reference (system − reference; count where system > reference)

| system − ref | mia:maxprob | mia:neg_entropy | mia:sorted_prob_lr | mia:emb_lr | relearn:10 | relearn:100 |
|---|---|---|---|---|---|---|
| S0full − oracle | +0.051 (28/30) | +0.051 (26/30) | +0.043 (28/30) | +0.047 (29/30) | +0.726 (30/30) | +0.374 (30/30) |
| S6 − oracle | -0.041 (1/30) | -0.043 (2/30) | +0.039 (28/30) | +0.040 (28/30) | +0.624 (30/30) | +0.345 (30/30) |
| S3 − S3scr | +0.000 (0/14) | +0.000 (0/14) | +0.000 (0/14) | +0.000 (0/14) | +0.000 (0/14) | +0.000 (0/14) |
| gate_S4 − gate_S3 | – | – | – | +0.015 (23/30) | -0.000 (5/30) | +0.045 (20/30) |

## Linear CKA on the deleted class's test images (retained-class images as control)

| pair | forget_test | retain_test |
|---|---|---|
| S6|oracle | 0.2309 ± 0.0410 | 0.8529 ± 0.0070 |
| S0full|oracle | 0.1380 ± 0.0295 | 0.8500 ± 0.0077 |
| S6|S0full | 0.9142 ± 0.0162 | 0.9829 ± 0.0018 |
| gate_S4|gate_S3 | 0.6380 ± 0.0204 | 0.8915 ± 0.0050 |
| S3|S3scr | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| oracle seed a vs oracle seed b (noise floor, 30 pairs) | 0.5854 ± 0.0232 | – |

S3 vs scratch embeddings bitwise identical: 14/14 requests.
S6 re-run vs reported S6 test predictions: mean agreement 1.0000, identical in 30/30.
Oracle re-runs vs run_s0 (25-27 Nov) test predictions: identical in 30/30, min agreement 1.0000.
