# Reference audit (P4.6) — every citation in paper/refs.bib

Status: **V** = title/authors/venue/year confirmed by web search (date); **K** = canonical paper, details checked against
the original PDF's reference or our own PDF copy. Re-check page numbers before the freeze.

| Key | What it supports in the paper | Status | Source |
|---|---|---|---|
| bourtoule2021sisa | SISA design (shard/isolate/slice/aggregate) | K (PDF in papers/) | arXiv:1912.03817; IEEE S&P 2021 pp.141–159 |
| yan2022arcane | ARCANE design, Eq. (1), aggregation, experiment settings | K (PDF in papers/) | doi:10.24963/ijcai.2022/556 |
| thudi2022auditable | unlearning auditable only via the algorithm | V 24 Nov | USENIX Security 2022 pp.4007–4022 |
| mahi2026sisa | our original system | K | arXiv:2604.27804 |
| krizhevsky2009cifar | CIFAR-10 | K | U. Toronto tech report 2009 |
| he2016resnet | ResNet-20 trunk | K | CVPR 2016 pp.770–778 |
| yeom2018privacy | confidence/loss MIA recipe | K | IEEE CSF 2018 pp.268–282 |
| shokri2017membership | membership inference | K | IEEE S&P 2017 pp.3–18 |
| cao2015forget | first systems framing of forgetting | V 24 Nov | IEEE S&P 2015 pp.463–480 |
| chen2022graph | GraphEraser, learned aggregation | V 24 Nov | doi:10.1145/3548606.3559352 |
| chen2022rec | RecEraser, adaptive aggregation | V 24 Nov | doi:10.1145/3485447.3511997 |
| su2023knot | KNOT clustered federated unlearning | V 24 Nov | doi:10.1109/INFOCOM53939.2023.10229075 |
| schelter2021hedgecut | low-latency unlearning as a system requirement | V 24 Nov | doi:10.1145/3448016.3457239 |
| schelter2020amnesia | decremental updates for fast forgetting | V 25 Nov | https://www.cidrdb.org/cidr2020/papers/p32-schelter-cidr20.pdf |
| shastri2020gdpr | GDPR → system capabilities, overhead | V 24 Nov | doi:10.14778/3384345.3384354 |
| chen2021jeopardize | unlearning can leak via before/after comparison | V 24 Nov | doi:10.1145/3460120.3484756 |
| graves2021amnesiac | approximate unlearning (amnesiac) | V 25 Nov | doi:10.1609/aaai.v35i13.17371 |
| kurmanji2023scrub | SCRUB | V 25 Nov | NeurIPS 2023; arXiv:2302.09880 |
| fan2024salun | SalUn (correct name; the original paper miscited it as "GBAU") | V 25 Nov | ICLR 2024; arXiv:2310.12508 |
| ruff2018deep | Deep SVDD: bias-free network to avoid hypersphere collapse (S5 remedy) | V 25 Nov | PMLR 80:4393–4402, https://proceedings.mlr.press/v80/ruff18a.html |
| golatkar2020eternal | weight scrubbing (pages differ between sources: omitted) | V 25 Nov | CVPR 2020 open access |
| mokhov2018build | store rebuilds only invalidated components, as build systems do (architecture.tex, store subsection; O5) | V 30 Nov + Crossref re-check 1 Dec | doi:10.1145/3236774; PACMPL 2(ICFP), 2018, pp. 1–29 |
| dukler2023safe | SAFE shard graphs: accuracy vs forgetting cost of shard design (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1109/ICCV51070.2023.01569; ICCV 2023 pp. 17062–17072 |
| chowdhury2025s3t | S3T: sequential slices + PEFT layers, exact unlearning (related, 2 Dec) | V 2 Dec | ICLR 2025; arXiv:2406.16257 |
| hu2024eraser | ERASER: serving-aware unlearning design space in MLaaS (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1145/3658644.3670398; CCS 2024 pp. 3883–3897 |
| schelter2024snapcase | Snapcase: model as materialised view over training data (related, 2 Dec) | V 2 Dec (Crossref; Crossref title misspells "Snarcase", paper says Snapcase) | doi:10.14778/3685800.3685853; PVLDB 17(12) pp. 4273–4276 |
| chen2023boundary | Boundary Unlearning: class-level approximate unlearning (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1109/CVPR52729.2023.00750; CVPR 2023 pp. 7766–7775 |
| eisenhofer2025verifiable | cryptographic proofs of unlearning (related, 2 Dec) | V 2 Dec (dblp; Crossref re-check) | IEEE SaTML 2025 pp. 479–496, doi:10.1109/SaTML64287.2025.00033; arXiv:2210.09126 |
| ebrahimpour2026leakage | class-unlearning evaluations miss leakage via remaining classes (related, 2 Dec) | V 2 Dec | ICML 2026, PMLR 306:27569–27593 |
| ding2026ease | concurrent: efficient unlearning vs early-stopped retrain control (related, 2 Dec) | V 2 Dec (preprint, not peer reviewed). The paper is on federated multimodal unlearning; the cited point is its App. D "Compute-Matched Retrain Comparison" (retrain early-stopped at 25/50/75% of rounds vs. the method), checked in the PDF 2 Dec | arXiv:2605.00733 (May 2026) |

Independent re-check of the 8 refs added 2 Dec (shift session, 2 Dec 03:30): Crossref (SAFE, ERASER, Snapcase, Boundary,
Eisenhofer), PMLR v306 listing + abstract (Ebrahimpour-Boroojeny), OpenReview venue "ICLR 2025 Poster" (S3T), arXiv API +
PDF (EASE). Titles, authors, venues, pages match refs.bib; each sentence in related.tex matches the source's abstract.
30/30 entries cited.

Not cited (unverified or unnecessary): Polyzotis et al. SIGMOD Record 2018; Clipper; sparsely-gated MoE; CheckFreq.

Other O5 candidate, verified 30 Nov via Crossref API, NOT in refs.bib (mokhov2018build was added 1 Dec, 22/22 cited):
| mokhov2020buildjfp | extended version | V 30 Nov | Mokhov, Mitchell, Peyton Jones, "Build systems à la carte: Theory and practice", J. Funct. Program. 30, e11, 2020, doi:10.1017/S0956796820000088 |

Added 4 Dec (Stanford agentic-review follow-up), verified via the arXiv API (titles, authors, dates, abstracts) and PMLR:
| guo2020certified | certified removal: statistical indistinguishability instead of exactness (related, approximate) | V 4 Dec (PMLR v119 page + arXiv 1911.03030 "Accepted to ICML 2020") | PMLR 119:3832–3842 |
| cosma2026ruler | representation-level verification; M2 oracle-comparative, M4 oracle-free (related + V&V) | V 4 Dec (arXiv API, abstract) — preprint | arXiv:2605.27569 (May 2026) |
| dehghani2026sfra | source-free class relearning audit (head-only recovery of a forgotten class) (related + V&V) | V 4 Dec (arXiv API, abstract) — preprint | arXiv:2609.02018 (Sep 2026) |
| sk2026idsisa | influence-guided SISA partitioning that concentrates forget requests in few shards (related, placement) | V 4 Dec (arXiv API, abstract) — preprint, submitted to IEEE | arXiv:2611.06519 (Nov 2026) |
Our relearning test is few-shot (k labelled images of the class), not SFRA's source-free variant; the text says "in the spirit of".

4 Dec: KNOT (su2023knot) no longer cited (cut for space; kept in refs.bib). 33 of 34 entries cited. IEEEtran BST control
entry (not a reference) added at the top of refs.bib: references with more than six authors show "et al." (4 refs).

## Added 4 Dec 2026 (Stanford review 2, ICML framing) — verified by web search the same day
- quan2025purge — "Efficient Verified Unlearning for Distillation" (PURGE), Quan, Li, Montana; NeurIPS 2025 poster 116015; arXiv:2503.22539 (arXiv title "Efficient Verified Machine Unlearning For Distillation"). SISA for teacher-student ensembles with constituent mapping; exact guarantees inherited from SISA.
- koloskova2025certified — "Certified Unlearning for Neural Networks", Koloskova, Allouah, Jha, Guerraoui, Koyejo; ICML 2025, PMLR 267 (proceedings.mlr.press/v267/koloskova25a); arXiv:2506.06985. Noisy fine-tuning on retain data, privacy amplification by iteration, non-convex.
- carlini2022lira — "Membership Inference Attacks From First Principles", Carlini et al., IEEE S&P 2022, pp. 1897-1914 (LiRA; we use its offline variant with a global variance).
- golan2018geometric — "Deep Anomaly Detection Using Geometric Transformations", Golan & El-Yaniv, NeurIPS 2018 (proceedings.neurips.cc hash 5e62d03a...).
- hendrycks2019selfsup — "Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty", Hendrycks, Mazeika, Kadavath, Song, NeurIPS 2019 (proceedings.neurips.cc hash a2b15837...).

## Added 7 Dec 2026 (Stanford review 3) — verified by web search the same day unless noted
- hayes2024inexact — Hayes, Shumailov, Triantafillou, Khalifa, Papernot, arXiv:2403.01218 (per-example U-MIAs; venue not confirmed -> cited as arXiv).
- cadet2024deepunlearn — Cadet, Borovykh, Malekzadeh, Ahmadi-Abhari, Haddadi, arXiv:2410.01276 (v2 title "...for Image Classification").
- kim2026truly — Kim, Cha, Kim, "Are We Truly Forgetting?...", arXiv:2503.06991; accepted to Eng. Appl. of AI vol. 167 (2026), per arXiv journal-ref.
- singh2022swag — SWAG, CVPR 2022 (torchvision weights IMAGENET1K_SWAG_LINEAR_V1 cite this paper); well-known, not re-searched.
- dosovitskiy2021vit — ViT, ICLR 2021; well-known, not re-searched.
- liu2020energy — energy-based OOD detection, NeurIPS 2020; well-known, not re-searched.
- cosma2026ruler details re-read 7 Dec: Cosma & Finke, WIPE-OUT @ ECML PKDD 2026; M2/M4 definitions used in src/audit_ruler.py.

## 7 Dec 2026 (overnight) — citation set after the review-3 integration
- Verified by web search 7 Dec: singh2022swag (CVF open access + mlanthology: CVPR 2022, pp. 804-814, doi 10.1109/CVPR52688.2022.00088; pages added to refs.bib); liu2020energy (NeurIPS 2020 poster 17313, arXiv:2010.03759, same four authors).
- Now cited: singh2022swag (frozen ViT-B/16 SWAG backbone, Sec. VI-F), liu2020energy (energy routing, Sec. VI-F), koloskova2025certified (noisy FT, Sec. VI-C), cosma2026ruler (M4, Sec. VI-C).
- No longer cited (kept in refs.bib, not printed): cadet2024deepunlearn, kim2026truly, hendrycks2019selfsup, dosovitskiy2021vit, su2023knot — removed for the 8-page limit; each was a secondary citation next to a kept one.
- Printed reference list: 40 entries; every \cite key resolves (no '?' in the PDF).
