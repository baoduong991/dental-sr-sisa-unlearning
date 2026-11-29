# Radiograph-clustered statistical analysis

Input: original/bicubic_x4/proposed_sr test NPZ; 6 radiographs, 162 retained crops; forgotten class 8 excluded.

Paired cluster bootstrap: 12000 draws with replacement of 6 radiographs, seed 20261121. Percentile 95% CI. All crops within a radiograph resampled together.
Exact paired cluster randomization: 2^6=64 swaps of whole-radiograph method predictions; two-sided p-values. Exploratory; no multiplicity correction.
Macro-F1 computed on fixed 7 retained labels, zero_division=0.

## Confidence intervals

| kind              | method_a    | method_b   | metric   |   estimate |   ci_low |   ci_high |   bootstrap_replicates |   clusters |
|:------------------|:------------|:-----------|:---------|-----------:|---------:|----------:|-----------------------:|-----------:|
| method            | original    |            | accuracy |     0.2346 |   0.2099 |    0.2611 |                  12000 |          6 |
| method            | original    |            | macro_f1 |     0.2272 |   0.1810 |    0.2636 |                  12000 |          6 |
| method            | bicubic_x4  |            | accuracy |     0.2654 |   0.2195 |    0.3125 |                  12000 |          6 |
| method            | bicubic_x4  |            | macro_f1 |     0.2747 |   0.2104 |    0.3183 |                  12000 |          6 |
| method            | proposed_sr |            | accuracy |     0.2284 |   0.1646 |    0.3036 |                  12000 |          6 |
| method            | proposed_sr |            | macro_f1 |     0.2265 |   0.1402 |    0.3122 |                  12000 |          6 |
| paired_difference | bicubic_x4  | original   | accuracy |     0.0309 |   0.0000 |    0.0617 |                  12000 |          6 |
| paired_difference | bicubic_x4  | original   | macro_f1 |     0.0474 |   0.0108 |    0.0703 |                  12000 |          6 |
| paired_difference | proposed_sr | original   | accuracy |    -0.0062 |  -0.0629 |    0.0606 |                  12000 |          6 |
| paired_difference | proposed_sr | original   | macro_f1 |    -0.0008 |  -0.0724 |    0.0742 |                  12000 |          6 |
| paired_difference | proposed_sr | bicubic_x4 | accuracy |    -0.0370 |  -0.1118 |    0.0370 |                  12000 |          6 |
| paired_difference | proposed_sr | bicubic_x4 | macro_f1 |    -0.0482 |  -0.1284 |    0.0342 |                  12000 |          6 |

## Paired tests

| method_a    | method_b   | metric   |   observed_difference |   exact_two_sided_p |   permutations | test                                                    |
|:------------|:-----------|:---------|----------------------:|--------------------:|---------------:|:--------------------------------------------------------|
| bicubic_x4  | original   | accuracy |                0.0309 |              0.2500 |             64 | paired radiograph-cluster prediction-swap randomization |
| bicubic_x4  | original   | macro_f1 |                0.0474 |              0.0625 |             64 | paired radiograph-cluster prediction-swap randomization |
| proposed_sr | original   | accuracy |               -0.0062 |              1.0000 |             64 | paired radiograph-cluster prediction-swap randomization |
| proposed_sr | original   | macro_f1 |               -0.0008 |              0.9375 |             64 | paired radiograph-cluster prediction-swap randomization |
| proposed_sr | bicubic_x4 | accuracy |               -0.0370 |              0.5000 |             64 | paired radiograph-cluster prediction-swap randomization |
| proposed_sr | bicubic_x4 | macro_f1 |               -0.0482 |              0.3125 |             64 | paired radiograph-cluster prediction-swap randomization |

## Limitations

- Only 6 radiographs; intervals and p-values have low resolution and may be unstable.
- The six images are treated as independent clusters, but source/patient independence has not been established.
- These are within-test uncertainty estimates, not an external generalization guarantee.
- No multiple-comparison correction; no significant superiority should be claimed without further validation.
- 95% percentile cluster bootstrap may under-cover with six clusters.
- The test is exploratory and does not establish equivalence or noninferiority.