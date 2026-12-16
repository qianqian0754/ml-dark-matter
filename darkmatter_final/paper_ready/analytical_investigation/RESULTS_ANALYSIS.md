# Analytical baseline investigation

The existing additive model fits three signed annular corrections to the halo-mean linear density difference. Each uses three parameters, is applied at the native pixel radius including the corners, and floors the result at 10⁻⁶ × CDM. The candidate fits five parameters shared across cross-sections by variable projection on the log10 ratio of linear annular means, with equal projection, channel and ring weight. It uses nine fixed L-BFGS-B starts, applies one common multiplier per ring, and copies CDM outside 50 px. External halo mass is outside the single-CDM-map inference contract. [Coefficients and equivalence](coefficients.csv)

Candidate minus additive, 834 paired snapshot halos. Positive differences represent increased error.

| Metric | Difference | Relative | 95% interval |
|---|---|---|---|
| Log MAE (dex) | -0.0231641 | -19.56% | [-0.0240374, -0.0222818] |
| LF-MAE (dex) | -0.028099 | -29.19% | [-0.0290976, -0.0270976] |
| HF-MAE (dex) | +0.00189393 | +4.16% | [+0.00186485, +0.00192153] |
| Radial Change MAE (pp) | -4.56998 | -41.11% | [-4.73542, -4.41236] |
| Central Density Contrast MAE (pp) | -0.443489 | -4.91% | [-0.530376, -0.358808] |

The candidate is a stronger analytical comparator for the physical metrics and total log error in these development results. Its fixed radial response improves central contrast while retaining CDM small-scale texture, and its HF error is higher than the additive baseline. Compare with RF, U-Net and PADT-Net before author approval. The additive model remains the default. [All paired comparisons](paired_comparisons.csv)
