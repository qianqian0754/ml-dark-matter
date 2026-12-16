# Development results

| Method | Log MAE (dex) | LF-MAE (dex) | HF-MAE (dex) | Radial Change MAE (pp) | Central Density Contrast MAE (pp) |
|---|---|---|---|---|---|
| Identity | 0.0953 | 0.0682 | 0.0474 | 6.911 | 11.702 |
| Simple Function | 0.1184 | 0.0963 | 0.0455 | 11.116 | 9.036 |
| Random Forest | 0.0770 | 0.0595 | 0.0344 | 6.332 | 8.653 |
| U-Net | 0.0740 | 0.0586 | 0.0322 | 7.566 | 8.877 |
| PADT-Net | 0.0768 | 0.0594 | 0.0342 | 6.186 | 8.773 |

## Learned and analytical predictions

All three learned methods have lower errors than Simple Function on all five scores. Simple Function has Log MAE 0.1184 dex and Radial Change MAE 11.116 pp. It improves on Identity in HF-MAE and CC-MAE, with higher Log, LF and radial errors. PADT reduces Log MAE by 35.1% and radial error by 44.3% relative to Simple Function.

## Spatial reconstruction and radial fidelity

U-Net has the lowest Log, LF and HF errors (0.0740, 0.0586 and 0.0322 dex). PADT has the lowest radial error at 6.186 pp. Its change versus U-Net is -1.380 [-1.451, -1.308] pp (18.2% lower), and versus RF it is -0.146 [-0.189, -0.104] pp. Its HF-MAE is 6.36% higher than U-Net. That exceeds the earlier 5% reconstruction ceiling. No PADT variant met all earlier balanced guardrails at 1%, 3% or 5%.

## Central physical response

Mean central reductions for PADT versus truth at 0.1, 0.3 and 1.0 cm²/g are 4.69 vs 4.61, 10.70 vs 10.60, 21.82 vs 21.70 pp. RF has the lowest individual-halo CC-MAE (8.653 pp), followed by PADT (8.773 pp). PADT minus RF CC-MAE is 0.120 [0.008, 0.226] pp. The paired PADT minus U-Net CC-MAE interval includes zero.

## PADT components and training objectives

The radial expert changes radial MAE by -0.642 [-0.679, -0.606] pp versus the prior. Adaptive detail changes HF-MAE by -0.0031 [-0.0032, -0.0031] dex versus fixed detail. At the same architecture, adding radial supervision changes radial MAE by -1.441 [-1.501, -1.380] pp. At the strongest TV weight, radial error is higher than without TV. Reducing reconstruction weight can preserve or improve radial error while making pixel reconstruction worse. These patterns are consistent with objective trade-offs. The comparisons do not isolate a causal relationship to three-dimensional substructure.

## Limitations

- All scores are development out-of-fold estimates. Historical CDM/SIDM0.1 exploratory metrics covered all 624 projections in the current internal held-out partition. At z=0, 31 current held-out halos were in the earlier formal development/refit set and another 15 had been scored. The frozen all-redshift fits use development rows only.
- Simple Function and Random Forest fit four development folds. The neural models fit three plus a separate monitor and use fixed epoch-30 forecasts. PADT adds radial pretraining and transfer. Intervals condition on the existing fitted models and snapshot halo grouping. Cross-redshift lineage and seed sensitivity remain unquantified.
- A Gaussian high-pass residual measures reconstruction at a fixed projected pixel scale. Central contrast can cancel a common reduction bias. Population mean response agreement does not establish per-halo accuracy.

[Benchmark values](benchmark.csv) · [Architecture results](architecture_ablation.csv) · [Loss results](loss_ablation.csv)
