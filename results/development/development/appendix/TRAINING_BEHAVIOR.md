# Training behavior

Fit curves use the recorded training objective. Monitor curves use their own metric and distinct fold. The neural spatial models publish epoch 30. Radial pretraining selects the lowest monitor ratio MSE. Earlier minima quantify monitor behavior for these fits. They leave open how much the model generalizes beyond this dataset.

- matched-unet · final monitor error was lower than epoch 1 in 5/5 available folds. The minimum preceded the final point with strictly lower error in 2/5 folds.
- padt-radial · final monitor error was lower than epoch 1 in 5/5 available folds. The minimum preceded the final point with strictly lower error in 1/5 folds.
- radial-expert · final monitor error was lower than epoch 1 in 0/5 available folds. The minimum preceded the final point with strictly lower error in 5/5 folds.

[Recorded values](training_summary.csv)

All 15 primary histories were available.
