# Training behavior

Fit curves use the recorded training objective. Monitor curves use their own metric and distinct fold. The neural spatial models publish epoch 30. Radial pretraining selects the lowest monitor ratio MSE. Earlier minima quantify monitor behavior for these fits. They leave open how much the model generalizes beyond this dataset.

- matched-unet · final monitor error was lower than epoch 1 in 4/4 available folds. The minimum preceded the final point with strictly lower error in 2/4 folds.
- padt-radial · final monitor error was lower than epoch 1 in 4/4 available folds. The minimum preceded the final point with strictly lower error in 1/4 folds.
- radial-expert · final monitor error was lower than epoch 1 in 0/4 available folds. The minimum preceded the final point with strictly lower error in 4/4 folds.

[Recorded values](training_summary.csv)

Unavailable histories: matched-unet fold 0, padt-radial fold 0, radial-expert fold 0.
