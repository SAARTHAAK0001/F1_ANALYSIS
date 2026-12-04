F1 MODEL AUDIT - FIRST CORRECTED RUN
====================================

Included:
- Model_training_leakage_controlled.py
- F1_PowerBI_Master_Dataset.csv (input snapshot supplied for this audit)
- F1_PowerBI_Holdout_Predictions.csv (2022-2025 holdout predictions)
- model_metrics.csv (validation and final test metrics)
- models/points_finish_classifier.joblib
- models/finish_position_regressor.joblib

Run:
  pip install pandas numpy scikit-learn joblib
  python Model_training_leakage_controlled.py

The script expects F1_PowerBI_Master_Dataset.csv beside it and writes the
prediction CSV, metrics CSV, and model files beside the script.

Evaluation design:
- Train: 2000-2018
- Validation: 2019-2021 (select classification model by ROC-AUC)
- Final test: 2022-2025
- Final test is not used to select the classifier.

Predictors retained:
- grid_position, quali_gap_to_pole_sec, driver_age
- air_temp_c, track_temp_c, track_length_km
- constructor_tier, circuit_type, weather, primary_tire

Excluded from model predictors:
- pit_stop_count, avg_pit_duration_sec, pit_efficiency_delta
- driver_circuit_avg_points, constructor_dnf_rate
- all outcome/target/prediction columns

Important caveats:
1. The uploaded source does not include Cleaned_F1_Dataset.csv. This audit uses
   the uploaded F1_PowerBI_Master_Dataset.csv as the data source, but only
   uses the explicit predictor and target columns above.
2. Before treating this as a true pre-race predictor, confirm that air_temp_c,
   track_temp_c, weather and primary_tire are values known before the prediction
   timestamp. If any are recorded during/after the race, they must be removed
   or replaced with pre-race forecast/planned values.
3. finish_position_imputed assigns 20 to DNF entries. Regression metrics
   therefore measure error against this project's imputed target, not only
   against classified finishing positions.
4. Classification predicts whether a driver finishes in the points (top 10
   according to the project's points_finish target). It does not directly
   predict exact points scored.
5. Predictions are historical holdout estimates for seasons 2022-2025, not
   live predictions for an upcoming race.
