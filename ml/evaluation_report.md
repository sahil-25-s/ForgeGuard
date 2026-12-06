# Model evaluation (synthetic development data)

This is a synthetic development dataset created for the ForgeGuard AI academic prototype. It does not represent measurements obtained from a real industrial folder-gluer machine. Scores below are simulator scores. They are not evidence that the model detects real faults.

## Task

Predict `anomaly_type` from process measurements. `anomaly` is then 1 when the predicted type is not `NONE`.

Features are the sensor and state fields plus trailing 1-second and 15-second changes and short rolling statistics. Labels, `timestamp`, `jam_detected`, `alarm_code`, `downtime_seconds`, and `glue_level_percent` are withheld. Glue level is a smooth inventory trend in this simulator, so it marks when a scenario occurred rather than which fault is present.

Models:

- L2 logistic regression (scaled numeric inputs), a linear baseline
- Random forest
- Histogram gradient boosting

Selection rule: highest macro-averaged F1 on an episode holdout from `data/synthetic_folder_gluer_dataset.csv`. If two models are within 0.005 macro F1, the simpler one is kept (logistic regression, then random forest, then gradient boosting). The unseen draw is scored only after selection.

## Split

Whole scenarios are held out, stratified by `anomaly_type`, so adjacent seconds from the same fault block do not sit on both sides of the split. About 20% of episodes per class are held out. The first row of each machine-class run can remain in training when a class has only one episode.

| anomaly_type | train rows | holdout rows |
| --- | ---: | ---: |
| NONE | 15145 | 3455 |
| MOTOR_OVERLOAD | 966 | 234 |
| HIGH_VIBRATION | 830 | 250 |
| OVERHEATING | 888 | 192 |
| JAM | 894 | 186 |
| GLUE_ABNORMALITY | 736 | 224 |

Majority-class macro F1 on the holdout (always predict the training majority label): **0.144**.

## Holdout comparison

| model | accuracy | balanced accuracy | precision macro | recall macro | F1 macro | F1 weighted | binary precision | binary recall | binary F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.551 | 0.777 | 0.544 | 0.777 | 0.571 | 0.602 | 0.343 | 0.897 | 0.496 |
| random_forest (selected) | 0.809 | 0.648 | 0.756 | 0.648 | 0.694 | 0.822 | 0.605 | 0.610 | 0.608 |
| hist_gradient_boosting | 0.734 | 0.563 | 0.559 | 0.563 | 0.546 | 0.747 | 0.474 | 0.552 | 0.510 |

Selected model: **random_forest**.

Holdout classification report for the selected model:

```text
                  precision    recall  f1-score   support

            NONE      0.877     0.875     0.876      3455
  MOTOR_OVERLOAD      0.758     0.765     0.762       234
  HIGH_VIBRATION      0.995     0.768     0.867       250
     OVERHEATING      0.931     0.635     0.755       192
             JAM      0.975     0.844     0.905       186
GLUE_ABNORMALITY      0.000     0.000     0.000       224

        accuracy                          0.809      4541
       macro avg      0.756     0.648     0.694      4541
    weighted avg      0.841     0.809     0.822      4541

```

Holdout confusion matrix (rows are true labels):

| true \ predicted | NONE | MOTOR_OVERLOAD | HIGH_VIBRATION | OVERHEATING | JAM | GLUE_ABNORMALITY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NONE | 3022 | 44 | 1 | 9 | 4 | 375 |
| MOTOR_OVERLOAD | 55 | 179 | 0 | 0 | 0 | 0 |
| HIGH_VIBRATION | 58 | 0 | 192 | 0 | 0 | 0 |
| OVERHEATING | 67 | 3 | 0 | 122 | 0 | 0 |
| JAM | 19 | 10 | 0 | 0 | 157 | 0 |
| GLUE_ABNORMALITY | 224 | 0 | 0 | 0 | 0 | 0 |

Figure: `ml/figures/confusion_matrix_holdout.png`.

## Unseen synthetic draw

A second simulator run of 6,000 rows, seed 424242, starting 2026-04-06 08:00:00. It was not used to fit the models or to choose among them. It is still synthetic data from the same generator.

| metric | value |
| --- | ---: |
| accuracy | 0.732 |
| balanced accuracy | 0.719 |
| precision macro | 0.694 |
| recall macro | 0.719 |
| F1 macro | 0.655 |
| F1 weighted | 0.785 |
| binary anomaly precision | 0.487 |
| binary anomaly recall | 0.859 |
| binary anomaly F1 | 0.622 |

```text
                  precision    recall  f1-score   support

            NONE      0.947     0.737     0.829      4650
  MOTOR_OVERLOAD      0.690     0.810     0.745       300
  HIGH_VIBRATION      0.878     0.478     0.619       270
     OVERHEATING      0.589     0.611     0.600       270
             JAM      0.917     0.863     0.889       270
GLUE_ABNORMALITY      0.145     0.812     0.245       240

        accuracy                          0.732      6000
       macro avg      0.694     0.719     0.655      6000
    weighted avg      0.882     0.732     0.785      6000

```

| true \ predicted | NONE | MOTOR_OVERLOAD | HIGH_VIBRATION | OVERHEATING | JAM | GLUE_ABNORMALITY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NONE | 3428 | 46 | 13 | 102 | 21 | 1040 |
| MOTOR_OVERLOAD | 10 | 243 | 0 | 12 | 0 | 35 |
| HIGH_VIBRATION | 91 | 49 | 129 | 1 | 0 | 0 |
| OVERHEATING | 24 | 2 | 0 | 165 | 0 | 79 |
| JAM | 26 | 11 | 0 | 0 | 233 | 0 |
| GLUE_ABNORMALITY | 39 | 1 | 5 | 0 | 0 | 195 |

Figure: `ml/figures/confusion_matrix_unseen.png`.

## Features the selected model relied on

Importance is impurity importance for the tree models and mean absolute coefficient for logistic regression. It is a training-set diagnostic, not a causal ranking.

| feature | score |
| --- | ---: |
| `numeric__feeder_speed_mpm_d15` | 0.2810 |
| `numeric__vibration_g` | 0.1326 |
| `numeric__motor_temperature_c_d15` | 0.1242 |
| `numeric__motor_temperature_c_d1` | 0.0561 |
| `numeric__vibration_g_rm10` | 0.0506 |
| `numeric__glue_flow_ml_min` | 0.0380 |
| `numeric__motor_current_a_d15` | 0.0372 |
| `numeric__glue_temperature_c` | 0.0366 |
| `numeric__production_rate` | 0.0284 |
| `numeric__glue_temperature_c_d15` | 0.0268 |
| `numeric__motor_speed_rpm` | 0.0206 |
| `numeric__machine_temperature_c` | 0.0204 |

## Interface check

Live buffer prediction for the last row of a 40-sample SIM-FG-01 prefix matched the batch prediction (`NONE` vs `NONE`).

Batch training and the live buffer call `build_features` and `predict_frame`. A future MQTT payload that matches `INPUT_COLUMNS` can use the same path.

## Limits

Healthy heavy jobs, acceleration inrush, planned stops, and thermal recovery after a fault overlap the fault scenarios. Early seconds of a ramped fault still carry the fault label while the signals are close to healthy operation. That overlap is why accuracy is not a fixed-threshold exercise, and why a perfect score is not the goal.

Do not describe these scores as performance on a real folder-gluer or on real sensor attacks.
