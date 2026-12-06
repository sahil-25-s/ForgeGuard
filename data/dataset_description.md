# Synthetic folder-gluer development dataset

This is a synthetic development dataset created for the ForgeGuard AI academic prototype. It does not represent measurements obtained from a real industrial folder-gluer machine.

It is not a recording from Care Pack, Chengyuan, or any other factory. No value in `synthetic_folder_gluer_dataset.csv` was measured on a physical folder-gluer. The file exists so the machine-learning pipeline can be built and tested before real machine data is available.

## What was generated

- Records: **24,000**
- Sample period: 1 second
- Random seed: 42
- Machines: `SIM-FG-01` and `SIM-FG-02` (simulator identities, not plant asset numbers)
- Abnormal rows (`anomaly = 1`): **5,400** (22.50%)
- Normal rows (`anomaly = 0`): **18,600** (77.50%)

The mix is intentionally unbalanced, about three normal rows for every abnormal row. Abnormal rows are spread across several scenario types rather than one generic fault flag.

### Counts by fault_type

| fault_type | rows | share |
| --- | ---: | ---: |
| NORMAL | 18600 | 77.50% |
| MOTOR_OVERLOAD | 1200 | 5.00% |
| HIGH_VIBRATION | 1080 | 4.50% |
| OVERHEATING | 1080 | 4.50% |
| JAM | 1080 | 4.50% |
| GLUE_SYSTEM | 960 | 4.00% |

### Counts by anomaly_type

`fault_type` and `anomaly_type` use different names for the glue scenario, matching the project field list.

| anomaly_type | rows | share |
| --- | ---: | ---: |
| NONE | 18600 | 77.50% |
| MOTOR_OVERLOAD | 1200 | 5.00% |
| HIGH_VIBRATION | 1080 | 4.50% |
| OVERHEATING | 1080 | 4.50% |
| JAM | 1080 | 4.50% |
| GLUE_ABNORMALITY | 960 | 4.00% |

### Machines

| machine_id | rows | first timestamp | last timestamp |
| --- | ---: | --- | --- |
| SIM-FG-01 | 11462 | 2026-03-02 08:00:00 | 2026-03-02 11:11:01 |
| SIM-FG-02 | 12538 | 2026-03-02 08:00:01 | 2026-03-02 11:28:58 |

## How the series was built

Rows are not drawn independently. Each machine has a continuous clock. A scenario runs for a contiguous block of seconds, then the next scenario continues from the same motor temperature, glue level, and speed. Normal production blocks sit between fault blocks.

Within a block the simulator keeps a small internal state:

- Motor speed lags the commanded speed.
- Motor current rises with speed and with a slowly changing load.
- Motor temperature and machine temperature move through a thermal lag, so they rise and fall over minutes.
- Feeder speed tracks motor speed through a fixed simulator gear ratio, and belt speed tracks the feeder with a small slip.
- Box feed rate and production rate follow feeder speed and a job efficiency.
- Glue temperature and glue pressure follow setpoints. Glue flow follows production rate and pressure, except in a clog scenario where pressure rises while flow falls.
- Glue level falls while the line is producing and steps upward on a simulated refill.
- Sensor noise and short normal transients are included: acceleration inrush, brief belt slip, planned stops, and nuisance alarms.

Fault magnitude follows a smooth ramp and a random peak, so the start of a fault block overlaps healthy operation. After a fault block ends, temperature and glue temperature recover during the next normal block. Those recovery rows stay labeled `NORMAL`. A single fixed threshold on temperature or current is therefore a weak rule.

Startup from a standstill, planned changeovers (`machine_state = STOPPED`, `downtime_seconds` increasing, `anomaly = 0`), and heavy-but-healthy jobs are included so a stop or a high current is not automatically an anomaly.

## Scenario notes

These are simulator behaviors used to create labels. They are not a claim about a particular installed machine.

| Scenario | fault_type | anomaly_type | Behavior in the simulator |
| --- | --- | --- | --- |
| Healthy production | NORMAL | NONE | Speed, current, temperature, vibration, glue, and production stay coupled. Downtime is zero while the line is running. `alarm_code` is usually 0. |
| Motor overload | MOTOR_OVERLOAD | MOTOR_OVERLOAD | Load and current rise, speed slips down, vibration rises modestly, production eases down, motor temperature follows the higher current with a lag. |
| Excessive vibration | HIGH_VIBRATION | HIGH_VIBRATION | Vibration climbs and wanders, with smaller current and speed disturbances. |
| Overheating | OVERHEATING | OVERHEATING | Cooling is degraded, so motor and machine temperature climb. A severe block can end in a protective stop. |
| Feeder jam | JAM | JAM | Feeder and belt slow relative to the motor, production drops, current rises, `jam_detected` becomes 1 after a delay, and downtime accumulates. |
| Glue system | GLUE_SYSTEM | GLUE_ABNORMALITY | One of: glue cooling, glue overheating, low pressure, or a clog (pressure up, flow down). The drift is gradual. |

## Fields

| Field | Unit or values | Role |
| --- | --- | --- |
| timestamp | `YYYY-MM-DD HH:MM:SS` | Sample time. The two lines run in parallel. |
| machine_id | `SIM-FG-01`, `SIM-FG-02` | Simulator line id. |
| machine_state | STARTING, RUNNING, IDLE, STOPPED, FAULT | Operating state. `FAULT` is only a protective stop. Most abnormal rows remain `RUNNING`. |
| motor_speed_rpm | rpm | Main-drive speed. |
| motor_current_a | A | Drive current. |
| motor_temperature_c | °C | Motor temperature. |
| machine_temperature_c | °C | Frame / section temperature, slower than the motor. |
| vibration_g | g | Vibration magnitude. |
| feeder_speed_mpm | m/min | Feeder speed. |
| belt_speed_mpm | m/min | Transport belt speed. |
| glue_temperature_c | °C | Glue temperature. |
| glue_pressure_bar | bar | Glue pressure. |
| glue_flow_ml_min | ml/min | Glue flow. |
| glue_level_percent | % | Tank level. |
| box_feed_rate | boxes/min | Feed estimate from feeder speed and carton pitch. |
| production_rate | boxes/min | Output estimate after efficiency. |
| jam_detected | 0 or 1 | Jam flag. It can lag a jam and can chatter during healthy running. |
| sensor_status | OK, WARN, FAULT | Coarse sensor health. Usually OK. |
| alarm_code | integer | 0 means no active alarm. |
| downtime_seconds | s | Seconds accumulated in the current stop or confirmed jam. Resets when production resumes. Planned stops also increase it. |
| fault_type | see table above | Scenario label. |
| anomaly | 0 or 1 | 0 healthy, 1 abnormal scenario. |
| anomaly_type | see table above | Abnormal scenario name, or NONE. |

### alarm_code

| code | meaning in this simulator |
| --- | --- |
| 0 | no active alarm |
| 101 | motor overload alarm |
| 202 | high vibration alarm |
| 303 | overtemperature alarm |
| 404 | jam alarm |
| 505 | glue system alarm |

Alarms are delayed and incomplete on purpose. Healthy rows can carry a short nuisance alarm.

## Simulator summary statistics

Means by `anomaly_type`. Glue faults mix hot and cold cases, so the glue-temperature mean can stay near the healthy mean while the spread is wider. Overlap with `NONE` is expected.

| anomaly_type | motor_speed_rpm | motor_current_a | motor_temperature_c | vibration_g | feeder_speed_mpm | production_rate | glue_temperature_c | glue_pressure_bar | glue_flow_ml_min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NONE | 1359.40 | 11.53 | 53.12 | 0.48 | 145.77 | 298.77 | 165.99 | 2.76 | 38.84 |
| MOTOR_OVERLOAD | 1333.10 | 14.27 | 52.01 | 0.62 | 143.70 | 282.41 | 166.01 | 2.76 | 36.97 |
| HIGH_VIBRATION | 1459.57 | 13.00 | 54.38 | 0.99 | 156.16 | 320.38 | 165.96 | 2.76 | 41.78 |
| OVERHEATING | 1371.81 | 12.16 | 54.14 | 0.48 | 147.29 | 302.98 | 166.04 | 2.74 | 39.33 |
| JAM | 1380.57 | 13.28 | 53.83 | 0.50 | 106.30 | 178.80 | 165.97 | 2.76 | 24.29 |
| GLUE_ABNORMALITY | 1395.02 | 12.28 | 53.37 | 0.49 | 149.97 | 312.77 | 165.75 | 2.92 | 33.73 |

Plausibility checks on healthy running rows (simulator self-check, not a calibration against a plant):

| check | value |
| --- | ---: |
| corr(current, speed) | 0.690 |
| corr(feeder, belt) | 0.999 |
| corr(feeder, production) | 0.972 |
| corr(vibration, speed) | 0.701 |
| corr(glue flow, production) | 0.971 |
| motor temperature lag-1 autocorrelation | 1.000 |
| fraction of healthy running steps with falling glue level | 0.925 |
| median motor-temperature rise during an overheating block (°C) | 6.20 |
| glue-temperature standard deviation, abnormal / healthy | 6.45 |
| glue-pressure standard deviation, abnormal / healthy | 8.69 |

## Figures

Signal plots use one 1800-second window on `SIM-FG-02` from 2026-03-02 10:39:01 to 2026-03-02 11:09:00, chosen because it contains several scenario types. Shaded bands are abnormal scenario rows. The anomaly figure shows both full machine timelines.

- `figures/temperature_over_time.png`
- `figures/vibration_over_time.png`
- `figures/motor_current_over_time.png`
- `figures/motor_speed_over_time.png`
- `figures/production_rate_over_time.png`
- `figures/anomaly_occurrences.png`

## Shared pipeline contract

`forgeguard/schema.py` is the common record contract.

Development mode:

```text
Synthetic dataset
    → DatasetSimulator
    → MQTT-shaped records
    → features
    → ML model
    → (later) digital twin and dashboard
```

Production mode, when a broker exists:

```text
PLC / sensors
    → gateway
    → MQTT
    → FastAPI
    → ML model
    → digital twin
    → dashboard
```

`DatasetSimulator` and `MqttMachineSource` both speak `INPUT_COLUMNS`. Feature building (`forgeguard/preprocessing.py`) and scoring (`forgeguard/inference.py`) do not read the CSV path. Live scoring keeps a short per-machine buffer so 1-second and 15-second changes match the batch features.

The classifier does not receive `fault_type`, `anomaly`, `anomaly_type`, `timestamp`, `jam_detected`, `alarm_code`, `downtime_seconds`, or `glue_level_percent`. The first three are labels. The timestamp would memorize this particular schedule. The jam flag, alarm, and downtime counter often restate the event. Glue level falls on a smooth inventory trend and would mark where a scenario sat in the shift. Those fields remain in the schema for storage, display, and future rules.

## Reproduce

```text
python data/generate_dataset.py
python ml/train_models.py
```

Training writes `models/folder_gluer_anomaly_model.joblib` and `ml/evaluation_report.md`. Metrics in that report are scores on this simulator, including a second draw that was not used to fit or select the model.
