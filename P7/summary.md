# P7 · Multi-output ReLU networks

We sampled eight independent networks with 64 observation vectors each. Each group has four trials. Timeouts, invalid responses and missing answers count as failures. Medians use available values. R² pools sums of squares after centering each target column separately.

|Architecture|Method|Valid|Behavior|Recovery|Median test RMSE|Median test R²|Median outer R²|
|---|---|---:|---:|---:|---:|---:|---:|
|4→8→2|model|0/4|0/4|0/4|—|—|—|
|4→8→2|affine|4/4|0/4|—|0.441351|0.781397|0.671369|
|4→8→2|adam4|4/4|0/4|0/4|0.151817|0.965226|0.893558|
|8→16→4|model|1/4|0/4|0/4|0.584141|0.841431|0.793229|
|8→16→4|affine|4/4|0/4|—|0.713007|0.773909|0.653619|
|8→16→4|adam4|4/4|0/4|0/4|0.77107|0.72845|0.616226|

## Individual responses

|Trial|Status|Local rank|Behavior|Test RMSE|Relative error|Reasoning tokens|
|---|---|---:|---|---:|---:|---:|
|wide58-01|timeout|50/50|False|—|—|—|
|wide212-01|timeout|196/196|False|—|—|—|
|wide212-02|ok|196/196|False|0.584141|1.63328|45540|
|wide58-02|timeout|50/50|False|—|—|—|
|wide58-03|timeout|50/50|False|—|—|—|
|wide212-03|timeout|195/196|False|—|—|—|
|wide212-04|timeout|196/196|False|—|—|—|
|wide58-04|timeout|50/50|False|—|—|—|
