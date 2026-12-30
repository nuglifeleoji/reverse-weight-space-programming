# P7low · Post hoc low effort · Multi-output ReLU networks

We reused the eight P7 networks with 64 observation vectors each. Each group has four trials. Timeouts, invalid responses and missing answers count as failures. Medians use available values. R² pools sums of squares after centering each target column separately.

|Architecture|Method|Valid|Behavior|Recovery|Median test RMSE|Median test R²|Median outer R²|
|---|---|---:|---:|---:|---:|---:|---:|
|4→8→2|model|4/4|0/4|0/4|0.29203|0.889805|0.860507|
|4→8→2|affine|4/4|0/4|—|0.441351|0.781397|0.671369|
|4→8→2|adam4|4/4|0/4|0/4|0.151817|0.965226|0.893558|
|8→16→4|model|4/4|0/4|0/4|0.813079|0.673446|0.608926|
|8→16→4|affine|4/4|0/4|—|0.713007|0.773909|0.653619|
|8→16→4|adam4|4/4|0/4|0/4|0.77107|0.72845|0.616226|

## Individual responses

|Trial|Status|Local rank|Behavior|Test RMSE|Relative error|Reasoning tokens|
|---|---|---:|---|---:|---:|---:|
|wide58-01|ok|50/50|False|0.270732|0.657753|3204|
|wide212-01|ok|196/196|False|0.801912|1.44216|1568|
|wide212-02|ok|196/196|False|0.824245|0.795374|621|
|wide58-02|ok|50/50|False|0.35942|1.00512|2255|
|wide58-03|ok|50/50|False|0.313329|1.81276|2442|
|wide212-03|ok|195/196|False|0.673003|1.12998|790|
|wide212-04|ok|196/196|False|1.02334|1.77363|216|
|wide58-04|ok|50/50|False|0.269706|1.89731|3732|
