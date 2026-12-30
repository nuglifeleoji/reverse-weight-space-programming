# P8 · Independent validation of observation 65

After seeing P6, we drew 12 fresh pairs with the same generator. A preserves ambiguity. B raises the local rank from 9 to 10. The full denominator includes failures. Complete pairs require two valid answers. We used a two-sided exact McNemar test for recovery at ≤ 1% aligned relative error.

|Method|Pairs|A recovered|B recovered|A only|B only|p|A behavior|B behavior|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Model · all|12|0|10|0|10|0.00195312|12|11|
|Model · complete pairs|12|0|10|0|10|0.00195312|12|11|
|Adam × 4|12|0|0|0|0|1|12|12|
|LM × 8|12|0|2|0|2|0.5|12|12|

[Plan](../P8_PLAN.md) · [Pairs](pairs.csv) · [Audit](audit.json) · [Prompts](prompts/) · [Answers](answers/)

Event and format checks yielded ok × 24. The model saw neither candidate network. We chose the queries using both candidates, then randomly designated one as the target. Results apply to these constructed pairs with nearby hinges. We did not test whether a model could choose the informative query.
