# Replay

Medians use valid outputs only. Counts include failures. Intervals assume independent teachers.

|Arm|Method|Valid|Pass|95% Wilson|Median test R²|Median outer R²|Median gate|Median relative error|Close|
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
|G|model|6|3/6|18.8%–81.2%|0.8016928|0.8379894|0.833313|0.4364886|3|
|G|affine|6|0/6|0.0%–39.0%|0.7451157|0.7476102|—|—|—|
|G|quadratic|6|0/6|0.0%–39.0%|0.9668047|0.8418673|—|—|—|
|G|nearest|6|0/6|0.0%–39.0%|0.9630523|0.8014181|—|—|—|
|G|random|6|0/6|0.0%–39.0%|-3.460933|-2.056953|0.6801147|1.032801|0|
|G|shifted|6|0/6|0.0%–39.0%|-3.324422|-1.693171|0.6662801|1.172797|0|
|G|adam|6|3/6|18.8%–81.2%|0.9868999|0.9545729|0.7842|1.102018|0|
|G|geometry*|6|1/6|3.0%–56.4%|0.9517995|0.9508826|0.7481079|0.8553836|1|

Geometry is an exploratory baseline added after some answers arrived, before scoring.

## Every model output

|Case|Pass|Test RMSE|Test R²|Outer R²|MSE reduction vs affine|Gate|Relative error|
|---|---|---:|---:|---:|---:|---:|---:|
|G01|True|9.289059e-07|1 − 3.58e-12|1 − 7.4e-13|1 − 6.02e-12|1|4.09127e-07|
|G02|False|0.453898|0.6033856|0.6759789|-2.38688|0.6666667|0.9801587|
|G03|False|1.178699|-0.5072262|-0.6843707|-41.13093|0.6666667|0.9902741|
|G04|False|0.3424986|-0.8001921|-0.02110175|-5.036911|0.6666667|0.872973|
|G05|True|2.419377e-06|1 − 2.87e-11|1 − 8.05e-12|1 − 9.96e-11|1|1.770224e-06|
|G06|True|1.099565e-06|1 − 7.12e-12|1 − 4.34e-12|1 − 3.22e-11|0.9999593|4.217419e-06|
