# Replay

Medians use valid outputs only. Counts include failures. Intervals assume independent teachers.

|Arm|Method|Valid|Pass|95% Wilson|Median test R²|Median outer R²|Median gate|Median relative error|Close|
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
|R|model|3|3/3|43.9%–100.0%|1 − 1.01e-13|1 − 7.08e-14|1|4.40753e-07|3|
|R|affine|3|0/3|0.0%–56.1%|0.8718954|0.5199722|—|—|—|
|R|quadratic|3|0/3|0.0%–56.1%|0.9761776|0.7431703|—|—|—|
|R|nearest|3|0/3|0.0%–56.1%|0.9448082|0.5623719|—|—|—|
|R|random|3|0/3|0.0%–56.1%|-0.93606|-0.6409739|0.6766357|1.040815|0|
|R|shifted|3|0/3|0.0%–56.1%|-1.818121|-2.50068|0.6013997|1.131051|0|
|R|adam|3|1/3|6.1%–79.2%|0.9799473|0.9075839|0.7200928|0.9988639|0|
|R|geometry*|3|2/3|20.8%–93.9%|1 − 2.6e-13|1 − 3.68e-13|1|6.578323e-07|2|

Geometry is an exploratory baseline added after some answers arrived, before scoring.

## Every model output

|Case|Pass|Test RMSE|Test R²|Outer R²|MSE reduction vs affine|Gate|Relative error|
|---|---|---:|---:|---:|---:|---:|---:|
|R01|True|2.301822e-07|1 − 1.01e-13|1 − 7.08e-14|1 − 2.28e-12|1|8.868965e-07|
|R02|True|2.266427e-07|1 − 1.09e-13|1 − 1.07e-13|1 − 2e-13|1|4.40753e-07|
|R03|True|2.642258e-07|1 − 9.64e-14|1 − 6.53e-14|1 − 7.52e-13|1|4.370973e-07|
