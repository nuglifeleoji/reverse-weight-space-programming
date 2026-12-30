# Replay

Medians use valid outputs only. Counts include failures. Intervals assume independent teachers.

|Arm|Method|Valid|Pass|95% Wilson|Median test R²|Median outer R²|Median gate|Median relative error|Close|
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
|G|model|3|3/3|43.9%–100.0%|1 − 2.34e-12|1 − 7.88e-13|1|1.869057e-06|2|
|G|affine|3|0/3|0.0%–56.1%|0.9211133|0.9036631|—|—|—|
|G|quadratic|3|1/3|6.1%–79.2%|0.9920669|0.9440808|—|—|—|
|G|nearest|3|0/3|0.0%–56.1%|0.9767044|0.858704|—|—|—|
|G|random|3|0/3|0.0%–56.1%|-0.326483|-0.4433026|0.6960856|0.9571031|0|
|G|shifted|3|0/3|0.0%–56.1%|-3.282787|-2.717117|0.728007|1.160389|0|
|G|adam|3|3/3|43.9%–100.0%|0.9992085|0.989771|0.7341512|0.8412413|0|

## Every model output

|Case|Pass|Test RMSE|Test R²|Outer R²|MSE reduction vs affine|Gate|Relative error|
|---|---|---:|---:|---:|---:|---:|---:|
|G01|True|7.080617e-07|1 − 3.02e-13|1 − 3.02e-13|1 − 3.83e-12|1|1.833011e-06|
|G02|True|0.002965399|1 − 4.06e-06|1 − 4.03e-06|0.9998407|0.9956055|0.9810632|
|G03|True|7.059719e-07|1 − 2.34e-12|1 − 7.88e-13|1 − 3.27e-12|1|1.869057e-06|
