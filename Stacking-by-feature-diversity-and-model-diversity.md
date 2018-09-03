# Four leaf clover :four_leaf_clover:
[:four_leaf_clover: code](https://github.com/neptune-ml/open-solution-home-credit/tree/solution-6)

We added model and feature diversity and used stacking to combine the results.

# Feature Extraction
We refactored the feature engineering so that it extracts all the features from train/valid/test in one go and later the features are divided by idx.

### Application data -> [eda-application.ipynb :memo:](https://github.com/neptune-ml/open-solution-home-credit/blob/solution-6/notebooks/eda-application.ipynb)

### Installment Payments data -> [eda-installments.ipynb :memo:](https://github.com/neptune-ml/open-solution-home-credit/blob/solution-6/notebooks/eda-installments.ipynb)

### POS Cash Balance application data -> [eda-pos_cash_balance.ipynb :memo:](https://github.com/neptune-ml/open-solution-home-credit/blob/solution-6/notebooks/eda-pos_cash_balance.ipynb)

# Model
* Logistic Regression CV 0.749 [neptune experiment](https://app.neptune.ml/-/dashboard/experiment/ca4e9455-5307-4b22-b667-a40877e62150)
* Neural Network CV 0.762 [neptune experiment](https://app.neptune.ml/-/dashboard/experiment/5aecd58a-3e68-40dd-82d0-a934043708f7)
* LightGBM on various feature subsets 

Then we used stacking on all the out of fold predictions we had:
* out of fold predictions stacking with LightGBM got CV 0.7972 [neptune experiment](https://app.neptune.ml/-/dashboard/experiment/32f350ef-4837-4460-978c-0bcd9573d952)
* out of fold predictions + features (specified in the [neptune_stacking.yaml](https://github.com/neptune-ml/open-solution-home-credit/blob/master/configs/neptune_stacking.yaml) CV 0.7975 [neptune experiment](https://app.neptune.ml/-/dashboard/experiment/3f0ebc80-cc7c-423d-b3d5-11ac2abbdc72)


# Pipeline diagram
Since the diagram below is quite wide (it uses multiple input files), here is a link to the [larger version](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/36b1da8a23f9226e4e936c176d7d928024ed7c00/home_credit_solution_6_pipeline.png).

[![HC-solution-6](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/38119684e5ea88178df084b5668aa1ccd8226408/home_credit_solution_6_pipeline.png)](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/38119684e5ea88178df084b5668aa1ccd8226408/home_credit_solution_6_pipeline.png)

[![HC-solution-5](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/36b1da8a23f9226e4e936c176d7d928024ed7c00/home_credit_solution_5_pipeline.png)](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/36b1da8a23f9226e4e936c176d7d928024ed7c00/home_credit_solution_5_pipeline.png)
