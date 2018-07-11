# Seedling :seedling:
[:seedling: code](https://github.com/neptune-ml/open-solution-home-credit/tree/solution-2)

## Run experiment!
#### Random search in the hyper-parameters space<a name='random-search'></a> with XGBoost model
* Put correct paths to data: [neptune_random_search.yaml:L21](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune_random_search.yaml#L21).
* Put your [neptune.ml](https://neptune.ml/) user-name (you specify it upon registration :wink:) in the first line: [neptune_random_search.yaml:L1](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune_random_search.yaml#L1).
* Consider your own ranges of hyper-parameters and number of runs. We put some reasonable values, hence setup as-is should give you decent results.
* Run experiment :rocket:

```
neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name XGBoost
```

#### How to train other models?
Once you put your [paths to data](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune_random_search.yaml#L21) and [neptune.ml](https://neptune.ml/) user-name, you have five end-to-end pipelines available:

| the model | run command |
|:----------|:------------|
| lightGBM  | neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name lightGBM |
| XGBoost   | neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name XGBoost |
| random_forest | neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name random_forest |
| log_reg | neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name log_reg |
| svc | neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name svc |

_'log\_reg' is logistic regression and 'svc' is Support Vector Classifier_

All of them are parameterizable in the [neptune_random_search.yaml](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune_random_search.yaml), so you can easily run multiple experiments :smiley:


#### Single run<a name='single-run'></a>
* Make sure that you put correct paths to data: [neptune.yaml:L21](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune.yaml#L21) and [neptune.ml](https://neptune.ml/) user-name (you specify it upon registration) in the first line: [neptune.yaml:L1](https://github.com/minerva-ml/open-solution-home-credit/tree/solution-2/neptune.yaml#L1).
* run experiment :rocket:

```
neptune run --config neptune.yaml main.py train_evaluate_predict --pipeline_name lightGBM
```

## Solution Overview
### New features :notebook:
We have added substantial number of group-by based featurs. The recipe for extracting them is showed here: [aggregation_recipes](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-2/pipeline_config.py#L146)
Transformed that calculated features is implemented here: [GroupbyAggregations](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-2/feature_extraction.py#L83)
### New models :computer:
XGBoost model is defined in the [models.py:L12](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-2/models.py#L12) and its parameters are all listed in the configuration file:
1. random search: [neptune_random_search.yaml:L71](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-2/neptune_random_search.yaml#L71)
2. single run: [neptune.yaml:L71](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-2/neptune.yaml#L71)

Besides this, your have three sklearn-based algorithm available, namely: random forest, logistic regression and support Vector Classifier.
