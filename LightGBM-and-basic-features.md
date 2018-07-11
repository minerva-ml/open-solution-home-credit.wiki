# chestnut :chestnut:
[:chestnut: code](https://github.com/neptune-ml/open-solution-home-credit/tree/solution-1)

## Run experiment!
#### Random search in the hyper-parameters space<a name='random-search'></a>
* Make sure that you put correct paths to data: [neptune_random_search.yaml:L21](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/neptune_random_search.yaml#L21). Consider your own ranges of hyper-parameters and number of runs.
* `neptune run --config neptune_random_search.yaml main.py train_evaluate_predict --pipeline_name lightGBM`

#### Single run<a name='single-run'></a>
* Make sure that you put correct paths to data: [neptune.yaml:L21](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/neptune.yaml#L21)
* `neptune run --config neptune.yaml main.py train_evaluate_predict --pipeline_name lightGBM`

In both cases pipeline is called [lightGBM](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipelines.py#L13)

## Solution Overview
### Features
First solution uses some of the features from `application_{train, test}.csv` provided explicitly in the [pipeline_config.py](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py), that is [CATEGORICAL_COLUMNS](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py#L11) and [NUMERICAL_COLUMNS](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py#L49).

### Model
The model is [LightGBM](https://lightgbm.readthedocs.io/en/latest/) and is defined here: [models.py:L7](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/models.py#L7). Model accepts parameters from the [neptune.yaml:L39](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/neptune.yaml#L39) in case of the [single run](#single-run) or from the [neptune_random_search.yaml:L39](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/neptune_random_search.yaml#L39) in case of the [random search](#random-search)

### Postprocessing
We do simple predictions clipping, defined in the post [postprocessing.py:L6](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/postprocessing.py#L6)
