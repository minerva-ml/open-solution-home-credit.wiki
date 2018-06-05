## Overview
### Features
First solution uses some of the features from `application_{train, test}.csv` provided explicitly in the [pipeline_config.py](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py), that is:

1. [CATEGORICAL_COLUMNS](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py#L11)
1. [NUMERICAL_COLUMNS](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/pipeline_config.py#L49)

### Model
The model is [LightGBM](https://lightgbm.readthedocs.io/en/latest/) and is defined here: [models.py:L7](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/models.py#L7). Model accepts parameters from the [neptune.yaml:L39](https://github.com/minerva-ml/open-solution-home-credit/blob/solution-1/neptune.yaml#L39) in case of the [single run](#single-run) or from the 


To create an anchor to a heading in github flavored markdown. Add - characters between each word in the heading and wrap the value in parens (#some-markdown-heading) so your link should look like so:

[create an anchor](#anchors-in-markdown)


### Pipeline

#### [Single run](#single-run)

#### random search in the hyper-parameters space
Pipeline is defined in `pipeline.py:L14` and LightGBM hyperparameters are defined in ``. Feel free to fine-tune them using a random search and hyperparameters in `neptune_random_search.yaml:L38`.

Pipeline consists of:
* feature extraction
* predicting using LightGBM
* results clipping into the interval [0,1]

### Run default experiment
```
neptune run --config neptune.yaml main.py train_evaluate_predict --pipeline_name main
```

### Perform random search on hyperparameters
```
neptune run --config neptune_random_search.yaml main.py train --pipeline_name main
```