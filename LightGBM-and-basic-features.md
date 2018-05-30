## Overview
First solution uses some of the features from `application_{train, test}.csv` (provided explicitly in `pipeline_config.py` and [LightGBM](https://lightgbm.readthedocs.io/en/latest/) as a model. Pipeline is defined in `pipeline.py:L14` and LightGBM hyperparameters are defined in `neptune.yaml:L39`. Feel free to fine-tune them using a random search and hyperparameters in `neptune_random_search.yaml:L38`.

Pipeline consists of:
* feature extraction
* predicting using LightGBM
* results clipping into the interval [0,1]

### Run default experiment
```
neptune send --config neptune.yaml main.py train_evaluate_predict --pipeline_name main
```

### Perform random search on hyperparameters
```
neptune send --config neptune_random_search.yaml main.py train --pipeline_name main
```