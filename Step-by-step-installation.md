## Assumptions
* Python3.5 on Ubuntu 16.04 machine

## :desktop_computer: Installation
### :snake: environment
Install requirements in your Python3.5 environment, *(preferably create new environment: `virtualenv home-credit -p python3.5`)*
```bash
pip3 install -r requirements.txt
```

### :spiral_notepad: Code
Clone repository
```bash
git clone https://github.com/minerva-ml/open-solution-home-credit.git
```
Update data directories in the [neptune.yaml](https://github.com/neptune-ml/open-solution-home-credit/blob/master/configs/neptune.yaml) configuration file, specifically:
```yaml
project: ORGANIZATION/home-credit   # ORGANIZATION is your user-name.

...

# Data
  train_filepath:                 YOUR/PATH/TO/application_train.csv
  test_filepath:                  YOUR/PATH/TO/application_test.csv
  bureau_balance_filepath:        YOUR/PATH/TO/bureau_balance.csv
  bureau_filepath:                YOUR/PATH/TO/bureau.csv
  credit_card_balance_filepath:   YOUR/PATH/TO/credit_card_balance.csv
  installments_payments_filepath: YOUR/PATH/TO/installments_payments.csv
  POS_CASH_balance_filepath:      YOUR/PATH/TO/POS_CASH_balance.csv
  previous_application_filepath:  YOUR/PATH/TO/previous_application.csv
  sample_submission_filepath:     YOUR/PATH/TO/sample_submission.csv
  experiment_directory:           YOUR/PATH/WORKDIR
```

### :trident: Neptune setup
1. Register to the [neptune.ml](http://bit.ly/2HHbSEy) _(if you wish to use it)_
2. Go to the [neptune.ml](http://bit.ly/2HHbSEy), log in and create project `Home-Credit-Default-Risk` (button at the top left side of the screen).

### :microscope: Run experiment
Run experiment based on [LightGBM](https://github.com/neptune-ml/open-solution-home-credit/wiki/LightGBM-clean-dynamic-features):

:trident:
```bash
neptune login
neptune run --config configs/neptune.yaml main.py train_evaluate_predict_cv --pipeline_name lightGBM
```

:snake:
```bash
python main.py -- train_evaluate_predict_cv --pipeline_name lightGBM
```

Collect submit from `experiment_directory` specified in the [neptune.yaml](https://github.com/neptune-ml/open-solution-home-credit/blob/master/configs/neptune.yaml)
#

Happy training :smiley:
