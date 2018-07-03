![solution-3](https://gist.githubusercontent.com/jakubczakon/cac72983726a970690ba7c33708e100b/raw/f8766a4ef21f2e973359cef5a01d5f263196720a/home_credit_solution_3.png)

# Validation
* 5-fold stratified K-fold

# Preprocessing

# Feature Extraction
 * ## Application 
*All the info can be found in the `notebooks/eda-application.ipynb`*

  * Diff aggregated features. Simply take a `diff` and `absolute diff` of groubpy value with the feature value


```
NAME_EDUCATION_TYPE_OCCUPATION_TYPE_mean_EXT_SOURCE_3_diff                                           0.180676
OCCUPATION_TYPE_mean_EXT_SOURCE_3_diff                                                               0.180197
OCCUPATION_TYPE_mean_EXT_SOURCE_2_diff                                                               0.162917
NAME_EDUCATION_TYPE_OCCUPATION_TYPE_mean_EXT_SOURCE_2_diff                                           0.159719
CODE_GENDER_NAME_EDUCATION_TYPE_OCCUPATION_TYPE_REG_CITY_NOT_WORK_CITY_mean_EXT_SOURCE_2_diff        0.157282
CODE_GENDER_NAME_EDUCATION_TYPE_mean_EXT_SOURCE_2_diff                                               0.153519
CODE_GENDER_ORGANIZATION_TYPE_mean_EXT_SOURCE_1_diff                                                 0.145575
CODE_GENDER_NAME_EDUCATION_TYPE_mean_EXT_SOURCE_1_diff                                               0.142056
OCCUPATION_TYPE_mean_EXT_SOURCE_1_diff                                                               0.141020
NAME_EDUCATION_TYPE_OCCUPATION_TYPE_mean_EXT_SOURCE_1_diff                                           0.137948
NAME_EDUCATION_TYPE_OCCUPATION_TYPE_REG_CITY_NOT_WORK_CITY_mean_EXT_SOURCE_1_diff                    0.135217
CODE_GENDER_NAME_EDUCATION_TYPE_OCCUPATION_TYPE_REG_CITY_NOT_WORK_CITY_mean_EXT_SOURCE_1_diff        0.133843
...
OCCUPATION_TYPE_mean_DAYS_BIRTH_abs_diff                                                             0.003032
OCCUPATION_TYPE_mean_DAYS_ID_PUBLISH_abs_diff                                                        0.002765
CODE_GENDER_ORGANIZATION_TYPE_mean_AMT_INCOME_TOTAL_abs_diff                                         0.002290
OCCUPATION_TYPE_mean_CNT_FAM_MEMBERS_diff                                                            0.001500
```

# Model
* ## LightGBM CV 0.784 LB 0.790
