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
* Instalment Payments
  * Hand crafted

```
TARGET                                    1.000000
instalment_paid_late_mean                 0.028205
last_instalment_paid_late_mean            0.026989
instalment_paid_late_sum                  0.024870
instalment_paid_late_in_days_min          0.014083
last_instalment_paid_late_in_days_min     0.012402
last_instalment_paid_late_in_days_mean    0.011999
instalment_paid_late_in_days_mean         0.011797
instalment_paid_late_in_days_sum          0.011590
last_instalment_paid_late_in_days_sum     0.011505
last_instalment_paid_late_in_days_max     0.011501
last_instalment_paid_over_amount_std      0.010351
instalment_paid_over_amount_sum           0.009034
instalment_paid_late_in_days_max          0.008772
instalment_paid_late_in_days_std          0.008682
instalment_paid_over_sum                  0.008642
last_instalment_paid_over_mean            0.008530
last_instalment_paid_over_amount_sum      0.008483
last_instalment_paid_over_amount_max      0.008421
instalment_paid_over_amount_std           0.008273
instalment_paid_over_amount_max           0.008270
last_instalment_paid_over_amount_mean     0.008213
instalment_paid_over_amount_mean          0.007711
last_instalment_paid_over_amount_min      0.007622
instalment_paid_over_mean                 0.007265
instalment_paid_over_amount_min           0.006588
last_instalment_paid_over_count           0.004973
last_instalment_paid_late_count           0.004973
last_instalment_paid_late_in_days_std     0.002640
```

* Added nan_count

# Model
* ## LightGBM CV 0.788 LB 0.794
