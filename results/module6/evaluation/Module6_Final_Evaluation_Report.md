# MODULE 6 - FINAL EVALUATION REPORT

## 1. Dataset
- Validation patients: 55
- Validation slices: 7,231
- Branches: A and B

## 2. Global Comparison
| branch   |   validation_patients |   validation_slices |   GT_positive_pixels |   raw_TP |   raw_FP |   raw_FN |   raw_global_Dice |   raw_global_IoU |   raw_Precision |   raw_Recall |   post_TP |   post_FP |   post_FN |   post_global_Dice |   post_global_IoU |   post_Precision |   post_Recall |   delta_global_Dice |   delta_global_IoU |   mean_raw_slice_Dice |   mean_post_slice_Dice |   empty_GT_slices |   raw_FP_empty_slices |   post_FP_empty_slices |
|:---------|----------------------:|--------------------:|---------------------:|---------:|---------:|---------:|------------------:|-----------------:|----------------:|-------------:|----------:|----------:|----------:|-------------------:|------------------:|-----------------:|--------------:|--------------------:|-------------------:|----------------------:|-----------------------:|------------------:|----------------------:|-----------------------:|
| Branch_A |                    55 |                7231 |              1520793 |  1311235 |   152897 |   209558 |          0.878571 |         0.78344  |        0.895572 |     0.862205 |   1311036 |    152690 |    209757 |           0.878558 |          0.783418 |         0.895684 |      0.862074 |        -1.38381e-05 |       -2.20068e-05 |              0.851927 |               0.852854 |              3634 |                    91 |                     84 |
| Branch_B |                    55 |                7231 |              2709855 |  2297820 |   232468 |   412035 |          0.877007 |         0.780954 |        0.908126 |     0.847949 |   2297592 |    232084 |    412263 |           0.877022 |          0.780979 |         0.908255 |      0.847865 |         1.54075e-05 |        2.44351e-05 |              0.851299 |               0.851311 |              3634 |                   141 |                    141 |

## 3. Localization
| branch   |   total_components |   patients_with_components |   positive_prediction_slices |   total_predicted_pixels |
|:---------|-------------------:|---------------------------:|-----------------------------:|-------------------------:|
| Branch_A |               4064 |                         55 |                         3194 |                  1463726 |
| Branch_B |               5188 |                         55 |                         3313 |                  2529676 |

## 4. Patient-level Evaluation
- Patient records: 110
- Branch A patients: 55
- Branch B patients: 55

## 5. Important Limitation
CELL 42C previously reported low spatial Dice against original WT masks for multiple positive samples. Branch A and Branch B also use different resized GT arrays. Therefore, cross-branch comparisons are provisional. This evaluation does not repair or alter the Ground Truth.

## 6. Integrity
- No training performed.
- No test data accessed.
- No checkpoint modified.
- No cache modified.
- No predictions modified.

## 7. Conclusion
Quantitative validation evaluation completed. Cross-branch conclusions remain provisional until the Ground Truth spatial alignment issue identified in CELL 42C is resolved.