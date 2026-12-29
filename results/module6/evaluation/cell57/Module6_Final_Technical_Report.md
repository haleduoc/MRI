# MODULE 6 - FINAL TECHNICAL REPORT

## 1. Project status

**FINAL MODULE 6 STATUS: PASS**

## 2. Development dataset

- Total patients: 313
- Training patients: 258
- Validation patients: 55
- Development slices: 41,481
- Validation slices: 7,231
- Image resolution: 128 x 128

## 3. Branch comparison

| branch   |   validation_patients |   validation_slices |   GT_positive_pixels |   raw_TP |   raw_FP |   raw_FN |   raw_global_Dice |   raw_global_IoU |   raw_Precision |   raw_Recall |   post_TP |   post_FP |   post_FN |   post_global_Dice |   post_global_IoU |   post_Precision |   post_Recall |   delta_global_Dice |   delta_global_IoU |   mean_raw_slice_Dice |   mean_post_slice_Dice |   empty_GT_slices |   raw_FP_empty_slices |   post_FP_empty_slices |
|:---------|----------------------:|--------------------:|---------------------:|---------:|---------:|---------:|------------------:|-----------------:|----------------:|-------------:|----------:|----------:|----------:|-------------------:|------------------:|-----------------:|--------------:|--------------------:|-------------------:|----------------------:|-----------------------:|------------------:|----------------------:|-----------------------:|
| Branch_A |                    55 |                7231 |              1520793 |  1311235 |   152897 |   209558 |          0.878571 |         0.78344  |        0.895572 |     0.862205 |   1311036 |    152690 |    209757 |           0.878558 |          0.783418 |         0.895684 |      0.862074 |        -1.38381e-05 |       -2.20068e-05 |              0.851927 |               0.852854 |              3634 |                    91 |                     84 |
| Branch_B |                    55 |                7231 |              2709855 |  2297820 |   232468 |   412035 |          0.877007 |         0.780954 |        0.908126 |     0.847949 |   2297592 |    232084 |    412263 |           0.877022 |          0.780979 |         0.908255 |      0.847865 |         1.54075e-05 |        2.44351e-05 |              0.851299 |               0.851311 |              3634 |                   141 |                    141 |

## 4. Critical error comparison

| branch   |   complete_tumor_miss |   false_positive_empty_GT |   mixed_FP_FN |
|:---------|----------------------:|--------------------------:|--------------:|
| Branch_A |                   487 |                        84 |          2768 |
| Branch_B |                   425 |                       141 |          2897 |

## 5. Technical conclusion

Branch A performs better on aggregate validation metrics. Branch B has fewer complete tumor misses. Neither branch is declared an unconditional winner.

## 6. Completed work

- Development cache construction and integrity audit
- Branch A and Branch B validation inference
- Post-processing comparison
- Tumor localization
- Ground truth visualization
- Global, patient and slice evaluation
- Original WT and SEG source audit
- Spatial orientation diagnosis
- Adaptive mask fallback verification
- Module 6 acceptance audit
- Validation error analysis
- Failure visualization
- Final branch comparison

## 7. Checkpoints

- best_unet_A.pth: 88.95 MB - VERIFIED
- last_unet_A.pth: 88.95 MB - VERIFIED
- best_unet_B.pth: 88.95 MB - VERIFIED
- last_unet_B.pth: 88.95 MB - VERIFIED

## 8. Limitations

- Evaluation is based on the development validation set.
- No independent test-set evaluation is claimed.
- Branch selection is not a clinical validation result.
- Complete tumor misses remain an important limitation.

## 9. Final restrictions

- No additional training.
- No inference.
- No test data access.
- No cache modification.
- No checkpoint modification.

## 10. Final result

**MODULE 6: COMPLETED - PASS**