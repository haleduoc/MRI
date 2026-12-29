
# MODULE 5 - FINAL EXPERIMENTAL REPORT

## 1. Objective

Develop and evaluate two U-Net segmentation branches
for Whole Tumor (WT) segmentation using BraTS2020 MRI data.

The experiments compare:

- Branch A: Full-image preprocessing.
- Branch B: ROI-based preprocessing.

The objective is to compare segmentation accuracy,
false positive behavior, false negative behavior,
and generalization on an independent Test set.

## 2. Dataset

| Split | Patients | Slices |
|---|---:|---:|
| Train | 258 | 34,250 |
| Validation | 55 | 7,231 |
| Test | 55 | 7,344 |

Test labels:

- Positive slices: 3,853
- Negative slices: 3,491

The Test set was not used for model training.

## 3. Model Training

Training used U-Net with:

- Input resolution: 128 x 128
- Batch size: 32
- Learning rate: 0.0001
- Maximum epochs: 30
- Early stopping patience: 5
- Optimizer: Adam
- Loss: BCE + Dice Loss
- Prediction threshold: 0.5

### Training results

| branch | best_epoch | train_loss | val_loss | dice_pos | iou_pos | fp_slices | fp_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 16 | 0.122284 | 0.158171 | 0.726856 | 0.650866 | 87 | 0.023941 |
| B | 15 | 0.132695 | 0.175958 | 0.728207 | 0.649288 | 102 | 0.028068 |

## 4. Independent Test Evaluation

Both best checkpoints were evaluated on the same
7,344 Test slices.

### Test results

| branch | slice_macro_dice | slice_macro_iou | pixel_precision | pixel_recall | pixel_dice | pixel_iou | patient_macro_dice | patient_macro_iou | fp_slices | fp_rate | fn_slices |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.723414 | 0.648861 | 0.909805 | 0.845191 | 0.876309 | 0.779848 | 0.838026 | 0.749658 | 48 | 0.013750 | 568 |
| B | 0.733056 | 0.657726 | 0.909960 | 0.843339 | 0.875383 | 0.778384 | 0.841594 | 0.752100 | 131 | 0.037525 | 493 |

### Interpretation

Branch A achieved the higher pixel-level Dice and lower
false positive rate.

Branch B achieved the higher slice-level Dice and
patient-level Dice, with fewer completely missed
positive slices.

The results show a trade-off between segmentation
sensitivity and false positive control.

## 5. Error Analysis

| branch | positive_slices | negative_slices | false_positive_slices | complete_miss_slices | mean_positive_dice | worst_dice | best_dice |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3853 | 3491 | 48 | 568 | 0.723414 | 0.000000 | 0.993258 |
| B | 3853 | 3491 | 131 | 493 | 0.733056 | 0.000000 | 0.984829 |

### Main findings

- Branch A produced fewer false positive slices.
- Branch B produced fewer completely missed positive slices.
- Both branches had positive slices with Dice equal to zero.
- These cases require visual inspection and further analysis.

## 6. Model Comparison

| Criterion | Selected branch |
|---|---|
| Slice Macro Dice | B |
| Patient Macro Dice | B |
| Pixel Dice | A |
| Lowest FP rate | A |
| Pixel Recall | A |

No single branch is declared universally superior.
The final choice depends on the intended evaluation priority.

Both checkpoints are retained.

## 7. Visualization

Visualization directory:

results/Module5_Test_Visualization/

The selected cases include:

- Best Dice cases.
- Worst Dice cases.
- False Positive cases.
- Complete Miss cases.

Ground Truth and predictions are compared visually.

## 8. Saved Experimental Outputs

- Module5_Training_Summary.csv
- Module5_Test_Summary.csv
- Module5_Test_PerSlice.csv
- Module5_Test_PerPatient.csv
- Module5_Test_Error_Analysis.csv
- Module5_Test_Selected_Cases.csv
- Module5_Final_Comparison.csv
- Module5_Final_Error_Summary.csv
- Module5_Visualization_Summary.json
- Four U-Net checkpoints.

## 9. Limitations

1. Evaluation is based on one patient-level Test split.
2. Results depend on the selected threshold of 0.5.
3. The model performs 2D slice-based segmentation.
4. False positive and false negative cases remain.
5. Further external validation is needed before clinical use.

## 10. Conclusion

Module 5 successfully completed U-Net training,
validation, independent Test evaluation,
and prediction error analysis.

Both preprocessing branches achieved competitive
segmentation performance.

Branch A showed better false positive control,
while Branch B achieved better macro Dice scores
and fewer completely missed positive slices.

Both models and their experimental results
are retained for further comparison in Module 6.

---

**END OF MODULE 5 REPORT**
