# MODULE 6 - FINAL ERROR SYNTHESIS

## Dataset
- Validation patients: 55
- Validation slices: 7,231

## Branch comparison
  branch  raw_global_Dice  post_global_Dice  raw_global_IoU  post_global_IoU  raw_FP  post_FP
Branch_A         0.878571          0.878558        0.783440         0.783418  152897   152690
Branch_B         0.877007          0.877022        0.780954         0.780979  232468   232084

## Critical errors
  branch  complete_tumor_miss  false_positive_empty_GT  mixed_FP_FN
Branch_A                  487                       84         2768
Branch_B                  425                      141         2897

## Branch decision
The branches have different error trade-offs. Branch A performs better on aggregate overlap and FP/FN counts, while Branch B has fewer complete tumor miss slices. Final selection requires review of failure cases and intended clinical evaluation criteria.

## Visual analysis
- Branch A: 9 cases
- Branch B: 9 cases

## Restrictions
- No training
- No inference
- No test access
- No cache modification
- No checkpoint modification