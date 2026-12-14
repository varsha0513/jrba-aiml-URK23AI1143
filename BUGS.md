# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold |A probability for 0.5 will give 0 instead of 1 | the logic used > insstead of >= | Changed the code from > to >= | The test was failed and showed 0 instead of 1|
| 2 | encode_labels | Shows keyerror: "yes", "no"| The values are not cleaned|used python's strip().lower() method  | failing test Keyerror: Yes|
| 3 | split_and_scale |test rows leak into scaling, no error |before splitting, fit on every X | spliting first, and used X_train|gtraining mean should be !, but i got wrogn results |
| 4 | confusion_counts | swapped between FP and FN| fp and fn are in wrong batches| swap both| the test was expected 3,1,2,2. but different results are obtained|
| 5 | precision_recall | the logic throws error, if the denominator is 0| the division by 0 logic was not checked  | should return 0.0 | test: precision to 0 |
| 6 | f1 |no error, but gives wrong scoring | taking simple average | used 2PR / (P + R) formula for calculation | though test cases |