# Model Card: MFN Churn Model

## 1. What the model does

The model is predicting whether a customer is likely to churn in the upcoming month. The MFN can now use to prioritise by offering the offers to the people who is at the high risk


## 2. Data
There are 600 customers after cleaning, out of which 450 are training and 150 is testing. the features that we used are, tenure_months, monthly_fee, avg_speed_mbps, outages_last_3m, support_calls_last_3m, late_payments_last_6m, plan, and payment_mode. since all these are contributing much for prediction. we left, final_bill_raised, customer_id, area which are all just a column about the customer, which does not contribute anything in predicting.




## 3. Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage run (not for use) | 0.993 | 1.000 | 0.975 | 0.987 |

the balanced logistic regression, is the best,. it had the good evaluation matrix

## 4. Fairness check
Rural recall: 0.500. Urban recall: 0.682.

which means, the model identifies only 50% actual real churners.  MFN should increase rural representation, evaluate a rural-specific threshold, and monitor rural recall continuously

## 5. Limitations and safe use

he model makes probability estimates, not confirmed predictions. It can miss churners or incorrectly flag customers, and it does not establish causal reasons for churn.    