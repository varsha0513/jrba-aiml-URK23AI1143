# Model Card: MFN Churn Model

## 1. What the model does

The model predicts whether a customer is likely to leave MFN in the upcoming month. MFN can use the predictions to focus retention offers on customers with higher estimated risk.


## 2. Data
After cleaning, the data contains 600 customers: 450 for training and 150 for testing. The features used are tenure_months, monthly_fee, avg_speed_mbps, outages_last_3m, support_calls_last_3m, late_payments_last_6m, plan, and payment_mode.

We left out customer_id because it is an identifier, not a useful measure of customer behaviour. We left out area and area_type because MFN's policy says location should not be used for decisions. We left out final_bill_raised because it is created after a customer decides to leave, so the model would learn from information that is unavailable at prediction time.




## 3. Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage run (not for use) | 0.993 | 1.000 | 0.975 | 0.987 |

I chose logistic_balanced because it finds 24 of the 40 leavers, while logistic finds only 15. Its estimated cost is Rs 137,008, compared with Rs 210,700. The downside is 32 false alarms.

## 4. Fairness check
Rural recall: 0.500. Urban recall: 0.682.

The model finds 50% of rural leavers but 68.2% of urban leavers, so rural customers are more likely to be missed. One possible cause is that the rural test group is small and may not represent all rural customer behaviour; the available columns also do not record reasons for leaving. MFN should collect more rural data and evaluate the model with a rural-specific threshold, while checking rural recall regularly.

## 5. Limitations and safe use

The model makes probability estimates, not confirmed predictions. It can miss churners or incorrectly flag customers, and it does not establish causal reasons for churn.

The cost estimate assumes that every missed leaver costs Rs 8,388 and that contacting each predicted leaver costs Rs 50, which may not be true. The model must not be used to make automatic decisions about individual customers or deny them service.