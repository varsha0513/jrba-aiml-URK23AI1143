# AI-assisted (Claude), checked by me
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import prep

raw = prep.load_raw("data/customers.csv")
clean = prep.clean_customers(raw)

known = raw["churned"].str.strip().str.lower().isin(["yes", "no"])
repeats = raw[known]["customer_id"].str.strip().duplicated().sum()
print("R4 removed:", (~known).sum())
print("R5 removed:", repeats)
print("R6 removed:", known.sum() - repeats - len(clean))

rates = prep.churn_rate_by(clean, "outages_last_3m")
print(rates)
rates.plot(kind="bar")
plt.ylabel("Churn %")
plt.title("Churn % by outages in last 3 months")
plt.tight_layout()
plt.savefig("outages.png")