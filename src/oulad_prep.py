"""Prepare OULAD module BBB (presentations 2013J and 2014J) for early prediction.

Prediction point: end of day 55 (eight weeks after the official start).
Students who unregistered before day 56 are excluded (their outcome is known).
Label: 1 if final_result is Fail or Withdrawn, 0 if Pass or Distinction.
Sequence: daily sums of clicks for each of the 11 activity types, days -23..55
(79 steps); values are log(1 + clicks).
Static features (9): gender, highest education (ordinal), IMD band (ordinal,
missing -> median), age band (ordinal), number of previous attempts,
studied credits, disability, registration day (missing -> median),
presentation 2014J flag.
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "oulad"
CUT, START = 56, -23

si = pd.read_csv(f"{D}/studentInfo.csv")
sr = pd.read_csv(f"{D}/studentRegistration.csv")
sv = pd.read_csv(f"{D}/studentVle.csv.gz")
vle = pd.read_csv(f"{D}/vle.csv")

df = si.merge(sr[["code_presentation", "id_student", "date_registration", "date_unregistration"]],
              on=["code_presentation", "id_student"], how="left")
n_all = len(df)
df = df[~(df.date_unregistration < CUT)].reset_index(drop=True)
n_kept = len(df)

edu = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
       "HE Qualification": 3, "Post Graduate Qualification": 4}
age = {"0-35": 0, "35-55": 1, "55<=": 2}
imd = df.imd_band.str.replace("%", "").str.split("-").str[0].astype(float) / 10
tab = pd.DataFrame({
    "gender": (df.gender == "M").astype(float),
    "education": df.highest_education.map(edu).astype(float),
    "imd": imd.fillna(imd.median()),
    "age": df.age_band.map(age).astype(float),
    "prev_attempts": df.num_of_prev_attempts.astype(float),
    "credits": df.studied_credits.astype(float),
    "disability": (df.disability == "Y").astype(float),
    "registration": df.date_registration.fillna(df.date_registration.median()).astype(float),
    "pres2014": (df.code_presentation == "2014J").astype(float),
})
y = df.final_result.isin(["Fail", "Withdrawn"]).astype(np.float32).values

types = sorted(vle.activity_type.unique())
sv = sv.merge(vle[["id_site", "activity_type"]], on="id_site")
sv = sv[(sv.date >= START) & (sv.date < CUT)]
key = {(p, s): i for i, (p, s) in enumerate(zip(df.code_presentation, df.id_student))}
L = CUT - START
seq = np.zeros((len(df), L, len(types)), np.float32)
g = sv.groupby(["code_presentation", "id_student", "date", "activity_type"]).sum_click.sum().reset_index()
ti = {t: i for i, t in enumerate(types)}
for p, s, d, t, c in g.itertuples(index=False):
    i = key.get((p, s))
    if i is not None:
        seq[i, d - START, ti[t]] += c
seq = np.log1p(seq)
np.savez_compressed("oulad_bbb.npz", tab=tab.values.astype(np.float32), seq=seq, y=y,
                    pres=df.code_presentation.values, tab_names=np.array(tab.columns), types=np.array(types))
print(f"enrolments {n_all}, kept {n_kept} (excluded unregistered before day {CUT}: {n_all - n_kept})")
print(f"positives {int(y.sum())} ({y.mean():.3f}); sequence {seq.shape}; activity types {types}")
print("students with no clicks in window:", int((seq.sum((1, 2)) == 0).sum()))
