"""Agreement between the dataset labels (T1/T2 = retained, T3 = not retained) and the engineers' votes on the 151 survey
hunks (release survey repo_MSR_EEL_SUBMIT/Data/Evaluation/Discussion; tiers from submit_1cdf6f2 llm_t12/tier3 files,
matched on the diff -> survey_tiers.json).  Each hunk has 3 votes: retain / not certain / reject.
Calls are binary as in Table XI and RQ5: 'reject' = remove; 'retain' and 'not certain' = keep (not removed).
  A  paper Table XI: median of the 3 votes vs label (reproduces 29/36/44 = 109/151)
  B  as A, but a hunk whose median is 'not certain' is left out (no engineer decision to contradict)
  C  one maintainer: each engineer alone against the label, averaged over the 3 engineers (a repository has one
     maintainer per change, not a panel); compared with engineer-vs-engineer agreement on the same hunks (human ceiling)
  D  at least one of the 3 engineers makes the same call as the label (the label is a call a qualified maintainer makes)
Cohen's kappa (label vs median) and Fleiss' kappa (engineers) are also given.
"""
import collections, csv, itertools, json
G = "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild"
R = G + "/repo_MSR_EEL_SUBMIT/Data/Evaluation/Discussion/"
tier = json.load(open(G + "/human_eval_test/label_agreement/survey_tiers.json"))
code = {"retain": 2, "not certain": 1, "reject": 0}
votes = collections.defaultdict(list)
for r in csv.DictReader(open(R + "labels.csv")):
    votes[f"{r['task_id']}|{r['hunk_id']}"].append(code[r["label"]])
assert set(votes) == set(tier) and all(len(v) == 3 for v in votes.values())
want = lambda t: t in (1, 2)                      # dataset label: keep (True) / remove (False)
keep = lambda x: x != 0                            # engineer vote -> keep / remove
names = {1: "T1 (retained)", 2: "T2 (retained)", 3: "T3 (not retained)"}


def table(title, rule):
    print(f"\n{title}")
    print(f"  {'Tier':<20}{'Hunks':>6}{'Agree':>7}{'Disagree':>9}{'Left out':>9}{'Agreement':>11}")
    tot = [0, 0, 0, 0]
    for t in (1, 2, 3):
        ks = [k for k in tier if tier[k] == t]
        res = [rule(votes[k], want(t)) for k in ks]
        a = sum(x for x in res if x is not None); n = sum(1 for x in res if x is not None)
        tot = [tot[0] + len(ks), tot[1] + a, tot[2] + n - a, tot[3] + len(ks) - n]
        print(f"  {names[t]:<20}{len(ks):>6}{a:>7.1f}{n - a:>9.1f}{len(ks) - n:>9}{a / n:>10.1%}")
    print(f"  {'Total':<20}{tot[0]:>6}{tot[1]:>7.1f}{tot[2]:>9.1f}{tot[3]:>9}{tot[1] / (tot[1] + tot[2]):>10.1%}")


med = lambda v: sorted(v)[1]
table("A  Table XI: median vote vs label", lambda v, w: float(keep(med(v)) == w))
table("B  median vote vs label, hunks with a 'not certain' median left out", lambda v, w: None if med(v) == 1 else float(keep(med(v)) == w))
table("C  one maintainer: each engineer alone vs label, mean over the 3 engineers", lambda v, w: sum(keep(x) == w for x in v) / 3)
table("C' one maintainer, 'not certain' votes left out", lambda v, w: None if all(x == 1 for x in v) else sum(keep(x) == w for x in v if x != 1) / sum(1 for x in v if x != 1))
table("D  at least one engineer makes the label's call", lambda v, w: float(any(keep(x) == w for x in v)))
# human ceiling for C: engineer vs engineer on the same hunk
pairs = [(keep(a) == keep(b)) for v in votes.values() for a, b in itertools.combinations(v, 2)]
pairs_nc = [(keep(a) == keep(b)) for v in votes.values() for a, b in itertools.combinations([x for x in v if x != 1], 2)]
print(f"\nEngineer vs engineer (same hunk): same keep/remove call {sum(pairs) / len(pairs):.1%} of {len(pairs)} pairs; "
      f"without 'not certain' votes {sum(pairs_nc) / len(pairs_nc):.1%} of {len(pairs_nc)} pairs")
lab_vs_eng = [(keep(x) == want(tier[k])) for k, v in votes.items() for x in v]
lab_vs_eng_nc = [(keep(x) == want(tier[k])) for k, v in votes.items() for x in v if x != 1]
print(f"Label vs engineer (same hunk):    {sum(lab_vs_eng) / len(lab_vs_eng):.1%} of {len(lab_vs_eng)}; without 'not certain' {sum(lab_vs_eng_nc) / len(lab_vs_eng_nc):.1%}")


def cohen(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b); pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe)


def fleiss(rows, cats=(0, 1, 2)):
    N = len(rows); n = len(rows[0])
    P = [(sum(r.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows]
    p = [sum(r.count(c) for r in rows) / (N * n) for c in cats]
    Pb = sum(P) / N; Pe = sum(x * x for x in p)
    return (Pb - Pe) / (1 - Pe)


ks = sorted(votes)
print(f"Cohen kappa, label vs median call: {cohen([want(tier[k]) for k in ks], [keep(med(votes[k])) for k in ks]):.3f}; "
      f"Fleiss kappa among the 3 engineers (keep/remove): {fleiss([[keep(x) for x in votes[k]] for k in ks], cats=(True, False)):.3f}")
print("vote patterns by tier:")
for t in (1, 2, 3):
    print(f"  {names[t]:<20}", dict(collections.Counter(tuple(sorted(votes[k], reverse=True)) for k in tier if tier[k] == t).most_common()))

# reference points for each rule: chance (label drawn at random with the dataset's keep rate) and human ceiling
pk = sum(want(t) for t in tier.values()) / len(tier)
def chance(rule):
    vals = [pk * (rule(votes[k], True) or 0) + (1 - pk) * (rule(votes[k], False) or 0) for k in ks if rule(votes[k], True) is not None]
    return sum(vals) / len(vals)
rA = lambda v, w: float(keep(med(v)) == w)
rC = lambda v, w: sum(keep(x) == w for x in v) / 3
rD = lambda v, w: float(any(keep(x) == w for x in v))
# human ceiling: one engineer in the label's place, judged against the other two
def loo(rule2):
    vals = []
    for k in ks:
        v = votes[k]
        for i in range(3):
            vals.append(rule2([x for j, x in enumerate(v) if j != i], keep(v[i])))
    return sum(vals) / len(vals)
cC = loo(lambda o, w: sum(keep(x) == w for x in o) / 2)
cD = loo(lambda o, w: float(any(keep(x) == w for x in o)))
print(f"\nReference points (keep rate of the labels {pk:.3f}):")
print(f"  A median          label {sum(rA(votes[k], want(tier[k])) for k in ks) / len(ks):.1%}   chance {chance(rA):.1%}")
print(f"  C one maintainer  label {sum(rC(votes[k], want(tier[k])) for k in ks) / len(ks):.1%}   chance {chance(rC):.1%}   "
      f"one engineer vs another (ceiling) {cC:.1%}")
print(f"  D >=1 engineer    label {sum(rD(votes[k], want(tier[k])) for k in ks) / len(ks):.1%}   chance {chance(rD):.1%}   "
      f"one engineer vs >=1 of the other two (ceiling, 2 instead of 3 judges) {cD:.1%}")
print("T1 disagreements are unanimous:", sum(1 for k in ks if tier[k] == 1 and votes[k] == [0, 0, 0]), "of",
      sum(1 for k in ks if tier[k] == 1 and not keep(med(votes[k]))), "| T2/T3 disagreements with a split vote:",
      sum(1 for k in ks if tier[k] in (2, 3) and keep(med(votes[k])) != want(tier[k]) and len(set(map(keep, votes[k]))) > 1), "of",
      sum(1 for k in ks if tier[k] in (2, 3) and keep(med(votes[k])) != want(tier[k])))
