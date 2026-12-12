from collections import defaultdict

import numpy as np
from sklearn.metrics import precision_recall_curve


def choose_threshold(rows, target=0.95):
    labels = [r["label"] == "crash" for r in rows]
    if len(set(labels)) != 2:
        raise ValueError("Threshold selection requires both classes")
    p, r, thresholds = precision_recall_curve(labels, [x["score"] for x in rows])
    index = max((i for i in range(len(thresholds)) if r[i] >= target),
                key=lambda i: (p[i], r[i], thresholds[i]))
    return {"threshold": float(thresholds[index]), "precision": float(p[index]),
            "recall": float(r[index])}


def decision(score, own, threshold, confidence=0.7):
    positive = score >= threshold
    role = None
    if positive:
        role = "unknown"
        if own is not None and max(own, 1-own) >= confidence:
            role = "own" if own >= 0.5 else "third_party"
    return dict(crash_detected=bool(positive), crash_score=float(score), involvement=role)


def ratio(x, y):
    return float(x / y) if y else None


def counts(rows, threshold):
    result = np.zeros(4, dtype=int)
    for r in rows:
        actual, positive = r["label"] == "crash", r["score"] >= threshold
        index = (0 if positive else 1) if actual else (2 if positive else 3)
        result[index] += 1
    return result


def summary(values):
    tp, fn, fp, tn = map(int, values)
    return dict(clips=tp+fn+fp+tn, caught=tp, missed=fn, false_alarms=fp, true_negatives=tn,
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                false_alarms_per_1000_negatives=ratio(1000*fp,fp+tn))


def report(rows, threshold, role_threshold=0.7):
    scored = [r for r in rows if r["label"] != "ambiguous"]
    if len({r["label"] for r in scored}) != 2:
        raise ValueError("Evaluation requires confirmed crashes and no-crash clips")
    overall = summary(counts(scored, threshold))
    by_group = defaultdict(list)
    for r in scored:
        by_group[r["recording_group"]].append(r)
    groups = np.array([counts(members,threshold) for members in by_group.values()])
    rng = np.random.default_rng(42)
    intervals = defaultdict(list)
    for _ in range(1000):
        sampled = summary(groups[rng.integers(len(groups), size=len(groups))].sum(axis=0))
        for key in ("precision", "recall", "false_alarms_per_1000_negatives"):
            if sampled[key] is not None:
                intervals[key].append(sampled[key])
    results = dict(overall=overall, independent_groups=len(groups),
                   recall_target_met=overall["recall"] >= 0.95,
                   grouped_95pct_ci={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in intervals.items()})
    tp, fn, fp, tn = counts(scored, threshold)
    results["prevalence"] = ratio(tp+fn, len(scored))
    tpr, fpr = overall["recall"], fp/(fp+tn)
    results["projected_precision"] = {str(p):ratio(tpr*p,tpr*p+fpr*(1-p)) for p in (.01,.05,.20)}
    results["always_crash"] = summary([tp+fn, 0, fp+tn, 0])
    p, r, ts = precision_recall_curve([x["label"] == "crash" for x in scored], [x["score"] for x in scored])
    results["precision_recall_curve"] = [dict(threshold=float(t),precision=float(a),recall=float(b))
                                         for t,a,b in zip(ts,p,r)]
    tags = {"night","distant","near_miss","impact_beginning","impact_middle","impact_end"}
    tags.update(tag for x in scored for tag in x["tags"])
    results["slices"] = {t:summary(counts([x for x in scored if t in x["tags"]],threshold)) for t in sorted(tags)}
    known = [x for x in scored if x["label"] == "no_crash" or x["involvement"] in {"own","third_party"}]
    roles = [decision(x["score"], x["own_score"], threshold, role_threshold)["involvement"] for x in known]
    results["involvement"] = {}
    for role in ("own","third_party"):
        actual = [x for x in scored if x["involvement"] == role]
        correct = sum(x["involvement"] == role and pred == role for x,pred in zip(known,roles))
        results["involvement"][role] = dict(count=len(actual),binary_recall=summary(counts(actual, threshold))["recall"],
                                             subtype_precision=ratio(correct,roles.count(role)),
                                             subtype_recall=ratio(correct,len(actual)))
    detected = [decision(x["score"],x["own_score"],threshold,role_threshold)["involvement"] for x in scored if x["score"] >= threshold]
    results["unknown_fraction_of_detections"] = ratio(detected.count("unknown"),len(detected))
    ambiguous = [x for x in rows if x["label"] == "ambiguous"]
    results["ambiguous"] = dict(count=len(ambiguous), predicted_crash=sum(x["score"] >= threshold for x in ambiguous))
    return results


def save_curve(result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6.4,4.5),dpi=150,layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    curve = result["precision_recall_curve"]
    recall = [p["recall"] for p in curve]+[0.]
    precision = [p["precision"] for p in curve]+[1.]
    ax.step(recall,precision,where="post",color="#145a86",label="Crash detector")
    ax.axhline(result["prevalence"],ls="--",color="#767676",label="Crash prevalence")
    point = result["overall"]
    if point["precision"] is not None:
        ax.scatter(point["recall"],point["precision"],color="#b14c23",zorder=3,label="Locked threshold")
    ax.set(xlim=(-.01,1.01),ylim=(-.01,1.01),xlabel="Crash recall",ylabel="Crash precision",
           title=f"Crash detection on the {result['split']} set ({point['clips']} clips)")
    ax.grid(alpha=.18)
    ax.legend(loc="lower left")
    fig.savefig(path)
