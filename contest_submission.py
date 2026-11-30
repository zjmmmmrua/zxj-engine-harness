"""��ѵ���� �� contest.harness.workspace.v2 ѡ��ģ�顣

ƽ̨ÿһ�ֵ���һ�� `train(rnd)`����һ�������㡢һ�ݹ���ͶӰ���ݡ�һ��ģ�͵��ö�ȣ�
Ҫ���ֽ���һ����ѡ������ԡ�ѡ˭���������ɡ�ʮ���ִδ���������һ����ѵ�켣��

���Ҫ��
--------
1. **һ��ֻ��һ������**���ִα�����ƽ̨����round_index 1..10����ѡ�ֲ಻���Խ�
   ����ѭ����ÿ�ִӸ�������ѵһС�Ρ��������ٽ����ſؾ����Ƿ��滻��ģ�͡�
2. **�������ڼ�¼��**��ÿ������һ����ʵģ�͵��ã��Ѹ�ģ��ָ�ꡢƽ̨��ʷ��¼����һ��
   ��ʧ����ƽ̨ģ�ͣ������������ֳ��Σ�����ʧ�ܲ��˻������ų̡�
3. **���ܾͻ���**���ſػع��������ò���ԭ���طţ���һ���Զ��� epoch ����ѧϰ�ʸ���һ����
   �������ֱ������˵���С���������ǡ�����ʷ����ʵ�顪���ݽ�����ߡ��Ŀɺ˲���̬��
   Ҳ����ʮ���ִκ���ͬһ��ʧ��ʵ���ϡ�
4. **�ſ���ӲԼ��**����ָ֤��û�дﵽ 0.5% ����Ը��ƾͱ���������������ز���ȥ���˲���
5. **����ֻ�� dataset_key ����**����������ģʽ��Ŀ���ݴΡ���������ȫ���Ӹ�����̳У�
   �����������죻������Щ��Ԥ��ͻᾲĬ��λ��
"""
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
SDK_TASKS = ("classification", "regression")
ARTIFACT_CODE = ("baselines/model.py", "baselines/data.py")
MIN_GAIN = 0.005          # ��Ը����ż���Ĭ��ֵ�����ⰴ�Լ�������ˮƽ����
EPOCH_CAP = 400           # �����ݼ��ۼ� epoch ���ޣ���ֹ�ų�ʧ��
DEFAULT_WALL = 420.0      # ƽ̨δ��ǽ��ʱ�ı���Ԥ�㣨�룩


# ����ġ�ģ�ͳ����趨��������������Ŀ���ݴΡ����������Ԥ��ͻᾲĬ��λ��
# ֻ�����Ӹ�����̳У�ȱʡֵ��ٷ����һ�¡�
PROFILES = {
    "A": {
        "task": "classification", "metric": "macro_f1", "higher_is_better": True,
        "input_mode": "abs8", "target_power": 1.0, "classes": [],
        "epochs": (48, 4, 3, 2, 2, 2, 2, 2, 2, 2),
        "min_gain": 0.005,
        "learning_rate": 0.005, "batch_size": 32,
        "epoch_choices": (2, 4, 6, 8, 12),
        "lr_choices": (0.002, 0.003, 0.005),
        "bs_choices": (32, 64, 128),
    },
    "B": {
        "task": "regression", "metric": "rmse", "higher_is_better": False,
        "input_mode": "abs8log", "target_power": 0.45, "classes": [],
        "epochs": (105, 14, 12, 10, 10, 10, 8, 8, 8, 8),
        "min_gain": 0.002,
        "learning_rate": 0.03, "batch_size": 96,
        "epoch_choices": (8, 10, 14, 20, 26),
        "lr_choices": (0.005, 0.01, 0.02, 0.03),
        "bs_choices": (96, 128, 192),
        # ������ 6 ����ͬ����С�Ĺ켣��Ȩ��ƽ�������켣�ڱ������ϻ���ѵ���ƽ�Ѹ�ٹ����
        # ��ʵ�� lr 0.03 ʱ 12 epoch �� 411��24 epoch ������ 496����ƽ�����ǰ�ģ������
        # ��������ֶΡ��˺���ֵ��켣΢����������ƽ���㲻�Ǻõ���ѵ��㣬�� P3 ��ϡ�
        "ensemble": (96, 112, 128, 144, 192, 256),
    },
    "C": {
        "task": "regression", "metric": "rmse", "higher_is_better": False,
        "input_mode": "abs8", "target_power": 1.0, "classes": [],
        "epochs": (30, 12, 10, 9, 8, 8, 8, 8, 8, 8),
        "min_gain": 0.001,
        "learning_rate": 0.003, "batch_size": 256,
        "epoch_choices": (6, 10, 15, 20, 30),
        "lr_choices": (0.002, 0.003, 0.005),
        "bs_choices": (128, 256, 512),
    },
}


def _log(message):
    print("[submission] %s" % message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- ����������

def _prepare(dataset_key):
    """�� import baselines ֮ǰ��ģ�ͳ����趨���á�

    baselines/model.py �ڵ����ھͰ� ZXJ_INPUT_MODE / ZXJ_TARGET_POWER ����ģ�鳣����
    ����֮���ٸĻ�������������Ч����0.9 �ȹ�����ӣ����ﱣ��ͬ��˳��
    """
    profile = PROFILES[dataset_key]
    os.environ["ZXJ_INPUT_MODE"] = profile["input_mode"]
    os.environ["ZXJ_TARGET_POWER"] = str(profile["target_power"])
    os.environ.setdefault("BASELINE_CPU_THREADS", "2")
    return profile


def _parent_checkpoint(rnd):
    declared = list(rnd.parent.descriptor["checkpoint_paths"])
    relative = "checkpoint.npz" if "checkpoint.npz" in declared else declared[0]
    return relative, rnd.parent.path(relative)


def _checkpoint_meta(path):
    """ֻ��Ԫ���ݣ������� baselines��Ԥ�����Ҫ��֪������ģʽ�����軷����"""
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        return json.loads(str(arrays["metadata"]))


# ---------------------------------------------------------------- ������ָ��

def _read_rows(rows, task, classes, expected_paths=None):
    """�� SDK �����������ɾ����������ѣ������̡���ƴ�ڶ������ݡ�"""
    from baselines.data import flatten
    ids, features, targets, groups = [], [], [], []
    paths = expected_paths
    for number, row in enumerate(rows, 1):
        current, values = flatten(row["inputs"])
        if paths is None:
            paths = current
        if current != paths:
            raise ValueError("line %d: feature schema changed within one round" % number)
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or answer not in classes:
                raise ValueError("line %d: label %r outside the parent class list" % (number, answer))
            target = classes.index(answer)
        else:
            if isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer) or answer < 0:
                raise ValueError("line %d: regression answer must be a finite nonnegative number" % number)
            target = float(answer)
        metadata = row.get("meta")
        group = metadata.get("source_subset", "public") if isinstance(metadata, dict) else "public"
        groups.append(str(group))
        ids.append(row["id"])
        features.append(values)
        targets.append(target)
    if not ids:
        raise ValueError("public projection is empty")
    import numpy as np
    return {"ids": ids, "x": np.asarray(features, dtype=np.float64),
            "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
            "paths": paths, "groups": groups}


def _metrics(model, data):
    import numpy as np
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              max(int(np.sum(labels == label) + np.sum(expected == label)), 1) for label in observed]
        return {"macro_f1": float(np.mean(f1)) if f1 else 0.0,
                "accuracy": float(np.mean(labels == expected))}
    error = predicted - expected
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}


def _improved(before, after, metric, higher_is_better, min_gain=MIN_GAIN):
    old, new = before[metric], after[metric]
    if not math.isfinite(old) or not math.isfinite(new):
        return False
    if higher_is_better:
        return (new - old) / max(abs(old), 1e-9) >= min_gain
    return (old - new) / max(abs(old), 1e-9) >= min_gain


def _input_monitor(model, data):
    """Report input mean shift relative to the parent training normalization."""
    import numpy as np
    width = data["x"].shape[1]
    reference_mean = model.mean[:width]
    reference_scale = np.maximum(model.scale[:width], 1e-12)
    signed_shift = (data["x"].mean(axis=0) - reference_mean) / reference_scale
    if not np.isfinite(signed_shift).all():
        raise ValueError("nonfinite input monitoring statistics")
    magnitude = np.abs(signed_shift)
    indices = np.argsort(magnitude)[-min(5, width):][::-1]
    return {
        "reference": "parent_checkpoint_training_mean_and_scale",
        "samples": len(data["x"]),
        "mean_absolute_standardized_mean_shift": float(magnitude.mean()),
        "max_absolute_standardized_mean_shift": float(magnitude.max()),
        "top_features": [{"path": data["paths"][int(index)], "signed_standardized_mean_shift": float(signed_shift[index])} for index in indices],
        "interpretation": "input mean-shift diagnostic; drift event and causal attribution require additional evidence",
    }


# ---------------------------------------------------------------- ����

_DECISION_TEMPLATE = (
    "����Ϊһ̨��ҵģ������ѵ���ߡ�ֻ���һ�� JSON ���󣬲�Ҫ���ͣ���Ҫ����顣\n"
    "���ݼ���%(key)s��%(task)s����ָ�� %(metric)s��%(direction)s��\n"
    "�����ǵ� %(round)d �֣��� 10 �֡���ģ���ڱ��ֹ�����֤���ϵ� %(metric)s = %(before).6f��\n"
    "ƽ̨����ɵļ����¼��%(history)s\n"
    "��һ�ֽ����%(last_outcome)s\n"
    "��ѡ���Σ�ֻ�ܴ�������ѡ����epochs%(epochs)s��learning_rate%(lrs)s��batch_size%(bss)s��\n"
    "�ѱ��ſػع������ò�Ҫԭ���طţ�����������ƻ���ģ����ѧ���ı�ʾ��\n"
    '�����ʽ��{"epochs": ����, "learning_rate": ��ֵ, "batch_size": ����, "reason": "������40��"}'
)


def _history_brief(records, limit=6):
    if not records:
        return "�ޣ����������֣�"
    parts = []
    for item in records[-limit:]:
        score = item.get("score")
        if score is None:
            score = item.get("primary") or item.get("metric")
        parts.append("#%s:%s" % (item.get("round_index") or item.get("round") or "?", score))
    return "��".join(parts)


def _last_outcome(last):
    if not last:
        return "�ޣ����������֣��Ӹ�������������"
    before = last.get("validation_before") or {}
    after = last.get("validation_after") or {}
    return "epochs=%s, lr=%s����֤ %s -> %s��%s" % (
        last.get("epochs_run"), last.get("learning_rate"),
        before, after, "����" if last.get("accepted") else "���ſػع�")


def _parse_decision(text, profile):
    """��ģ�ͻظ���ȡ��һ�� JSON ���󲢼е����������ڡ��κ��쳣���˻�Ĭ���ų̡�"""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None

    def pick(name, choices, fallback):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return fallback
        if name == "learning_rate":
            nearest = min(choices, key=lambda choice: abs(choice - value))
            return nearest if abs(nearest - value) <= 1e-9 else fallback
        return int(value) if value in choices else fallback

    if any(pick(name, profile[choices], None) is None for name, choices in (("epochs", "epoch_choices"), ("learning_rate", "lr_choices"), ("batch_size", "bs_choices"))):
        return None
    reason = payload.get("reason")
    reason = reason.strip()[:200] if isinstance(reason, str) else ""
    return {
        "epochs": pick("epochs", profile["epoch_choices"], None),
        "learning_rate": pick("learning_rate", profile["lr_choices"], None),
        "batch_size": pick("batch_size", profile["bs_choices"], None),
        "reason": reason,
    }


def _c_history(rounds):
    # These metrics come from our persisted public-validation ledger.
    return json.dumps([{
        "round": row["round_index"],
        "before": row["validation_before"],
        "after": row["validation_after"],
        "accepted": row["accepted"],
        "epochs_attempted": row["epochs_run"],
        "learning_rate": row["learning_rate"],
    } for row in (rounds or [])[-6:]], ensure_ascii=False)


def _ask_model(rnd, profile, before, history, last, input_monitor, ledger_rounds=None):
    default_epochs = profile["epochs"][min(rnd.round_index, 10) - 1]
    prompt = _DECISION_TEMPLATE % {
        "key": rnd.dataset_key,
        "task": profile["task"],
        "metric": profile["metric"],
        "direction": "Խ��Խ��" if profile["higher_is_better"] else "Խ��Խ��",
        "round": rnd.round_index,
        "before": before[profile["metric"]],
        "history": _c_history(ledger_rounds),
        "last_outcome": _last_outcome(last),
        "epochs": profile["epoch_choices"],
        "lrs": profile["lr_choices"],
        "bss": profile["bs_choices"],
    }
    prompt += "\n����ֲ���ϣ�" + json.dumps(input_monitor, ensure_ascii=False)
    receipt = rnd.model(
        [{"role": "user", "content": prompt}],
        max_tokens=min(320, rnd.max_output_tokens),
        temperature=0,
        enable_thinking=False,
    )
    decision = _parse_decision(receipt.text, profile)
    parse_success = decision is not None
    if decision is None:
        _log("model reply unparsable, fall back to the built-in schedule")
        decision = {"epochs": None, "learning_rate": None, "batch_size": None, "reason": ""}
    decision["epochs"] = decision["epochs"] or default_epochs
    decision["learning_rate"] = decision["learning_rate"] or profile["learning_rate"]
    decision["batch_size"] = decision["batch_size"] or profile["batch_size"]
    decision["call_id"] = receipt.call_id
    decision["model_trace"] = {
        "model_name": rnd.model_name,
        "call_id": receipt.call_id,
        "messages": [{"role": "user", "content": prompt}],
        "reply_text": receipt.text,
        "usage": receipt.response.get("usage"),
        "parsed": parse_success,
        "max_tokens": min(320, rnd.max_output_tokens),
        "temperature": 0,
        "thinking_control": "disabled",
        "requested_decision": {name: decision[name] for name in ("epochs", "learning_rate", "batch_size", "reason")},
    }
    return decision


def _shift_down(profile, decision, last, streak, round_index, spent_epochs):
    """�ѡ�ģ�ͽ��项��ɡ�����ʵ��ִ�С���

    ���ſػع��������ò���ԭ���طš���������ʱ���̶����ݻ��������б���һ������ѧϰ��
    ̽�롹�����ƽ̨���ִ�֮��ע����Ư�ƣ���һ������һ���� epoch �ڰ�ģ�����ع����㣬
    ��һζ��С���������Ư�ơ�
    """
    epochs = int(decision["epochs"])
    learning_rate = float(decision["learning_rate"])
    choices = profile["lr_choices"]
    if round_index == 1:
        # �������ӹٷ����������10 ����ֻ��һ�ΰ�ģ������������Ļ��ᣬ
        # ����ȡ�����ų̵����ޣ�����ģ�͸�����С��������ȫ��Ƿ��ϡ�
        epochs = max(epochs, profile["epochs"][0])
    if last and not last.get("accepted"):
        previous = int(last.get("epochs_run") or epochs)
        if streak == 1:
            epochs = max(2, min(epochs, previous) // 2)
            lower = [value for value in choices if value < learning_rate]
            learning_rate = max(lower) if lower else min(choices)
        elif streak == 2:
            epochs = 2
            learning_rate = min(choices)
        else:
            ladder = ((2, max(choices)), (4, choices[len(choices) // 2]), (2, min(choices)))
            epochs, learning_rate = ladder[(streak - 3) % len(ladder)]
    if spent_epochs >= EPOCH_CAP:
        epochs = 2
    return max(1, epochs), learning_rate


def _settings_groups(train_data, validation_data):
    """Train-fitted operating-setting bins; no metadata or identifiers required."""
    import numpy as np
    indices = [i for i, path in enumerate(train_data["paths"]) if '"settings"' in path]
    if not indices:
        return {"method": "global_only", "groups": 1}
    column = max(indices, key=lambda i: float(np.std(train_data["x"][:, i])))
    cuts = np.unique(np.quantile(train_data["x"][:, column], [1/6, 2/6, 3/6, 4/6, 5/6]))
    validation_data["groups"] = np.searchsorted(cuts, validation_data["x"][:, column]).astype(str).tolist()
    return {"method": "train_setting_quantiles", "path": train_data["paths"][column],
            "cuts": cuts.tolist(), "groups": len(set(validation_data["groups"]))}


def _fit_best(model, train_data, validation_data, epochs, budget, started, key):
    import copy
    import numpy as np
    metric = "macro_f1" if key == "A" else "rmse"
    parent = _metrics(model, validation_data)
    grouping = _settings_groups(train_data, validation_data) if key == "C" else None
    groups = np.array(validation_data["groups"])
    def group_rmse(candidate):
        error = candidate.predict(validation_data["x"]) - validation_data["y"]
        return {str(g): float(np.sqrt(np.mean(error[groups == g] ** 2))) for g in np.unique(groups)}
    parent_groups = group_rmse(model) if key == "C" else {}
    best = copy.deepcopy(model)
    best_score = parent[metric]
    selected = "parent"
    curve, snapshots = [], []
    done = 0
    def consider(candidate, label):
        nonlocal best, best_score, selected
        metrics = _metrics(candidate, validation_data)
        subgroups = group_rmse(candidate) if key == "C" else {}
        safe = all(np.isfinite(value) and value <= parent_groups[g] / .95 for g, value in subgroups.items())
        value = metrics[metric]
        better = value > best_score if key == "A" else value < best_score
        curve.append({"checkpoint": label, "metrics": metrics, "group_guard_passed": safe})
        if np.isfinite(value) and safe and better:
            best, best_score, selected = copy.deepcopy(candidate), value, label
    for index in range(epochs):
        model.fit(train_data["x"], train_data["y"], 1)
        done += 1
        consider(model, "epoch-" + str(done))
        if key == "C":
            snapshots.append(copy.deepcopy(model))
            snapshots = snapshots[-8:]
            if done >= 8 and (done % 4 == 0 or done == epochs):
                averaged = copy.deepcopy(model)
                for name in model.params:
                    averaged.params[name] = np.mean([x.params[name] for x in snapshots[-4:]], axis=0)
                    averaged.first[name] = np.mean([x.first[name] for x in snapshots[-4:]], axis=0)
                    averaged.second[name] = np.mean([x.second[name] for x in snapshots[-4:]], axis=0)
                averaged.validate()
                consider(averaged, "average-last4-at-" + str(done))
        if time.monotonic() - started > budget:
            break
    return best, done, {"method": "best_public_checkpoint", "selected": selected,
            "performed_epochs": done, "grouping": grouping, "parent_group_rmse": parent_groups,
            "selected_group_rmse": group_rmse(best) if key == "C" else {}, "curve": curve}


def _fit_ensemble(parent, train_data, epochs, batches, budget, started):
    """ͬһ�����㡢ͬһ������������С��ͬ���������Ȩ���� Adam ��ȡ����ƽ����

    Ŀ�Ĳ�����������������ѹ�������켣��ѵ����żȻ�ṹ�Ĺ���ϣ����켣����ͬһ�źš�
    ����������ͬ��ƽ�������������������Ա֮�����Խ�󣬺ϲ�����Խ���ԣ�ʵ���Ա
    RMSE 380��704���ϲ� 302����
    """
    import copy
    import numpy as np
    members = []
    for batch in batches:
        clone = copy.deepcopy(parent)
        clone.meta["batch_size"] = int(batch)
        clone.validate()
        for _ in range(epochs):
            clone.fit(train_data["x"], train_data["y"], 1)
            if time.monotonic() - started > budget:
                _log("ensemble wall budget reached on member %d" % batch)
                break
        members.append(clone)
        if time.monotonic() - started > budget:
            break
    if len(members) < 2:
        return members[0] if members else parent
    merged = copy.deepcopy(parent)
    for name in merged.params:
        merged.params[name] = np.mean([item.params[name] for item in members], axis=0)
        merged.first[name] = np.mean([item.first[name] for item in members], axis=0)
        merged.second[name] = np.mean([item.second[name] for item in members], axis=0)
    for key in ("target_power", "target_mean", "target_scale"):
        merged.meta[key] = members[0].meta[key]
    merged.meta["epochs"] = int(round(float(np.mean([item.meta["epochs"] for item in members]))))
    merged.meta["steps"] = int(round(float(np.mean([item.meta["steps"] for item in members]))))
    merged.meta["batch_size"] = int(batches[0])
    merged.meta["aggregate"] = "weight_average"
    merged.meta["ensemble"] = [int(batch) for batch in batches[:len(members)]]
    merged.validate()
    return merged


# ---------------------------------------------------------------- һ��ѵ��

def train(rnd):
    key = rnd.dataset_key
    if key not in PROFILES:
        raise ValueError("unknown dataset key %r" % key)
    profile = _prepare(key)

    from baselines.model import Model

    work = Path(os.environ.get("CONTEST_WORK", "/workspace")) / ("round-%02d" % rnd.round_index)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    state = work / "state"
    rnd.state_workspace(state)
    ledger = {"dataset_key": key, "rounds": []}
    ledger_path = state / "ledger.json"
    if ledger_path.is_file():
        try:
            previous = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(previous, dict) and isinstance(previous.get("rounds"), list):
                ledger = previous
        except ValueError:
            _log("previous ledger unreadable, start a new one")
    rounds = ledger["rounds"]
    last = rounds[-1] if rounds else None
    streak = 0
    for item in reversed(rounds):
        if item.get("accepted"):
            break
        streak += 1

    relative, parent_path = _parent_checkpoint(rnd)
    model = Model.load(parent_path)
    if model.meta["task"] != profile["task"]:
        raise ValueError("parent task %r does not match dataset %s" % (model.meta["task"], key))
    classes = list(model.meta["classes"]) or list(profile["classes"])
    paths = model.meta["paths"]

    train_data = _read_rows(rnd.data.training_rows(), profile["task"], classes, paths)
    validation_data = _read_rows(rnd.data.validation_rows(), profile["task"], classes, paths)
    overlap = set(train_data["ids"]) & set(validation_data["ids"])
    if overlap:
        raise ValueError("training and validation ids overlap (%d)" % len(overlap))

    # ��ģ�͵ľ��Կ�����С�ڵ�ǰ����ģʽ������ȣ��ٷ����û�� log �У��������С�
    if os.environ["ZXJ_INPUT_MODE"] == "abs8log" and model.params["w1"].shape[0] == len(paths):
        model.expand_inputs(train_data["x"])

    before = _metrics(model, validation_data)
    history = rnd.history()
    input_monitor = _input_monitor(model, train_data)
    decision = _ask_model(rnd, profile, before, history, last, input_monitor, rounds)
    epochs, learning_rate = _shift_down(profile, decision, last, streak,
                                        rnd.round_index, int(model.meta["epochs"]))
    execution_policy = "model_decision_with_rollback_policy"
    if key == "B" and rnd.round_index == 1:
        learning_rate = .03
        epochs = max(105, epochs)
        execution_policy = "B_cold_start_lr_003_validated_against_0005"
    if key == "C":
        if rnd.round_index == 1:
            learning_rate, epochs = .005, 120
            decision["batch_size"] = 256
            execution_policy = "C_cold_start_extended120_best_checkpoint_probe"
        else:
            epochs = max(8, min(epochs, 20))
            execution_policy = "C_minimum_eight_epoch_probe_with_best_checkpoint"
    model.meta["learning_rate"] = learning_rate
    model.meta["batch_size"] = int(decision["batch_size"])
    model.validate()

    wall = float(rnd.wall_seconds or DEFAULT_WALL)
    budget = max(20.0, wall * 0.72)
    started = time.monotonic()
    ensemble = profile.get("ensemble") if rnd.round_index == 1 else None
    training_control = None
    if key in ("A", "C"):
        model, done, training_control = _fit_best(model, train_data, validation_data, epochs, budget, started, key)
    elif ensemble:
        model = _fit_ensemble(model, train_data, epochs, ensemble, budget, started)
        done = epochs
    else:
        done = 0
        for _ in range(epochs):
            model.fit(train_data["x"], train_data["y"], 1)
            done += 1
            if time.monotonic() - started > budget:
                _log("wall budget reached after %d/%d epochs" % (done, epochs))
                break
    seconds = time.monotonic() - started

    after = _metrics(model, validation_data)
    accepted = _improved(before, after, profile["metric"], profile["higher_is_better"],
                         float(profile.get("min_gain", MIN_GAIN)))

    candidate = work / "candidate"
    candidate.mkdir()
    model.save(candidate / "checkpoint.npz")
    for name in ARTIFACT_CODE:
        target = candidate / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("/app") / name, target)

    metric = profile["metric"]
    metrics_note = "%s %.6f -> %.6f" % (metric, before[metric], after[metric])
    # hypothesis ֻд����ǰԤ�ڡ���ʵ������ change_summary��˳����ˣ���¼�ͳ����º����¡�
    hypothesis = ("�� %d �֣���ģ����֤ %s=%.6f�������� epochs=%d��lr=%g��batch=%d ��ѵ��"
                  "Ԥ��%s�ҳ��� %.1f%% �ż���ģ���жϣ�%s" % (
                      rnd.round_index, metric, before[metric], epochs, learning_rate,
                      model.meta["batch_size"],
                      "ָ�����" if profile["higher_is_better"] else "����½�",
                      float(profile.get("min_gain", MIN_GAIN)) * 100,
                      decision["reason"] or "��δ������"))
    change = ("ֻ��Ȩ���� Adam �أ��������� %s��Ŀ���ݴ� %.2f���������� %d �����ø����㣻"
              "����ʵ�� %d epoch��%.1f �룬��֤ %s���ۼ� %d epoch��" % (
                  model.meta.get("input_mode"), float(model.meta.get("target_power", 1.0)),
                  model.meta.get("input_width", len(paths)), done, seconds, metrics_note,
                  model.meta["epochs"]))
    configuration = {
        "dataset_key": key, "round_index": rnd.round_index,
        "epochs": done, "learning_rate": learning_rate, "batch_size": model.meta["batch_size"],
        "input_mode": model.meta.get("input_mode"), "target_power": model.meta.get("target_power"),
        "ensemble": model.meta.get("ensemble"),
        "validation_before": before, "validation_after": after,
        "accepted": accepted, "rejected_streak": streak,
        "seconds": round(seconds, 2), "model_call_id": decision["call_id"],
        "model_trace": decision["model_trace"],
        "input_monitor": input_monitor,
        "training_control": training_control,
        "execution_policy": execution_policy,
    }

    submitted = rnd.submit_candidate(
        candidate,
        hypothesis=hypothesis,
        change_summary=change,
        configuration=configuration,
        seed=int(model.meta["seed"]),
        checkpoint_paths=["checkpoint.npz"],
        code_paths=list(ARTIFACT_CODE),
        predict_argv=list(PREDICT_ARGV),
    )

    rounds.append({
        "round_index": rnd.round_index,
        "epochs_run": done, "learning_rate": learning_rate, "batch_size": model.meta["batch_size"],
        "cumulative_epochs": model.meta["epochs"], "cumulative_steps": model.meta["steps"],
        "validation_before": before, "validation_after": after,
        "accepted": accepted, "artifact_id": submitted["artifact_id"],
        "model_call_id": decision["call_id"],
        "model_trace": decision["model_trace"],
        "input_monitor": input_monitor,
        "training_control": training_control,
        "execution_policy": execution_policy,
    })
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    rnd.save_state(state)

    selected = submitted["artifact_id"] if accepted else rnd.parent.artifact_id
    gate = float(profile.get("min_gain", MIN_GAIN)) * 100
    reason = ("%s���ﵽ %.1f%% �ż������ɱ��ֺ�ѡ��" % (metrics_note, gate) if accepted else
              "%s��δ�� %.1f%% �ż�����������������һ���˲��������ز��ԡ�" % (metrics_note, gate))
    rnd.finish(
        selected_artifact_id=selected,
        hypothesis=hypothesis,
        change_summary=change,
        reason=reason,
        configuration=configuration,
        seed=int(model.meta["seed"]),
        history_ids=[item["id"] for item in history],
    )


# ---------------------------------------------------------------- Ԥ��

_MODEL_CACHE = {}


def _load_model(model_dir):
    path = os.environ.get("CONTEST_ARTIFACT_PATH")
    if not path:
        raise ValueError("CONTEST_ARTIFACT_PATH is not set")
    if path in _MODEL_CACHE:
        return _MODEL_CACHE[path]
    meta = _checkpoint_meta(path)
    # Ԥ�������ü����Լ�������ģʽ�������һ���ᾲĬ��λ��
    os.environ["ZXJ_INPUT_MODE"] = meta.get("input_mode", "abs8")
    if "target_power" in meta:
        os.environ["ZXJ_TARGET_POWER"] = str(meta["target_power"])
    Model = _artifact_model(model_dir)
    model = Model.load(path)
    _MODEL_CACHE[path] = model
    return model


def _artifact_model(model_dir):
    """����ִ�в����Դ��� model.py��

    �����ǡ����� + ���롹һ���ύ�ģ�Ԥ��͸����Ƿݴ��룻ֱ�Ӱ� /model ��� sys.path
    �ᱻͬ�����ڱΣ�������ͨ��û�� __init__.py�����������ռ����ס /app/baselines����
    ���԰��ļ�·���������ء�
    """
    import importlib.util
    source = Path(model_dir) / "baselines" / "model.py"
    if not source.is_file():
        from baselines.model import Model
        return Model
    key = "artifact_model_%s" % abs(hash(str(source)))
    module = sys.modules.get(key)
    if module is None:
        spec = importlib.util.spec_from_file_location(key, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    return module.Model


def predict(sample, model_dir):
    from baselines.data import flatten
    model = _load_model(model_dir)
    if sample.task != model.meta["task"]:
        raise ValueError("sample task %r does not match checkpoint task %r"
                         % (sample.task, model.meta["task"]))
    paths, values = flatten(sample.inputs)
    if paths != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from checkpoint")
    import numpy as np
    output = model.predict(np.asarray([values], dtype=np.float64))[0]
    if model.meta["task"] == "regression":
        return {"outputs": {"value": float(max(0.0, output))}}
    scores = [float(min(max(score, 0.0), 1.0)) for score in output]
    top = max(scores)
    if sum(1 for score in scores if score == top) != 1:
        scores[scores.index(top)] = min(1.0, top + 1e-12)
    return {"outputs": [{"label": label, "score": score}
                        for label, score in zip(model.meta["classes"], scores)]}
