import numpy as np
import pandas as pd


def make_lists(pairs, score):
    ordered = pairs.sort_values(["source", score, "target"], ascending=[True, False, True])
    return {s: list(zip(group.target, group[score])) for s, group in ordered.groupby("source")}


def recommend(lists, seeds, seen, k):
    ranks = []
    for sources, known in zip(seeds, seen):
        best = {}
        for source in sources:
            for target, score in lists.get(source, ()):
                if target not in known:
                    best[target] = max(score, best.get(target, -np.inf))
        ranks.append(sorted(best, key=lambda i: (-best[i], i))[:k])
    return ranks


def eligible_targets(raw, item_index, seen, seeds):
    targets = []
    dropped = dict(outside=0, seen=0, no_anchor=0)
    positives = 0
    for ratings, known, sources in zip(raw, seen, seeds):
        target = set()
        for item, value in ratings.items():
            if value != 1:
                continue
            positives += 1
            if item not in item_index:
                dropped["outside"] += 1
            elif item_index[item] in known:
                dropped["seen"] += 1
            elif not sources:
                dropped["no_anchor"] += 1
            else:
                target.add(item_index[item])
        targets.append(target)
    users = sum(bool(t) for t in targets)
    kept = sum(map(len, targets))
    assert positives == kept + sum(dropped.values())
    stats = {"Пользователей": len(targets), "Без опоры": sum(not s for s in seeds),
             "С опорой, без цели": sum(bool(s) and not t for s, t in zip(seeds, targets)),
             "В оценке": users, "Лайков": positives, "Вне каталога": dropped["outside"],
             "Уже просмотрены": dropped["seen"], "Без опоры (лайки)": dropped["no_anchor"],
             "Целей в оценке": kept}
    return targets, stats


def metrics(ranks, targets, k):
    discounts = 1 / np.log2(np.arange(k) + 2)
    values = []
    for rank, target in zip(ranks, targets):
        if target:
            hits = [i in target for i in rank[:k]]
            dcg = np.dot(hits, discounts[:len(hits)])
            idcg = discounts[:min(k, len(target))].sum()
            values.append((dcg / idcg, sum(hits) / len(target)))
    return pd.Series(np.mean(values, axis=0), index=[f"NDCG@{k}", f"Recall@{k}"])


def group_ndcg(examples, pairs):
    table = examples.join(pairs[["target", "relevance", "attractiveness"]], on="row")
    key = ["user", "source"]
    # Обе оценки нужны, чтобы перестановка могла изменить качество.
    table = table[table.groupby(key).rating.transform("nunique") == 2].copy()
    positives = table.groupby(key).rating.sum().clip(upper=10)
    discounts = 1 / np.log2(np.arange(10) + 2)
    ideal = np.cumsum(discounts)[positives.to_numpy() - 1]
    result = {}
    for score in ["relevance", "attractiveness"]:
        ranked = table.sort_values([score, "target"], ascending=[False, True]).copy()
        rank = ranked.groupby(key).cumcount()
        ranked["gain"] = ranked.rating * np.where(rank < 10, discounts[rank.clip(upper=9)], 0)
        dcg = ranked.groupby(key).gain.sum().reindex(positives.index)
        result[score] = np.mean(dcg.to_numpy() / ideal)
    return pd.Series(result, name="NDCG@10"), len(positives), len(table)
