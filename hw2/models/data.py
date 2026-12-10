import csv
import gzip
import json
import random
from collections import Counter

import pandas as pd


def ratings(field):
    # В CSV ключи словарей заключены в одинарные кавычки и содержат только ID.
    return {int(k): v for k, v in json.loads(field.replace("'", '"')).items()}


def sample_users(folder, size, min_history, seed):
    rng = random.Random(seed)
    sample = []
    all_items = set()
    n_train = n_test = eligible = 0
    csv.field_size_limit(16_000_000)
    with gzip.open(folder / "user_ratings.gz", "rt", encoding="utf-8", newline="") as f:
        for n_users, row in enumerate(csv.DictReader(f), 1):
            train = ratings(row["trainRatings"])
            test = ratings(row["testRatings"])
            all_items.update(train)
            all_items.update(test)
            n_train += len(train)
            n_test += len(test)
            if len(train) < min_history:
                continue
            eligible += 1
            # Резервуар даёт всем подходящим пользователям одинаковый шанс.
            slot = eligible - 1 if eligible <= size else rng.randrange(eligible)
            if slot < size:
                record = (int(row["userId"]), train, test)
                if eligible <= size:
                    sample.append(record)
                else:
                    sample[slot] = record

    sample_items = {i for _, train, test in sample for part in (train, test) for i in part}
    counts = pd.DataFrame([
        [n_users, len(all_items), n_train, n_test],
        [len(sample), len(sample_items), sum(len(t) for _, t, _ in sample),
         sum(len(t) for _, _, t in sample)],
    ], index=["Весь архив", "Подвыборка"],
       columns=["Пользователи", "Статьи", "Train", "Test"])
    return sorted(sample, key=lambda row: row[0]), counts


def split_train(sample, seed):
    parts = []
    for user, train, _ in sample:
        items = sorted(train)
        random.Random(user + seed).shuffle(items)
        first, second = len(items) * 6 // 10, len(items) * 8 // 10
        parts.append(tuple({i: train[i] for i in group} for group in
                           (items[:first], items[first:second], items[second:])))
    return parts


def catalog(folder, parts, limit):
    counts = Counter(i for history, _, _ in parts for i in history)
    selected = set(sorted(counts, key=lambda i: (-counts[i], i))[:limit])
    rows = []
    with gzip.open(folder / "item_meta.gz", "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item = int(row["itemId"])
            if item in selected and row["title"].strip() and row["content"].strip():
                rows.append((item, row["title"].strip(), row["content"][:2000]))
    return (pd.DataFrame(rows, columns=["item", "title", "body"]).drop_duplicates("item")
            .sort_values("item").reset_index(drop=True))


def encode(part, index):
    return {index[i]: value for i, value in part.items() if i in index}
