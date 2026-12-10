import random

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize


def build_pairs(meta, histories, neighbors, seed):
    n = len(meta)
    likes = np.zeros(n, dtype=int)
    views = np.zeros(n, dtype=int)
    users, items = [], []
    for u, history in enumerate(histories):
        for i, rating in history.items():
            views[i] += 1
            if rating == 1:
                users.append(u)
                items.append(i)
                likes[i] += 1

    # Два перехода RP3β от опорной статьи через пользователя к кандидату.
    matrix = csr_matrix((np.ones(len(items)), (users, items)), shape=(len(histories), n))
    graph = (normalize(matrix.T, norm="l1") @ normalize(matrix, norm="l1")).toarray()
    graph /= np.maximum(likes, 1) ** 0.5
    title = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                            dtype=np.float32).fit_transform(meta.title)
    title_sim = (title @ title.T).toarray()

    # Тексты статей используются только для автоматической разметки.
    body = TfidfVectorizer(min_df=2, max_df=0.5, max_features=20_000,
                           sublinear_tf=True, dtype=np.float32).fit_transform(meta.body)
    lexical = (body @ body.T).toarray()
    embedding = normalize(TruncatedSVD(48, random_state=seed).fit_transform(body))
    semantic = embedding @ embedding.T

    rows = []
    for source in range(n):
        base = {}
        for scores in (graph[source], title_sim[source]):
            order = np.argsort(-scores, kind="stable")
            top = order[(order != source) & (scores[order] > 0)][:neighbors]
            for rank, target in enumerate(top, 1):
                base[target] = base.get(target, 0) + 1 / (20 + rank)
        for target, score in base.items():
            related = lexical[source, target] >= 0.08 and semantic[source, target] >= 0.40
            rows.append((source, target, score, graph[source, target],
                         title_sim[source, target], int(related)))
    pairs = pd.DataFrame(rows, columns=["source", "target", "base", "graph", "title", "related"])
    pairs["log_views"] = np.log1p(views[pairs.target])
    pairs["like_rate"] = (likes[pairs.target] + 1) / (views[pairs.target] + 2)
    return pairs, likes


def fit_relevance(pairs, n_items, seed):
    # A → B и B → A должны попадать в одну часть разбиения.
    groups = np.minimum(pairs.source, pairs.target) * n_items + np.maximum(pairs.source, pairs.target)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, check = next(splitter.split(pairs, groups=groups))
    features = pairs[["graph", "title"]]
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    model.fit(features.iloc[train], pairs.related.iloc[train])
    pairs["relevance"] = model.predict_proba(features)[:, 1]
    return check


def anchors(history, limit, user, seed):
    liked = sorted(i for i, rating in history.items() if rating == 1)
    if len(liked) <= limit:
        return liked
    # Без дат берём воспроизводимую выборку опорных статей.
    return sorted(random.Random(user + seed).sample(liked, limit))


def rated_pairs(lists, seeds, ratings):
    # Ключ группы — (пользователь, опорная статья). Пропуски не считаем нулями.
    examples = []
    for u, sources in enumerate(seeds):
        for source in sources:
            for target, row in lists.get(source, ()):
                if target in ratings[u]:
                    examples.append((u, source, row, ratings[u][target]))
    return pd.DataFrame(examples, columns=["user", "source", "row", "rating"])


def fit_attractiveness(filtered, examples, seed):
    features = filtered[["relevance", "graph", "title", "log_views", "like_rate"]]
    model = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15, learning_rate=0.08,
                                           early_stopping=False, random_state=seed)
    model.fit(features.loc[examples.row], examples.rating)
    return model.predict_proba(features)[:, 1]
