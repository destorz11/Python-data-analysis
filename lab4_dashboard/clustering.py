"""Расчеты для дашборда: загрузка данных, три алгоритма, подбор параметров, метрики.

Модуль не зависит от Streamlit, поэтому его можно проверить отдельно
(см. tests/test_clustering.py). Параметры по умолчанию взяты из лабораторных 1-3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / 'data' / 'Econom_Cities_data.csv'
MISSING_CODE = -9999
BASE_FEATURES = ['Work', 'Price', 'Salary']
NOISE = -1
NOISE_NAME = 'Шум'
KMEANS_N_INIT = 50
RANDOM_STATE = 0

ALGORITHMS = {
    'ward': 'Иерархический (Уорд)',
    'kmeans': 'k-средние',
    'dbscan': 'DBSCAN',
}

FEATURE_SPACES = {
    'main': {
        'title': 'Work, Price, Salary',
        'features': ['Work', 'Price', 'Salary'],
        # Кластеры нумерую по убыванию этого признака, как в лабораторных.
        'rank_by': 'Salary',
    },
    'real': {
        'title': 'Work, RealWage',
        'features': ['Work', 'RealWage'],
        'rank_by': 'RealWage',
    },
}

# Параметры, выбранные в лабораторных 1-3.
DEFAULT_PARAMS = {
    'main': {
        'ward': {'k': 4},
        'kmeans': {'k': 4},
        'dbscan': {'eps': 0.80, 'min_samples': 5},
    },
    'real': {
        'ward': {'k': 4},
        'kmeans': {'k': 4},
        'dbscan': {'eps': 0.50, 'min_samples': 4},
    },
}

# Названия групп из лабораторных, в порядке убывания признака rank_by.
LAB_NAMES = {
    ('main', 'ward'): ['Элитки', 'Богачи', 'Бюджетные города', 'Работяги'],
    ('main', 'kmeans'): ['Элитки', 'Богачи', 'Скромные доходы', 'Длинная смена'],
    ('main', 'dbscan'): ['Высокая зарплата', 'Низкая зарплата'],
    ('real', 'ward'): [
        'Высокая способность', 'Средняя способность', 'Низкая способность', 'Длинный день',
    ],
    ('real', 'kmeans'): [
        'Высокая способность', 'Средняя способность', 'Длинный день', 'Низкая способность',
    ],
    ('real', 'dbscan'): ['Высокая способность', 'Средняя способность', 'Длинный день'],
}


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    raw: pd.DataFrame          # файл как есть, 48 строк
    clean: pd.DataFrame        # 46 городов, индекс City, плюс RealWage
    excluded: pd.DataFrame     # строки, убранные из-за -9999


def load_dataset(path: Path = DATA_PATH) -> Dataset:
    raw = pd.read_csv(path, sep=';', decimal=',')
    with_nan = raw.copy()
    with_nan[BASE_FEATURES] = with_nan[BASE_FEATURES].replace(MISSING_CODE, np.nan)
    missing = with_nan[BASE_FEATURES].isna().any(axis=1)

    excluded = raw.loc[missing].set_index('City')
    clean = with_nan.loc[~missing].copy()
    clean['Work'] = clean['Work'].astype(int)
    clean = clean.set_index('City')
    clean['RealWage'] = clean['Salary'] / clean['Price'] * 100
    return Dataset(raw=raw, clean=clean, excluded=excluded)


def scale(clean: pd.DataFrame, features: list[str]) -> np.ndarray:
    return StandardScaler().fit_transform(clean[features])


def iqr_outliers(clean: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for column in features:
        q1, q3 = clean[column].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        cities = clean.index[(clean[column] < low) | (clean[column] > high)]
        rows.append({
            'Признак': column,
            'Нижняя граница': round(low, 2),
            'Верхняя граница': round(high, 2),
            'Выбросы': ', '.join(cities) if len(cities) else '—',
        })
    return pd.DataFrame(rows).set_index('Признак')


# ---------------------------------------------------------------------------
# Кластеризация
# ---------------------------------------------------------------------------

@dataclass
class ClusterResult:
    algorithm: str
    space: str
    params: dict
    labels: pd.Series                 # 1..k по убыванию rank_by, шум = -1
    names: dict                       # номер -> название
    roles: pd.Series | None = None    # для DBSCAN: основная / граничная / шум
    linkage_matrix: np.ndarray | None = None
    inertia: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def named(self) -> pd.Series:
        return self.labels.map(self.names)

    @property
    def order(self) -> list[str]:
        """Названия в порядке номеров, шум в конце."""
        numbers = sorted(n for n in self.names if n != NOISE)
        result = [self.names[n] for n in numbers]
        if NOISE in self.names:
            result.append(self.names[NOISE])
        return result

    @property
    def n_clusters(self) -> int:
        return int(self.labels[self.labels != NOISE].nunique())

    @property
    def n_noise(self) -> int:
        return int((self.labels == NOISE).sum())

    @property
    def is_default(self) -> bool:
        return self.params == DEFAULT_PARAMS[self.space][self.algorithm]


def renumber(raw_labels, values: pd.Series) -> pd.Series:
    """Номера 1..k по убыванию среднего values, шум остается -1."""
    labels = pd.Series(np.asarray(raw_labels), index=values.index)
    kept = labels != NOISE
    order = values[kept].groupby(labels[kept]).mean().sort_values(ascending=False).index
    mapping = {old: new for new, old in enumerate(order, start=1)}
    mapping[NOISE] = NOISE
    return labels.map(mapping).astype(int)


def cluster_names(space: str, algorithm: str, params: dict, labels: pd.Series) -> dict:
    numbers = sorted(n for n in labels.unique() if n != NOISE)
    lab = LAB_NAMES.get((space, algorithm))
    use_lab = params == DEFAULT_PARAMS[space][algorithm] and lab and len(lab) == len(numbers)
    names = {n: (lab[i] if use_lab else f'Кластер {n}') for i, n in enumerate(numbers)}
    if (labels == NOISE).any():
        names[NOISE] = NOISE_NAME
    return names


def run(clean: pd.DataFrame, space: str, algorithm: str, params: dict) -> ClusterResult:
    features = FEATURE_SPACES[space]['features']
    rank_values = clean[FEATURE_SPACES[space]['rank_by']]
    X = scale(clean, features)
    roles = None
    Z = None
    inertia = None

    if algorithm == 'ward':
        Z = linkage(X, method='ward', metric='euclidean')
        raw = fcluster(Z, t=params['k'], criterion='maxclust')
    elif algorithm == 'kmeans':
        model = KMeans(
            n_clusters=params['k'], init='k-means++',
            n_init=KMEANS_N_INIT, random_state=RANDOM_STATE,
        ).fit(X)
        raw = model.labels_
        inertia = float(model.inertia_)
    elif algorithm == 'dbscan':
        model = DBSCAN(eps=params['eps'], min_samples=params['min_samples']).fit(X)
        raw = model.labels_
        core = np.zeros(len(X), dtype=bool)
        core[model.core_sample_indices_] = True
        roles = pd.Series(
            np.where(raw == NOISE, 'шум', np.where(core, 'основная', 'граничная')),
            index=clean.index,
        )
    else:
        raise ValueError(f'Неизвестный алгоритм: {algorithm}')

    labels = renumber(raw, rank_values)
    return ClusterResult(
        algorithm=algorithm,
        space=space,
        params=dict(params),
        labels=labels,
        names=cluster_names(space, algorithm, params, labels),
        roles=roles,
        linkage_matrix=Z,
        inertia=inertia,
    )


# ---------------------------------------------------------------------------
# Метрики и сравнение
# ---------------------------------------------------------------------------

def quality(X: np.ndarray, labels, mask=None) -> dict:
    """Silhouette, Davies–Bouldin, Calinski–Harabasz без шума.

    mask позволяет посчитать метрики на заданном подмножестве городов
    (например, на тех, кого DBSCAN не отнес к шуму).
    """
    labels = np.asarray(labels)
    keep = labels != NOISE
    if mask is not None:
        keep &= np.asarray(mask)
    used_labels = labels[keep]
    n_clusters = len(set(used_labels))
    result = {
        'Кластеров': len(set(labels) - {NOISE}),
        'Шум, городов': int((labels == NOISE).sum()),
        'Шум, доля': float((labels == NOISE).mean()),
        'Городов в расчете': int(keep.sum()),
        'Silhouette': np.nan,
        'Davies–Bouldin': np.nan,
        'Calinski–Harabasz': np.nan,
    }
    if 2 <= n_clusters < keep.sum():
        result['Silhouette'] = float(silhouette_score(X[keep], used_labels))
        result['Davies–Bouldin'] = float(davies_bouldin_score(X[keep], used_labels))
        result['Calinski–Harabasz'] = float(calinski_harabasz_score(X[keep], used_labels))
    return result


def sizes_text(result: ClusterResult) -> str:
    counts = result.named.value_counts()
    return ', '.join(f'{name}: {counts.get(name, 0)}' for name in result.order)


def ari_matrix(results: dict[str, ClusterResult]) -> pd.DataFrame:
    """Adjusted Rand между разбиениями. Шум считается отдельной группой."""
    keys = list(results)
    matrix = pd.DataFrame(index=keys, columns=keys, dtype=float)
    for a in keys:
        for b in keys:
            matrix.loc[a, b] = adjusted_rand_score(results[a].labels, results[b].labels)
    return matrix


def crosstab_cities(a: ClusterResult, b: ClusterResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Таблица сопряженности и списки городов в каждой ячейке."""
    counts = pd.crosstab(a.named, b.named).reindex(index=a.order, columns=b.order, fill_value=0)
    cities = pd.DataFrame('', index=counts.index, columns=counts.columns)
    frame = pd.DataFrame({'a': a.named, 'b': b.named})
    for (row, col), group in frame.groupby(['a', 'b']):
        cities.loc[row, col] = ', '.join(group.index)
    return counts, cities


def centroid_distances(X: np.ndarray, labels: pd.Series) -> pd.Series:
    """Расстояние от города до центра своей группы в z-оценках (шум не считается)."""
    frame = pd.DataFrame(X, index=labels.index)
    kept = labels != NOISE
    centers = frame[kept].groupby(labels[kept]).mean()
    dist = pd.Series(np.nan, index=labels.index)
    for number, center in centers.iterrows():
        idx = labels.index[labels == number]
        dist[idx] = np.linalg.norm(frame.loc[idx].to_numpy() - center.to_numpy(), axis=1)
    return dist


# ---------------------------------------------------------------------------
# Подбор параметров
# ---------------------------------------------------------------------------

def ward_scree(Z: np.ndarray, max_k: int = 10) -> pd.DataFrame:
    heights = Z[:, 2][::-1][:max_k]
    table = pd.DataFrame({'Расстояние': heights}, index=range(1, len(heights) + 1))
    table.index.name = 'k'
    table['Скачок'] = table['Расстояние'] - table['Расстояние'].shift(-1)
    return table


def k_selection(X: np.ndarray, algorithm: str, ks=range(2, 11)) -> pd.DataFrame:
    """Silhouette по k, для k-средних еще сумма квадратов J (k от 1)."""
    rows = []
    Z = linkage(X, method='ward') if algorithm == 'ward' else None
    all_ks = [1, *ks] if algorithm == 'kmeans' else list(ks)
    for k in all_ks:
        row = {'k': k, 'Silhouette': np.nan, 'Davies–Bouldin': np.nan}
        if algorithm == 'ward':
            labels = fcluster(Z, t=k, criterion='maxclust')
        else:
            model = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE).fit(X)
            labels = model.labels_
            row['J'] = model.inertia_
        if len(set(labels)) > 1:
            row['Silhouette'] = silhouette_score(X, labels)
            row['Davies–Bouldin'] = davies_bouldin_score(X, labels)
        rows.append(row)
    return pd.DataFrame(rows).set_index('k')


def kmeans_start_stability(X: np.ndarray, k: int, runs: int = 200) -> pd.DataFrame:
    """J одиночных запусков (n_init = 1) при случайном старте и k-means++."""
    rows = []
    for init in ('k-means++', 'random'):
        for seed in range(runs):
            model = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(X)
            rows.append({'Старт': init, 'J': model.inertia_})
    return pd.DataFrame(rows)


def dbscan_grid(X: np.ndarray, eps_values, min_samples_values) -> pd.DataFrame:
    rows = []
    for min_samples in min_samples_values:
        for eps in eps_values:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit(X).labels_
            kept = labels != NOISE
            n_clusters = len(set(labels[kept]))
            silhouette = np.nan
            if 2 <= n_clusters < kept.sum():
                silhouette = silhouette_score(X[kept], labels[kept])
            rows.append({
                'eps': round(float(eps), 3),
                'min_samples': int(min_samples),
                'Кластеров': n_clusters,
                'Шум': int((~kept).sum()),
                'Silhouette': silhouette,
            })
    return pd.DataFrame(rows)


def k_distance(X: np.ndarray, index: pd.Index, min_samples: int) -> pd.Series:
    """Расстояние до min_samples-го соседа (сама точка считается первой, как в sklearn)."""
    distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return pd.Series(distances[:, -1], index=index).sort_values()


def dendrogram_segments(Z: np.ndarray, cities: list[str], labels: pd.Series, cut: float):
    """Отрезки дендрограммы для Plotly.

    Возвращает список (xs, ys, номер кластера или None для веток выше разреза)
    и подписи листьев в порядке слева направо.
    """
    tree = dendrogram(Z, labels=cities, no_plot=True)
    leaves = tree['ivl']
    segments = []
    for xs, ys in zip(tree['icoord'], tree['dcoord']):
        if max(ys) > cut:
            segments.append((xs, ys, None))
            continue
        # Под разрезом все листья ветки в одном кластере, беру любой лист под ней.
        leaf = leaves[min(int((xs[0] - 5) // 10), len(leaves) - 1)]
        segments.append((xs, ys, int(labels[leaf])))
    return segments, leaves


def cut_height(Z: np.ndarray, k: int) -> float:
    """Высота разреза между k-м и (k-1)-м объединением с конца."""
    if k <= 1:
        return float(Z[-1, 2]) * 1.05
    return float((Z[-k, 2] + Z[-k + 1, 2]) / 2)
