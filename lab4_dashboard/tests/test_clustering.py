"""Проверка, что дашборд воспроизводит результаты лабораторных 1-3."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import clustering as cl  # noqa: E402


@pytest.fixture(scope='module')
def data():
    return cl.load_dataset()


def test_preprocessing(data):
    assert len(data.raw) == 48
    assert len(data.clean) == 46
    assert sorted(data.excluded.index) == ['Cairo', 'Jakarta']
    assert data.clean.isna().sum().sum() == 0


@pytest.mark.parametrize('algorithm, sizes', [
    ('ward', {'Элитки': 6, 'Богачи': 19, 'Бюджетные города': 7, 'Работяги': 14}),
    ('kmeans', {'Элитки': 6, 'Богачи': 19, 'Скромные доходы': 11, 'Длинная смена': 10}),
    ('dbscan', {'Высокая зарплата': 18, 'Низкая зарплата': 19, 'Шум': 9}),
])
def test_lab_partitions(data, algorithm, sizes):
    result = cl.run(data.clean, 'main', algorithm, cl.DEFAULT_PARAMS['main'][algorithm])
    assert result.named.value_counts().to_dict() == sizes


def test_lab_metrics(data):
    X = cl.scale(data.clean, cl.FEATURE_SPACES['main']['features'])
    expected = {'ward': 0.355, 'kmeans': 0.366, 'dbscan': 0.523}
    for algorithm, silhouette in expected.items():
        result = cl.run(data.clean, 'main', algorithm, cl.DEFAULT_PARAMS['main'][algorithm])
        assert round(cl.quality(X, result.labels)['Silhouette'], 3) == silhouette
    kmeans = cl.run(data.clean, 'main', 'kmeans', {'k': 4})
    assert round(kmeans.inertia, 2) == 35.55


def test_elite_cities(data):
    result = cl.run(data.clean, 'main', 'kmeans', {'k': 4})
    elite = sorted(result.named.index[result.named == 'Элитки'])
    assert elite == ['Geneva', 'Helsinki', 'Oslo', 'Stockholm', 'Tokyo', 'Zurich']


def test_realwage_dbscan(data):
    result = cl.run(data.clean, 'real', 'dbscan', cl.DEFAULT_PARAMS['real']['dbscan'])
    assert result.named.value_counts().to_dict() == {
        'Средняя способность': 17, 'Шум': 13, 'Длинный день': 10, 'Высокая способность': 6,
    }


def test_custom_params_get_generic_names(data):
    result = cl.run(data.clean, 'main', 'kmeans', {'k': 3})
    assert result.order == ['Кластер 1', 'Кластер 2', 'Кластер 3']
