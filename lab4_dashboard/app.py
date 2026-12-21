"""Лабораторная работа 4. Дашборд по кластеризации городов (Streamlit).

Запуск из папки lab4_dashboard:
    streamlit run app.py
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import silhouette_samples

import clustering as cl

st.set_page_config(
    page_title='Кластеризация городов: ЛР4',
    page_icon='🏙️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ---------------------------------------------------------------------------
# Единый стиль: цвета и маркеры закреплены за группами, а не за номерами
# ---------------------------------------------------------------------------

BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
MAGENTA, GREEN, RED, YELLOW = '#ee7fac', '#008a17', '#ec4647', '#f2a600'
NOISE_COLOR = '#9c9c9c'
INK, INK_2, GRID = '#191919', '#666666', '#e7e7e7'

GROUP_COLORS = {
    # Основное пространство: похожие по смыслу группы разных методов одного цвета.
    'Элитки': VIOLET,
    'Богачи': BLUE,
    'Высокая зарплата': BLUE,
    'Бюджетные города': AQUA,
    'Скромные доходы': AQUA,
    'Низкая зарплата': AQUA,
    'Работяги': ORANGE,
    'Длинная смена': ORANGE,
    # Покупательная способность.
    'Высокая способность': BLUE,
    'Средняя способность': VIOLET,
    'Низкая способность': AQUA,
    'Длинный день': ORANGE,
    cl.NOISE_NAME: NOISE_COLOR,
}
GENERIC_COLORS = [BLUE, ORANGE, AQUA, VIOLET, MAGENTA, GREEN, RED, YELLOW]

# Форма маркера дублирует цвет: четыре цвета на одной диаграмме рассеяния
# не различаются надежно при нарушениях цветового зрения.
GROUP_SYMBOLS = {
    'Элитки': 'diamond',
    'Богачи': 'circle',
    'Высокая зарплата': 'circle',
    'Бюджетные города': 'square',
    'Скромные доходы': 'square',
    'Низкая зарплата': 'square',
    'Работяги': 'triangle-up',
    'Длинная смена': 'triangle-up',
    'Высокая способность': 'circle',
    'Средняя способность': 'diamond',
    'Низкая способность': 'square',
    'Длинный день': 'triangle-up',
    cl.NOISE_NAME: 'x',
}
SYMBOLS_3D = {'circle', 'diamond', 'square', 'cross', 'x'}  # остальные Scatter3d не умеет
GENERIC_SYMBOLS = ['circle', 'triangle-up', 'square', 'diamond', 'pentagon', 'star', 'hexagon', 'cross']

FEATURE_LABELS = {
    'Work': 'Work, часов в год',
    'Price': 'Price, индекс цен (Цюрих = 100)',
    'Salary': 'Salary, индекс зарплаты (Цюрих = 100)',
    'RealWage': 'RealWage = Salary / Price · 100',
}
ALL_FEATURES = ['Work', 'Price', 'Salary', 'RealWage']

PARAM_RANGES = {
    'k': (2, 8, 1),
    'eps': (0.30, 1.50, 0.05),
    'min_samples': (2, 10, 1),
}

# Новые версии Streamlit растягивают элементы через width='stretch'.
_NEW_WIDTH = 'width' in inspect.signature(st.plotly_chart).parameters


def show(fig, key: str | None = None):
    if _NEW_WIDTH:
        st.plotly_chart(fig, width='stretch', theme=None, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key)


def table(data, **kwargs):
    if _NEW_WIDTH:
        st.dataframe(data, width='stretch', **kwargs)
    else:
        st.dataframe(data, use_container_width=True, **kwargs)


def style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template='plotly_white',
        height=height,
        title=dict(text=title, x=0, font=dict(size=15, color=INK)) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=dict(color=INK_2, size=12),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor='white', font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def colors_for(result: cl.ClusterResult) -> dict:
    mapping = {}
    for i, name in enumerate(n for n in result.order if n != cl.NOISE_NAME):
        mapping[name] = GROUP_COLORS.get(name, GENERIC_COLORS[i % len(GENERIC_COLORS)])
    mapping[cl.NOISE_NAME] = NOISE_COLOR
    return mapping


def symbols_for(result: cl.ClusterResult) -> dict:
    mapping = {}
    for i, name in enumerate(n for n in result.order if n != cl.NOISE_NAME):
        mapping[name] = GROUP_SYMBOLS.get(name, GENERIC_SYMBOLS[i % len(GENERIC_SYMBOLS)])
    mapping[cl.NOISE_NAME] = 'x'
    return mapping


def fmt(value, digits: int = 3) -> str:
    return '—' if value is None or pd.isna(value) else f'{value:.{digits}f}'


def params_text(algorithm: str, params: dict) -> str:
    if algorithm == 'dbscan':
        return f"eps = {params['eps']:.2f}, min_samples = {params['min_samples']}"
    if algorithm == 'kmeans':
        return f"k = {params['k']}, k-means++, n_init = {cl.KMEANS_N_INIT}"
    return f"k = {params['k']}, ward, евклидово расстояние"


# ---------------------------------------------------------------------------
# Кэшированные расчеты
# ---------------------------------------------------------------------------

@st.cache_data
def get_dataset() -> cl.Dataset:
    return cl.load_dataset()


@st.cache_data
def get_X(space: str) -> np.ndarray:
    return cl.scale(get_dataset().clean, cl.FEATURE_SPACES[space]['features'])


@st.cache_data
def get_result(space: str, algorithm: str, params_items: tuple) -> cl.ClusterResult:
    return cl.run(get_dataset().clean, space, algorithm, dict(params_items))


@st.cache_data
def get_k_selection(space: str, algorithm: str) -> pd.DataFrame:
    return cl.k_selection(get_X(space), algorithm)


@st.cache_data
def get_start_stability(space: str, k: int) -> pd.DataFrame:
    return cl.kmeans_start_stability(get_X(space), k)


@st.cache_data
def get_dbscan_grid(space: str) -> pd.DataFrame:
    eps_values = np.round(np.arange(0.30, 1.51, 0.05), 2)
    return cl.dbscan_grid(get_X(space), eps_values, range(3, 9))


# ---------------------------------------------------------------------------
# Тексты из лабораторных 1–3
# ---------------------------------------------------------------------------

RATIONALE = {
    ('main', 'ward'): (
        'Метод Уорда по евклидовым расстояниям между z-оценками: на каждом шаге объединяются '
        'группы, при которых внутригрупповой разброс растет меньше всего. На осыпи после '
        'главного скачка (к одному кластеру) следующий заметный скачок при переходе от 4 к 3 '
        'кластерам. У двух кластеров силуэт выше, но деление на «богатые» и «бедные» города '
        'слишком грубое. Разрез на 4 кластера.'
    ),
    ('main', 'kmeans'): (
        'Одиночный запуск находит лучшее J реже чем в одном случае из десяти, поэтому '
        'k-means++ и 50 запусков, random_state = 0. После k = 4 падение J меньше 8. '
        'При k = 3 не отделяются самые дорогие города, при k = 5 «Богачи» делятся по часам '
        'и в длинную группу попадает Taipei.'
    ),
    ('main', 'dbscan'): (
        'min_samples = 5 лежит между p + 1 = 4 и 2p = 6. При 4 группы слипаются уже на '
        'eps = 0.85, при 6 на том же радиусе в шуме 12 городов. eps = 0.80 стоит посередине '
        'отрезка 0.75–0.85, где состав групп не меняется (adjusted Rand = 1). Около 0.97 '
        'Houston становится основной точкой и через Tel Aviv склеивает обе группы; изгиб '
        'графика расстояния до 5-го соседа (около 1.2) для этих данных уже слишком большой радиус.'
    ),
    ('real', 'ward'): (
        'Price и Salary связаны (r ≈ 0.80), поэтому их заменяет один признак '
        'RealWage = Salary / Price · 100. Иерархия Уорда по Work и RealWage, разрез на 4 '
        'кластера, чтобы сравнивать с основным пространством.'
    ),
    ('real', 'kmeans'): (
        'Те же настройки, что в основном пространстве: k = 4, k-means++, 50 запусков. '
        'Признаков два: Work и RealWage.'
    ),
    ('real', 'dbscan'): (
        'Признаков два, поэтому порог от p + 1 = 3 до 2p = 4. При 3 ядром становится тройка '
        'Stockholm, Lisbon, Rio de Janeiro, поэтому 4. eps = 0.50: на 0.45 Zurich и Mexico City '
        'еще в шуме, на 0.55 Montreal уходит из высокой способности в среднюю.'
    ),
}

GROUP_TEXT = {
    'Элитки': 'Geneva, Helsinki, Oslo, Stockholm, Tokyo, Zurich. Самые высокие цены и зарплаты '
              'при обычном рабочем дне. Группа неоднородная: у Zurich зарплата 100, у Stockholm 39.',
    'Богачи': 'Города Европы, Северной Америки и Sydney. Цены и зарплаты высокие, но ниже, чем у '
              '«Элиток», а зарплата относительно цен лучшая из всех групп.',
    'Бюджетные города': 'Athens, Lagos, Lisbon, Nicosia, Rio de Janeiro, San Paulo, Seoul. Низкие '
                        'цены и зарплаты при обычном рабочем дне.',
    'Работяги': 'Города Азии, Латинской Америки, Африки и Tel Aviv. Самый длинный рабочий день '
                'за самую низкую зарплату.',
    'Скромные доходы': 'Низкие цены и зарплаты, рабочий день чуть длиннее, чем у богатых городов. '
                       'По сравнению с Уордом сюда перешли Buenos Aires, Johannesburg, Mexico City '
                       'и Nairobi: до этого центра им ближе.',
    'Длинная смена': 'Самый длинный рабочий день и низкая зарплата: Bogota, Bombay, Caracas, '
                     'Hong Kong, Manila, Taipei и другие.',
    'Высокая зарплата': 'Плотная группа, по составу это «Богачи» без Los Angeles.',
    'Низкая зарплата': '«Скромные доходы» и «Длинная смена» вместе: по плотности промежутка между '
                       'коротким и длинным днем нет. Группа рыхлее первой.',
    'Шум': 'Города без плотного окружения: все шесть «Элиток» (крайние в разные стороны, общего '
           'ядра нет), Hong Kong с самым длинным днем, Taipei и Los Angeles.',
    'Высокая способность': 'На зарплату здесь можно купить больше всего: Zurich, Geneva, '
                           'Luxembourg, города США и Канады.',
    'Средняя способность': 'Большинство европейских городов, а также дорогие Helsinki, Oslo и '
                           'Tokyo, у которых высокие цены съедают зарплату.',
    'Низкая способность': 'Низкая покупательная способность при обычном рабочем дне; сюда попадает '
                          'и Stockholm: зарплата 39 при цене 111.',
    'Длинный день': 'Самый длинный рабочий день и низкая покупательная способность.',
}

# ---------------------------------------------------------------------------
# Боковая панель
# ---------------------------------------------------------------------------

dataset = get_dataset()
clean = dataset.clean

st.sidebar.header('Настройки')

space = st.sidebar.radio(
    'Пространство признаков',
    options=list(cl.FEATURE_SPACES),
    format_func=lambda s: {'main': 'Основное: Work, Price, Salary',
                           'real': 'Покупательная способность: Work, RealWage'}[s],
)
features = cl.FEATURE_SPACES[space]['features']

algorithm = st.sidebar.radio(
    'Алгоритм',
    options=list(cl.ALGORITHMS),
    format_func=cl.ALGORITHMS.get,
    horizontal=False,
)


def param_key(sp: str, algo: str, name: str) -> str:
    return f'param_{sp}_{algo}_{name}'


def widget_key(sp: str, algo: str, name: str) -> str:
    return 'w_' + param_key(sp, algo, name)


def ensure_param_defaults():
    # Параметры хранятся отдельно от слайдеров: Streamlit удаляет состояние виджета,
    # когда тот не показан, а параметры других алгоритмов нужны во вкладке сравнения.
    for sp, by_algo in cl.DEFAULT_PARAMS.items():
        for algo, params in by_algo.items():
            for name, value in params.items():
                st.session_state.setdefault(param_key(sp, algo, name), value)


def sync_param(pkey: str, wkey: str):
    st.session_state[pkey] = st.session_state[wkey]


def reset_params(sp: str, algo: str):
    for name, value in cl.DEFAULT_PARAMS[sp][algo].items():
        st.session_state[param_key(sp, algo, name)] = value
        st.session_state.pop(widget_key(sp, algo, name), None)


def current_params(sp: str, algo: str) -> dict:
    params = {}
    for name, default in cl.DEFAULT_PARAMS[sp][algo].items():
        value = st.session_state[param_key(sp, algo, name)]
        params[name] = round(float(value), 2) if isinstance(default, float) else int(value)
    return params


ensure_param_defaults()

with st.sidebar.expander('Параметры алгоритма', expanded=True):
    for name in cl.DEFAULT_PARAMS[space][algorithm]:
        low, high, step = PARAM_RANGES[name]
        pkey, wkey = param_key(space, algorithm, name), widget_key(space, algorithm, name)
        st.slider(name, min_value=low, max_value=high, step=step,
                  value=st.session_state[pkey], key=wkey,
                  on_change=sync_param, args=(pkey, wkey))
    st.button('Вернуть параметры из лабораторных', on_click=reset_params,
              args=(space, algorithm))

params = current_params(space, algorithm)
result = get_result(space, algorithm, tuple(sorted(params.items())))
X = get_X(space)
named = result.named
colors = colors_for(result)
symbols = symbols_for(result)

if not result.is_default:
    st.sidebar.info('Параметры отличаются от выбранных в лабораторных, поэтому группы '
                    'названы «Кластер N» и упорядочены по убыванию '
                    f"{cl.FEATURE_SPACES[space]['rank_by']}.")

selected_clusters = st.sidebar.multiselect(
    'Кластеры для просмотра',
    options=result.order,
    default=result.order,
    key=f'clusters_{space}_{algorithm}_{tuple(sorted(params.items()))}',
)

with st.sidebar.expander('Фильтр по признакам'):
    ranges = {}
    for feature in ALL_FEATURES:
        low, high = float(clean[feature].min()), float(clean[feature].max())
        ranges[feature] = st.slider(
            feature, min_value=np.floor(low), max_value=np.ceil(high),
            value=(np.floor(low), np.ceil(high)), step=1.0,
        )

highlight = st.sidebar.multiselect('Подсветить города', options=sorted(clean.index))

st.sidebar.caption('Фильтры меняют только то, что показано. Кластеры и метрики '
                   'считаются по всем 46 городам.')

visible = named.isin(selected_clusters)
for feature, (low, high) in ranges.items():
    visible &= clean[feature].between(low, high)
view = clean.loc[visible].assign(Кластер=named[visible])

# ---------------------------------------------------------------------------
# Расчеты для всех трех алгоритмов (с параметрами из боковой панели)
# ---------------------------------------------------------------------------

all_results = {
    algo: get_result(space, algo, tuple(sorted(current_params(space, algo).items())))
    for algo in cl.ALGORITHMS
}
metrics = {algo: cl.quality(X, res.labels) for algo, res in all_results.items()}
current = metrics[algorithm]

# ---------------------------------------------------------------------------
# Шапка и ключевые показатели (левый верхний угол)
# ---------------------------------------------------------------------------

st.title('Экономика 46 городов мира: три метода кластеризации')

kpi = st.columns(6)
kpi[0].metric('Городов в анализе', len(clean), delta=f'−{len(dataset.excluded)} с пропусками',
              delta_color='off', help='Cairo и Jakarta удалены: у них известен только Price.')
kpi[1].metric('Кластеров', current['Кластеров'],
              help='Без учета шума DBSCAN.')
kpi[2].metric('Шум', f"{current['Шум, доля']:.0%}",
              delta=f"{current['Шум, городов']} городов", delta_color='off',
              help='Только у DBSCAN: города, у которых нет плотного окружения.')
kpi[3].metric('Silhouette', fmt(current['Silhouette']),
              help='От −1 до 1, больше лучше. Для DBSCAN считается без шума.')
kpi[4].metric('Davies–Bouldin', fmt(current['Davies–Bouldin']),
              help='Меньше лучше: группы компактны и далеко друг от друга.')
kpi[5].metric('Calinski–Harabasz', fmt(current['Calinski–Harabasz'], 1),
              help='Больше лучше: отношение межгруппового разброса к внутригрупповому.')

st.markdown('''
<style>
div[data-testid="stHorizontalBlock"] {
    align-items: stretch;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:has(
    > div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"]:only-child
) > div[data-testid="stVerticalBlock"] {
    display: flex;
    flex-direction: column;
    height: 100%;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:has(
    > div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"]:only-child
) > div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
    flex: 1 1 auto;
}
div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
    gap: 0.5rem;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    flex: 1 1 0;
    justify-content: center;
    min-height: 3.5rem;
    padding: 0.75rem 1rem;
    font-size: 1.15rem;
    font-weight: 600;
}
</style>
''', unsafe_allow_html=True)

tabs = st.tabs([
    'Данные',
    'Кластеры',
    'Сравнение алгоритмов',
    'Интерпретация',
    'Выводы',
])

# ---------------------------------------------------------------------------
# Вкладка 1. Данные
# ---------------------------------------------------------------------------

with tabs[0]:
    left, right = st.columns([1, 1.3])
    with left:
        with st.container(border=True):
            st.subheader('Предобработка')
            excluded = ', '.join(
                f"{city} (известен только Price = {row['Price']})"
                for city, row in dataset.excluded.iterrows()
            )
            steps = pd.DataFrame({
                'Шаг': [
                    'Исходный файл', 'Пропуски', 'Решение', 'Дубликаты',
                    'Выбросы (1.5 IQR)', 'Масштаб', 'Новый признак',
                ],
                'Результат': [
                    f'{len(dataset.raw)} городов, 3 числовых признака, 1991 год',
                    f'записаны числом −9999: {excluded}',
                    'строки удалены: заполнять 2 признака из 3 средним нельзя',
                    f"{int(dataset.raw['City'].duplicated().sum())}",
                    'Hong_Kong по Work (2375 ч), оставлен: это не ошибка записи',
                    'z-оценки: Work в тысячах часов задавил бы индексы',
                    'RealWage = Salary / Price · 100, покупательная способность',
                ],
            })
            table(steps, hide_index=True)
    with right:
        with st.container(border=True):
            st.subheader('Описательные статистики')
            stats = clean[ALL_FEATURES].describe().T
            stats['skew'] = clean[ALL_FEATURES].skew()
            table(stats.round(2))

    left, right = st.columns([1.4, 1])
    with left:
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.2, 1, 1])
            hist_feature = c1.selectbox('Признак', ALL_FEATURES, key='hist_feature')
            bins = c2.slider('Интервалов', 5, 20, 10)
            by_cluster = c3.toggle('По кластерам', value=True)
            fig = px.histogram(
                view, x=hist_feature, nbins=bins,
                color='Кластер' if by_cluster else None,
                color_discrete_map=colors,
                category_orders={'Кластер': result.order},
                labels={hist_feature: FEATURE_LABELS[hist_feature]},
            )
            if not by_cluster:
                fig.update_traces(marker_color=BLUE)
            fig.add_vline(clean[hist_feature].median(), line_dash='dash', line_color=INK_2,
                          annotation_text='медиана (46 городов)', annotation_font_color=INK_2)
            fig.update_traces(marker_line_color='white', marker_line_width=1)
            fig.update_layout(bargap=0.05, yaxis_title='Городов')
            show(style(fig, 360, f'Распределение {hist_feature}'))
    with right:
        with st.container(border=True):
            corr = clean[ALL_FEATURES].corr()
            fig = px.imshow(
                corr, text_auto='.2f', zmin=-1, zmax=1, aspect='auto',
                color_continuous_scale=[[0, BLUE], [0.5, '#efefef'], [1, RED]],
            )
            fig.update_layout(coloraxis_colorbar=dict(title='r'))
            show(style(fig, 360, 'Корреляция Пирсона'))
            st.caption('Price и Salary связаны (r ≈ 0.80), с Work оба связаны отрицательно. '
                       'RealWage построен из них, поэтому его корреляция с ними ожидаема.')

    with st.container(border=True):
        st.subheader('Выбросы и разброс')
        left, right = st.columns([1.4, 1])
        with left:
            z_all = (clean[ALL_FEATURES] - clean[ALL_FEATURES].mean()) / clean[ALL_FEATURES].std(ddof=0)
            long = z_all.loc[view.index].reset_index().melt(
                id_vars='City', var_name='Признак', value_name='z')
            fig = px.box(long, x='Признак', y='z', points='all', hover_name='City')
            fig.update_traces(marker_color=BLUE, line_color=INK_2, jitter=0.35)
            fig.update_layout(yaxis_title='z-оценка')
            show(style(fig, 330))
        with right:
            table(cl.iqr_outliers(clean, ALL_FEATURES))
            st.caption('Правило 1.5 IQR находит только Hong Kong по Work. Признаки на графике '
                       'в z-оценках, чтобы часы и индексы были на одной шкале.')

# ---------------------------------------------------------------------------
# Вкладка 2. Кластеры выбранного алгоритма
# ---------------------------------------------------------------------------


def cluster_scatter(frame: pd.DataFrame, res: cl.ClusterResult, x: str, y: str,
                    z: str | None = None, height: int = 520, legend: bool = True) -> go.Figure:
    fig = go.Figure()
    res_colors, res_symbols = colors_for(res), symbols_for(res)
    groups = res.named.loc[frame.index]
    for name in res.order:
        part = frame[groups == name]
        if part.empty:
            continue
        symbol = res_symbols[name]
        if z is not None and symbol not in SYMBOLS_3D:
            symbol = 'circle'
        if res.roles is not None and name != cl.NOISE_NAME:
            roles = res.roles.loc[part.index]
            symbol_list = [symbol if r == 'основная' else f'{symbol}-open' for r in roles]
        else:
            roles = pd.Series('', index=part.index)
            symbol_list = symbol
        hover = [
            f'<b>{city}</b><br>{name}' + (f' · {roles[city]}' if roles[city] else '') + '<br>'
            + '<br>'.join(f'{f}: {part.loc[city, f]:.1f}' for f in ALL_FEATURES)
            for city in part.index
        ]
        marker = dict(color=res_colors[name], symbol=symbol_list, size=11 if z is None else 6,
                      line=dict(color='white' if name != cl.NOISE_NAME else res_colors[name],
                                width=1.5))
        if z is None:
            fig.add_trace(go.Scatter(
                x=part[x], y=part[y], mode='markers', name=name, marker=marker,
                hovertext=hover, hoverinfo='text', showlegend=legend,
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=part[x], y=part[y], z=part[z], mode='markers', name=name, marker=marker,
                hovertext=hover, hoverinfo='text', showlegend=legend,
            ))
    marked = [c for c in highlight if c in frame.index]
    if marked:
        part = frame.loc[marked]
        if z is None:
            fig.add_trace(go.Scatter(
                x=part[x], y=part[y], mode='markers+text', text=marked,
                textposition='top center', textfont=dict(color=INK),
                marker=dict(size=20, color='rgba(0,0,0,0)', line=dict(color=INK, width=2)),
                name='подсвеченные', hoverinfo='skip',
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=part[x], y=part[y], z=part[z], mode='text', text=marked,
                textfont=dict(color=INK), name='подсвеченные', hoverinfo='skip',
            ))
    if z is None:
        fig.update_layout(xaxis_title=FEATURE_LABELS[x], yaxis_title=FEATURE_LABELS[y])
    else:
        fig.update_layout(scene=dict(xaxis_title=x, yaxis_title=y, zaxis_title=z))
    return style(fig, height)


def dendrogram_figure(res: cl.ClusterResult) -> go.Figure:
    Z = res.linkage_matrix
    cut = cl.cut_height(Z, res.params['k'])
    segments, leaves = cl.dendrogram_segments(Z, list(clean.index), res.labels, cut)
    res_colors = colors_for(res)
    fig = go.Figure()
    for xs, ys, number in segments:
        color = '#b5b5b5' if number is None else res_colors[res.names[number]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', line=dict(color=color, width=2),
                                 hoverinfo='skip', showlegend=False))
    fig.add_hline(cut, line_dash='dash', line_color=INK_2,
                  annotation_text=f'разрез на {res.params["k"]} кластера',
                  annotation_font_color=INK_2)
    fig.update_xaxes(tickvals=[5 + 10 * i for i in range(len(leaves))], ticktext=leaves,
                     tickangle=-90, showgrid=False)
    fig.update_yaxes(title='Расстояние объединения')
    return style(fig, 430, 'Дендрограмма, метод Уорда')


with tabs[1]:
    left, right = st.columns([2.1, 1])
    with left:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
            mode = c1.radio('Вид', ['2D', '3D'], horizontal=True)
            x_axis = c2.selectbox('Ось X', ALL_FEATURES, index=ALL_FEATURES.index('Price'))
            y_axis = c3.selectbox('Ось Y', ALL_FEATURES, index=ALL_FEATURES.index('Salary'))
            z_axis = c4.selectbox('Ось Z', ALL_FEATURES, index=0, disabled=mode == '2D')
            fig = cluster_scatter(view, result, x_axis, y_axis, z_axis if mode == '3D' else None)
            show(fig, key='main_scatter')
            note = 'Форма маркера повторяет цвет группы. '
            if result.roles is not None:
                note += 'Залитые маркеры — основные точки DBSCAN, пустые — граничные, крестики — шум.'
            st.caption(note + ' Оси можно выбрать любые, кластеры считаются по признакам '
                              f"{cl.FEATURE_SPACES[space]['title']}.")
    with right:
        with st.container(border=True):
            st.subheader('Параметры')
            st.markdown(f'**{cl.ALGORITHMS[algorithm]}**: `{params_text(algorithm, params)}`')
            if result.is_default:
                st.write(RATIONALE[(space, algorithm)])
            else:
                st.warning('Параметры изменены вручную. Обоснование выбора из лабораторных '
                           'относится к параметрам по умолчанию.')
        with st.container(border=True):
            sizes = named.value_counts().reindex(result.order).fillna(0).astype(int)
            fig = go.Figure(go.Bar(
                x=sizes.values, y=sizes.index, orientation='h',
                marker=dict(color=[colors[n] for n in sizes.index], line=dict(color='white', width=2)),
                text=sizes.values, textposition='outside', textfont=dict(color=INK),
                hovertemplate='%{y}: %{x} городов<extra></extra>',
            ))
            fig.update_yaxes(autorange='reversed')
            fig.update_xaxes(title='Городов', range=[0, sizes.max() * 1.25])
            show(style(fig, 250, 'Размеры кластеров'))

    st.subheader('Подбор параметров')
    if algorithm == 'ward':
        show(dendrogram_figure(result), key='dendrogram')
        left, right = st.columns(2)
        scree = cl.ward_scree(result.linkage_matrix)
        with left:
            with st.container(border=True):
                fig = go.Figure(go.Scatter(
                    x=scree.index, y=scree['Расстояние'], mode='lines+markers',
                    line=dict(color=BLUE, width=2), marker=dict(size=8),
                    customdata=scree['Скачок'],
                    hovertemplate='k = %{x}<br>высота %{y:.2f}<br>скачок %{customdata:.2f}<extra></extra>',
                ))
                fig.add_vline(params['k'], line_dash='dot', line_color=INK_2)
                fig.update_layout(xaxis_title='Число кластеров', yaxis_title='Высота объединения')
                show(style(fig, 300, 'Каменистая осыпь'))
        with right:
            with st.container(border=True):
                ks = get_k_selection(space, 'ward')
                fig = go.Figure(go.Scatter(x=ks.index, y=ks['Silhouette'], mode='lines+markers',
                                           line=dict(color=BLUE, width=2), marker=dict(size=8)))
                fig.add_vline(params['k'], line_dash='dot', line_color=INK_2)
                fig.update_layout(xaxis_title='Число кластеров', yaxis_title='Silhouette')
                show(style(fig, 300, 'Silhouette по числу кластеров'))

    elif algorithm == 'kmeans':
        ks = get_k_selection(space, 'kmeans')
        left, middle, right = st.columns(3)
        with left:
            with st.container(border=True):
                fig = go.Figure(go.Scatter(x=ks.index, y=ks['J'], mode='lines+markers',
                                           line=dict(color=BLUE, width=2), marker=dict(size=8)))
                fig.add_vline(params['k'], line_dash='dot', line_color=INK_2)
                fig.update_layout(xaxis_title='k', yaxis_title='J, сумма квадратов')
                show(style(fig, 300, 'Метод локтя'))
        with middle:
            with st.container(border=True):
                fig = go.Figure(go.Scatter(x=ks.index, y=ks['Silhouette'], mode='lines+markers',
                                           line=dict(color=BLUE, width=2), marker=dict(size=8)))
                fig.add_vline(params['k'], line_dash='dot', line_color=INK_2)
                fig.update_layout(xaxis_title='k', yaxis_title='Silhouette')
                show(style(fig, 300, 'Silhouette по k'))
        with right:
            with st.container(border=True):
                runs = get_start_stability(space, params['k'])
                fig = px.histogram(runs, x='J', color='Старт', barmode='overlay', nbins=30,
                                   color_discrete_map={'k-means++': BLUE, 'random': ORANGE})
                fig.update_traces(opacity=0.75, marker_line_color='white', marker_line_width=1)
                fig.add_vline(result.inertia, line_dash='dot', line_color=INK_2,
                              annotation_text=f'n_init = 50: {result.inertia:.2f}',
                              annotation_font_color=INK_2)
                fig.update_layout(yaxis_title='Запусков из 200')
                show(style(fig, 300, f'J одиночных запусков, k = {params["k"]}'))
        best = runs['J'].min()
        share = runs.groupby('Старт')['J'].apply(lambda s: float(np.mean(np.abs(s - best) < 0.01)))
        st.caption(
            'Доля одиночных запусков, нашедших лучшее J: '
            + ', '.join(f'{k} — {v:.0%}' for k, v in share.items())
            + '. Поэтому итог считается с 50 запусками.'
        )

    else:
        grid = get_dbscan_grid(space)
        left, right = st.columns(2)
        for col, value, title in ((left, 'Кластеров', 'Число кластеров'),
                                  (right, 'Шум', 'Городов в шуме')):
            with col:
                with st.container(border=True):
                    pivot = grid.pivot(index='min_samples', columns='eps', values=value)
                    pivot.columns = [f'{e:.2f}' for e in pivot.columns]
                    pivot.index = [str(m) for m in pivot.index]
                    fig = px.imshow(
                        pivot, text_auto=True, aspect='auto',
                        color_continuous_scale=['#cce3fd', '#257de0', '#0e3d7e'],
                        labels=dict(x='eps', y='min_samples', color=value),
                    )
                    fig.update_xaxes(tickangle=-45)
                    chosen_x, chosen_y = f"{params['eps']:.2f}", str(params['min_samples'])
                    if chosen_x in pivot.columns and chosen_y in pivot.index:
                        fig.add_trace(go.Scatter(
                            x=[chosen_x], y=[chosen_y], mode='markers', name='выбрано',
                            marker=dict(symbol='square-open', size=24, color=ORANGE,
                                        line=dict(width=3)),
                            hoverinfo='skip', showlegend=False,
                        ))
                    fig.update_layout(coloraxis_showscale=False)
                    show(style(fig, 330, title))
        left, right = st.columns([1.4, 1])
        with left:
            with st.container(border=True):
                kdist = cl.k_distance(X, clean.index, params['min_samples'])
                fig = go.Figure(go.Scatter(
                    x=list(range(1, len(kdist) + 1)), y=kdist.values, mode='lines+markers',
                    line=dict(color=BLUE, width=2), marker=dict(size=7),
                    hovertext=kdist.index, hovertemplate='%{hovertext}: %{y:.3f}<extra></extra>',
                ))
                fig.add_hline(params['eps'], line_dash='dash', line_color=ORANGE,
                              annotation_text=f"eps = {params['eps']:.2f}",
                              annotation_font_color=INK_2)
                fig.update_layout(xaxis_title='Города по возрастанию',
                                  yaxis_title=f"Расстояние до {params['min_samples']}-го соседа")
                show(style(fig, 330, 'Расстояние до соседа'))
                st.caption('Точка основная, если ее расстояние до min_samples-го соседа (сама '
                           'точка считается первой) не больше eps. Города выше линии — кандидаты '
                           'в граничные или в шум.')
        with right:
            with st.container(border=True):
                st.markdown('**Роли точек**')
                roles = pd.crosstab(named, result.roles).reindex(result.order).fillna(0).astype(int)
                table(roles)
                noise_cities = named.index[named == cl.NOISE_NAME]
                if len(noise_cities):
                    st.markdown('**Шум:** ' + ', '.join(noise_cities))

    with st.expander('Таблица городов', expanded=False):
        sil = pd.Series(np.nan, index=clean.index)
        kept = (result.labels != cl.NOISE).to_numpy()
        if result.n_clusters > 1:
            sil[kept] = silhouette_samples(X[kept], result.labels[kept])
        city_table = clean[ALL_FEATURES].copy()
        city_table.insert(0, 'Кластер', named)
        if result.roles is not None:
            city_table.insert(1, 'Роль', result.roles)
        city_table['До центра (z)'] = cl.centroid_distances(X, result.labels)
        city_table['Силуэт города'] = sil
        table(city_table.loc[view.index].round(2).sort_values('Кластер'))
        st.caption('Отрицательный силуэт значит, что город ближе к соседней группе, чем к своей.')

# ---------------------------------------------------------------------------
# Вкладка 3. Сравнение алгоритмов
# ---------------------------------------------------------------------------

with tabs[2]:
    rows = []
    for algo, res in all_results.items():
        m = metrics[algo]
        rows.append({
            'Алгоритм': cl.ALGORITHMS[algo],
            'Параметры': params_text(algo, res.params),
            'Кластеров': m['Кластеров'],
            'Размеры': cl.sizes_text(res),
            'Доля шума': m['Шум, доля'],
            'Городов в расчете': m['Городов в расчете'],
            'Silhouette': m['Silhouette'],
            'Davies–Bouldin': m['Davies–Bouldin'],
            'Calinski–Harabasz': m['Calinski–Harabasz'],
        })
    comparison = pd.DataFrame(rows).set_index('Алгоритм')

    with st.container(border=True):
        st.subheader('Сравнительная таблица')
        styled = (
            comparison.style
            .format({'Доля шума': '{:.0%}', 'Silhouette': '{:.3f}',
                     'Davies–Bouldin': '{:.3f}', 'Calinski–Harabasz': '{:.1f}'})
            .highlight_max(subset=['Silhouette', 'Calinski–Harabasz'], props='font-weight: bold')
            .highlight_min(subset=['Davies–Bouldin'], props='font-weight: bold')
        )
        table(styled)
        st.caption('Жирным выделено лучшее значение. Метрики DBSCAN посчитаны только по городам '
                   'вне шума, поэтому напрямую с другими методами их сравнивать нельзя: ниже '
                   'то же сравнение на одинаковом наборе городов. Параметры берутся из боковой '
                   'панели отдельно для каждого алгоритма.')

    db_kept = (all_results['dbscan'].labels != cl.NOISE).to_numpy()
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            metric_name = st.radio('Метрика', ['Silhouette', 'Davies–Bouldin', 'Calinski–Harabasz'],
                                   horizontal=True)
            same_rows = []
            for algo, res in all_results.items():
                same_rows.append({'Алгоритм': cl.ALGORITHMS[algo], 'Набор': 'все города',
                                  'Значение': metrics[algo][metric_name]})
                same_rows.append({'Алгоритм': cl.ALGORITHMS[algo],
                                  'Набор': f'{int(db_kept.sum())} городов вне шума DBSCAN',
                                  'Значение': cl.quality(X, res.labels, db_kept)[metric_name]})
            same = pd.DataFrame(same_rows)
            fig = px.bar(same, x='Алгоритм', y='Значение', color='Набор', barmode='group',
                         text_auto='.3f',
                         color_discrete_sequence=[BLUE, ORANGE])
            fig.update_traces(marker_line_color='white', marker_line_width=2,
                              textfont_color=INK, textposition='outside')
            better = 'меньше лучше' if metric_name == 'Davies–Bouldin' else 'больше лучше'
            fig.update_layout(yaxis_title=f'{metric_name} ({better})', xaxis_title=None)
            show(style(fig, 360, f'{metric_name}: все города и одинаковый набор'))
    with right:
        with st.container(border=True):
            ari = cl.ari_matrix(all_results)
            ari.index = ari.columns = [cl.ALGORITHMS[a] for a in ari.index]
            fig = px.imshow(ari, text_auto='.2f', zmin=0, zmax=1, aspect='auto',
                            color_continuous_scale=['#cce3fd', '#257de0', '#0e3d7e'])
            fig.update_layout(coloraxis_showscale=False)
            show(style(fig, 360, 'Согласие разбиений (adjusted Rand)'))
            st.caption('1 — одинаковые разбиения. Шум DBSCAN считается отдельной группой.')

    with st.container(border=True):
        st.subheader('Кто куда попал')
        c1, c2 = st.columns(2)
        algo_a = c1.selectbox('Строки', list(cl.ALGORITHMS), format_func=cl.ALGORITHMS.get, index=0)
        algo_b = c2.selectbox('Столбцы', list(cl.ALGORITHMS), format_func=cl.ALGORITHMS.get, index=1)
        counts, cities = cl.crosstab_cities(all_results[algo_a], all_results[algo_b])
        fig = go.Figure(go.Heatmap(
            z=counts.values, x=counts.columns, y=counts.index, text=counts.values,
            texttemplate='%{text}', customdata=cities.values,
            colorscale=[[0, '#f4f8fd'], [0.0001, '#cce3fd'], [1, '#1757ac']], showscale=False,
            hovertemplate='%{y} → %{x}: %{z}<br>%{customdata}<extra></extra>',
            xgap=2, ygap=2,
        ))
        fig.update_yaxes(autorange='reversed', title=cl.ALGORITHMS[algo_a])
        fig.update_xaxes(title=cl.ALGORITHMS[algo_b], side='top')
        show(style(fig, 330))
        st.caption('Наведите на ячейку, чтобы увидеть города.')

    st.subheader('Три разбиения рядом')
    c1, c2 = st.columns(2)
    sm_x = c1.selectbox('Ось X', ALL_FEATURES, index=ALL_FEATURES.index('Work'), key='sm_x')
    sm_y = c2.selectbox('Ось Y', ALL_FEATURES,
                        index=ALL_FEATURES.index('Salary' if space == 'main' else 'RealWage'),
                        key='sm_y')
    for col, (algo, res) in zip(st.columns(3), all_results.items()):
        with col:
            fig = cluster_scatter(view, res, sm_x, sm_y, height=360)
            fig.update_layout(title=dict(text=cl.ALGORITHMS[algo], x=0, font=dict(color=INK)),
                              margin=dict(t=80), legend=dict(y=-0.25, yanchor='top'))
            show(fig, key=f'small_{algo}')

# ---------------------------------------------------------------------------
# Вкладка 4. Интерпретация
# ---------------------------------------------------------------------------

with tabs[3]:
    z_all = (clean[ALL_FEATURES] - clean[ALL_FEATURES].mean()) / clean[ALL_FEATURES].std(ddof=0)
    distances = cl.centroid_distances(X, result.labels)
    profile = clean[ALL_FEATURES].groupby(named).mean().reindex(result.order)
    profile.insert(0, 'Городов', named.value_counts().reindex(result.order))
    profile['Salary / Price'] = clean['Salary'].groupby(named).mean() / clean['Price'].groupby(named).mean()
    profile['До центра (z)'] = distances.groupby(named).mean()
    z_profile = z_all.groupby(named).mean().reindex(result.order)
    shown = [c for c in result.order if c in selected_clusters] or result.order

    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.subheader('Профили кластеров')
            table(profile.loc[shown].round(2))
            st.caption('Средние по исходным шкалам. «До центра» — среднее расстояние до центра '
                       'группы в z-оценках, чем меньше, тем плотнее группа. У шума центра нет.')
    with right:
        with st.container(border=True):
            fig = px.imshow(
                z_profile.loc[shown], text_auto='.2f', zmin=-2.5, zmax=2.5, aspect='auto',
                color_continuous_scale=[[0, BLUE], [0.5, '#efefef'], [1, RED]],
            )
            fig.update_layout(coloraxis_colorbar=dict(title='σ'))
            show(style(fig, 300, 'Отклонение от среднего по 46 городам, σ'))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader('Карточка кластера')
            focus = st.selectbox('Кластер', shown, key='focus')
            members = named.index[named == focus]
            means = clean.loc[members, ALL_FEATURES].mean()
            overall = clean[ALL_FEATURES].mean()
            cols = st.columns(4)
            for c, feature in zip(cols, ALL_FEATURES):
                c.metric(feature, f'{means[feature]:.1f}',
                         delta=f'{means[feature] - overall[feature]:+.1f} к среднему',
                         delta_color='off')
            st.markdown(f'**Городов: {len(members)}.** ' + GROUP_TEXT.get(focus, ''))
            st.markdown(', '.join(members))
            if focus != cl.NOISE_NAME and len(members) > 1:
                d = distances.loc[members].sort_values()
                st.caption(f'Самый типичный город (ближе всего к центру): {d.index[0]}. '
                           f'Самый удаленный: {d.index[-1]} ({d.iloc[-1]:.2f} σ).')
            top = z_profile.loc[focus].sort_values(key=np.abs, ascending=False)
            st.caption('Сильнее всего отличается от среднего: ' + ', '.join(
                f'{f} ({v:+.2f} σ)' for f, v in top.head(2).items()))
    with right:
        with st.container(border=True):
            st.subheader('Сравнение двух кластеров')
            options = shown
            c1, c2 = st.columns(2)
            first = c1.selectbox('Кластер A', options, index=0, key='cmp_a')
            second = c2.selectbox('Кластер B', options, index=min(1, len(options) - 1), key='cmp_b')
            fig = go.Figure()
            for name in (first, second):
                fig.add_trace(go.Bar(
                    x=ALL_FEATURES, y=z_profile.loc[name], name=name,
                    marker=dict(color=colors[name], line=dict(color='white', width=2)),
                    customdata=profile.loc[name, ALL_FEATURES].round(1),
                    hovertemplate='%{x}: %{customdata} (%{y:+.2f} σ)<extra>' + name + '</extra>',
                ))
            fig.update_layout(barmode='group', yaxis_title='Среднее, σ от общего среднего')
            fig.add_hline(0, line_color=INK_2, line_width=1)
            show(style(fig, 300))
            if first == second:
                st.info('Выберите два разных кластера.')
            else:
                diff = pd.DataFrame({
                    f'A: {first}': profile.loc[first, ALL_FEATURES],
                    f'B: {second}': profile.loc[second, ALL_FEATURES],
                    'A − B, σ': z_profile.loc[first] - z_profile.loc[second],
                })
                table(diff.round(2))

    with st.container(border=True):
        c1, _ = st.columns([1, 3])
        box_feature = c1.selectbox('Признак для сравнения групп', ALL_FEATURES,
                                   index=ALL_FEATURES.index('Salary'), key='box_feature')
        fig = px.box(view.reset_index(), x='Кластер', y=box_feature, color='Кластер',
                     points='all', hover_name='City', color_discrete_map=colors,
                     category_orders={'Кластер': result.order})
        fig.update_layout(showlegend=False, xaxis_title=None,
                          yaxis_title=FEATURE_LABELS[box_feature])
        show(style(fig, 340, f'{box_feature} по кластерам'))

    if result.is_default:
        with st.container(border=True):
            st.subheader('Описание групп')
            for name in result.order:
                count = int((named == name).sum())
                st.markdown(f'**{name}** ({count}). {GROUP_TEXT.get(name, "")}')

# ---------------------------------------------------------------------------
# Вкладка 5. Выводы (числа берутся из расчета с параметрами лабораторных)
# ---------------------------------------------------------------------------

with tabs[4]:
    X_main = get_X('main')
    lab = {a: get_result('main', a, tuple(sorted(cl.DEFAULT_PARAMS['main'][a].items())))
           for a in cl.ALGORITHMS}
    lab_q = {a: cl.quality(X_main, r.labels) for a, r in lab.items()}
    kept_lab = (lab['dbscan'].labels != cl.NOISE).to_numpy()
    same_q = {a: cl.quality(X_main, lab[a].labels, kept_lab) for a in ('ward', 'kmeans')}
    lab_ari = cl.ari_matrix(lab)
    moved = sorted(c for c in clean.index
                   if lab['ward'].named[c] == 'Работяги' and lab['kmeans'].named[c] == 'Скромные доходы')
    elite_noise = (lab['kmeans'].named.eq('Элитки') & lab['dbscan'].named.eq(cl.NOISE_NAME)).sum()

    st.caption('Выводы относятся к основному пространству (Work, Price, Salary) и к параметрам '
               'из лабораторных 1–3, независимо от настроек на боковой панели.')

    verdict = pd.DataFrame({
        'Silhouette': [lab_q[a]['Silhouette'] for a in cl.ALGORITHMS],
        'Davies–Bouldin': [lab_q[a]['Davies–Bouldin'] for a in cl.ALGORITHMS],
        'Calinski–Harabasz': [lab_q[a]['Calinski–Harabasz'] for a in cl.ALGORITHMS],
        'Доля шума': [lab_q[a]['Шум, доля'] for a in cl.ALGORITHMS],
        'Структура': ['4 группы, дерево вложенности', '4 группы с центрами', '2 плотные группы + шум'],
        'Интерпретация': ['понятная', 'понятная, есть центры', 'грубая, «Элитки» в шуме'],
        'Роль': ['проверка', 'основное разбиение', 'поиск нетипичных городов'],
    }, index=[cl.ALGORITHMS[a] for a in cl.ALGORITHMS])

    left, right = st.columns([1.1, 1])
    with left:
        with st.container(border=True):
            st.subheader('Рекомендация: k-средние, k = 4')
            st.markdown(f"""
- **Все города получают группу, а метрики лучше, чем у Уорда.** Silhouette
  {lab_q['kmeans']['Silhouette']:.3f} против {lab_q['ward']['Silhouette']:.3f},
  Calinski–Harabasz {lab_q['kmeans']['Calinski–Harabasz']:.1f} против
  {lab_q['ward']['Calinski–Harabasz']:.1f}. По Davies–Bouldin чуть лучше Уорд
  ({lab_q['ward']['Davies–Bouldin']:.3f} против {lab_q['kmeans']['Davies–Bouldin']:.3f}),
  так что разница небольшая.
- **Разбиение подтверждается вторым методом.** Adjusted Rand с Уордом
  {lab_ari.loc['kmeans', 'ward']:.2f}: «Элитки» и «Богачи» совпадают полностью,
  расходятся только {len(moved)} города ({', '.join(moved)}), которые лежат между
  двумя нижними группами. k-средние могут переложить такой город к ближайшему центру,
  Уорд — нет.
- **Группы легко описать.** Центры дают профиль каждой группы: дорогие города с
  высокой зарплатой, богатые города, города с низкой зарплатой и обычным днем, города
  с самым длинным днем.
""")
    with right:
        with st.container(border=True):
            st.subheader('Почему не DBSCAN')
            st.markdown(f"""
- Метрики DBSCAN выше (Silhouette {lab_q['dbscan']['Silhouette']:.3f}), но посчитаны
  по {lab_q['dbscan']['Городов в расчете']} городам без шума. На тех же городах Уорд и
  k-средние с четырьмя группами дают {same_q['ward']['Silhouette']:.3f} и
  {same_q['kmeans']['Silhouette']:.3f}, а с двумя группами разбиение совпадает с DBSCAN.
  Выигрыш объясняется тем, что трудные города выброшены.
- В шуме {lab_q['dbscan']['Шум, доля']:.0%} городов, среди них все {int(elite_noise)}
  «Элиток»: самые дорогие города не образуют плотного ядра.
- Зато DBSCAN полезен как проверка: он показывает, что плотных областей в данных две
  (высокая и низкая зарплата), а деление внутри них проведено по расстоянию, а не по
  разрывам в плотности.
""")

    with st.container(border=True):
        st.subheader('Итоговая таблица')
        table(verdict.style.format({'Silhouette': '{:.3f}', 'Davies–Bouldin': '{:.3f}',
                                    'Calinski–Harabasz': '{:.1f}', 'Доля шума': '{:.0%}'}))
        st.markdown(
            'Покупательная способность (Work и RealWage) подтверждает вывод: группы с низкой '
            'зарплатой и длинным днем устойчивы при любом методе и наборе признаков, а деление '
            'богатых городов зависит от того, учитываются ли цены отдельно. Helsinki, Oslo и '
            'Tokyo по способности оказываются рядом с обычными европейскими городами.'
        )
