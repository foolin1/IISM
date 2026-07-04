import math
import time
from functools import reduce

import ipywidgets as widgets
import numpy as np
from IPython.display import display
from jupyter_ui_poll import ui_events
import sympy as sp
import scipy.stats as stats
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

a = 6364136223846793005
c = 1
current = 0
RAND_MAX = 2**64

def set_seed(value):
    global current
    current = value

def random():
    global current
    current = (a * current + c) % RAND_MAX
    return current

# Функции для ввода данных

def float_input(prompt, min_val, max_val, count, first_inclusive=True, last_inclusive=True):
    clicked = False
    prompt_widget = widgets.Label(value=prompt)
    value_widgets = [widgets.FloatText(placeholder=0.0) for _ in range(count)]

    def on_button_clicked(button):
        nonlocal clicked
        clicked = True

    button = widgets.Button(description="Ok")
    button.on_click(on_button_clicked)
    display(prompt_widget, *value_widgets, button)

    with ui_events() as poll:
        while True:
            if clicked:
                values = [w.value for w in value_widgets]
                if all(min_val < v < max_val or (first_inclusive and v == min_val) or (last_inclusive and v == max_val) for v in values):
                    prompt_widget.close()
                    for w in value_widgets:
                        w.close()
                    button.close()
                    return values
                clicked = False
            poll(10)
            time.sleep(0.1)

def int_input(prompt, min_val, max_val, count, first_inclusive=True, last_inclusive=True):
    clicked = False
    prompt_widget = widgets.Label(value=prompt)
    value_widgets = [widgets.IntText(placeholder=0) for _ in range(count)]

    def on_button_clicked(button):
        nonlocal clicked
        clicked = True

    button = widgets.Button(description="Ok")
    button.on_click(on_button_clicked)
    display(prompt_widget, *value_widgets, button)

    with ui_events() as poll:
        while True:
            if clicked:
                values = [w.value for w in value_widgets]
                if all(min_val < v < max_val or (first_inclusive and v == min_val) or (last_inclusive and v == max_val) for v in values):
                    prompt_widget.close()
                    for w in value_widgets:
                        w.close()
                    button.close()
                    return values
                clicked = False
            poll(10)
            time.sleep(0.1)

def selector(prompt, options):
    prompt_widget = widgets.Label(value=prompt)
    wgt = widgets.Dropdown(options=options, value=options[0])
    clicked = False

    def on_button_clicked(button):
        nonlocal clicked
        clicked = True

    button = widgets.Button(description="Ok")
    button.on_click(on_button_clicked)
    display(prompt_widget, wgt, button)

    with ui_events() as poll:
        while True:
            if clicked:
                prompt_widget.close()
                wgt.close()
                button.close()
                return wgt.value
            poll(10)
            time.sleep(0.1)

# Функции для Задания 1 (непрерывная случайная величина)

# Генерирует выборку из совместного распределения f(x,y) методом отклонений
def generate_bivariate_continuous(n_samples, f_xy_np, domain=(0,1)):
    samples = []
    min_x, max_x = domain
    max_f = 2 * (1 + 1/3) 
    
    while len(samples) < n_samples:
        x_prop, y_prop = np.random.uniform(min_x, max_x, 2)
        u = np.random.uniform(0, max_f)
        if u <= f_xy_np(x_prop, y_prop):
            samples.append((x_prop, y_prop))
    return np.array(samples)

# Строит гистограмму выборки и теоретическую плотность.
def plot_hist_and_density(values, density_func, var_sym, title, bins=30, domain=(0,1)):
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, density=True, alpha=0.6, label='Гистограмма')
    var_range = np.linspace(domain[0], domain[1], 1000)
    density_np = sp.lambdify(var_sym, density_func, 'numpy')
    plt.plot(var_range, density_np(var_range), 'r-', label='Теоретическая плотность')
    plt.title(title)
    plt.legend()
    plt.show()

# Строит сравнение эмпирической и теоретической плотности в 3D
def plot_3d_hist_and_density(samples, f_xy_np, title_hist='3D-гистограмма', title_density='3D-плотность', bins=20, grid_res=50, domain=(0,1)):
    fig = plt.figure(figsize=(12, 6))
    
    ax1 = fig.add_subplot(121, projection='3d')
    hist, xedges, yedges = np.histogram2d(samples[:,0], samples[:,1], bins=bins, density=True)
    xpos, ypos = np.meshgrid(xedges[:-1] + 0.025, yedges[:-1] + 0.025, indexing="ij")
    ax1.bar3d(xpos.ravel(), ypos.ravel(), 0, 0.05, 0.05, hist.ravel(), zsort='average')
    ax1.set_title(title_hist)
    
    ax2 = fig.add_subplot(122, projection='3d')
    min_val, max_val = domain
    X_grid, Y_grid = np.meshgrid(np.linspace(min_val, max_val, grid_res), np.linspace(min_val, max_val, grid_res))
    Z = f_xy_np(X_grid, Y_grid)
    ax2.plot_surface(X_grid, Y_grid, Z, cmap='viridis', alpha=0.8)
    ax2.contourf(X_grid, Y_grid, Z, zdir='z', offset=np.min(Z), cmap='viridis', alpha=0.5)
    ax2.set_title(title_density)
    
    plt.show()

# Функции для Задания 2 (дискретная случайная величина)

# Ввод матрицы вероятностей P для дискретной совместной СВ
def input_discrete_matrix(size=3):
    prompt = f"Введите {size*size} вероятностей для матрицы P (строки по порядку, сумма=1):"
    probs = float_input(prompt, 0, 1, size*size, first_inclusive=True, last_inclusive=True)
    P = np.array(probs).reshape(size, size)
    if np.isclose(P.sum(), 1):
        return P
    else:
        print("Сумма вероятностей не равна 1! Повторите ввод.")
        return input_discrete_matrix(size)

# Генерация выборки (X, Y) из заданной дискретной матрицы P
def generate_bivariate_discrete(n_samples, P):
    flat_P = P.flatten()
    samples_idx = np.random.choice(len(flat_P), n_samples, p=flat_P)
    X = samples_idx // P.shape[1]
    Y = samples_idx % P.shape[1]
    return X, Y

def plot_disc_hist(values, probs, vals, title, bins=None):
    if bins is None:
        bins = np.arange(-0.5, len(vals) + 0.5, 1)
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, density=True, alpha=0.6, label='Гистограмма')
    plt.step(vals, probs, where='mid', label='Теоретические вероятности')
    plt.title(title)
    plt.legend()
    plt.show()

# Строит 3D-гистограмму для дискретной пары (X, Y)
def plot_3d_hist_disc(X, Y, title='3D-гистограмма ДСВ', bins=3):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    hist, xedges, yedges = np.histogram2d(X, Y, bins=bins, density=True)
    xpos, ypos = np.meshgrid(xedges[:-1] + 0.5, yedges[:-1] + 0.5, indexing="ij")
    ax.bar3d(xpos.ravel(), ypos.ravel(), 0, 0.5, 0.5, hist.ravel(), zsort='average')
    ax.set_title(title)
    plt.show()

# Общие функции для расчёта характеристик и проверки гипотез

# Вычисляет теоретические характеристики распределения
def compute_theoretical_chars(X_sym, Y_sym, f_xy_or_P, marginal_x, marginal_y, is_continuous=True):
    if is_continuous:
        E_x = float(sp.integrate(X_sym * marginal_x, (X_sym, 0, 1)))
        E_y = float(sp.integrate(Y_sym * marginal_y, (Y_sym, 0, 1)))
        Var_x = float(sp.integrate(X_sym**2 * marginal_x, (X_sym, 0, 1)) - E_x**2)
        Var_y = float(sp.integrate(Y_sym**2 * marginal_y, (Y_sym, 0, 1)) - E_y**2)
        Cov = float(sp.integrate((X_sym - E_x)*(Y_sym - E_y)*f_xy_or_P, (X_sym,0,1), (Y_sym,0,1)))
    else:
        x_vals, y_vals = np.arange(len(marginal_x)), np.arange(len(marginal_y))
        E_x = np.sum(x_vals * marginal_x)
        E_y = np.sum(y_vals * marginal_y)
        Var_x = np.sum(x_vals**2 * marginal_x) - E_x**2
        Var_y = np.sum(y_vals**2 * marginal_y) - E_y**2
        Cov = np.sum((x_vals[:, None] - E_x) * (y_vals[None, :] - E_y) * f_xy_or_P)
    Corr = Cov / np.sqrt(Var_x * Var_y) if Var_x * Var_y > 0 else 0
    return E_x, E_y, Var_x, Var_y, Corr

# Вычисляет выборочные характеристики
def compute_sample_chars(X, Y):
    E_x = np.mean(X)
    E_y = np.mean(Y)
    Var_x = np.var(X, ddof=1)
    Var_y = np.var(Y, ddof=1)
    Corr = np.corrcoef(X, Y)[0,1]
    return E_x, E_y, Var_x, Var_y, Corr

def compute_confidence_intervals(X, Y, N, conf_level=0.95, boot_samples=1000):
    """
    Строит доверительные интервалы для средних, дисперсий и корреляции.
    - Средние: t-интервалы
    - Дисперсии: chi²-интервалы
    - Корреляция: бутстрэп с выборкой пар
    """
    alpha = (1 - conf_level) / 2
    # Доверительные интервалы для средних
    ci_mean_x = stats.t.interval(conf_level, N-1, loc=np.mean(X), scale=stats.sem(X))
    ci_mean_y = stats.t.interval(conf_level, N-1, loc=np.mean(Y), scale=stats.sem(Y))
    # Интервалы для дисперсий
    sample_var_x = np.var(X, ddof=1)
    sample_var_y = np.var(Y, ddof=1)
    ci_var_x = ((N-1)*sample_var_x / stats.chi2.ppf(1 - alpha, N-1),
                (N-1)*sample_var_x / stats.chi2.ppf(alpha, N-1))
    ci_var_y = ((N-1)*sample_var_y / stats.chi2.ppf(1 - alpha, N-1),
                (N-1)*sample_var_y / stats.chi2.ppf(alpha, N-1))
    # Бутстрэп-доверительный интервал для корреляции
    boot_corrs = []
    indices = np.arange(N)
    for _ in range(boot_samples):
        boot_indices = np.random.choice(indices, N, replace=True)
        boot_X = X[boot_indices]
        boot_Y = Y[boot_indices]
        corr = np.corrcoef(boot_X, boot_Y)[0,1]
        boot_corrs.append(corr)
    ci_corr = np.percentile(boot_corrs, [alpha * 100, (1 - alpha) * 100])
    return ci_mean_x, ci_mean_y, ci_var_x, ci_var_y, ci_corr

def test_hypotheses(X, Y, E_x_theor, E_y_theor, Var_x_theor, Var_y_theor, N):
    """
    Проверяет статистические гипотезы:
    - H0: E(X) = E_x_theor (t-критерий)
    - H0: E(Y) = E_y_theor (t-критерий)
    - H0: Var(X) = Var_x_theor (chi²)
    - H0: Var(Y) = Var_y_theor (chi²)
    - H0: Corr(X,Y) = 0 (тест Пирсона)
    Возвращает p-values для каждой проверки.
    """
    _, p_mean_x = stats.ttest_1samp(X, E_x_theor)
    _, p_mean_y = stats.ttest_1samp(Y, E_y_theor)
    
    sample_var_x = np.var(X, ddof=1)
    sample_var_y = np.var(Y, ddof=1)
    chi2_var_x = (N-1) * sample_var_x / Var_x_theor
    p_var_x = stats.chi2.cdf(chi2_var_x, N-1) if chi2_var_x < (N-1) else 1 - stats.chi2.cdf(chi2_var_x, N-1)
    p_var_x = min(2 * p_var_x, 1)
    chi2_var_y = (N-1) * sample_var_y / Var_y_theor
    p_var_y = stats.chi2.cdf(chi2_var_y, N-1) if chi2_var_y < (N-1) else 1 - stats.chi2.cdf(chi2_var_y, N-1)
    p_var_y = min(2 * p_var_y, 1)
    
    _, p_corr = stats.pearsonr(X, Y)
    
    return p_mean_x, p_mean_y, p_var_x, p_var_y, p_corr
