import math
from enum import Enum, auto
from functools import reduce

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

class Distribution(Enum):
    pass

# Для непрерывных СВ
class ContinuousDistribution(Distribution):
    NORMAL = auto()
    EXPONENTIAL = auto()

# Функция очистки данных от выбросов
def clear_left(sorted_distribution, vals_part, width_part, cut_coeff):
    while True:
        vals_count = int(len(sorted_distribution) * vals_part)
        distribution_width = sorted_distribution[-1] - sorted_distribution[0]
        if distribution_width == 0:
            break
        shorted_part_width = sorted_distribution[vals_count] - sorted_distribution[0]
        shorted_part = shorted_part_width / distribution_width
        if shorted_part < width_part:
            return sorted_distribution
        trash_sep_width = shorted_part_width / vals_count * cut_coeff
        for i in range(vals_count):
            left_width_diff = (
                sorted_distribution[vals_count - i]
                - sorted_distribution[vals_count - i - 1]
            )
            if abs(left_width_diff) > abs(trash_sep_width):
                sorted_distribution = sorted_distribution[vals_count - i :]
                break
    return sorted_distribution

def clear(sorted_distribution, vals_part, width_part, cut_coeff):
    sorted_distribution = clear_left(
        sorted_distribution, vals_part, width_part, cut_coeff
    )
    sorted_distribution = clear_left(
        sorted_distribution[::-1], vals_part, width_part, cut_coeff
    )[::-1]
    return sorted_distribution

# Функция создания осей для гистограммы
def get_x_axis(sorted_distribution, step):
    x_start = math.floor(sorted_distribution[0] / step) * step
    if x_start >= sorted_distribution[0]:
        x_start -= step
    current = x_start
    result = []
    while current <= sorted_distribution[-1]:
        result.append(current)
        current += step
    return result

def get_heights(x_axis, sorted_distribution):
    heights = [0] * len(x_axis)
    current_index = len(x_axis) - 1
    for value in reversed(sorted_distribution):
        if value > x_axis[current_index]:
            heights[current_index] += 1
        else:
            if value == x_axis[current_index]:
                heights[current_index] += 0.5
                heights[current_index - 1] += 0.5
            current_index -= 1
    return heights

def get_expected_value(distribution):
    return reduce(lambda x, y: x + y, distribution) / len(distribution)

def get_variance(distribution, expected_value):
    return (
        reduce(lambda x, y: x + y * y, distribution, 0) / len(distribution)
        - expected_value**2
    )

def lower_count(sorted_distribution, value):
    if len(sorted_distribution) == 0:
        return 0
    median = len(sorted_distribution) // 2
    if sorted_distribution[median] <= value:
        return median + 1 + lower_count(sorted_distribution[median + 1 :], value)
    else:
        return lower_count(sorted_distribution[:median], value)

# Функция вычисления эмпирической функции распределения
def distribution_function(sorted_distribution, value):
    return lower_count(sorted_distribution, value) / len(sorted_distribution)

def draw_hist(cleared_sorted_distribution, step, distribution_type=None, mean=None, std=None):
    """Рисует гистограмму с теоретической плотностью или PMF."""
    import matplotlib.pyplot as plt
    import numpy as np
    import scipy.stats as stats

    x_axis = get_x_axis(cleared_sorted_distribution, step)
    heights = get_heights(x_axis, cleared_sorted_distribution)
    heights = [h / (len(cleared_sorted_distribution) * step) for h in heights]  # Нормализация для плотности

    # Построение гистограммы
    plt.bar([value + step / 2 for value in x_axis], heights, step, alpha=0.7, label='Empirical')

    # Теоретическая кривая, если distribution_type и параметры предоставлены
    if distribution_type and mean is not None:
        xs = np.linspace(min(x_axis), max(x_axis), 1000) if distribution_type in [ContinuousDistribution.NORMAL, ContinuousDistribution.EXPONENTIAL] else np.arange(min(x_axis), max(x_axis) + 1)
        if distribution_type == ContinuousDistribution.NORMAL:
            ys = stats.norm.pdf(xs, mean, std)
            plt.plot(xs, ys, 'r-', label='Theoretical PDF')
        elif distribution_type == ContinuousDistribution.EXPONENTIAL:
            lambda_ = 1 / mean
            ys = lambda_ * np.exp(-lambda_ * xs) * (xs >= 0)
            plt.plot(xs, ys, 'r-', label='Theoretical PDF')
        elif distribution_type == DiscreteDistribution.POISSON:
            lambda_ = mean
            ys = stats.poisson.pmf(xs, lambda_)
            plt.stem(xs, ys, 'r-', label='Theoretical PMF', bottom=0)

    plt.legend()
    if distribution_type == DiscreteDistribution.POISSON:
        plt.title('Гистограмма с теоретической PMF')
    else:
        plt.title('Гистограмма с теоретической плотностью')
    plt.show()

def draw_distribution_plot(sorted_distribution, distribution_function, density, low, high):
    """Рисует эмпирическую и теоретическую функции распределения на одном графике."""
    import matplotlib.pyplot as plt
    import numpy as np

    # Проверка входных данных
    if len(sorted_distribution) == 0:
        print("Ошибка: sorted_distribution пустой.")
        return

    # Эмпирическая CDF
    x_emp = np.sort(sorted_distribution)
    emp_cdf = np.arange(1, len(sorted_distribution) + 1) / len(sorted_distribution)
    plt.step(x_emp, emp_cdf, where='post', color='blue', label='Эмпирическая ФР', alpha=0.7, linewidth=2, linestyle='--')

    # Теоретическая CDF
    x_theo = np.linspace(low, high, density)
    theo_cdf = [distribution_function(x) for x in x_theo]
    plt.plot(x_theo, theo_cdf, 'r-', label='Теоретическая ФР', linewidth=1)

    # Настройка графика
    plt.legend()
    plt.title('Эмпирическая vs Теоретическая Функция Распределения')
    plt.xlabel('Значение')
    plt.ylabel('CDF')
    plt.grid(True)
    plt.show()

def get_kolmogorov_statistics(first_function, second_function, distribution):
    diff = np.max([np.abs(first_function(value) - second_function(value)) for value in distribution])
    return np.sqrt(len(distribution)) * diff

def get_distribution_function_t(sorted_distribution):
    def distribution_function_t(value):
        return distribution_function(sorted_distribution, value)
    return distribution_function_t

def get_normal_distribution_function(mean, std):
    def normal_distribution_function(value):
        return 0.5 * (1 + math.erf((value - mean) / (std * math.sqrt(2))))
    return normal_distribution_function

def get_exponential_distribution_function(mean, std=None):
    if mean is not None and std is not None:
        raise ValueError("Нельзя указывать оба параметра mean и std.")
    elif mean is not None:
        lambda_ = 1 / mean
    elif std is not None:
        lambda_ = 1 / std
    else:
        raise ValueError("Укажите mean или std.")
    def exponential_distribution_function(value):
        if value < 0:
            return 0
        return 1 - math.exp(-lambda_ * value)
    return exponential_distribution_function

def check_distribution(distribution_function, distribution, alpha):
    starting_distribution = get_distribution_function_t(distribution)
    statistics_val = get_kolmogorov_statistics(distribution_function, starting_distribution, distribution)
    p_value = stats.kstwobign.sf(statistics_val)
    return p_value >= alpha

def get_inverse_normal_distribution_function(mean, std):
    def inverse_normal_distribution_function(value):
        from scipy.special import erfinv
        return mean + std * math.sqrt(2) * erfinv(2 * value - 1)
    return inverse_normal_distribution_function

def get_inverse_exponential_distribution_function(mean, std=None):
    if mean is not None and std is not None:
        raise ValueError("Нельзя указывать оба параметра mean и std.")
    elif mean is not None:
        lambda_ = 1 / mean
    elif std is not None:
        lambda_ = 1 / std
    else:
        raise ValueError("Укажите mean или std.")
    def inverse_exponential_distribution_function(value):
        return -math.log(1 - value) / lambda_
    return inverse_exponential_distribution_function

# Функция генерации непрерывного распределения методом обратных функций
def generate_continuous_distribution(distribution_function_inverse, random_values_sorted):
    return [distribution_function_inverse(value) for value in random_values_sorted]

DISTRIBUTION_GENERATORS = {
    ContinuousDistribution.NORMAL: get_normal_distribution_function,
    ContinuousDistribution.EXPONENTIAL: get_exponential_distribution_function,
}

INVERSE_CONTINUOUS_DISTRIBUTION_GENERATORS = {
    ContinuousDistribution.NORMAL: get_inverse_normal_distribution_function,
    ContinuousDistribution.EXPONENTIAL: get_inverse_exponential_distribution_function,
}

# Для дискретных СВ
class DiscreteDistribution(Distribution):
    POISSON = auto() 

def get_poisson_distribution_function(mean, std=None):
    if mean is not None and std is not None:
        raise ValueError("Нельзя указывать оба параметра mean и std.")
    elif mean is not None:
        lambda_ = mean
    elif std is not None:
        lambda_ = std ** 2
    else:
        raise ValueError("Укажите mean или std.")
    def poisson_distribution_function(value):
        value = int(math.floor(value))
        sum_prob = 0
        for k in range(value + 1):
            sum_prob += (lambda_ ** k) / math.factorial(k)
        return math.exp(-lambda_) * sum_prob
    return poisson_distribution_function

# Функция генерации дискретного распределения методом интервалов
def generate_discrete_distribution(distribution_function, random_values_sorted):
    result = []
    i = 0
    current_p = distribution_function(i)
    for value in random_values_sorted:
        while value > current_p and i < 1000:  
            i += 1
            current_p = distribution_function(i)
        result.append(i)
    return result

def draw_hist(cleared_sorted_distribution, step, distribution_type=None, mean=None, std=None):
    """Рисует гистограмму с теоретической плотностью или PMF."""
    import matplotlib.pyplot as plt
    import numpy as np
    import scipy.stats as stats

    x_axis = get_x_axis(cleared_sorted_distribution, step)
    heights = get_heights(x_axis, cleared_sorted_distribution)
    heights = [h / (len(cleared_sorted_distribution) * step) for h in heights]  # Нормализация для плотности

    # Построение гистограммы
    plt.bar([value + step / 2 for value in x_axis], heights, step, alpha=0.7, label='Empirical')

    # Теоретическая кривая
    if distribution_type and mean is not None:
        xs = np.linspace(min(x_axis), max(x_axis), 1000) if distribution_type in [ContinuousDistribution.NORMAL, ContinuousDistribution.EXPONENTIAL] else np.arange(min(x_axis), max(x_axis) + 1)
        if distribution_type == ContinuousDistribution.NORMAL:
            ys = stats.norm.pdf(xs, mean, std)
            plt.plot(xs, ys, 'r-', label='Theoretical PDF')
        elif distribution_type == ContinuousDistribution.EXPONENTIAL:
            lambda_ = 1 / mean
            ys = lambda_ * np.exp(-lambda_ * xs) * (xs >= 0)
            plt.plot(xs, ys, 'r-', label='Theoretical PDF')
        elif distribution_type == DiscreteDistribution.POISSON:
            lambda_ = mean
            ys = stats.poisson.pmf(xs, lambda_)
            plt.stem(xs, ys, 'r-', label='Theoretical PMF', bottom=0)

    plt.legend()
    if distribution_type == DiscreteDistribution.POISSON:
        plt.title('Гистограмма с теоретической PMF')
    else:
        plt.title('Гистограмма с теоретической плотностью')
    plt.show()

DISTRIBUTION_GENERATORS.update({
    DiscreteDistribution.POISSON: get_poisson_distribution_function,
})

# Функция для критерия Пирсона (хи-квадрат) для дискретных СВ
def check_chi_square(distribution, mu, alpha, min_expected=5):
    """
    Проверяет соответствие дискретному распределению Пуассона с помощью критерия Пирсона (хи-квадрат).
    Объединяет бины с ожидаемой частотой < min_expected для валидности теста.
    
    :param distribution: Список значений выборки (дискретные, целые числа).
    :param mu: Оцененное среднее (lambda для Пуассона).
    :param alpha: Уровень значимости (например, 0.05).
    :param min_expected: Минимальная ожидаемая частота в бине (стандартно 5).
    :return: True, если p-value >= alpha (гипотеза о соответствии не отвергается).
    """
    if len(distribution) == 0:
        return True

    min_val = 0
    max_val = max(distribution)
    values = np.arange(min_val, max_val + 1)
    
    # Наблюдаемые частоты (включая 0 для отсутствующих значений)
    observed = np.bincount(distribution, minlength=len(values))
    
    # Ожидаемые частоты
    expected = len(distribution) * stats.poisson.pmf(values, mu)
    
    # Добавляем хвост (вероятность > max_val) к последнему бину
    tail_prob = 1 - stats.poisson.cdf(max_val, mu)
    tail_expected = len(distribution) * tail_prob
    expected[-1] += tail_expected
    
    # Объединение бинов слева (малые значения)
    i = 0
    while i < len(expected) - 1:
        if expected[i] < min_expected:
            expected[i + 1] += expected[i]
            observed[i + 1] += observed[i]
            expected = np.delete(expected, i)
            observed = np.delete(observed, i)
            values = np.delete(values, i)
        else:
            i += 1
    
    # Объединение бинов справа (хвост распределения)
    i = len(expected) - 1
    while i > 0:
        if expected[i] < min_expected:
            expected[i - 1] += expected[i]
            observed[i - 1] += observed[i]
            expected = np.delete(expected, i)
            observed = np.delete(observed, i)
            values = np.delete(values, i)
        i -= 1
    
    # Степени свободы: число бинов минус 1 (за распределение) минус 1 (за оценку mu)
    ddof = 1  # Для Пуассона с оцененным lambda
    if len(expected) <= ddof + 1:  # Если бинов слишком мало, тест неинформативен
        print("Warning: Too few bins after merging. Assuming suited.")
        return True
    
    stat, p_value = stats.chisquare(observed, expected, ddof=ddof)
    
    return p_value >= alpha