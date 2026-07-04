import math
import time
from functools import reduce

import ipywidgets as widgets
import numpy as np
from IPython.display import display
from jupyter_ui_poll import ui_events

a = 6364136223846793005  # Мультипликатор
c = 1442695040888963407  # Инкремент (улучшенное значение)
current = 0
RAND_MAX = 2**63 - 1  # Уменьшено для избежания переполнения

def set_seed(value):
    """Устанавливает начальное значение для генератора случайных чисел."""
    global current
    current = value % RAND_MAX

def random():
    """Генерирует псевдослучайное число в диапазоне [0, RAND_MAX] с помощью параметров."""
    global current
    current = (a * current + c) % RAND_MAX
    return current

def float_input(prompt, min_val, max_val, count, first_inclusive=True, last_inclusive=True):
    """Запрашивает вещественные числа с проверкой диапазона."""
    clicked = False

    prompt_widget = widgets.Label(value=prompt)
    probability_widgets = [widgets.FloatText(placeholder=0.0) for _ in range(count)]

    def on_button_clicked(button):
        nonlocal clicked
        clicked = True

    button = widgets.Button(description="Ok")
    button.on_click(on_button_clicked)

    display(prompt_widget, *probability_widgets, button)

    with ui_events() as poll:
        while True:
            if clicked:
                values = []
                valid = True
                for widget in probability_widgets:
                    try:
                        val = widget.value
                        if val is None:
                            print("Введите значение.")
                            valid = False
                            break
                        if (first_inclusive and val < min_val) or (not first_inclusive and val <= min_val) or \
                           (last_inclusive and val > max_val) or (not last_inclusive and val >= max_val):
                            print(f"Значение должно быть в диапазоне ({'[' if first_inclusive else '('}{min_val}, {max_val}{']' if last_inclusive else ')'}")
                            valid = False
                            break
                        values.append(val)
                    except ValueError:
                        print("Введите корректное число.")
                        valid = False
                        break
                if valid:
                    for widget in [prompt_widget, *probability_widgets, button]:
                        widget.close()
                    return values
                clicked = False

            poll(10)
            time.sleep(0.1)

def int_input(prompt, min_val, max_val, count, first_inclusive=True, last_inclusive=True):
    """Запрашивает целые числа с проверкой диапазона."""
    clicked = False

    prompt_widget = widgets.Label(value=prompt)
    probability_widgets = [widgets.IntText(placeholder=0) for _ in range(count)]

    def on_button_clicked(button):
        nonlocal clicked
        clicked = True

    button = widgets.Button(description="Ok")
    button.on_click(on_button_clicked)

    display(prompt_widget, *probability_widgets, button)

    with ui_events() as poll:
        while True:
            if clicked:
                values = []
                valid = True
                for widget in probability_widgets:
                    try:
                        val = widget.value
                        if val is None:
                            print("Введите значение.")
                            valid = False
                            break
                        if (first_inclusive and val < min_val) or (not first_inclusive and val <= min_val) or \
                           (last_inclusive and val > max_val) or (not last_inclusive and val >= max_val):
                            print(f"Значение должно быть в диапазоне ({'[' if first_inclusive else '('}{min_val}, {max_val}{']' if last_inclusive else ')'}")
                            valid = False
                            break
                        values.append(val)
                    except ValueError:
                        print("Введите корректное число.")
                        valid = False
                        break
                if valid:
                    for widget in [prompt_widget, *probability_widgets, button]:
                        widget.close()
                    return values
                clicked = False

            poll(10)
            time.sleep(0.1)

def selector(prompt, options):
    """Предлагает выбор из списка опций."""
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