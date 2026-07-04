import itertools
import random


def simple_event_generator(prob):
    while True:
        yield random.random() < prob


def complex_event_generator(probs):
    while True:
        event_list = []
        for prob in probs:
            event_list.append(prob >= random.random())
        yield event_list


def complex_event_of_dependent_events_generator(p_a, p_b_given_a):
    p_not_a = 1 - p_a
    p_b_given_not_a = 1 - p_b_given_a

    p_ab = p_a * p_b_given_a
    p_a_not_b = p_a * (1 - p_b_given_a)
    p_not_a_b = p_not_a * p_b_given_not_a

    cumulative_probs = [p_ab, p_ab + p_a_not_b, p_ab + p_a_not_b + p_not_a_b, 1.0]

    while True:
        r = random.random()
        if r < cumulative_probs[0]:
            yield 0
        elif r < cumulative_probs[1]:
            yield 1
        elif r < cumulative_probs[2]:
            yield 2
        else:
            yield 3


def multi_event_generator(probs):
    if not abs(sum(probs) - 1.0) < 1e-8:
        raise ValueError("Sum of probabilities must be equal to 1.0")

    cumulative_probs = list(itertools.accumulate(probs))

    while True:
        r = random.random()
        for i, cp in enumerate(cumulative_probs):
            if r < cp:
                yield i
                break