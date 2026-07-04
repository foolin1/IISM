import random
import time

class Wheel:
    def __init__(self):
        self.games = {}  # Словарь {игра: сумма}

    def add_donation(self, game, amount):
        if amount <= 0:
            raise ValueError("Сумма должна быть положительной")
        self.games[game] = self.games.get(game, 0) + amount

    def show_donations(self):
        if not self.games:
            print("Список игр для Evelone пуст.")
            return
        total = sum(self.games.values())
        print(f"\nПривет от зрителей Evelone! Текущие донаты:")
        for game, amount in self.games.items():
            print(f"{game}: {amount} (доля: {amount/total:.2%})")
        print(f"Общая сумма: {total}")

    def spin(self):
        if not self.games:
            raise ValueError("Нет игр для выбора.")
        total = sum(self.games.values())
        games = list(self.games.keys())
        weights = [amount / total for amount in self.games.values()]
        
        # Анимация спина с выводом "Крутим..."
        print("Крутим колесо удачи для Evelone...", end="")
        for _ in range(2):
            time.sleep(0.3)
            print(".", end="")
        print()
        
        return random.choices(games, weights=weights, k=1)[0]