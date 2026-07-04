import tkinter as tk
import random
import math

# === ПАРАМЕТРЫ СИСТЕМЫ ===
LAMBDA = 1.0    
MU = 0.5          
N = 2           
QUEUE_CAP = 4   
DT = 100          # время между отрисовками (мс)
STEPS_PER_UPDATE = 100  # сколько внутренних шагов выполняем за одно обновление
DT_MODEL = 0.1         # длина одного шага моделирования (в минутах)

# === МОДЕЛЬ СИСТЕМЫ ===
class GasStation:
    def __init__(self):
        self.time = 0.0
        self.servers = [None] * N
        self.queue = []
        self.total_arrived = 0
        self.total_served = 0
        self.total_rejected = 0
        self.next_arrival = self.exp_time(LAMBDA)

    def exp_time(self, rate):
        return -math.log(random.random()) / rate

    def step(self, dt_minutes):
        """Один шаг симуляции на dt_minutes минут"""
        self.time += dt_minutes

        # Проверяем, пришла ли новая машина
        self.next_arrival -= dt_minutes
        if self.next_arrival <= 0:
            self.total_arrived += 1
            self.next_arrival = self.exp_time(LAMBDA)

            busy = sum(s is not None for s in self.servers)
            if busy < N:
                for i in range(N):
                    if self.servers[i] is None:
                        self.servers[i] = self.exp_time(MU)
                        break
            elif len(self.queue) < QUEUE_CAP:
                self.queue.append(self.exp_time(MU))
            else:
                self.total_rejected += 1 

        # Обновляем состояние каналов (уменьшаем оставшееся время обслуживания)
        for i in range(N):
            if self.servers[i] is not None:
                self.servers[i] -= dt_minutes
                if self.servers[i] <= 0:
                    self.total_served += 1
                    if self.queue:
                        self.servers[i] = self.queue.pop(0)
                    else:
                        self.servers[i] = None

# === ГРАФИЧЕСКИЙ ИНТЕРФЕЙС ===
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Симуляция АЗС M/M/n/m")
        self.running = False

        self.model = GasStation()

        self.canvas = tk.Canvas(root, width=700, height=300, bg="white")
        self.canvas.pack(pady=10)

        frm = tk.Frame(root)
        frm.pack()
        tk.Button(frm, text="Старт", command=self.start).pack(side="left", padx=5)
        tk.Button(frm, text="Стоп", command=self.stop).pack(side="left", padx=5)
        tk.Button(frm, text="Сброс", command=self.reset).pack(side="left", padx=5)

        self.stats = tk.Label(root, text="", font=("Consolas", 12))
        self.stats.pack()

        self.update_view()

    def draw_station(self):
        self.canvas.delete("all")
        for i in range(N):
            x = 100 + i * 120
            self.canvas.create_rectangle(x, 100, x + 80, 160, outline="black", width=2)
            if self.model.servers[i] is not None:
                self.canvas.create_oval(x + 25, 110, x + 55, 140, fill="green")
        start_x = 380
        for i in range(len(self.model.queue)):
            x = start_x + i * 40
            self.canvas.create_oval(x, 110, x + 30, 140, fill="orange")

    def update_stats(self):
        total = self.model.total_arrived or 1
        P_reject = self.model.total_rejected / total
        Q = 1 - P_reject
        A = LAMBDA * Q
        self.stats.config(
            text=(f"Время: {self.model.time:.1f} мин\n"
                  f"Прибыло: {self.model.total_arrived} | "
                  f"Обслужено: {self.model.total_served} | "
                  f"Отказов: {self.model.total_rejected}\n"
                  f"Pотк={P_reject:.3f} | Q={Q:.3f} | A={A:.3f}")
        )

    def update_view(self):
        # делаем несколько модельных шагов перед каждым обновлением GUI
        if self.running:
            for _ in range(STEPS_PER_UPDATE):
                self.model.step(DT_MODEL)

        self.draw_station()
        self.update_stats()

        if self.running:
            self.root.after(DT, self.update_view)

    def start(self):
        if not self.running:
            self.running = True
            self.update_view()

    def stop(self):
        self.running = False

    def reset(self):
        self.running = False
        self.model = GasStation()
        self.update_view()

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
