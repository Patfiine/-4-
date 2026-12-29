"""
Оптимизатор распределения рекламного бюджета (РГР)
Метод: Генетический алгоритм с вещественным кодированием,
       интерполяционным кроссовером, гауссовской мутацией,
       элитизмом и штрафной функцией.
Интерфейс: Tkinter + Matplotlib (3D-визуализация эволюции и графики сравнения).
Экспорт: CSV / Excel (.xlsx).
"""

import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================
# 1. ГЕНЕТИЧЕСКИЙ АЛГОРИТМ
# ============================

class BudgetGeneticAlgorithm:
    def __init__(
        self,
        total_budget: float,
        names: list,
        cpa: np.ndarray,
        seasonality: np.ndarray,
        min_share: np.ndarray,
        max_share: np.ndarray,
        pop_size: int = 80,
        generations: int = 120,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.25,
        mutation_sigma: float = 0.06,
        elitism_count: int = 2,
        penalty_weight: float = 5000.0,
        seed: int = 42,
    ):
        self.total_budget = float(total_budget)
        self.names = names
        self.n_channels = len(names)
        self.cpa = np.array(cpa, dtype=float)
        self.seasonality = np.array(seasonality, dtype=float)
        self.min_share = np.array(min_share, dtype=float)
        self.max_share = np.array(max_share, dtype=float)

        self.pop_size = max(10, int(pop_size))
        self.generations = max(5, int(generations))
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.mutation_sigma = float(mutation_sigma)
        self.elitism_count = max(1, min(int(elitism_count), self.pop_size // 2))
        self.penalty_weight = float(penalty_weight)

        self.rng = np.random.default_rng(seed)

    def calc_conversions(self, shares: np.ndarray) -> float:
        """
        Целевая функция: суммарная прогнозируемая конверсия.
        Для реалистичности учитываем эффект убывающей отдачи (saturation):
        чем больше доля бюджета в одном канале, тем чуть ниже его маржинальная
        эффективность при перегреве аукциона.
        """
        budgets = shares * self.total_budget
        # Базовая конверсия: (бюджет / CPA) * сезонность
        # Мягкий коэффициент насыщения для нелинейности задачи:
        saturation = 1.0 / (1.0 + 0.15 * (shares ** 2))
        conversions = (budgets / self.cpa) * self.seasonality * saturation
        return float(np.sum(conversions))

    def calc_penalty(self, shares: np.ndarray) -> float:
        """Штрафная функция за нарушение ограничений суммы и границ долей."""
        penalty = 0.0
        # 1. Сумма долей должна быть равна 1.0
        sum_error = abs(np.sum(shares) - 1.0)
        penalty += self.penalty_weight * (sum_error ** 2 + sum_error)

        # 2. Мин/макс границы по каждому каналу
        low_violation = np.maximum(0.0, self.min_share - shares)
        high_violation = np.maximum(0.0, shares - self.max_share)
        penalty += self.penalty_weight * np.sum(low_violation ** 2 + high_violation ** 2 + low_violation + high_violation)
        return float(penalty)

    def fitness(self, shares: np.ndarray) -> float:
        """Приспособленность = Конверсия - Штраф."""
        return self.calc_conversions(shares) - self.calc_penalty(shares)

    def repair(self, shares: np.ndarray) -> np.ndarray:
        """Мягкая нормализация в допустимый диапазон."""
        s = np.clip(shares, self.min_share, self.max_share)
        total = np.sum(s)
        if total > 0:
            s = s / total
        else:
            s = np.ones(self.n_channels) / self.n_channels
        return s

    def init_population(self) -> np.ndarray:
        pop = []
        for _ in range(self.pop_size):
            x = self.rng.uniform(self.min_share, self.max_share)
            x = self.repair(x)
            pop.append(x)
        return np.array(pop)

    def tournament_selection(self, pop: np.ndarray, fits: np.ndarray, k: int = 3) -> np.ndarray:
        idx = self.rng.integers(0, len(pop), size=k)
        best_idx = idx[np.argmax(fits[idx])]
        return pop[best_idx].copy()

    def crossover_interpolation(self, p1: np.ndarray, p2: np.ndarray):
        """Кроссовер интерполяцией (арифметический/BLX-подобный)."""
        if self.rng.random() < self.crossover_rate:
            alpha = self.rng.uniform(0.0, 1.0, size=self.n_channels)
            c1 = alpha * p1 + (1.0 - alpha) * p2
            c2 = (1.0 - alpha) * p1 + alpha * p2
            return c1, c2
        return p1.copy(), p2.copy()

    def mutate_gaussian(self, ind: np.ndarray) -> np.ndarray:
        """Мутация гауссовским шумом."""
        if self.rng.random() < self.mutation_rate:
            noise = self.rng.normal(0.0, self.mutation_sigma, size=self.n_channels)
            ind = ind + noise
            ind = np.clip(ind, 0.0, 1.0)
        return ind

    def run(self):
        pop = self.init_population()
        history_best_shares = []
        history_best_conv = []
        history_mean_conv = []
        history_best_fit = []

        global_best_ind = None
        global_best_fit = -np.inf

        for gen in range(self.generations):
            fits = np.array([self.fitness(ind) for ind in pop])
            convs = np.array([self.calc_conversions(ind) for ind in pop])

            order = np.argsort(fits)[::-1]
            pop = pop[order]
            fits = fits[order]
            convs = convs[order]

            if fits[0] > global_best_fit:
                global_best_fit = fits[0]
                global_best_ind = self.repair(pop[0].copy())

            history_best_shares.append(pop[0].copy())
            history_best_conv.append(convs[0])
            history_mean_conv.append(float(np.mean(convs)))
            history_best_fit.append(fits[0])

            # Элитизм
            new_pop = [pop[i].copy() for i in range(self.elitism_count)]

            # Генерация нового поколения
            while len(new_pop) < self.pop_size:
                p1 = self.tournament_selection(pop, fits)
                p2 = self.tournament_selection(pop, fits)
                c1, c2 = self.crossover_interpolation(p1, p2)
                c1 = self.repair(self.mutate_gaussian(c1))
                c2 = self.repair(self.mutate_gaussian(c2))
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            pop = np.array(new_pop)

        # Равномерное распределение для сравнения
        uniform_shares = np.ones(self.n_channels) / self.n_channels
        uniform_conv = self.calc_conversions(uniform_shares)
        best_conv = self.calc_conversions(global_best_ind)

        return {
            "best_shares": global_best_ind,
            "best_budgets": global_best_ind * self.total_budget,
            "best_conv": best_conv,
            "best_fit": global_best_fit,
            "uniform_shares": uniform_shares,
            "uniform_budgets": uniform_shares * self.total_budget,
            "uniform_conv": uniform_conv,
            "history_best_shares": np.array(history_best_shares),
            "history_best_conv": np.array(history_best_conv),
            "history_mean_conv": np.array(history_mean_conv),
            "history_best_fit": np.array(history_best_fit),
        }


# ============================
# 2. ГРАФИЧЕСКИЙ ИНТЕРФЕЙС
# ============================

DEFAULT_CHANNELS = [
    ("Яндекс.Директ", 650, 1.15, 0.10, 0.45),
    ("VK Реклама",    480, 1.05, 0.05, 0.35),
    ("Telegram Ads",  520, 1.25, 0.05, 0.40),
    ("YouTube",       890, 0.95, 0.05, 0.30),
    ("SEO / Контент", 390, 1.10, 0.10, 0.35),
]


class BudgetOptimizerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Оптимизатор распределения рекламного бюджета (ГА)")
        self.geometry("1220x740")
        self.minsize(1050, 650)

        self.last_result = None
        self.last_df = None
        self.channel_rows = []

        self._build_ui()

    def _build_ui(self):
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # --- Левая панель: параметры и таблица каналов ---
        left_frame = ttk.Frame(main_pane, width=440)
        main_pane.add(left_frame, weight=1)

        # Блок общих параметров
        param_box = ttk.LabelFrame(left_frame, text="Параметры задачи и ГА", padding=8)
        param_box.pack(fill=tk.X, pady=(0, 8))

        self.budget_var = tk.StringVar(value="1000000")
        self.pop_var = tk.StringVar(value="80")
        self.gen_var = tk.StringVar(value="100")
        self.mut_var = tk.StringVar(value="0.25")
        self.sigma_var = tk.StringVar(value="0.06")
        self.elite_var = tk.StringVar(value="2")

        params = [
            ("Общий бюджет (руб.):", self.budget_var),
            ("Размер популяции:", self.pop_var),
            ("Кол-во поколений:", self.gen_var),
            ("Вероятность мутации:", self.mut_var),
            ("Сигма мутации (шум):", self.sigma_var),
            ("Элитизм (особей):", self.elite_var),
        ]
        for i, (label, var) in enumerate(params):
            ttk.Label(param_box, text=label).grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=(4, 4), pady=3)
            ttk.Entry(param_box, textvariable=var, width=11).grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=(0, 10), pady=3)

        # Блок таблицы каналов
        ch_box = ttk.LabelFrame(left_frame, text="Рекламные каналы (можно редактировать)", padding=8)
        ch_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        headers = ["Канал", "CPA (руб)", "Сезонн.", "Мин.доля", "Макс.доля"]
        widths = [16, 9, 8, 8, 8]
        for col, (h, w) in enumerate(zip(headers, widths)):
            ttk.Label(ch_box, text=h, font=("Segoe UI", 9, "bold")).grid(row=0, column=col, padx=2, pady=(0, 4))

        for idx, row_data in enumerate(DEFAULT_CHANNELS, start=1):
            self._add_channel_row(ch_box, idx, row_data)

        # Кнопки управления
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(btn_frame, text="▶ Запустить оптимизацию", command=self.run_optimization).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(btn_frame, text="💾 Экспорт CSV/Excel", command=self.export_results).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        # Блок текстового вывода результатов
        res_box = ttk.LabelFrame(left_frame, text="Сравнение с равномерным распределением", padding=8)
        res_box.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(res_box, height=13, wrap=tk.WORD, font=("Consolas", 9))
        self.result_text.pack(fill=tk.BOTH, expand=True)
        self.result_text.insert(tk.END, "Нажмите «Запустить оптимизацию», чтобы рассчитать оптимальный план бюджета.")
        self.result_text.config(state=tk.DISABLED)

        # --- Правая панель: графики ---
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=2)

        notebook = ttk.Notebook(right_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Вкладка 1: 3D эволюция лучших решений
        tab_3d = ttk.Frame(notebook)
        notebook.add(tab_3d, text="3D-эволюция по поколениям")

        self.fig_3d = Figure(figsize=(6.8, 5.2), dpi=100)
        self.ax_3d = self.fig_3d.add_subplot(111, projection="3d")
        self.canvas_3d = FigureCanvasTkAgg(self.fig_3d, master=tab_3d)
        self.canvas_3d.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Вкладка 2: Сходимость ГА и сравнение
        tab_2d = ttk.Frame(notebook)
        notebook.add(tab_2d, text="Сходимость и сравнение")

        self.fig_2d = Figure(figsize=(6.8, 5.2), dpi=100)
        self.canvas_2d = FigureCanvasTkAgg(self.fig_2d, master=tab_2d)
        self.canvas_2d.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _add_channel_row(self, parent, row_idx, data):
        vars_row = [tk.StringVar(value=str(val)) for val in data]
        widths = [16, 9, 8, 8, 8]
        for col, (v, w) in enumerate(zip(vars_row, widths)):
            ttk.Entry(parent, textvariable=v, width=w).grid(row=row_idx, column=col, padx=2, pady=2)
        self.channel_rows.append(vars_row)

    def _parse_inputs(self):
        total_budget = float(self.budget_var.get().replace(" ", "").replace(",", "."))
        pop_size = int(self.pop_var.get())
        generations = int(self.gen_var.get())
        mut_rate = float(self.mut_var.get().replace(",", "."))
        sigma = float(self.sigma_var.get().replace(",", "."))
        elitism = int(self.elite_var.get())

        names, cpa, seas, min_s, max_s = [], [], [], [], []
        for row_vars in self.channel_rows:
            name = row_vars[0].get().strip()
            if not name:
                continue
            names.append(name)
            cpa.append(float(row_vars[1].get().replace(",", ".")))
            seas.append(float(row_vars[2].get().replace(",", ".")))
            min_s.append(float(row_vars[3].get().replace(",", ".")))
            max_s.append(float(row_vars[4].get().replace(",", ".")))

        if len(names) < 2:
            raise ValueError("Нужно минимум 2 рекламных канала.")
        if sum(min_s) > 1.0 + 1e-6:
            raise ValueError(f"Сумма минимальных долей ({sum(min_s):.2f}) превышает 1.0!")
        if sum(max_s) < 1.0 - 1e-6:
            raise ValueError(f"Сумма максимальных долей ({sum(max_s):.2f}) меньше 1.0!")
        for n, mn, mx in zip(names, min_s, max_s):
            if mn > mx:
                raise ValueError(f"В канале «{n}» мин. доля ({mn}) больше макс. доли ({mx}).")

        return total_budget, names, cpa, seas, min_s, max_s, pop_size, generations, mut_rate, sigma, elitism

    def run_optimization(self):
        try:
            (
                total_budget, names, cpa, seas, min_s, max_s,
                pop_size, generations, mut_rate, sigma, elitism
            ) = self._parse_inputs()
        except Exception as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return

        ga = BudgetGeneticAlgorithm(
            total_budget=total_budget,
            names=names,
            cpa=cpa,
            seasonality=seas,
            min_share=min_s,
            max_share=max_s,
            pop_size=pop_size,
            generations=generations,
            mutation_rate=mut_rate,
            mutation_sigma=sigma,
            elitism_count=elitism,
        )
        res = ga.run()
        self.last_result = (names, res, total_budget, cpa, seas, min_s, max_s)

        # Формируем DataFrame для вывода и экспорта
        rows = []
        for i, name in enumerate(names):
            rows.append({
                "Канал": name,
                "CPA (руб)": cpa[i],
                "Сезонность": seas[i],
                "Мин. доля": min_s[i],
                "Макс. доля": max_s[i],
                "Опт. доля (%)": round(res["best_shares"][i] * 100, 2),
                "Опт. бюджет (руб)": round(res["best_budgets"][i], 2),
                "Равн. доля (%)": round(res["uniform_shares"][i] * 100, 2),
                "Равн. бюджет (руб)": round(res["uniform_budgets"][i], 2),
            })
        self.last_df = pd.DataFrame(rows)

        # Обновляем текст
        diff_abs = res["best_conv"] - res["uniform_conv"]
        diff_pct = (diff_abs / res["uniform_conv"] * 100.0) if res["uniform_conv"] > 0 else 0.0

        report_lines = [
            f"Общий бюджет: {total_budget:,.0f} руб.".replace(",", " "),
            f"Оптимальная конверсия (ГА):  {res['best_conv']:.2f}",
            f"Равномерное распределение:   {res['uniform_conv']:.2f}",
            f"Прирост эффективности:       +{diff_abs:.2f} (+{diff_pct:.2f}%)",
            "-" * 46,
            f"{'Канал':<16} {'Доля':>7} {'Бюджет (руб)':>15}",
            "-" * 46,
        ]
        for i, name in enumerate(names):
            b_str = f"{res['best_budgets'][i]:,.0f}".replace(",", " ")
            report_lines.append(f"{name:<16} {res['best_shares'][i]*100:>6.1f}% {b_str:>15}")

        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "\n".join(report_lines))
        self.result_text.config(state=tk.DISABLED)

        self._plot_3d(names, res)
        self._plot_2d(names, res)

    def _plot_3d(self, names, res):
        self.ax_3d.clear()
        hist_shares = res["history_best_shares"]  # shape: (generations, n_channels)
        hist_conv = res["history_best_conv"]      # shape: (generations,)
        gens = np.arange(1, len(hist_conv) + 1)

        # Оси: X = номер поколения, Y = индекс канала, Z = доля бюджета (%)
        # Цвет точек зависит от итоговой конверсии поколения
        n_gen, n_ch = hist_shares.shape
        step = max(1, n_gen // 40)
        sel_idx = np.arange(0, n_gen, step)
        if sel_idx[-1] != n_gen - 1:
            sel_idx = np.append(sel_idx, n_gen - 1)

        xs, ys, zs, cs = [], [], [], []
        for gi in sel_idx:
            for ci in range(n_ch):
                xs.append(gens[gi])
                ys.append(ci)
                zs.append(hist_shares[gi, ci] * 100.0)
                cs.append(hist_conv[gi])

        sc = self.ax_3d.scatter(xs, ys, zs, c=cs, cmap="viridis", s=26, alpha=0.9)

        # Соединяем траекторию каждого канала линией
        for ci in range(n_ch):
            self.ax_3d.plot(
                gens[sel_idx],
                np.full_like(sel_idx, ci),
                hist_shares[sel_idx, ci] * 100.0,
                alpha=0.55,
                linewidth=1.2,
            )

        self.ax_3d.set_xlabel("Поколение")
        self.ax_3d.set_ylabel("Канал")
        self.ax_3d.set_zlabel("Доля бюджета (%)")
        self.ax_3d.set_yticks(range(n_ch))
        self.ax_3d.set_yticklabels(names, fontsize=7)
        self.ax_3d.set_title("3D-визуализация лучших решений по поколениям", fontsize=10)

        self.fig_3d.tight_layout()
        self.canvas_3d.draw()

    def _plot_2d(self, names, res):
        self.fig_2d.clear()
        ax1 = self.fig_2d.add_subplot(211)
        ax2 = self.fig_2d.add_subplot(212)

        gens = np.arange(1, len(res["history_best_conv"]) + 1)
        ax1.plot(gens, res["history_best_conv"], label="Лучшее решение ГА", linewidth=2, color="#1f77b4")
        ax1.plot(gens, res["history_mean_conv"], label="Среднее по популяции", linestyle="--", color="#ff7f0e")
        ax1.axhline(res["uniform_conv"], color="#d62728", linestyle=":", linewidth=1.8, label="Равномерное распр.")
        ax1.set_title("Сходимость генетического алгоритма", fontsize=10)
        ax1.set_xlabel("Поколение")
        ax1.set_ylabel("Конверсия")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        x = np.arange(len(names))
        w = 0.36
        ax2.bar(x - w / 2, res["best_shares"] * 100, width=w, label="Оптимальный план (ГА)", color="#2ca02c")
        ax2.bar(x + w / 2, res["uniform_shares"] * 100, width=w, label="Равномерное", color="#7f7f7f")
        ax2.set_title("Сравнение долей бюджета (%)", fontsize=10)
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=12, fontsize=8)
        ax2.set_ylabel("Доля (%)")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

        self.fig_2d.tight_layout()
        self.canvas_2d.draw()

    def export_results(self):
        if self.last_df is None:
            messagebox.showwarning("Нет данных", "Сначала запустите оптимизацию!")
            return

        file_path = filedialog.asksaveasfilename(
            title="Сохранить оптимальный план",
            defaultextension=".xlsx",
            filetypes=[("Excel файл", "*.xlsx"), ("CSV файл", "*.csv")],
        )
        if not file_path:
            return

        try:
            if file_path.lower().endswith(".csv"):
                self.last_df.to_csv(file_path, index=False, sep=";", encoding="utf-8-sig")
            else:
                self.last_df.to_excel(file_path, index=False)
            messagebox.showinfo("Готово", f"Файл успешно сохранен:\n{os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("Ошибка экспорта", str(e))


if __name__ == "__main__":
    app = BudgetOptimizerApp()
    app.mainloop()
