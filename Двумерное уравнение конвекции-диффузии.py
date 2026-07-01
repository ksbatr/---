from numba import jit
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from scipy.sparse import diags, csr_matrix, eye
from scipy.sparse.linalg import spsolve
import datetime
import warnings
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from functools import partial

warnings.filterwarnings("ignore", category=RuntimeWarning)

class ConvectionDiffusion2DApp:
       
    def __init__(self, root):
        self.root = root
        self.root.title("Моделирование 2D конвекции-диффузии")
        self.center_window(1400, 900)
        
        # Данные решения
        self.x = None
        self.y = None
        self.X = None
        self.Y = None
        self.t = None
        self.u = None
        self.current_view = "2D"
        
        # Управление слоями
        self.selected_layers = set()
        self.layer_buttons = []
        
        # Параметры моделирования
        self.Lx_var = tk.StringVar(value="10.0")
        self.Ly_var = tk.StringVar(value="10.0")
        self.nx_var = tk.StringVar(value="50")
        self.ny_var = tk.StringVar(value="50")
        self.ax_var = tk.StringVar(value="1.0")
        self.ay_var = tk.StringVar(value="0.5")
        self.gamma_var = tk.StringVar(value="0.1")
        self.sigma_var = tk.StringVar(value="0.25")
        self.T_var = tk.StringVar(value="5.0")
        self.dt_var = tk.StringVar(value="0.01")
        self.layers_var = tk.StringVar(value="0,50,100,200,300,500")
        # Параметр волнового числа для начального условия
        self.k_var = tk.StringVar(value="1")



        # Значения на границах
        self.left_bc = tk.StringVar(value="0.0")
        self.right_bc = tk.StringVar(value="0.0")
        self.bottom_bc = tk.StringVar(value="0.0")
        self.top_bc = tk.StringVar(value="0.0")


        
        # Параметры итерационного метода
        self.cg_tol = 1e-8
        
        # Экстремумы
        self.u_min_per_time = None
        self.u_max_per_time = None
        
        # Статистика CG
        self.cg_iterations = []
        
        # Настройка интерфейса
        self.setup_ui()
        
        # Кэш для графиков
        self.plot_cache = {
            '2D': None,
            '3D': None,
            'HEATMAP': None,
            'MINMAX': None
        }
        self.cache_valid = False
        self.last_params_hash = None

    def center_window(self, width, height):
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        
    def setup_ui(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        control_frame = ttk.LabelFrame(main_paned, text="ПАНЕЛЬ УПРАВЛЕНИЯ", padding="10")
        main_paned.add(control_frame, weight=2)
        
        plot_frame = ttk.LabelFrame(main_paned, text="ГРАФИК РЕШЕНИЯ", padding="5")
        main_paned.add(plot_frame, weight=3)
        
        self.setup_control_panel(control_frame)
        self.setup_plot_panel(plot_frame)

    def setup_control_panel(self, parent):
        # Кнопка справки
        help_button = ttk.Button(parent, text="СПРАВКА", command=self.show_help)
        help_button.pack(fill=tk.X, pady=(0, 10))
        
        # РАЗДЕЛ 1: ГРАНИЧНЫЕ УСЛОВИЯ (только Дирихле)
        bc_frame = ttk.LabelFrame(parent, text="ГРАНИЧНЫЕ УСЛОВИЯ (ДИРИХЛЕ)", padding="8")
        bc_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Рамка для ввода значений на каждой границе
        values_frame = ttk.LabelFrame(bc_frame, text="Значения на границах", padding="5")
        values_frame.pack(fill=tk.X, pady=5)
        
        # Сетка 2x2 для четырёх границ
        grid_frame = ttk.Frame(values_frame)
        grid_frame.pack(fill=tk.X)
        
        # Левая граница (x=0)
        left_frame = ttk.Frame(grid_frame)
        left_frame.grid(row=0, column=0, padx=10, pady=5, sticky="w")
        ttk.Label(left_frame, text="Левая (x=0):", width=12).pack(side=tk.LEFT)
        self.left_bc_entry = ttk.Entry(left_frame, textvariable=self.left_bc, width=8)
        self.left_bc_entry.pack(side=tk.LEFT, padx=5)
        
        # Правая граница (x=Lx)
        right_frame = ttk.Frame(grid_frame)
        right_frame.grid(row=0, column=1, padx=10, pady=5, sticky="w")
        ttk.Label(right_frame, text="Правая (x=Lx):", width=12).pack(side=tk.LEFT)
        self.right_bc_entry = ttk.Entry(right_frame, textvariable=self.right_bc, width=8)
        self.right_bc_entry.pack(side=tk.LEFT, padx=5)
        
        # Нижняя граница (y=0)
        bottom_frame = ttk.Frame(grid_frame)
        bottom_frame.grid(row=1, column=0, padx=10, pady=5, sticky="w")
        ttk.Label(bottom_frame, text="Нижняя (y=0):", width=12).pack(side=tk.LEFT)
        self.bottom_bc_entry = ttk.Entry(bottom_frame, textvariable=self.bottom_bc, width=8)
        self.bottom_bc_entry.pack(side=tk.LEFT, padx=5)
        
        # Верхняя граница (y=Ly)
        top_frame = ttk.Frame(grid_frame)
        top_frame.grid(row=1, column=1, padx=10, pady=5, sticky="w")
        ttk.Label(top_frame, text="Верхняя (y=Ly):", width=12).pack(side=tk.LEFT)
        self.top_bc_entry = ttk.Entry(top_frame, textvariable=self.top_bc, width=8)
        self.top_bc_entry.pack(side=tk.LEFT, padx=5)
        
        # ПАРАМЕТРЫ РАСЧЕТА (остаётся без изменений)
        params_frame = ttk.LabelFrame(parent, text="ПАРАМЕТРЫ РАСЧЕТА", padding="8")
        params_frame.pack(fill=tk.X, pady=(0, 10))
        
        params_grid = ttk.Frame(params_frame)
        params_grid.pack(fill=tk.X)
        
        left_col = ttk.Frame(params_grid)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        right_col = ttk.Frame(params_grid)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        params_left = [
            ("Lx (длина по x):", self.Lx_var),
            ("nx (точек по x):", self.nx_var),
            ("a_x (скорость по x):", self.ax_var),
            ("T (время):", self.T_var),
            ("γ² (диффузия):", self.gamma_var),
        ]
        
        for label, var in params_left:
            ttk.Label(left_col, text=label).pack(anchor=tk.W, pady=1)
            ttk.Entry(left_col, textvariable=var).pack(fill=tk.X, pady=1)
            
        params_right = [
            ("Ly (длина по y):", self.Ly_var),
            ("ny (точек по y):", self.ny_var),
            ("a_y (скорость по y):", self.ay_var),
            ("dt (шаг по времени):", self.dt_var),
            ("Волновое число k:", self.k_var),           # ← ДОБАВИТЬ
            ("Слои для отображения:", self.layers_var),
        ]
        
        for label, var in params_right:
            ttk.Label(right_col, text=label).pack(anchor=tk.W, pady=1)
            ttk.Entry(right_col, textvariable=var).pack(fill=tk.X, pady=1)
        
        # КНОПКИ УПРАВЛЕНИЯ
        buttons_frame = ttk.LabelFrame(parent, text="УПРАВЛЕНИЕ", padding="8")
        buttons_frame.pack(fill=tk.X, pady=(0, 10))
        
        row1 = ttk.Frame(buttons_frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Button(row1, text="ВЫЧИСЛИТЬ", command=self.solve).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        ttk.Button(row1, text="СОХРАНИТЬ ДАННЫЕ", command=self.save_current_plot_data).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        row2 = ttk.Frame(buttons_frame)
        row2.pack(fill=tk.X, pady=2)
        ttk.Button(row2, text="3D ПОВЕРХНОСТЬ", command=self.show_3d).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        ttk.Button(row2, text="2D СРЕЗ", command=self.show_2d).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        row3 = ttk.Frame(buttons_frame)
        row3.pack(fill=tk.X, pady=2)
        ttk.Button(row3, text="ТЕПЛОВАЯ КАРТА", command=self.show_heatmap).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        ttk.Button(row3, text="ПРОВЕРКА СХОДИМОСТИ", command=self.show_convergence_dialog).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        # УПРАВЛЕНИЕ СЛОЯМИ
        layers_frame = ttk.LabelFrame(parent, text="УПРАВЛЕНИЕ СЛОЯМИ", padding="8")
        layers_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        
        layers_control = ttk.Frame(layers_frame)
        layers_control.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Button(layers_control, text="Показать всё", command=self.select_all_layers).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        ttk.Button(layers_control, text="Скрыть всё", command=self.deselect_all_layers).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        self.setup_layers_scroll(layers_frame)

    def setup_layers_scroll(self, parent):
        scroll_container = ttk.Frame(parent)
        scroll_container.pack(fill=tk.BOTH, expand=True)
        
        self.layers_canvas = tk.Canvas(scroll_container, height=150, bg='#f0f0f0')
        scrollbar = ttk.Scrollbar(scroll_container, orient="vertical", command=self.layers_canvas.yview)
        
        self.layers_frame = ttk.Frame(self.layers_canvas)
        
        self.layers_canvas.create_window((0, 0), window=self.layers_frame, anchor="nw")
        self.layers_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.layers_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.layers_frame.bind("<Configure>", self.on_frame_configure)
        self.layers_canvas.bind("<MouseWheel>", self.on_mousewheel)
        
    def on_frame_configure(self, event):
        self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))
        
    def on_mousewheel(self, event):
        self.layers_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
    def setup_plot_panel(self, parent):
        self.plot_frame = parent
        self.fig = Figure(figsize=(10, 6.5), dpi=100, facecolor='white')
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def validate_input(self):
        try:
            Lx = float(self.Lx_var.get())
            Ly = float(self.Ly_var.get())
            nx = int(self.nx_var.get())
            ny = int(self.ny_var.get())
            ax = float(self.ax_var.get())
            ay = float(self.ay_var.get())
            gamma = float(self.gamma_var.get())
            sigma = float(self.sigma_var.get())
            T = float(self.T_var.get())
            dt = float(self.dt_var.get())

            k = float(self.k_var.get())
            if k <= 0:
                raise ValueError("Волновое число k должно быть положительным")
            if Lx <= 0 or Ly <= 0:
                raise ValueError("Размеры области должны быть положительными")
            if nx < 2 or ny < 2:
                raise ValueError("Число точек должно быть не менее 2")
            if gamma <= 0:
                raise ValueError("Коэффициент диффузии γ² должен быть положительным")
            if sigma < 0 or sigma > 0.5:
                raise ValueError("Параметр σ должен быть в диапазоне [0, 0.5]")
            if T <= 0:
                raise ValueError("Время моделирования должно быть положительным")
            if dt <= 0:
                raise ValueError("Шаг по времени должен быть положительным")
                
            layers_str = self.layers_var.get()
            layers = [int(x.strip()) for x in layers_str.split(',')]
            
            if not layers:
                raise ValueError("Не указаны слои для отображения")
                
            return Lx, Ly, nx, ny, ax, ay, gamma, sigma, T, dt, layers, k
            
        except ValueError as e:
            if "could not convert" in str(e):
                raise ValueError("Неверный формат числовых данных")
            else:
                raise e

    def build_matrix_A(self, nx, ny, hx, hy, gamma):
        """Построение матрицы диффузионного оператора D"""
        N = nx * ny
        rx = gamma / hx**2
        ry = gamma / hy**2
        
        center_coeff = 2*(rx + ry)      # коэффициенты для D u^n
        x_coeff = -rx
        y_coeff = -ry
        
        main_diag = np.ones(N) * center_coeff
        diag_x = np.ones(N-1) * x_coeff
        diag_y = np.ones(N-nx) * y_coeff
        
        # Корректировка для границ по x
        for j in range(ny):
            idx = (j+1)*nx - 1
            if idx < N-1:
                diag_x[idx] = 0
        
        diagonals = [main_diag, diag_x, diag_x, diag_y, diag_y]
        offsets = [0, -1, 1, -nx, nx]
        
        return diags(diagonals, offsets, format='csr')

    def modify_matrix_for_bc(self, A, F, nx, ny):
        """Модификация матрицы с учётом граничных условий (ТОЛЬКО ДИРИХЛЕ)"""
        N = nx * ny
        A = A.tolil()
        
        # Получаем значения из интерфейса
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())
        bottom_val = float(self.bottom_bc.get())
        top_val = float(self.top_bc.get())
        
        # Левая граница (i=0)
        for j in range(ny):
            idx = 0 + j * nx
            A[idx, :] = 0
            A[idx, idx] = 1.0
            F[idx] = left_val
        
        # Правая граница (i=nx-1)
        for j in range(ny):
            idx = (nx - 1) + j * nx
            A[idx, :] = 0
            A[idx, idx] = 1.0
            F[idx] = right_val
        
        # Нижняя граница (j=0)
        for i in range(nx):
            idx = i + 0 * nx
            A[idx, :] = 0
            A[idx, idx] = 1.0
            F[idx] = bottom_val
        
        # Верхняя граница (j=ny-1)
        for i in range(nx):
            idx = i + (ny - 1) * nx
            A[idx, :] = 0
            A[idx, idx] = 1.0
            F[idx] = top_val
        
        return A.tocsr(), F

    def compute_convection(self, u_flat, nx, ny, ax, ay, hx, hy):
        """Векторизованное вычисление конвективного члена (БЫСТРО)"""
        u_2d = u_flat.reshape(ny, nx)  # [ny, nx]
        Cu = np.zeros_like(u_2d)
        
        # Производная по x (центральные разности)
        du_dx = np.zeros_like(u_2d)
        du_dx[:, 1:-1] = (u_2d[:, 2:] - u_2d[:, :-2]) / (2 * hx)
        du_dx[:, 0] = (-3*u_2d[:, 0] + 4*u_2d[:, 1] - u_2d[:, 2]) / (2*hx)  # O(h²)
        du_dx[:, -1] = (3*u_2d[:, -1] - 4*u_2d[:, -2] + u_2d[:, -3]) / (2*hx)  # O(h²)
        
        # Производная по y (центральные разности)
        du_dy = np.zeros_like(u_2d)
        du_dy[1:-1, :] = (u_2d[2:, :] - u_2d[:-2, :]) / (2 * hy)
        du_dy[0, :] = (u_2d[1, :] - u_2d[0, :]) / hy
        du_dy[-1, :] = (u_2d[-1, :] - u_2d[-2, :]) / hy
        
        Cu = ax * du_dx + ay * du_dy
        return Cu.ravel()

    def solve_system(self, A, F):
        """
        Решение СЛАУ A·u = F прямым разреженным методом SuperLU.
        Быстрее и надёжнее итерационных методов для сеток до 300×300.
        При нехватке памяти переключается на GMRES.
        """
        try:
            return spsolve(A, F)
        except MemoryError:
            from scipy.sparse.linalg import gmres
            u_new, info = gmres(A, F, tol=1e-8, maxiter=500)
            if info > 0:
                print(f"Предупреждение: GMRES сошёлся за {info} итераций")
            return u_new

    def solve_cg_three_layer(self, A, F, u0, tol, maxiter=None):
        """
        Решение СЛАУ A·u = F трёхслойным итерационным методом CG
        """
        N = len(F)
        diag_A = A.diagonal()
        diag_A[diag_A == 0] = 1.0
        
        # Автоматическое определение максимального числа итераций
        if maxiter is None:
            maxiter = min(N, 5000)  # не больше размера системы
        
        y = u0.copy()
        
        # Итерация k=0
        r = F - A @ y
        w = r / diag_A
        rr = np.dot(w, r)
        
        r0_norm = np.sqrt(abs(rr))
        if r0_norm < tol * np.linalg.norm(F):
            return y, 0
        
        Aw = A @ w
        wAw = np.dot(Aw, w)
        if abs(wAw) < 1e-15:
            return y, 0
        tau = rr / wAw
        
        y_new = y + tau * w
        y_prev = y.copy()
        
        tau_prev = tau
        r_prev_norm = rr
        
        # Защита от бесконечного цикла: счётчик стагнации
        stagnation_counter = 0
        best_rr = rr
        
        for k in range(1, maxiter):
            y = y_new.copy()
            
            r = F - A @ y
            w = r / diag_A
            
            rr = np.dot(w, r)
            
            # Проверка сходимости
            if np.sqrt(abs(rr)) < tol * np.linalg.norm(F):
                return y, k
            
            # Проверка стагнации (защита от бесконечного цикла)
            if abs(rr) < best_rr * 0.999:
                best_rr = abs(rr)
                stagnation_counter = 0
            else:
                stagnation_counter += 1
            
            # Если невязка не уменьшается 50 итераций подряд — выход
            if stagnation_counter > 50:
                return y, k  # возвращаем лучшее, что есть
            
            # Если невязка растёт (расходимость)
            if abs(rr) > 1e10 * r0_norm:
                return y, k  # аварийный выход
            
            Aw = A @ w
            wAw = np.dot(Aw, w)
            if abs(wAw) < 1e-15:
                return y, k
            tau = rr / wAw
            
            if k == 1:
                alpha = 1.0
            else:
                ratio = (tau / tau_prev) * (rr / r_prev_norm) / alpha_prev
                denom = 1.0 - ratio
                if abs(denom) < 1e-15:
                    return y, k
                alpha = 1.0 / denom
            
            y_new = alpha * y + (1 - alpha) * y_prev + alpha * tau * w
            
            y_prev = y
            tau_prev = tau
            r_prev_norm = rr
            alpha_prev = alpha
        
        return y_new, maxiter


    def solve(self):
        """Решение двумерного уравнения конвекции-диффузии"""
        try:
            Lx, Ly, nx, ny, ax, ay, gamma, sigma, T, dt, layers_to_show, k = self.validate_input()
            tol = self.cg_tol
            
            
            hx = Lx / (nx - 1)
            hy = Ly / (ny - 1)
            nt = int(T / dt) + 1
            N = nx * ny
            
            # Создание сеток
            self.x = np.linspace(0, Lx, nx)
            self.y = np.linspace(0, Ly, ny)
            self.X, self.Y = np.meshgrid(self.x, self.y)
            self.t = np.linspace(0, T, nt)
            
            # Инициализация поля температуры
            self.u = np.zeros((nx, ny, nt))
            self.cg_iterations = []
            
            # Начальное условие: синус с волновым числом k
            k = float(self.k_var.get())
            for i in range(nx):
                for j in range(ny):
                    self.u[i, j, 0] = np.sin(k * np.pi * self.x[i] / Lx) * np.sin(k * np.pi * self.y[j] / Ly)

            # Проверка устойчивости и осцилляций
            CFL_x = abs(ax) * dt / hx
            CFL_y = abs(ay) * dt / hy
            Peclet_x = abs(ax) * hx / (2 * gamma) if gamma > 0 else float('inf')
            Peclet_y = abs(ay) * hy / (2 * gamma) if gamma > 0 else float('inf')

            warnings_list = []
            # Устойчивость (Курант)
            if sigma < 0.25 and CFL_x > 1:
                warnings_list.append(f"⚠ CFL_x = {CFL_x:.3f} > 1 (нарушена устойчивость)")
            if sigma < 0.25 and CFL_y > 1:
                warnings_list.append(f"⚠ CFL_y = {CFL_y:.3f} > 1 (нарушена устойчивость)")

            # Осцилляции (Пекле)
            if Peclet_x > 1:
                warnings_list.append(f"⚠ Pe_x = {Peclet_x:.1f} > 1 (возможны осцилляции по x)")
            if Peclet_y > 1:
                warnings_list.append(f"⚠ Pe_y = {Peclet_y:.1f} > 1 (возможны осцилляции по y)")

            # Грубая сетка при большом k
            k = float(self.k_var.get())
            points_per_wave_x = nx / k
            points_per_wave_y = ny / k
            if points_per_wave_x < 10:
                warnings_list.append(f"⚠ Всего {points_per_wave_x:.1f} точек на полуволну по x (рекомендуется ≥ 10)")
            if points_per_wave_y < 10:
                warnings_list.append(f"⚠ Всего {points_per_wave_y:.1f} точек на полуволну по y (рекомендуется ≥ 10)")
            
            if warnings_list:
                response = messagebox.askyesno(
                    "Проверка устойчивости",
                    "ПРЕДУПРЕЖДЕНИЯ:\n\n" + "\n".join(warnings_list) + 
                    f"\n\nσ = {sigma}" + 
                    ("\nСхема безусловно устойчива" if sigma >= 0.25 else "") +
                    "\n\nПродолжить?"
                )
                if not response:
                    return
            
            # Построение базовой матрицы A (без модификации для ГУ)
            A_base = self.build_matrix_A(nx, ny, hx, hy, gamma)
            
            # Прогресс-бар
            progress_window = tk.Toplevel(self.root)
            progress_window.title("Вычисление...")
            progress_window.geometry("450x180")
            progress_window.transient(self.root)
            
            x_pos = self.root.winfo_x() + (self.root.winfo_width() - 450) // 2
            y_pos = self.root.winfo_y() + (self.root.winfo_height() - 180) // 2
            progress_window.geometry(f"450x180+{x_pos}+{y_pos}")
            
            main_frame = ttk.Frame(progress_window, padding="20")
            main_frame.pack(fill=tk.BOTH, expand=True)
            
            ttk.Label(main_frame, text="Выполняется расчёт...", 
                     font=('Arial', 11, 'bold')).pack(pady=(0, 10))
            
            progress = ttk.Progressbar(main_frame, length=400, mode='determinate')
            progress.pack(pady=5)
            progress['maximum'] = nt - 1
            
            info_label = ttk.Label(main_frame, text="Шаг 0", font=('Arial', 9))
            info_label.pack()
            
            cg_label = ttk.Label(main_frame, text="CG: ожидание...", font=('Arial', 8))
            cg_label.pack()
            
            for n in range(1, nt):
                if n % max(1, nt//50) == 0:
                    progress['value'] = n
                    info_label.config(text=f"Шаг {n}/{nt-1}")
                    progress_window.update()
                
                u_curr_flat = self.u[:, :, n-1].flatten()
                
                if n == 1:
                    Cu = self.compute_convection(u_curr_flat, nx, ny, ax, ay, hx, hy)
                    
                    # Правая часть: u^0 - (1-σ)τ D u^0 - τ C u^0 + τ φ^0
                    rhs = (u_curr_flat 
                           - (1-sigma)*dt * (A_base @ u_curr_flat)
                           - dt * Cu)
                    
                    # Левая часть: (E + στ D) u^1
                    A_first = eye(N) + sigma*dt * A_base
                    
                    A_first, rhs = self.modify_matrix_for_bc(A_first, rhs, nx, ny)
                    u_new, iterations = self.solve_cg_three_layer(A_first, rhs, u_curr_flat, tol)
                    self.cg_iterations.append(iterations)
                    cg_label.config(text=f"CG шаг 1: {iterations} итераций")
                    
                else:
                    u_prev_flat = self.u[:, :, n-2].flatten()   # u^{n-1}
                    
                    # Вычисление операторов
                    Du_curr = A_base @ u_curr_flat   # D u^n
                    Du_prev = A_base @ u_prev_flat   # D u^{n-1}
                    Cu = self.compute_convection(u_curr_flat, nx, ny, ax, ay, hx, hy)  # C u^n
                    
                    # Правая часть (то, что справа от знака равенства)
                    # u^{n-1} - 2τ(1-2σ) D u^n - 2τσ D u^{n-1} - 2τ C u^n + 2τ φ^n
                    rhs = (u_prev_flat 
                           - 2*dt*(1-2*sigma) * Du_curr 
                           - 2*dt*sigma * Du_prev 
                           - 2*dt * Cu)
                    
                    # Левая часть: (E + 2τσ D) u^{n+1}
                    A_tri = eye(N) + 2*sigma*dt * A_base
                    
                    # Применяем граничные условия
                    A_tri, rhs = self.modify_matrix_for_bc(A_tri, rhs, nx, ny)
                    
                    # Решаем систему
                    u_new, iterations = self.solve_cg_three_layer(A_tri, rhs, u_curr_flat, tol)
                    self.cg_iterations.append(iterations)
                    cg_label.config(text=f"CG шаг {n}: {iterations} итераций")
                
                # Сохранение результата
                u_2d = u_new.reshape(nx, ny)
                self.u[:, :, n] = u_2d
                
                # Проверка на расходимость
                if np.any(np.isnan(self.u[:, :, n])) or np.any(np.isinf(self.u[:, :, n])):
                    progress_window.destroy()
                    messagebox.showerror("Ошибка", "Решение расходится!")
                    return
            
            progress_window.destroy()
            
            # Расчёт экстремумов
            self.calculate_extremes()
            
            # Создание кнопок слоев
            self.create_layer_buttons(layers_to_show)
            
            # Отображение 3D поверхности
            self.show_3d()
            
            # Статистика
            avg_cg = np.mean(self.cg_iterations) if self.cg_iterations else 0
            success_msg = (
                f"Расчет завершен!\n"
                f"Шагов по времени: {nt-1}\n"
                f"CFL_x: {CFL_x:.3f}, CFL_y: {CFL_y:.3f}\n"
                f"Pe_x: {Peclet_x:.1f}, Pe_y: {Peclet_y:.1f}\n"
                f"σ = {sigma}\n"
                f"Среднее число итераций CG: {avg_cg:.1f}"
            )
            messagebox.showinfo("Успешно", success_msg)
            
        except Exception as e:
            if 'progress_window' in locals():
                progress_window.destroy()
            messagebox.showerror("Ошибка", f"Ошибка при расчете:\n{str(e)}")
            import traceback
            traceback.print_exc()
        

    def check_stability_detailed(self):
        """Подробная проверка устойчивости и осцилляций"""
        try:
            Lx = float(self.Lx_var.get())
            Ly = float(self.Ly_var.get())
            nx = int(self.nx_var.get())
            ny = int(self.ny_var.get())
            ax = float(self.ax_var.get())
            ay = float(self.ay_var.get())
            gamma = float(self.gamma_var.get())
            sigma = float(self.sigma_var.get())
            dt = float(self.dt_var.get())
            
            hx = Lx / (nx - 1)
            hy = Ly / (ny - 1)
            
            CFL_x = abs(ax) * dt / hx
            CFL_y = abs(ay) * dt / hy
            Pe_x = abs(ax) * hx / (2 * gamma) if gamma > 0 else float('inf')
            Pe_y = abs(ay) * hy / (2 * gamma) if gamma > 0 else float('inf')
            M2 = (abs(ax)/hx + abs(ay)/hy)**2 * dt**2
            
            info = "АНАЛИЗ УСТОЙЧИВОСТИ\n" + "="*50 + "\n\n"
            info += f"Параметры сетки:\n  hx = {hx:.4f}, hy = {hy:.4f}\n  dt = {dt:.4f}\n\n"
            info += f"Числа Куранта:\n  CFL_x = {CFL_x:.3f}" + (" ✓\n" if CFL_x <= 1 else " ✗\n")
            info += f"  CFL_y = {CFL_y:.3f}" + (" ✓\n\n" if CFL_y <= 1 else " ✗\n\n")
            info += f"Числа Пекле:\n  Pe_x = {Pe_x:.1f}" + (" ✓\n" if Pe_x <= 2 else " ✗\n")
            info += f"  Pe_y = {Pe_y:.1f}" + (" ✓\n\n" if Pe_y <= 2 else " ✗\n\n")
            info += f"σ = {sigma}\n"
            
            if sigma >= 0.25:
                info += "Схема безусловно устойчива\n"
                info += f"M² = {M2:.4f}\n"
                condition = 1 + M2 * (4*sigma) / (4*sigma - 1)
                info += f"Константа устойчивости: {condition:.4f}\n"
            else:
                info += "Условная устойчивость\n"
            
            bc_type_name = "Дирихле" if self.bc_type.get() == "dirichlet" else "Нейман"
            info += f"  Тип условий на всех границах: {bc_type_name}\n"
            info += f"  Левая (x=0): значение = {self.left_bc.get()}\n"
            info += f"  Правая (x=Lx): значение = {self.right_bc.get()}\n"
            info += f"  Нижняя (y=0): значение = {self.bottom_bc.get()}\n"
            info += f"  Верхняя (y=Ly): значение = {self.top_bc.get()}\n"
            
            info += "\nРЕКОМЕНДАЦИИ:\n"
            if Pe_x > 2 or Pe_y > 2:
                info += "• Измельчить сетку (увеличить nx, ny)\n"
            if CFL_x > 1 or CFL_y > 1:
                info += "• Уменьшить dt\n"
            if sigma < 0.25:
                info += "• Увеличить σ до 0.25\n"
            
            messagebox.showinfo("Анализ устойчивости", info)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка анализа:\n{str(e)}")

    def show_cg_stats(self):
        """Показать статистику сходимости CG"""
        if not self.cg_iterations:
            messagebox.showwarning("Предупреждение", "Нет данных. Сначала выполните расчет!")
            return
        
        avg = np.mean(self.cg_iterations)
        max_iter = np.max(self.cg_iterations)
        min_iter = np.min(self.cg_iterations)
        std = np.std(self.cg_iterations)
        
        info = "СТАТИСТИКА CG\n" + "="*40 + "\n\n"
        info += f"Всего шагов: {len(self.cg_iterations)}\n"
        info += f"Среднее итераций: {avg:.1f}\n"
        info += f"Максимум итераций: {max_iter}\n"
        info += f"Минимум итераций: {min_iter}\n"
        info += f"СКО: {std:.1f}\n"
        
        messagebox.showinfo("Статистика CG", info)

    def calculate_extremes(self):
        nt = self.u.shape[2]
        self.u_min_per_time = np.zeros(nt)
        self.u_max_per_time = np.zeros(nt)
        for n in range(nt):
            self.u_min_per_time[n] = np.min(self.u[:, :, n])
            self.u_max_per_time[n] = np.max(self.u[:, :, n])
        
    def create_layer_buttons(self, layers):
        for widget in self.layers_frame.winfo_children():
            widget.destroy()
        self.layer_buttons = []
        self.selected_layers = set()
        
        # Создаём стили для кнопок
        style = ttk.Style()
        style.configure('Active.TButton', 
                       background='#4CAF50', 
                       foreground='black',
                       font=('Arial', 9, 'bold'),
                       borderwidth=2,
                       relief='solid')
        style.configure('Inactive.TButton', 
                       background='#f0f0f0', 
                       foreground='black',
                       font=('Arial', 9),
                       borderwidth=1,
                       relief='solid')
        style.map('Active.TButton',
                 background=[('active', '#45a049')])
        style.map('Inactive.TButton',
                 background=[('active', '#e0e0e0')])
        
        for i, layer in enumerate(layers):
            if 0 <= layer < len(self.t):
                if i == 0:
                    self.selected_layers.add(layer)
                    style_name = 'Active.TButton'
                    prefix = "●"
                else:
                    style_name = 'Inactive.TButton'
                    prefix = "○"
                
                btn = ttk.Button(
                    self.layers_frame,
                    text=f"{prefix} Слой {layer} (t={self.t[layer]:.2f})",
                    command=lambda l=layer: self.toggle_layer(l),
                    style=style_name
                )
                btn.pack(fill=tk.X, pady=1, padx=2)
                self.layer_buttons.append({
                    'button': btn,
                    'layer': layer,
                    'active': (i < 10)
                })
        
        self.layers_frame.update_idletasks()
        self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))


    def toggle_layer(self, layer):
        """Переключение видимости слоя — в 3D режиме только один слой активен"""
        if self.current_view == "3D" or self.current_view == "HEATMAP":
            # В 3D и Heatmap — только один слой
            self.selected_layers.clear()
            self.selected_layers.add(layer)
            
            # Обновляем все кнопки
            for btn_info in self.layer_buttons:
                if btn_info['layer'] == layer:
                    btn_info['active'] = True
                    btn_info['button'].config(style='Active.TButton', text=f"● Слой {btn_info['layer']} (t={self.t[btn_info['layer']]:.2f})")
                else:
                    btn_info['active'] = False
                    btn_info['button'].config(style='Inactive.TButton', text=f"○ Слой {btn_info['layer']} (t={self.t[btn_info['layer']]:.2f})")
        else:
            # В 2D режиме — можно выбирать несколько слоёв
            if layer in self.selected_layers:
                self.selected_layers.remove(layer)
                new_active = False
            else:
                self.selected_layers.add(layer)
                new_active = True
            
            for btn_info in self.layer_buttons:
                if btn_info['layer'] == layer:
                    btn_info['active'] = new_active
                    if new_active:
                        btn_info['button'].config(style='Active.TButton', text=f"● Слой {layer} (t={self.t[layer]:.2f})")
                    else:
                        btn_info['button'].config(style='Inactive.TButton', text=f"○ Слой {layer} (t={self.t[layer]:.2f})")
                    break
        
        # Обновить текущий вид
        self.refresh_current_view()


    def select_all_layers(self):
        """Выбор всех слоев с обновлением стилей"""
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        self.selected_layers = set(l for l in layers if 0 <= l < len(self.t))
        
        for btn_info in self.layer_buttons:
            if btn_info['layer'] in self.selected_layers:
                btn_info['active'] = True
                btn_info['button'].config(style='Active.TButton', 
                                         text=f"● Слой {btn_info['layer']} (t={self.t[btn_info['layer']]:.2f})")
        
        self.refresh_current_view()


    def deselect_all_layers(self):
        """Снятие выбора со всех слоев с обновлением стилей"""
        self.selected_layers.clear()
        
        for btn_info in self.layer_buttons:
            btn_info['active'] = False
            btn_info['button'].config(style='Inactive.TButton', 
                                     text=f"○ Слой {btn_info['layer']} (t={self.t[btn_info['layer']]:.2f})")
        
        self.refresh_current_view()


    def refresh_current_view(self):
        """Обновляет текущий вид графика"""
        if self.current_view == "2D":
            self.show_2d()
        elif self.current_view == "3D":
            self.show_3d()
        elif self.current_view == "HEATMAP":
            self.show_heatmap()

    def show_2d(self):
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
        self.current_view = "2D"
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ny_center = self.u.shape[1] // 2
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        colors = plt.cm.tab10(np.linspace(0, 1, len(layers)))
        for idx, layer in enumerate(layers):
            if 0 <= layer < len(self.t) and layer in self.selected_layers:
                ax.plot(self.x, self.u[:, ny_center, layer], color=colors[idx], 
                       linewidth=2, label=f't = {self.t[layer]:.2f}')
        ax.plot(self.x, self.u[:, ny_center, 0], 'r--', linewidth=1.5, label='t=0')
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('Температура', fontsize=12)
        ax.set_title(f'2D срез при y = {self.y[ny_center]:.2f}', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw()
        
    def show_3d(self, layer=None):
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
        self.current_view = "3D"
        self.fig.clear()
        
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        selected = [l for l in layers if l in self.selected_layers]
        
        if not selected:
            layer = 0
            self.selected_layers.add(0)
            for btn_info in self.layer_buttons:
                if btn_info['layer'] == 0:
                    btn_info['active'] = True
                    btn_info['button'].config(
                        style='Active.TButton', 
                        text=f"● Слой 0 (t={self.t[0]:.2f})"
                    )
                else:
                    btn_info['active'] = False
                    btn_info['button'].config(
                        style='Inactive.TButton', 
                        text=f"○ Слой {btn_info['layer']} (t={self.t[btn_info['layer']]:.2f})"
                    )
        else:
            if layer is None:
                layer = selected[0]
        
        ax = self.fig.add_subplot(111, projection='3d')
        
        u_slice = self.u[:, :, layer]
        
        surf = ax.plot_surface(
            self.X, self.Y, u_slice.T,
            cmap='plasma', alpha=0.8, 
            linewidth=0, antialiased=True
        )
        
        self.fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Температура')
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('y', fontsize=10)
        ax.set_zlabel('u(x,y,t)', fontsize=10)
        ax.set_title(f'3D поверхность, t = {self.t[layer]:.2f}', 
                    fontsize=12, fontweight='bold')
        ax.view_init(elev=30, azim=-60)
        
        # ============================================================
        # ФИКСИРОВАННЫЙ масштаб по ВСЕМ слоям — максимум t=0
        # ============================================================
        z_max_global = np.max(self.u[:, :, 0])  # максимум начального слоя
        z_min_global = np.min(self.u[:, :, :])  # минимум по всем слоям
        
        # Небольшой запас сверху (10%)
        margin = 0.1 * (z_max_global - z_min_global)
        ax.set_zlim(z_min_global - margin, z_max_global + margin)
        
        # Диагностика (можно убрать позже)
        z_curr_max = np.max(u_slice)
        z_curr_min = np.min(u_slice)
        print(f"Слой {layer}, t={self.t[layer]:.4f}, "
              f"текущий min={z_curr_min:.6f}, max={z_curr_max:.6f}, "
              f"ось Z: [{z_min_global - margin:.4f}, {z_max_global + margin:.4f}]")
        
        self.fig.tight_layout()
        self.canvas.draw()
        

    def show_heatmap(self):
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
        self.current_view = "HEATMAP"
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        selected = [l for l in layers if l in self.selected_layers]
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите хотя бы один слой!")
            return
        
        # Показываем только последний выбранный слой
        layer = max(selected)
        
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        im = ax.imshow(self.u[:, :, layer].T, 
                       extent=[self.x[0], self.x[-1], self.y[0], self.y[-1]],
                       origin='lower', cmap='hot', aspect='auto', interpolation='bilinear')
        self.fig.colorbar(im, ax=ax, label='Температура')
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        ax.set_title(f'Тепловая карта, t = {self.t[layer]:.2f}', fontsize=14, fontweight='bold')
        self.fig.tight_layout()
        self.canvas.draw()
        

        
    def save_current_plot_data(self):
        """Сохранение данных с выбором: все слои или только выбранные"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения!")
            return
        
        # Диалог выбора режима сохранения
        choice_window = tk.Toplevel(self.root)
        choice_window.title("Выбор режима сохранения")
        choice_window.geometry("400x200")
        choice_window.transient(self.root)
        choice_window.grab_set()
        
        # Центрируем окно
        x = self.root.winfo_x() + (self.root.winfo_width() - 400) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - 200) // 2
        choice_window.geometry(f"400x200+{x}+{y}")
        
        main_frame = ttk.Frame(choice_window, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="Выберите режим сохранения:", 
                 font=('Arial', 11, 'bold')).pack(pady=(0, 15))
        
        choice_var = tk.StringVar(value="all")
        
        ttk.Radiobutton(main_frame, text="Все доступные слои", 
                       variable=choice_var, value="all").pack(anchor=tk.W, pady=5)
        
        ttk.Radiobutton(main_frame, text="Только выбранные слои", 
                       variable=choice_var, value="selected").pack(anchor=tk.W, pady=5)
        
        if self.selected_layers:
            layers_list = sorted(list(self.selected_layers))[:5]
            layers_str = ', '.join([str(l) for l in layers_list])
            info_text = f"Выбрано слоёв: {len(self.selected_layers)} ({layers_str}...)"
        else:
            info_text = "Нет выбранных слоёв"
        
        ttk.Label(main_frame, text=info_text, font=('Arial', 9), 
                 foreground='blue' if self.selected_layers else 'gray').pack(pady=10)
        
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        def on_ok():
            choice_window.destroy()
            self._save_data_with_choice(choice_var.get())
        
        ttk.Button(button_frame, text="OK", command=on_ok, width=10).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="Отмена", command=choice_window.destroy, width=10).pack(side=tk.RIGHT, padx=5)


    def _save_data_with_choice(self, choice):
        """Сохранение данных с выбранным режимом"""
        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[
                    ("Текстовые файлы", "*.txt"),
                    ("CSV файлы", "*.csv"),
                    ("Все файлы", "*.*")
                ],
                initialfile=f"data_2d_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            )
            
            if not filename:
                return
            
            # Определяем слои для сохранения
            if choice == "all":
                layers_to_save = range(len(self.t))
                mode_text = "ВСЕ СЛОИ"
            else:
                layers_to_save = sorted(list(self.selected_layers)) if self.selected_layers else []
                mode_text = "ТОЛЬКО ВЫБРАННЫЕ СЛОИ"
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("РЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ 2D КОНВЕКЦИИ-ДИФФУЗИИ\n")
                f.write("=" * 80 + "\n\n")
                
                f.write("ПАРАМЕТРЫ РАСЧЕТА:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Дата и время: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Длина области Lx: {self.Lx_var.get()}\n")
                f.write(f"Длина области Ly: {self.Ly_var.get()}\n")
                f.write(f"Число точек по x (nx): {self.nx_var.get()}\n")
                f.write(f"Число точек по y (ny): {self.ny_var.get()}\n")
                f.write(f"Скорость конвекции a_x: {self.ax_var.get()}\n")
                f.write(f"Скорость конвекции a_y: {self.ay_var.get()}\n")
                f.write(f"Коэффициент диффузии γ²: {self.gamma_var.get()}\n")
                f.write(f"Параметр схемы σ: {self.sigma_var.get()}\n")
                f.write(f"Общее время T: {self.T_var.get()}\n")
                f.write(f"Шаг по времени dt: {self.dt_var.get()}\n")
                f.write(f"Количество шагов по времени: {len(self.t)}\n")
                f.write(f"Режим сохранения: {mode_text}\n\n")
                f.write("НАЧАЛЬНОЕ УСЛОВИЕ:\n")
                f.write("-" * 40 + "\n")
                f.write("Гауссово пятно в центре области\n\n")
                
                if self.cg_iterations:
                    f.write("СТАТИСТИКА CG:\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Среднее число итераций: {np.mean(self.cg_iterations):.1f}\n\n")
                
                f.write("=" * 80 + "\n")
                f.write("ДАННЫЕ ПО ВРЕМЕННЫМ СЛОЯМ\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"Количество сохраняемых слоёв: {len(layers_to_save)}\n\n")
                
                for layer in layers_to_save:
                    if 0 <= layer < len(self.t):
                        f.write("-" * 80 + "\n")
                        f.write(f"СЛОЙ {layer}: t = {self.t[layer]:.8f}\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"        x        \t        y        \t     u(x,y,t)      \n")
                        f.write("-" * 80 + "\n")
                        
                        for i in range(len(self.x)):
                            for j in range(len(self.y)):
                                f.write(f"{self.x[i]:12.6f}\t{self.y[j]:12.6f}\t{self.u[i, j, layer]:18.12f}\n")
                        
                        u_min = np.min(self.u[:, :, layer])
                        u_max = np.max(self.u[:, :, layer])
                        f.write(f"\nСтатистика: мин={u_min:.8f}, макс={u_max:.8f}\n\n")
                
                f.write("=" * 80 + "\n")
                f.write(f"КОНЕЦ ФАЙЛА\n")
                f.write(f"Сохранено слоёв: {len(layers_to_save)}\n")
                f.write("=" * 80 + "\n")
            
            messagebox.showinfo("Успех", f"Данные сохранены в файл:\n{filename}\n\nСохранено слоёв: {len(layers_to_save)}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")

    def show_convergence_dialog(self):
        """Показывает диалог для ввода параметров проверки сходимости"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Параметры проверки сеточной сходимости")
        dialog.geometry("450x350")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()
        
        main_frame = ttk.Frame(dialog, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Заголовок
        ttk.Label(main_frame, text="ПАРАМЕТРЫ БАЗОВОЙ СЕТКИ", 
                  font=('Arial', 12, 'bold')).pack(anchor=tk.W, pady=(0, 15))
        
        # Рамка для базовой сетки
        base_frame = ttk.LabelFrame(main_frame, text="Базовая сетка", padding="10")
        base_frame.pack(fill=tk.X, pady=(0, 15))
        
        # nx (разбиений по x)
        ttk.Label(base_frame, text="nx (точек по x):", font=('Arial', 10)).grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        nx_var = tk.StringVar(value="10")
        ttk.Entry(base_frame, textvariable=nx_var, width=10, font=('Arial', 10)).grid(row=0, column=1, padx=5, pady=5)
        
        # ny (разбиений по y)
        ttk.Label(base_frame, text="ny (точек по y):", font=('Arial', 10)).grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        ny_var = tk.StringVar(value="10")
        ttk.Entry(base_frame, textvariable=ny_var, width=10, font=('Arial', 10)).grid(row=1, column=1, padx=5, pady=5)
        
        # T (время)
        ttk.Label(base_frame, text="T (время):", font=('Arial', 10)).grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        T_var = tk.StringVar(value="0.5")
        ttk.Entry(base_frame, textvariable=T_var, width=10, font=('Arial', 10)).grid(row=2, column=1, padx=5, pady=5)
        
        # Слои (через запятую)
        ttk.Label(base_frame, text="Слои (через запятую):", font=('Arial', 10)).grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
        layers_var = tk.StringVar(value="0,10,20")
        ttk.Entry(base_frame, textvariable=layers_var, width=20, font=('Arial', 10)).grid(row=3, column=1, padx=5, pady=5)
        
        # Кнопки
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        def on_start():
            try:
                nx = int(nx_var.get())
                ny = int(ny_var.get())
                T = float(T_var.get())
                layers = [int(x.strip()) for x in layers_var.get().split(',')]
                
                if nx < 2 or ny < 2:
                    raise ValueError("nx и ny должны быть не менее 2")
                if T <= 0:
                    raise ValueError("T должно быть положительным")
                
                # Формируем параметры
                params = {
                    'base_nx': nx,
                    'base_ny': ny,
                    'base_T': T,
                    'base_layers': layers,
                    'Lx': float(self.Lx_var.get()),
                    'Ly': float(self.Ly_var.get()),
                    'ax': float(self.ax_var.get()),
                    'ay': float(self.ay_var.get()),
                    'gamma': float(self.gamma_var.get()),
                    'sigma': float(self.sigma_var.get()),
                    'left_bc': float(self.left_bc.get()),
                    'right_bc': float(self.right_bc.get()),
                    'bottom_bc': float(self.bottom_bc.get()),
                    'top_bc': float(self.top_bc.get())
                }
                
                dialog.destroy()
                self.run_convergence_test(params)
                
            except ValueError as e:
                messagebox.showerror("Ошибка ввода", f"Некорректные параметры:\n{str(e)}")
        
        def on_cancel():
            dialog.destroy()
        
        ttk.Button(button_frame, text="OK", command=on_start, width=10).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="Отмена", command=on_cancel, width=10).pack(side=tk.RIGHT, padx=5)
        
        dialog.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - dialog.winfo_width()) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{x}+{y}")

    def run_convergence_test(self, params):
        """Запускает проверку сходимости с фиксацией ФИЗИЧЕСКИХ времён"""
        try:
            space_refine = 2
            time_refine = 2
            max_iter = 4
            
            base_nx = params['base_nx']
            base_ny = params['base_ny']
            base_T = params['base_T']
            base_dt = float(self.dt_var.get())
            
            # ============================================================
            # ВАЖНО: фиксируем ФИЗИЧЕСКИЕ ВРЕМЕНА, а не индексы слоёв
            # ============================================================
            # Берём 5 равномерно распределённых моментов времени
            fixed_times = np.array([0.1])
            print(f"Фиксированные времена для сравнения: {fixed_times}")
            
            # Сохраняем исходные параметры
            original_params = {
                'Lx': float(self.Lx_var.get()),
                'Ly': float(self.Ly_var.get()),
                'nx': int(self.nx_var.get()),
                'ny': int(self.ny_var.get()),
                'ax': float(self.ax_var.get()),
                'ay': float(self.ay_var.get()),
                'gamma': float(self.gamma_var.get()),
                'sigma': float(self.sigma_var.get()),
                'T': float(self.T_var.get()),
                'dt': float(self.dt_var.get()),
                'left_bc': self.left_bc.get(),
                'right_bc': self.right_bc.get(),
                'bottom_bc': self.bottom_bc.get(),
                'top_bc': self.top_bc.get(),
                'layers': self.layers_var.get()
            }
            
            # Прогресс-бар
            progress_window = tk.Toplevel(self.root)
            progress_window.title("Проверка сходимости...")
            progress_window.geometry("450x200")
            progress_window.transient(self.root)
            
            x_pos = self.root.winfo_x() + (self.root.winfo_width() - 450) // 2
            y_pos = self.root.winfo_y() + (self.root.winfo_height() - 200) // 2
            progress_window.geometry(f"450x200+{x_pos}+{y_pos}")
            
            main_frame = ttk.Frame(progress_window, padding="20")
            main_frame.pack(fill=tk.BOTH, expand=True)
            
            ttk.Label(main_frame, text="Проверка сеточной сходимости...", 
                     font=('Arial', 11, 'bold')).pack(pady=(0, 10))
            
            progress = ttk.Progressbar(main_frame, length=400, mode='determinate')
            progress.pack(pady=5)
            progress['maximum'] = max_iter
            
            info_label = ttk.Label(main_frame, text="Подготовка...", font=('Arial', 9))
            info_label.pack()
            
            progress_window.update()
            
            # ============================================================
            # Расчёт всех сеток
            # ============================================================
            solutions = []
            
            for iteration in range(max_iter):
                space_factor = space_refine ** iteration
                time_factor = time_refine ** iteration
                
                current_nx = base_nx * space_factor
                current_ny = base_ny * space_factor
                current_dt = base_dt / time_factor
                
                info_label.config(
                    text=f"Расчёт сетки {iteration+1}: nx={current_nx}, ny={current_ny}, dt={current_dt:.6f}"
                )
                progress['value'] = iteration
                progress_window.update()
                
                # Запускаем расчёт — передаём None вместо fixed_layers
                # save_indices будут определены внутри solve_convergence
                result = self.solve_convergence(
                    nx=int(current_nx),
                    ny=int(current_ny),
                    T=base_T,
                    dt=current_dt,
                    fixed_layers=None  # ← будут использованы времена
                )
                
                if result is not None:
                    result['space_factor'] = space_factor
                    result['time_factor'] = time_factor
                    result['dt'] = current_dt
                    solutions.append(result)
            
            progress_window.destroy()
            
            if len(solutions) < 2:
                messagebox.showerror("Ошибка", "Недостаточно данных для анализа сходимости")
                return
            
            # ============================================================
            # Сравнение с эталоном по ФИЗИЧЕСКИМ ВРЕМЕНАМ
            # ============================================================
            self.show_convergence_results_fixed_times(solutions, params, fixed_times)
            
            # Восстанавливаем исходные параметры
            self.Lx_var.set(str(original_params['Lx']))
            self.Ly_var.set(str(original_params['Ly']))
            self.nx_var.set(str(original_params['nx']))
            self.ny_var.set(str(original_params['ny']))
            self.ax_var.set(str(original_params['ax']))
            self.ay_var.set(str(original_params['ay']))
            self.gamma_var.set(str(original_params['gamma']))
            self.sigma_var.set(str(original_params['sigma']))
            self.T_var.set(str(original_params['T']))
            self.dt_var.set(str(original_params['dt']))
            
            self.left_bc.set(original_params['left_bc'])
            self.right_bc.set(original_params['right_bc'])
            self.bottom_bc.set(original_params['bottom_bc'])
            self.top_bc.set(original_params['top_bc'])
            self.layers_var.set(original_params['layers'])
            
        except Exception as e:
            if 'progress_window' in locals():
                progress_window.destroy()
            messagebox.showerror("Ошибка", f"Ошибка при проверке сходимости:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def modify_rhs_for_bc(self, rhs, nx, ny):
        """Модификация ТОЛЬКО правой части для граничных условий (ТОЛЬКО ДИРИХЛЕ)"""
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())
        bottom_val = float(self.bottom_bc.get())
        top_val = float(self.top_bc.get())
        
        # Левая граница
        for j in range(ny):
            idx = 0 + j * nx
            rhs[idx] = left_val
        
        # Правая граница
        for j in range(ny):
            idx = (nx - 1) + j * nx
            rhs[idx] = right_val
        
        # Нижняя граница
        for i in range(nx):
            idx = i + 0 * nx
            rhs[idx] = bottom_val
        
        # Верхняя граница
        for i in range(nx):
            idx = i + (ny - 1) * nx
            rhs[idx] = top_val
        
        return rhs

    def solve_convergence(self, nx, ny, T, dt, fixed_layers=None):
        """Расчёт для проверки сходимости — правильные ГУ на каждом шаге"""
        try:
            Lx = float(self.Lx_var.get())
            Ly = float(self.Ly_var.get())
            ax = float(self.ax_var.get())
            ay = float(self.ay_var.get())
            gamma = float(self.gamma_var.get())
            sigma = float(self.sigma_var.get())
            
            hx = Lx / (nx - 1)
            hy = Ly / (ny - 1)
            nt = int(T / dt) + 1
            N = nx * ny
            
            # СОЗДАЁМ ЛОКАЛЬНЫЕ СЕТКИ — НЕ ИСПОЛЬЗУЕМ self.x, self.y
            x = np.linspace(0, Lx, nx)
            y = np.linspace(0, Ly, ny)
            t = np.linspace(0, T, nt)
            
            # ЛОКАЛЬНЫЙ МАССИВ РЕШЕНИЯ — НЕ self.u
            u = np.zeros((nx, ny, nt))
            
            # Начальное условие: синус с волновым числом k (из params)
            k = float(self.k_var.get())
            for i in range(nx):
                for j in range(ny):
                    u[i, j, 0] = np.sin(k * np.pi * x[i] / Lx) * np.sin(k * np.pi * y[j] / Ly)
            
            # Базовый оператор диффузии (БЕЗ dt и sigma)
            A_base = self.build_matrix_A(nx, ny, hx, hy, gamma)
            
            # Пошаговый расчет
            for n in range(1, nt):
                u_curr_flat = u[:, :, n-1].flatten()
                
                if n == 1:
                    # Первый шаг: двухслойная схема
                    Cu = self.compute_convection(u_curr_flat, nx, ny, ax, ay, hx, hy)
                    
                    # Правая часть: u^0 - (1-σ)τ D u^0 - τ C u^0
                    rhs = u_curr_flat - (1-sigma)*dt * (A_base @ u_curr_flat) - dt * Cu
                    
                    # Левая часть: 
                    A_first = eye(N) + sigma*dt * A_base
                    A_first, rhs = self.modify_matrix_for_bc(A_first, rhs, nx, ny)
                    
                    u_new, _ = self.solve_cg_three_layer(A_first, rhs, u_curr_flat, self.cg_tol)
                    
                else:
                    # Трёхслойная схема
                    u_prev_flat = u[:, :, n-2].flatten()   # u^{n-1}
                    
                    Du_curr = A_base @ u_curr_flat   # D u^n
                    Du_prev = A_base @ u_prev_flat   # D u^{n-1}
                    Cu = self.compute_convection(u_curr_flat, nx, ny, ax, ay, hx, hy)  # C u^n
                    
                    # Правая часть: u^{n-1} - 2τ(1-2σ) D u^n - 2τσ D u^{n-1} - 2τ C u^n
                    rhs = u_prev_flat - 2*dt*(1-2*sigma) * Du_curr - 2*dt*sigma * Du_prev - 2*dt * Cu
                    
                    # Левая часть: (E + 2τσ D)
                    A_tri = eye(N) + 2*sigma*dt * A_base
                    A_tri, rhs = self.modify_matrix_for_bc(A_tri, rhs, nx, ny)
                    
                    u_new, _ = self.solve_cg_three_layer(A_tri, rhs, u_curr_flat, self.cg_tol)
                
                u[:, :, n] = u_new.reshape(nx, ny)
            
            return {
                'nx': nx, 'ny': ny,
                'x': x, 'y': y, 't': t, 'u': u,
                'dt': dt,
                'CFL_x': abs(ax) * dt / hx,
                'CFL_y': abs(ay) * dt / hy
            }
            
        except Exception as e:
            print(f"Ошибка в solve_convergence: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def diagnostic_test(self):
        """Минимальный тест с СИНУСОМ в качестве начального условия"""
        try:
            Lx = float(self.Lx_var.get())
            Ly = float(self.Ly_var.get())
            ax = float(self.ax_var.get())
            ay = float(self.ay_var.get())
            gamma = float(self.gamma_var.get())
            sigma = float(self.sigma_var.get())
            dt = float(self.dt_var.get())
            T = 0.1
            
            print("\n" + "="*70)
            print("ДИАГНОСТИЧЕСКИЙ ТЕСТ (начальное условие: sin)")
            print("="*70)
            
            for nx, ny in [(10, 10), (20, 20)]:
                hx = Lx / (nx - 1)
                hy = Ly / (ny - 1)
                nt = int(T / dt) + 1
                N = nx * ny
                
                print(f"\nСетка {nx}×{ny}: hx={hx:.4f}, hy={hy:.4f}, nt={nt}")
                
                x = np.linspace(0, Lx, nx)
                y = np.linspace(0, Ly, ny)
                t = np.linspace(0, T, nt)
                
                u = np.zeros((nx, ny, nt))
                
                # ============================================================
                # СИНУС — гладкое начальное условие
                # ============================================================
                for i in range(nx):
                    for j in range(ny):
                        u[i, j, 0] = np.sin(np.pi * x[i] / Lx) * np.sin(np.pi * y[j] / Ly)
                
                print(f"  t=0: min={np.min(u[:,:,0]):.6f}, max={np.max(u[:,:,0]):.6f}")
                print(f"    Центр (x={x[nx//2]:.2f}, y={y[ny//2]:.2f}): {u[nx//2, ny//2, 0]:.6f}")
                
                # ОДИН шаг
                A_base = self.build_matrix_A(nx, ny, hx, hy, gamma)
                
                u_flat = u[:, :, 0].flatten()
                Cu = self.compute_convection(u_flat, nx, ny, ax, ay, hx, hy)
                
                rhs_before = u_flat - 2*(1-sigma)*dt*(A_base @ u_flat) - 2*dt*Cu
                
                A_first = eye(N) + 2*sigma*dt*A_base
                A_first, rhs_after = self.modify_matrix_for_bc(A_first.copy(), rhs_before.copy(), nx, ny)
                
                u_new, iters = self.solve_cg_three_layer(A_first, rhs_after, u_flat, self.cg_tol)
                u[:, :, 1] = u_new.reshape(nx, ny)
                
                print(f"  После 1 шага: min={np.min(u[:,:,1]):.6f}, max={np.max(u[:,:,1]):.6f}")
                print(f"    Центр: {u[nx//2, ny//2, 1]:.6f}")
                print(f"    CG итераций: {iters}")
            
            # ============================================================
            # Сравнение в центре (должны быть близки!)
            # ============================================================
            print("\n" + "="*70)
            print("СРАВНЕНИЕ ЗНАЧЕНИЙ В ЦЕНТРЕ ПОСЛЕ 1 ШАГА")
            print("="*70)
            
            # Пересчитываем для чистоты
            results = {}
            for nx, ny in [(10, 10), (20, 20)]:
                hx = Lx / (nx - 1)
                hy = Ly / (ny - 1)
                N = nx * ny
                
                x = np.linspace(0, Lx, nx)
                y = np.linspace(0, Ly, ny)
                
                u = np.zeros((nx, ny, 2))
                for i in range(nx):
                    for j in range(ny):
                        u[i, j, 0] = np.sin(np.pi * x[i] / Lx) * np.sin(np.pi * y[j] / Ly)
                
                A_base = self.build_matrix_A(nx, ny, hx, hy, gamma)
                u_flat = u[:, :, 0].flatten()
                Cu = self.compute_convection(u_flat, nx, ny, ax, ay, hx, hy)
                rhs = u_flat - 2*(1-sigma)*dt*(A_base @ u_flat) - 2*dt*Cu
                
                A_first = eye(N) + 2*sigma*dt*A_base
                A_first, rhs = self.modify_matrix_for_bc(A_first.copy(), rhs.copy(), nx, ny)
                
                u_new, _ = self.solve_cg_three_layer(A_first, rhs, u_flat, self.cg_tol)
                u[:, :, 1] = u_new.reshape(nx, ny)
                
                results[(nx, ny)] = {
                    'center': u[nx//2, ny//2, 1],
                    'max': np.max(u[:, :, 1]),
                    'min': np.min(u[:, :, 1])
                }
            
            for (nx, ny), vals in results.items():
                print(f"  {nx}×{ny}: центр = {vals['center']:.8f}, min = {vals['min']:.6f}, max = {vals['max']:.6f}")
            
            # Разница между сетками
            diff = abs(results[(10,10)]['center'] - results[(20,20)]['center'])
            print(f"\n  Разница в центре: {diff:.8f}")
            
            if diff < 0.01:
                print("  ✓ Решения близки — схема работает корректно")
            else:
                print("  ⚠ Решения различаются — есть проблема в схеме или ГУ")
            
            print("="*70 + "\n")
            
        except Exception as e:
            print(f"Ошибка: {e}")
            import traceback
            traceback.print_exc()
        

    def show_convergence_results_fixed_times(self, solutions, params, fixed_times):
        """Показывает результаты проверки сходимости — сравнение соседних сеток (Рунге)"""
        result_window = tk.Toplevel(self.root)
        result_window.title("Результаты проверки сеточной сходимости")
        result_window.geometry("1000x650")
        
        main_frame = ttk.Frame(result_window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Информация о параметрах
        info_text = f"""
    Параметры задачи:
    • Lx = {params['Lx']}, Ly = {params['Ly']}
    • ax = {params['ax']}, ay = {params['ay']}
    • γ² = {params['gamma']}, σ = {params['sigma']}
    • T = {params['base_T']}
    • Схема: трёхслойная явно-неявная (σ = {params['sigma']})
    • Граничные условия: Дирихле (левая={params['left_bc']}, правая={params['right_bc']}, нижняя={params['bottom_bc']}, верхняя={params['top_bc']})
    """
            
        info_frame = ttk.LabelFrame(main_frame, text="Параметры", padding="5")
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        info_label = ttk.Label(info_frame, text=info_text, font=('Arial', 10), justify=tk.LEFT)
        info_label.pack(anchor=tk.W, padx=5, pady=5)

        # ТАБЛИЦА СХОДИМОСТИ
        table_frame = ttk.LabelFrame(main_frame, text="Таблица сходимости (метод Рунге)", padding="5")
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        columns = ('compare', 'type', 'name', 'grid', 'h', 'dt', 'total_steps', 'max_error', 'ratio')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=8)
        
        tree.heading('compare', text='Сравнение')
        tree.heading('type', text='Тип сетки')
        tree.heading('name', text='Название сетки')
        tree.heading('grid', text='nx × ny')
        tree.heading('h', text='Шаг h')
        tree.heading('dt', text='Шаг dt')
        tree.heading('total_steps', text='Всего шагов по t')
        tree.heading('max_error', text='Макс. ошибка')
        tree.heading('ratio', text='Отношение ошибок')
        
        tree.column('compare', width=90, anchor=tk.CENTER)
        tree.column('type', width=90, anchor=tk.CENTER)
        tree.column('name', width=90, anchor=tk.CENTER)
        tree.column('grid', width=90, anchor=tk.CENTER)
        tree.column('h', width=110, anchor=tk.CENTER)
        tree.column('dt', width=110, anchor=tk.CENTER)
        tree.column('total_steps', width=110, anchor=tk.CENTER)
        tree.column('max_error', width=130, anchor=tk.CENTER)
        tree.column('ratio', width=110, anchor=tk.CENTER)
        
        # Базовая сетка (первая)
        base = solutions[0]
        base_nx = base['nx']
        base_ny = base['ny']
        base_dt = base['dt']
        base_h = params['Lx'] / (base_nx - 1)
        base_total_steps = len(base['t'])
        
        tree.insert('', tk.END, values=(
            "—",
            "БАЗОВАЯ",
            "Сетка 1",
            f"{base_nx}×{base_ny}",
            f"{base_h:.6e}",
            f"{base_dt:.6e}",
            str(base_total_steps),
            "—",
            "—"
        ), tags=('base',))
        
        # Сравниваем каждую следующую сетку с предыдущей
        prev_error = None
        
        for i in range(1, len(solutions)):
            curr_sol = solutions[i]
            prev_sol = solutions[i-1]
            
            curr_nx = curr_sol['nx']
            curr_ny = curr_sol['ny']
            curr_dt = curr_sol['dt']
            curr_h = params['Lx'] / (curr_nx - 1)
            curr_total_steps = len(curr_sol['t'])
            
            # Вычисляем максимальную разность
            max_diff = 0
            
            for target_time in fixed_times:
                # Индексы для текущей (мелкой) сетки
                c_idx = np.searchsorted(curr_sol['t'], target_time)
                c_prev = max(0, c_idx - 1)
                c_next = min(c_idx, len(curr_sol['t']) - 1)
                
                if c_prev == c_next:
                    u_curr = curr_sol['u'][:, :, c_prev]
                else:
                    a = (target_time - curr_sol['t'][c_prev]) / (curr_sol['t'][c_next] - curr_sol['t'][c_prev])
                    u_curr = (1-a)*curr_sol['u'][:, :, c_prev] + a*curr_sol['u'][:, :, c_next]
                
                # Индексы для предыдущей (грубой) сетки
                p_idx = np.searchsorted(prev_sol['t'], target_time)
                p_prev = max(0, p_idx - 1)
                p_next = min(p_idx, len(prev_sol['t']) - 1)
                
                if p_prev == p_next:
                    u_prev = prev_sol['u'][:, :, p_prev]
                else:
                    a = (target_time - prev_sol['t'][p_prev]) / (prev_sol['t'][p_next] - prev_sol['t'][p_prev])
                    u_prev = (1-a)*prev_sol['u'][:, :, p_prev] + a*prev_sol['u'][:, :, p_next]
                
                # Интерполяция мелкой сетки на грубую
                from scipy.interpolate import RegularGridInterpolator
                interp = RegularGridInterpolator(
                    (curr_sol['x'], curr_sol['y']),
                    u_curr.T,
                    bounds_error=False, fill_value=0.0
                )
                X_p, Y_p = np.meshgrid(prev_sol['x'], prev_sol['y'])
                points = np.stack([X_p.ravel(), Y_p.ravel()], axis=1)
                u_curr_on_prev = interp(points).reshape(X_p.shape)
                
                # Максимальная разность во внутренних точках
                diff = np.max(np.abs(u_prev[1:-1, 1:-1] - u_curr_on_prev[1:-1, 1:-1]))
                
                if diff > max_diff:
                    max_diff = diff
            
            error_str = f"{max_diff:.6e}"
            
            # Вычисляем отношение ошибок
            if prev_error is not None and prev_error > 0 and max_diff > 0:
                ratio = prev_error / max_diff
                ratio_str = f"{ratio:.3f}"
                if 3.5 <= ratio <= 4.5:
                    ratio_str += " "
            else:
                ratio_str = "—"
            
            tree.insert('', tk.END, values=(
                f"Сравнение {i}",
                "Контрольная",
                f"Сетка {i+1}",
                f"{curr_nx}×{curr_ny}",
                f"{curr_h:.6e}",
                f"{curr_dt:.6e}",
                str(curr_total_steps),
                error_str,
                ratio_str
            ))
            
            prev_error = max_diff
        
        tree.tag_configure('base', background='#e6f3ff')
        
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Анализ сходимости
        if len(solutions) >= 3:
            # Собираем ошибки
            errors = []
            h_values = []
            
            for i in range(len(solutions) - 1):
                curr_sol = solutions[i]
                next_sol = solutions[i+1]
                
                max_diff = 0
                for target_time in fixed_times:
                    # ... (тот же код сравнения, что выше)
                    c_idx = np.searchsorted(next_sol['t'], target_time)
                    c_prev = max(0, c_idx - 1)
                    c_next = min(c_idx, len(next_sol['t']) - 1)
                    
                    if c_prev == c_next:
                        u_next = next_sol['u'][:, :, c_prev]
                    else:
                        a = (target_time - next_sol['t'][c_prev]) / (next_sol['t'][c_next] - next_sol['t'][c_prev])
                        u_next = (1-a)*next_sol['u'][:, :, c_prev] + a*next_sol['u'][:, :, c_next]
                    
                    p_idx = np.searchsorted(curr_sol['t'], target_time)
                    p_prev = max(0, p_idx - 1)
                    p_next = min(p_idx, len(curr_sol['t']) - 1)
                    
                    if p_prev == p_next:
                        u_curr = curr_sol['u'][:, :, p_prev]
                    else:
                        a = (target_time - curr_sol['t'][p_prev]) / (curr_sol['t'][p_next] - curr_sol['t'][p_prev])
                        u_curr = (1-a)*curr_sol['u'][:, :, p_prev] + a*curr_sol['u'][:, :, p_next]
                    
                    # Интерполяция мелкой сетки на грубую
                    from scipy.interpolate import RegularGridInterpolator
                    interp = RegularGridInterpolator(
                        (next_sol['x'], next_sol['y']),
                        u_next.T,
                        bounds_error=False, fill_value=0.0
                    )
                    X_c, Y_c = np.meshgrid(curr_sol['x'], curr_sol['y'])
                    points = np.stack([X_c.ravel(), Y_c.ravel()], axis=1)
                    u_next_on_curr = interp(points).reshape(X_c.shape)
                    
                    diff = np.max(np.abs(u_curr[1:-1, 1:-1] - u_next_on_curr[1:-1, 1:-1]))
                    if diff > max_diff:
                        max_diff = diff
                
                errors.append(max_diff)
                h_values.append(params['Lx'] / (curr_sol['nx'] - 1))
            

        # Кнопки
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)
        ttk.Button(button_frame, text="Сохранить данные",
                  command=lambda: self.save_convergence_data(solutions, params, fixed_times)
                  ).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Закрыть",
                  command=result_window.destroy).pack(side=tk.RIGHT, padx=5)

    def save_convergence_data(self, solutions, params, fixed_times):
        """Сохраняет значения решения для проверки сходимости"""
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                initialfile=f"convergence_2d_values_{timestamp}.txt"
            )
            
            if not filename:
                return
                
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 100 + "\n")
                f.write("ЗНАЧЕНИЯ РЕШЕНИЯ u(x,y,t) ДЛЯ ПРОВЕРКИ СХОДИМОСТИ\n")
                f.write("Трёхслойная явно-неявная схема (2D)\n")
                f.write("=" * 100 + "\n")
                f.write(f"Время создания: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Lx = {params['Lx']}, Ly = {params['Ly']}\n")
                f.write(f"ax = {params['ax']}, ay = {params['ay']}\n")
                f.write(f"γ² = {params['gamma']}, σ = {params['sigma']}\n")
                f.write(f"T = {params['base_T']}\n")
                f.write("Тип условий: Дирихле\n")
                f.write(f"Левая: {params['left_bc']}\n")
                f.write(f"Правая: {params['right_bc']}\n")
                f.write(f"Нижняя: {params['bottom_bc']}\n")
                f.write(f"Верхняя: {params['top_bc']}\n")
                f.write("=" * 100 + "\n\n")
                
                # Данные для каждой сетки
                for grid_num, sol in enumerate(solutions):
                    nx = sol['nx']
                    ny = sol['ny']
                    hx = params['Lx'] / (nx - 1)
                    hy = params['Ly'] / (ny - 1)
                    
                    f.write(f"СЕТКА {grid_num+1} (nx={nx}, ny={ny})\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"Шаг по x: {hx:.6e}\n")
                    f.write(f"Шаг по y: {hy:.6e}\n")
                    f.write(f"Шаг по t: {sol['dt']:.6e}\n")
                    f.write(f"Координаты x: {len(sol['x'])} точек\n")
                    f.write(f"Координаты y: {len(sol['y'])} точек\n")
                    f.write(f"Временные слои t: {len(sol['t'])} шагов\n")
                    f.write(f"Фиксированные времена: {fixed_times}\n\n")
                    
                    # Для каждого фиксированного времени
                    for target_time in fixed_times:
                        # Находим ближайший слой
                        t_idx = np.argmin(np.abs(sol['t'] - target_time))
                        actual_time = sol['t'][t_idx]
                        
                        f.write(f"Время t = {target_time:.6f} (слой {t_idx}, фактическое t = {actual_time:.6f})\n")
                        f.write("-" * 60 + "\n")
                        f.write("x\t\ty\t\tu(x,y,t)\n")
                        f.write("-" * 60 + "\n")
                        
                        # Выводим все точки
                        for i in range(len(sol['x'])):
                            for j in range(len(sol['y'])):
                                f.write(f"{sol['x'][i]:.6f}\t{sol['y'][j]:.6f}\t{sol['u'][i, j, t_idx]:.12f}\n")
                        
                        u_slice = sol['u'][:, :, t_idx]
                        f.write(f"Всего точек: {len(sol['x'])}×{len(sol['y'])} = {len(sol['x'])*len(sol['y'])}\n")
                        f.write(f"min(u) = {np.min(u_slice):.12f}, max(u) = {np.max(u_slice):.12f}\n")
                        f.write("\n")
                    
                    f.write("\n")
                
                # Попарное сравнение соседних сеток
                if len(solutions) > 1:
                    f.write("ПОПАРНОЕ СРАВНЕНИЕ СОСЕДНИХ СЕТОК\n")
                    f.write("=" * 100 + "\n")
                    
                    from scipy.interpolate import RegularGridInterpolator
                    
                    for comp_num in range(len(solutions) - 1):
                        coarse = solutions[comp_num]      # грубая сетка
                        fine = solutions[comp_num + 1]     # мелкая (следующая)
                        
                        f.write(f"\nСетка {comp_num+1} ({coarse['nx']}×{coarse['ny']}) → Сетка {comp_num+2} ({fine['nx']}×{fine['ny']}):\n")
                        f.write("-" * 80 + "\n")
                        
                        for target_time in fixed_times:
                            # Индексы ближайших слоёв
                            coarse_idx = np.argmin(np.abs(coarse['t'] - target_time))
                            fine_idx = np.argmin(np.abs(fine['t'] - target_time))
                            
                            f.write(f"Время: {target_time:.6f}\n")
                            f.write("x\t\ty\t\tu_груб\t\tu_мелк\t\tразность\n")
                            f.write("-" * 80 + "\n")
                            
                            # Интерполируем МЕЛКУЮ сетку на ГРУБУЮ
                            interp = RegularGridInterpolator(
                                (fine['x'], fine['y']),
                                fine['u'][:, :, fine_idx].T,
                                bounds_error=False, fill_value=0.0
                            )
                            
                            X_coarse, Y_coarse = np.meshgrid(coarse['x'], coarse['y'])
                            points = np.stack([X_coarse.ravel(), Y_coarse.ravel()], axis=1)
                            u_fine_on_coarse = interp(points).reshape(X_coarse.shape)
                            
                            max_diff = 0.0
                            for i in range(len(coarse['x'])):
                                for j in range(len(coarse['y'])):
                                    u_c = coarse['u'][i, j, coarse_idx]
                                    u_f = u_fine_on_coarse[i, j]
                                    diff = abs(u_c - u_f)
                                    if diff > max_diff:
                                        max_diff = diff
                                    f.write(f"{coarse['x'][i]:.6f}\t{coarse['y'][j]:.6f}\t{u_c:.10f}\t{u_f:.10f}\t{diff:.2e}\n")
                            
                            f.write(f"\nМаксимальная разность для времени {target_time:.6f}: {max_diff:.6e}\n")
                            f.write("\n")
                
                # Сводная таблица с отношениями ошибок
                f.write("\n" + "=" * 100 + "\n")
                f.write("СВОДНАЯ ТАБЛИЦА СХОДИМОСТИ\n")
                f.write("=" * 100 + "\n")
                f.write(f"{'Сетка':<6} {'nx×ny':<10} {'hx':<12} {'hy':<12} {'dt':<15} {'nt':<8} {'Макс.ошибка':<15} {'Отношение':<12}\n")
                f.write("-" * 100 + "\n")
                
                # Вычисляем ошибки для всех сеток (кроме эталона)
                # Вычисляем ошибки напрямую через сравнение с эталоном
                reference = solutions[-1]
                # Вычисляем ошибки попарно между соседними сетками
                errors = []
                
                from scipy.interpolate import RegularGridInterpolator
                
                for i in range(len(solutions) - 1):
                    coarse = solutions[i]
                    fine = solutions[i + 1]
                    
                    target_time = fixed_times[0]
                    coarse_idx = np.argmin(np.abs(coarse['t'] - target_time))
                    fine_idx = np.argmin(np.abs(fine['t'] - target_time))
                    
                    interp = RegularGridInterpolator(
                        (fine['x'], fine['y']),
                        fine['u'][:, :, fine_idx].T,
                        bounds_error=False, fill_value=0.0
                    )
                    
                    X_c, Y_c = np.meshgrid(coarse['x'], coarse['y'])
                    points = np.stack([X_c.ravel(), Y_c.ravel()], axis=1)
                    u_fine_on_coarse = interp(points).reshape(X_c.shape)
                    
                    max_diff = np.max(np.abs(coarse['u'][:, :, coarse_idx] - u_fine_on_coarse))
                    errors.append(max_diff)
                
                for i, sol in enumerate(solutions):
                    hx = params['Lx'] / (sol['nx'] - 1)
                    hy = params['Ly'] / (sol['ny'] - 1)
                    
                    if i == len(solutions) - 1:
                        f.write(f"{i+1:<6} {sol['nx']}×{sol['ny']:<6} {hx:<12.4f} {hy:<12.4f} {sol['dt']:<15.6f} {len(sol['t']):<8} {'—':<15} {'—':<12}\n")
                    else:
                        err_str = f"{errors[i]:.6e}"
                        if i >= 1 and errors[i-1] > 0 and errors[i] > 0:
                            ratio = errors[i-1] / errors[i]
                            ratio_str = f"{ratio:.3f}"
                            if 3.5 <= ratio <= 4.5:
                                ratio_str += " "
                        else:
                            ratio_str = "—"
                        f.write(f"{i+1:<6} {sol['nx']}×{sol['ny']:<6} {hx:<12.4f} {hy:<12.4f} {sol['dt']:<15.6f} {len(sol['t']):<8} {err_str:<15} {ratio_str:<12}\n")
                
                f.write("\n" + "=" * 100 + "\n")
                f.write("СОХРАНЕНЫ ВСЕ ЗНАЧЕНИЯ РЕШЕНИЯ u(x,y,t) ДЛЯ ПРОВЕРКИ\n")
            
            messagebox.showinfo("Успех", f"Данные сохранены:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить:\n{str(e)}")

    def show_convergence_results(self, solutions, params, fixed_layers):
        """Показывает таблицу сходимости — все строки с данными"""
        result_window = tk.Toplevel(self.root)
        result_window.title("Результаты проверки сеточной сходимости")
        
        title_font = ('Arial', 13, 'bold')
        header_font = ('Arial', 12, 'bold')
        table_font = ('Arial', 11)
        explanation_font = ('Arial', 10)
        status_font = ('Arial', 11)
        
        main_frame = ttk.Frame(result_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Пояснение
        explanation_frame = ttk.LabelFrame(main_frame, text="Пояснение", padding="5")
        explanation_frame.pack(fill=tk.X, pady=(0, 10))
        
        explanation_text = (
            "Базовая сетка — исходная, заданная пользователем.\n"
            "Контрольные сетки — созданы автоматически сгущением в 2 раза по x,y и в 2 раза по t.\n"
            f"Схема: трёхслойная явно-неявная (σ = {params['sigma']}).\n"
         
           
        )
        
        explanation_label = ttk.Label(
            explanation_frame, text=explanation_text,
            font=explanation_font, wraplength=800, justify=tk.LEFT
        )
        explanation_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Таблица
        table_frame = ttk.LabelFrame(main_frame, text="Таблица сходимости", padding="5")
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        columns = ('comparison', 'grid_type', 'grid_name', 'points', 
                   'h_step', 'tau_step', 'max_error', 'error_ratio')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=8)
        
        tree.heading('comparison', text='Сравнение')
        tree.heading('grid_type', text='Тип сетки')
        tree.heading('grid_name', text='Название сетки')
        tree.heading('points', text='n×m (точек)')
        tree.heading('h_step', text='Шаг h')
        tree.heading('tau_step', text='Шаг τ')
        tree.heading('max_error', text='Макс. ошибка')
        tree.heading('error_ratio', text='Отношение макс. ошибок')
        
        tree.column('comparison', width=100, anchor=tk.CENTER)
        tree.column('grid_type', width=100, anchor=tk.CENTER)
        tree.column('grid_name', width=110, anchor=tk.CENTER)
        tree.column('points', width=100, anchor=tk.CENTER)
        tree.column('h_step', width=90, anchor=tk.CENTER)
        tree.column('tau_step', width=90, anchor=tk.CENTER)
        tree.column('max_error', width=110, anchor=tk.CENTER)
        tree.column('error_ratio', width=130, anchor=tk.CENTER)
        
        style = ttk.Style()
        style.configure("Treeview", font=table_font, rowheight=25)
        style.configure("Treeview.Heading", font=header_font)
  
        reference = solutions[-1]

    
        # Вычисляем ошибки ДО цикла с детальной диагностикой
        all_errors = []
        for idx, sol in enumerate(solutions[:-1]):
            print(f"\n--- Сетка {idx+1}: nx={sol['nx']}, ny={sol['ny']} ---")
            print(f"    x: {len(sol['x'])} точек, y: {len(sol['y'])} точек, u.shape: {sol['u'].shape}")
            print(f"    save_indices: {sol.get('save_indices', 'НЕТ КЛЮЧА')}")
            
            err = self._compute_max_diff(sol, reference, fixed_layers, params)
            print(f"    _compute_max_diff вернул: {err}")
            
            if err is None:
                print(f"    ❌ ОШИБКА: _compute_max_diff вернул None!")
                all_errors.append(None)
            elif err == 0:
                print(f"    ⚠ ПРЕДУПРЕЖДЕНИЕ: ошибка = 0 ()")
                all_errors.append(0.0)
            elif err > 0:
                print(f"    ✓ Ошибка = {err:.6e}")
                all_errors.append(err)
            else:
                print(f"    ❌ Некорректное значение: {err}")
                all_errors.append(None)
        
        print("\n" + "="*60)
        print("ИТОГОВЫЙ СПИСОК ОШИБОК:")
        for i, e in enumerate(all_errors):
            print(f"    Сетка {i+1}: {e}")
        print("="*60 + "\n")
        
        # Заполняем таблицу
        for i, sol in enumerate(solutions):
            nx = sol['nx']
            ny = sol['ny']
            hx = params['Lx'] / (nx - 1)
            hy = params['Ly'] / (ny - 1)
            dt = sol['dt']
            nt = int(params['base_T'] / dt) + 1
            
            h_formatted = f"{hx:.6e}"
            tau_formatted = f"{dt:.6e}"
            points = f"{nx}×{ny}×{nt}"
            
            if i == 0:
                # Базовая сетка
                tree.insert('', tk.END, values=(
                    "—", "БАЗОВАЯ", "Сетка 1", points,
                    h_formatted, tau_formatted, "—", "—"
                ), tags=('base_grid',))
            elif i == len(solutions) - 1:
                # Эталонная сетка
                tree.insert('', tk.END, values=(
                    f"Сравнение {i}", "ЭТАЛОН", f"Сетка {i+1}", points,
                    h_formatted, tau_formatted, "—", "—"
                ), tags=('reference',))
            else:
                # Контрольная сетка — ВСЕГДА показываем ошибку
                err_current = all_errors[i-1]  # i-1 потому что первая — базовая
                
                if err_current is not None:
                    max_error = f"{err_current:.6e}"
                    
                    # Отношение ошибок: предыдущая / текущая
                    err_prev = all_errors[i-2] if i >= 2 else None
                    if err_prev is not None and err_prev > 0:
                        ratio = err_prev / err_current
                        error_ratio = f"{ratio:.6f}"
                        # Проверка на 2-й порядок (ожидается ~4 при сгущении в 2 раза)
                        if 3.5 <= ratio <= 4.5:
                            error_ratio += " "
                    else:
                        error_ratio = "—"
                else:
                    max_error = "ОШИБКА"
                    error_ratio = "—"
                
                tree.insert('', tk.END, values=(
                    f"Сравнение {i}", "Контрольная", f"Сетка {i+1}", points,
                    h_formatted, tau_formatted, max_error, error_ratio
                ), tags=('control_grid',))
        
        tree.tag_configure('base_grid', background='#f0f0f0')
        tree.tag_configure('reference', background='#e6f3ff')
        
        # Прокрутка
        table_scrollbar_y = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        table_scrollbar_x = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=table_scrollbar_y.set, xscrollcommand=table_scrollbar_x.set)
        
        tree.grid(row=0, column=0, sticky='nsew')
        table_scrollbar_y.grid(row=0, column=1, sticky='ns')
        table_scrollbar_x.grid(row=1, column=0, sticky='ew')
        
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        
        # ============================================================
        # АНАЛИЗ ПОРЯДКА СХОДИМОСТИ
        # ============================================================
        bottom_panel = ttk.Frame(main_frame)
        bottom_panel.pack(fill=tk.X, pady=(10, 0))
        
        status_text = self._analyze_convergence_order(solutions, reference, fixed_layers, params)
        
        status_label = ttk.Label(
            bottom_panel, text=status_text,
            font=status_font, anchor=tk.CENTER,
            padding=(10, 5), relief=tk.RIDGE
        )
        status_label.pack(fill=tk.X, expand=True, pady=(0, 10))
        
        # Кнопки
        button_frame = ttk.Frame(bottom_panel)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="Сохранить данные",
                  command=lambda: self.save_convergence_data_2d(solutions, params, fixed_layers)
                  ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Закрыть",
                  command=result_window.destroy).pack(side=tk.RIGHT, padx=5)
        
        # Размер окна
        result_window.update_idletasks()
        screen_width = result_window.winfo_screenwidth()
        screen_height = result_window.winfo_screenheight()
        window_width = min(1200, int(screen_width * 0.85))
        window_height = min(700, int(screen_height * 0.8))
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        result_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
        result_window.minsize(900, 600)

    def _analyze_convergence_order(self, solutions, reference, fixed_layers, params):
        """Вычисляет фактический порядок сходимости"""
        if len(solutions) < 3:
            return "Недостаточно данных для анализа. Нужно минимум 3 сетки."
        
        # Собираем ошибки и шаги
        errors = []
        h_values = []
        
        for sol in solutions[:-1]:  # все кроме эталона
            err = self._compute_max_diff(sol, reference, fixed_layers, params)
            if err is not None and err > 0:
                errors.append(err)
                h_values.append(params['Lx'] / (sol['nx'] - 1))
        
        if len(errors) < 2:
            return "Недостаточно данных для вычисления порядка."
        
        # Порядок по пространству (используем первые две сетки)
        p_space = np.log(errors[0] / errors[1]) / np.log(h_values[0] / h_values[1])
        
        # Порядок по времени
        dt_values = [sol['dt'] for sol in solutions[:-1]]
        p_time = np.log(errors[0] / errors[1]) / np.log(dt_values[0] / dt_values[1]) if len(dt_values) >= 2 else 0
        
        expected = 2.0
        
        # Оценка
        if abs(p_space - expected) < 0.3:
            status_space = "✓ СООТВЕТСТВУЕТ"
        elif abs(p_space - expected) < 0.5:
            status_space = "≈ БЛИЗКО"
        else:
            status_space = "⚠ ОТЛИЧАЕТСЯ"
        
        if abs(p_time - expected) < 0.3:
            status_time = "✓ СООТВЕТСТВУЕТ"
        elif abs(p_time - expected) < 0.5:
            status_time = "≈ БЛИЗКО"
        else:
            status_time = "⚠ ОТЛИЧАЕТСЯ"
        
        return (
            f"Порядок сходимости по пространству: p ≈ {p_space:.3f} (ожидаемый {expected}) — {status_space}\n"
            f"Порядок сходимости по времени:      p ≈ {p_time:.3f} (ожидаемый {expected}) — {status_time}\n"
            f"При σ = {params['sigma']} схема имеет 2-й порядок. "
            f"При сгущении в 2 раза ошибка должна уменьшаться в ~4 раза."
        )

    def show_help(self):
        help_window = tk.Toplevel(self.root)
        help_window.title("Справка")
        help_window.geometry("900x750")
        x = self.root.winfo_x() + (self.root.winfo_width() - 900) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - 750) // 2
        help_window.geometry(f"900x750+{x}+{y}")
        
        text_frame = ttk.Frame(help_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=('Courier New', 10), 
                             bg='#f8f9fa', padx=20, pady=20)
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        help_text = """


    СПРАВКА ПО ПРОГРАММЕ
    Двумерная задача конвекции-диффузии


    1. ПОСТАНОВКА ЗАДАЧИ

    Программа решает уравнение конвекции-диффузии, которое описывает перенос
    тепла в движущейся среде:

        ∂u/∂t + a_x·∂u/∂x + a_y·∂u/∂y = γ²·(∂²u/∂x² + ∂²u/∂y²)

    где:
        u(x,y,t) — температура  в точке (x,y) в момент времени t
        a_x, a_y — компоненты скорости конвективного переноса
        γ² — коэффициент диффузии 
 

    2. ГРАНИЧНЫЕ УСЛОВИЯ

    Тип "Дирихле" — фиксированное значение температуры на границе
    Тип "Нейман" — фиксированный поток тепла через границу
    
    Выбранный тип применяется ко всем четырём границам одновременно.
    Значения задаются для каждой границы отдельно.


    3. НАЧАЛЬНОЕ УСЛОВИЕ

    В начальный момент времени t = 0 задаётся распределение:

        u(x,y,0) = sin(k·π·x/Lx) · sin(k·π·y/Ly)

    где k — волновое число (целое положительное).
    При k = 1 — одна полуволна в каждом направлении (классический случай).
    При k > 1 — более высокочастотные осцилляции.
    Функция равна нулю на всех границах при любом k.


    4. ЧИСЛЕННАЯ СХЕМА

    Используется трёхслойная явно-неявная схема. Эта схема:

    * Имеет второй порядок точности по пространству 
    * Безусловно устойчива при правильно выбранном параметре (в программе выбрано значение 0.25)
    * Позволяет использовать достаточно крупный шаг по времени без риска
      расходимости решения


    5. РЕШЕНИЕ СЛАУ

    После того как уравнение переведено в дискретный вид (разбито на сетку),
    получается большая система линейных уравнений. Для её решения используется
    трёхслойный метод сопряжённых градиентов — это итерационный метод,
    специально адаптированный для несимметричных задач конвекции-диффузии.

    Метод постепенно уточняет решение, итерация за итерацией, пока невязка
    (погрешность) не станет достаточно малой. В окне прогресса отображается,
    сколько итераций потребовалось на каждом временном шаге.


    6. ПАРАМЕТРЫ МОДЕЛИРОВАНИЯ

    Размеры и сетка:
        Lx, Ly — ширина и высота прямоугольной области 
        nx, ny — количество расчётных точек по горизонтали и вертикали.
                 Чем больше точек, тем точнее результат, но тем дольше считается.

    Физические параметры:
        a_x, a_y — скорость и направление конвекции по горизонтали и вертикали.
                   Положительное значение означает движение вправо или вверх.
        γ² — коэффициент диффузии. Чем он больше, тем быстрее тепло распространяется за счёт теплопроводности.
             

    Временные параметры:
        T — общее время моделирования 
        dt — шаг по времени. Чем меньше шаг, тем точнее, но тем дольше считается.

    Параметр схемы:
        σ — вес схемы. При этом значении схема устойчива при любых шагах по времени.

    Слои для отображения:
        Номера временных слоёв через запятую, которые будут показаны на графиках.
        Например: 0,50,100,200,300,500
        Слой 0 — начальный момент, последний слой — конечный момент.


    7. УПРАВЛЕНИЕ ПРОГРАММОЙ

    Кнопки управления:

        ВЫЧИСЛИТЬ — запуск расчёта. Появляется окно прогресса.

        3D ПОВЕРХНОСТЬ — трёхмерный график температуры для выбранного слоя.
                         График можно вращать мышью.

        2D СРЕЗ — график температуры вдоль горизонтальной линии y = const
                  (обычно посередине области) для всех выбранных слоёв.

        ТЕПЛОВАЯ КАРТА — цветное изображение распределения температуры.
                         Красный — горячо, синий — холодно.

        ГРАФИК МИН/МАКС — график изменения минимальной и максимальной
                          температуры во времени. Позволяет оценить
                          достижение стационарного состояния.

        СОХРАНИТЬ ДАННЫЕ — экспорт результатов в текстовый файл.
                           Возможен выбор: все слои или только выбранные.

        ПРОВЕРКА СХОДИМОСТИ — анализ устойчивости схемы.

        АНИМАЦИЯ — покадровая анимация распределения температуры.

    Управление слоями:

        Слои для отображения — номера временных слоёв через запятую.
                               Например: 0,50,100,200,300,500

        Кнопки слоёв — зелёные (●) — слой виден, серые (○) — скрыт.
        Нажатие на кнопку переключает видимость.

        "Показать всё" — выбрать все слои
        "Скрыть всё" — снять выбор со всех слоёв

    """
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)
        
        ttk.Button(help_window, text="Закрыть", command=help_window.destroy).pack(pady=10)

    def save_convergence_data_2d(self, solutions, params, fixed_layers):
        """Сохраняет данные сходимости в файл"""
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
                initialfile=f"convergence_2d_{timestamp}.txt"
            )
            
            if not filename:
                return
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 100 + "\n")
                f.write("РЕЗУЛЬТАТЫ ПРОВЕРКИ СЕТОЧНОЙ СХОДИМОСТИ (2D)\n")
                f.write("=" * 100 + "\n")
                f.write(f"Время создания: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write("ПАРАМЕТРЫ ЗАДАЧИ:\n")
                f.write("-" * 50 + "\n")
                f.write(f"Lx = {params['Lx']}, Ly = {params['Ly']}\n")
                f.write(f"a_x = {params['ax']}, a_y = {params['ay']}\n")
                f.write(f"γ² = {params['gamma']}, σ = {params['sigma']}\n")
                f.write(f"T = {params['base_T']}\n")
                f.write(f"Фиксированные слои: {fixed_layers}\n\n")
                
                f.write("ДАННЫЕ ПО СЕТКАМ:\n")
                f.write("=" * 100 + "\n")
                
                for i, sol in enumerate(solutions):
                    f.write(f"\nСЕТКА {i+1}:\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"nx = {sol['nx']}, ny = {sol['ny']}\n")
                    f.write(f"hx = {params['Lx']/(sol['nx']-1):.6e}\n")
                    f.write(f"hy = {params['Ly']/(sol['ny']-1):.6e}\n")
                    f.write(f"dt = {sol['dt']:.6e}\n")
                    f.write(f"Сохраненные слои: {sol['save_indices']}\n\n")
                    
                    for layer_idx, saved_idx in enumerate(sol['save_indices']):
                        f.write(f"  Слой {saved_idx}: t = {sol['t'][saved_idx]:.4f}\n")
                        f.write("    x          y          u(x,y,t)\n")
                        for xi in range(len(sol['x'])):
                            for yi in range(len(sol['y'])):
                                f.write(f"    {sol['x'][xi]:8.4f}  {sol['y'][yi]:8.4f}  {sol['u'][xi, yi, layer_idx]:12.6f}\n")
                        f.write("\n")
                
                f.write("=" * 100 + "\n")
                f.write("СРАВНЕНИЕ С ЭТАЛОННОЙ СЕТКОЙ\n")
                f.write("=" * 100 + "\n")
                
                reference = solutions[-1]
                
                for i, sol in enumerate(solutions[:-1]):
                    max_diff = self._compute_max_diff(sol, reference, fixed_layers, params)
                    f.write(f"\nСетка {i+1} → Сетка {len(solutions)} (эталон):\n")
                    f.write(f"  Максимальная разность: {max_diff:.6e}\n")
                
                f.write("\n" + "=" * 100 + "\n")
                f.write("Сводная таблица\n")
                f.write("=" * 100 + "\n")
                f.write(f"{'Сетка':<8} {'nx×ny':<12} {'hx':<15} {'hy':<15} {'dt':<15} {'Макс.ошибка':<20}\n")
                f.write("-" * 100 + "\n")
                
                for i, sol in enumerate(solutions):
                    hx = params['Lx']/(sol['nx']-1)
                    hy = params['Ly']/(sol['ny']-1)
                    if i < len(solutions) - 1:
                        max_diff = self._compute_max_diff(sol, reference, fixed_layers, params)
                        error_str = f"{max_diff:.6e}" if max_diff else "—"
                    else:
                        error_str = "—"
                    
                    f.write(f"{i+1:<8} {sol['nx']}×{sol['ny']:<9} {hx:<15.6e} {hy:<15.6e} {sol['dt']:<15.6e} {error_str}\n")
                
                f.write("\n" + "=" * 100 + "\n")
            
            messagebox.showinfo("Успех", f"Данные сходимости сохранены:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")

    def _compute_max_diff(self, sol, reference, fixed_layers, params):
        """
        Вычисляет максимальную разность между решением и эталоном
        
        Параметры:
        ----------
        sol : dict
            Решение для сравнения
        reference : dict
            Эталонное решение
        fixed_layers : list
            Список слоев для сравнения
        params : dict
            Параметры задачи
            
        Возвращает:
        -----------
        float
            Максимальная разность
        """
        try:
            max_diff = 0
            reference_x = reference['x']
            reference_y = reference['y']
            reference_u = reference['u']
            
            from scipy.interpolate import RegularGridInterpolator
            interpolator = RegularGridInterpolator(
                (reference_x, reference_y),
                reference_u[:, :, 0].T,
                bounds_error=False, fill_value=0
            )
            
            for layer_idx, saved_idx in enumerate(sol['save_indices']):
                if layer_idx >= sol['u'].shape[2] or saved_idx >= reference_u.shape[2]:
                    continue
                
                # Обновляем интерполятор для каждого слоя
                interpolator.values = reference_u[:, :, saved_idx].T
                
                X_grid, Y_grid = np.meshgrid(sol['x'], sol['y'])
                points = np.stack([X_grid.ravel(), Y_grid.ravel()], axis=1)
                u_ref_interp = interpolator(points).reshape(X_grid.shape)
                
                diff = np.max(np.abs(sol['u'][:, :, layer_idx] - u_ref_interp))
                if diff > max_diff:
                    max_diff = diff
            
            return max_diff
        except Exception as e:
            print(f"Ошибка при вычислении разности: {e}")
            return None

def main():
    root = tk.Tk()
    app = ConvectionDiffusion2DApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
