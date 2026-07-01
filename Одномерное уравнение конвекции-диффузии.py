from numba import jit
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import datetime
import platform
from matplotlib.figure import Figure
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

class ConvectionDiffusionApp:
    """
    Класс приложения для моделирования конвекции температурного фронта
    """
    
    def __init__(self, root):
        """
        Инициализация главного окна приложения
        
        Параметры:
        ----------
        root : tk.Tk
            Корневой элемент главного окна
        """
        self.root = root
        self.root.title("Моделирование конвекции-диффузии")
        self.center_window(1400, 900)
        
        # Данные решения
        self.x = None          # координаты по пространству
        self.t = None          # моменты времени
        self.u = None          # поле температуры
        self.current_view = "2D"
        
        # Управление слоями
        self.layer_lines = []
        self.layer_annotations = []
        self.selected_layers = set()
        self.layer_buttons = []
        
        # Параметры моделирования (строковые переменные для связи с GUI)
        self.L_var = tk.StringVar(value="30.0")      # длина области
        self.nx_var = tk.StringVar(value="200")       # число точек по x (участков сетки)
        self.u_var = tk.StringVar(value="1.0")        # скорость конвекции
        self.a_var = tk.StringVar(value="1.0")        # коэффициент диффузии (γ²)
        self.T_var = tk.StringVar(value="1200.0")       # общее время
        self.dt_var = tk.StringVar(value="0.01")       # шаг по времени
        self.scheme_var = tk.StringVar(value="Схема Кранка-Николсона")
        self.layers_var = tk.StringVar(value="0,1000,3000,5000,7000,10000,50000,120000")
        
        # Параметры для улучшенных схем
        self.q_var = tk.DoubleVar(value=0.5)           
        
        # Граничные условия
        self.bc_type = tk.StringVar(value="neumann")
        self.left_bc = tk.StringVar(value="1.0")
        self.right_bc = tk.StringVar(value="0.0")
        
        # Экстремумы
        self.u_min_per_time = None
        self.u_max_per_time = None
        self.x_min_indices = None
        self.x_max_indices = None
        
        # Настройка интерфейса
        self.setup_ui()
        
        # Для проверки сходимости
        self._base_dt = None
        self._prev_max_diff = None

        # Добавляем кэш для графиков
        self.plot_cache = {
            '2D': None,
            '3D': None,
            'HEATMAP': None,
            'MINMAX': None
        }
        self.cache_valid = False
        self.last_params_hash = None

    def analytical_steady_state(self, x):
        """
        Вычисляет аналитическое стационарное решение для текущих параметров.
        Поддерживает граничные условия Дирихле и Неймана.
        
        Для Неймана:
        - a = 0: u(x) = const = 0.25 (среднее начальное значение)
        - a ≠ 0: стационарного решения не существует (возвращает NaN)
        
        Для Дирихле:
        - Уравнение: a * u' - gamma2 * u'' = 0
        - Решение: u(x) = C1 + C2 * exp(a * x / gamma2)
        - С учетом ГУ: u(0) = left_val, u(L) = right_val
        """

        bc_type = self.bc_type.get()
        a = float(self.u_var.get())
    
        print(f"DEBUG: bc_type = '{bc_type}', a = {a}")  
    
        L = float(self.L_var.get())
               
        gamma2 = float(self.a_var.get())   # коэффициент диффузии
        
        
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())

        if bc_type == "neumann":
            u_mean = 0.25
            
            # Случай a = 0 (чистая диффузия)
            if abs(a) < 1e-15:
                return np.full_like(x, u_mean)
            
            # Случай a ≠ 0 (конвекция присутствует)
            return np.full_like(x, np.nan)

        else:
            
            exp_param = a / gamma2
            denominator = np.exp(exp_param * L) - 1.0
            
            if abs(denominator) < 1e-15:
                return left_val + (right_val - left_val) * (x / L)

            C2 = (right_val - left_val) / denominator
            C1 = left_val - C2
            
            u = C1 + C2 * np.exp(exp_param * x)
            return u

    def get_params_hash(self):
        """Получает хэш текущих параметров для проверки валидности кэша"""
        params_str = f"{self.L_var.get()}_{self.nx_var.get()}_{self.u_var.get()}_{self.a_var.get()}_{self.T_var.get()}_{self.dt_var.get()}_{self.scheme_var.get()}_{self.bc_type.get()}"
        return hash(params_str)
    
    def center_window(self, width, height):
        """
        Центрирование окна на экране
        
        Параметры:
        ----------
        width : int
            Ширина окна
        height : int
            Высота окна
        """
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        
    def setup_ui(self):
        """Настройка пользовательского интерфейса"""
        # Главный контейнер с разделителем
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Панель управления (левая)
        control_frame = ttk.LabelFrame(main_paned, text="ПАНЕЛЬ УПРАВЛЕНИЯ", padding="10")
        main_paned.add(control_frame, weight=2)
        
        # Панель графиков (правая)
        plot_frame = ttk.LabelFrame(main_paned, text="ГРАФИК РЕШЕНИЯ", padding="5")
        main_paned.add(plot_frame, weight=3)
        
        # Заполнение панелей
        self.setup_control_panel(control_frame)
        self.setup_plot_panel(plot_frame)

    def setup_control_panel(self, parent):
        """
        Настройка панели управления с настраиваемым расположением кнопок
        
        Параметры:
        ----------
        parent : ttk.Frame
            Родительский элемент для панели управления
        """
        
        # ПАРАМЕТРЫ ШРИФТА
        button_font_family = 'Arial'      # Название шрифта
        button_font_size = 9               # Размер шрифта
        button_font_weight = 'normal'      # 'normal' или 'bold'
        
        # ПАРАМЕТРЫ РАСПОЛОЖЕНИЯ
        buttons_per_row = 2                 # Количество кнопок в одном ряду
        button_width = 11                   # Ширина кнопок в символах
        
        # СПИСОК КНОПОК (в порядке отображения)
        button_list = [
            ("ВЫЧИСЛИТЬ", self.solve, 'Normal'),
            ("2D ГРАФИК", self.show_2d, 'Normal'),
            ("3D ГРАФИК", self.show_3d, 'Normal'),
            ("ТЕПЛОВАЯ КАРТА", self.show_heatmap, 'Normal'),
            ("ГРАФИК МИН/МАКС", self.show_minmax_plot, 'Normal'),
            ("СОХРАНИТЬ ДАННЫЕ", self.save_current_plot_data, 'Normal'),
            ("ПРОВЕРКА СХОДИМОСТИ", self.show_convergence_dialog, 'Normal'),
            ("СТАЦИОНАРНОЕ", self.show_analytical_only, 'Normal'),
            ("ТОЧКИ x=5,10", self.show_time_evolution, 'Normal'),  
        ]
        
        # ПАРАМЕТРЫ ДЛЯ КНОПОК УПРАВЛЕНИЯ СЛОЯМИ
        layers_button_width = 10            # Ширина кнопок управления слоями
        layers_button_font_size = 10        # Размер шрифта для кнопок слоев
        
        # Кнопка справки (всегда наверху)
        help_button = ttk.Button(
            parent,
            text="СПРАВКА",
            command=self.show_help,
            style='Action.TButton'
        )
        help_button.pack(fill=tk.X, pady=(0, 10))
        
        # РАЗДЕЛ 1: ГРАНИЧНЫЕ УСЛОВИЯ
        bc_frame = ttk.LabelFrame(parent, text="ГРАНИЧНЫЕ УСЛОВИЯ", padding="8")
        bc_frame.pack(fill=tk.X, pady=(0, 10))

        # Дирихле
        dirichlet_frame = ttk.Frame(bc_frame)
        dirichlet_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(
            dirichlet_frame,
            text="Дирихле:",
            variable=self.bc_type,
            value="dirichlet"
        ).pack(side=tk.LEFT)

        # Контейнер для значений Дирихле
        dirichlet_values_frame = ttk.Frame(dirichlet_frame)
        dirichlet_values_frame.pack(side=tk.LEFT, padx=10)

        ttk.Label(dirichlet_values_frame, text="u(0,t) =", font=('Courier', 9)).pack(side=tk.LEFT, padx=2)
        self.left_bc_entry = ttk.Entry(dirichlet_values_frame, textvariable=self.left_bc, width=6)
        self.left_bc_entry.pack(side=tk.LEFT, padx=2)

        ttk.Label(dirichlet_values_frame, text="u(L,t) =", font=('Courier', 9)).pack(side=tk.LEFT, padx=2)
        self.right_bc_entry = ttk.Entry(dirichlet_values_frame, textvariable=self.right_bc, width=6)
        self.right_bc_entry.pack(side=tk.LEFT, padx=2)

        # Нейман
        neumann_frame = ttk.Frame(bc_frame)
        neumann_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(
            neumann_frame,
            text="Нейман:   ",
            variable=self.bc_type,
            value="neumann"
        ).pack(side=tk.LEFT)
        ttk.Label(neumann_frame, text=" ∂u/∂x(0,t) = 0,  ∂u/∂x(L,t) = 0", 
                  font=('Courier', 9), foreground='black').pack(side=tk.LEFT, padx=5)
        '''
        reflecting_frame = ttk.Frame(bc_frame)
        reflecting_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(
            reflecting_frame,
            text="Гибридные:",
            variable=self.bc_type,
            value="reflecting"
        ).pack(side=tk.LEFT)
        ttk.Label(reflecting_frame, text="зависят от от направления потока", 
                  font=('Courier', 9), foreground='black').pack(side=tk.LEFT, padx=5)
        '''
        # Функция для включения/отключения полей ввода
        def on_bc_change(*args):
            bc = self.bc_type.get()
            
            if bc == "dirichlet":
                self.left_bc_entry.config(state='normal')
                self.right_bc_entry.config(state='normal')
                
            elif bc == "neumann":
                self.left_bc_entry.config(state='disabled')
                self.right_bc_entry.config(state='disabled')
                
            elif bc == "reflecting":
                self.left_bc_entry.config(state='disabled')
                self.right_bc_entry.config(state='disabled')
                
                # Автоматические значения для отражающих
                self.left_bc.set("1.0")
                self.right_bc.set("0.0")
                

        self.bc_type.trace_add('write', on_bc_change)
        on_bc_change()  # начальная установка

        # ПАРАМЕТРЫ РАСЧЕТА
        params_frame = ttk.LabelFrame(parent, text="ПАРАМЕТРЫ РАСЧЕТА", padding="8")
        params_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Сетка параметров (две колонки)
        params_grid = ttk.Frame(params_frame)
        params_grid.pack(fill=tk.X)
        
        # Левая колонка
        left_col = ttk.Frame(params_grid)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Правая колонка
        right_col = ttk.Frame(params_grid)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Параметры в левой колонке
        params_left = [
            ("L (длина области):", self.L_var),
            ("n (число разбиений по х):", self.nx_var),
            ("a (скорость):", self.u_var),
            ("γ² (температуропроводность):", self.a_var)
        ]
        
        for i, (label, var) in enumerate(params_left):
            ttk.Label(left_col, text=label).pack(anchor=tk.W, pady=1)
            ttk.Entry(left_col, textvariable=var).pack(fill=tk.X, pady=1)
            
        # Параметры в правой колонке
        params_right = [
            ("T (время):", self.T_var),
            ("dt (шаг по времени):", self.dt_var),
            ("Схема:", self.scheme_var),
            ("Слои:", self.layers_var)
        ]
        
        for i, (label, var) in enumerate(params_right):
            ttk.Label(right_col, text=label).pack(anchor=tk.W, pady=1)
            
            if label == "Схема:":
                combo = ttk.Combobox(
                    right_col,
                    textvariable=var,
                    values=[
                        "Явная схема",
                        "Схема Кранка-Николсона",
                        "4-точечная схема против потока"
                    ],
                    state="readonly"
                )
                combo.pack(fill=tk.X, pady=1)
                
                def on_scheme_change(*args):
                    scheme = self.scheme_var.get()
    
                    if "Явная" in scheme:
                        self.dt_var.set("0.01")  
                    elif "Кранка-Николсона" in scheme:
                        self.dt_var.set("0.01") 
                    elif "4-точечная" in scheme:
                        self.dt_var.set("0.01")
                
                self.scheme_var.trace_add('write', on_scheme_change)
            else:
                ttk.Entry(right_col, textvariable=var).pack(fill=tk.X, pady=1)


        q_frame = ttk.Frame(parent)
        q_frame.pack(fill=tk.X, pady=(5, 0))

        ttk.Label(q_frame, text="q (4-точечная схема):", 
                  font=('Arial', 9)).pack(side=tk.LEFT, padx=2)
        ttk.Entry(q_frame, textvariable=self.q_var, width=8, 
                  font=('Arial', 9)).pack(side=tk.LEFT, padx=2)
        #ttk.Label(q_frame, text="(опт. ≈ 0.5)", 
                  #font=('Arial', 8), foreground='gray').pack(side=tk.LEFT, padx=2)

        # КНОПКИ УПРАВЛЕНИЯ
        buttons_frame = ttk.LabelFrame(parent, text="УПРАВЛЕНИЕ", padding="8")
        buttons_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Создаем стиль для кнопок
        style = ttk.Style()
        
        # Базовый стиль для всех кнопок
        base_font = (button_font_family, button_font_size, button_font_weight)
        
        style.configure('Custom.Action.TButton',
                       font=base_font,
                       background='#4CAF50',
                       foreground='black')
        
        style.configure('Custom.View.TButton',
                       font=base_font,
                       background='#2196F3',
                       foreground='black')
        
        style.configure('Custom.Normal.TButton',
                       font=base_font,
                       background='#f0f0f0',
                       foreground='black')
        
        # Разбиваем кнопки на ряды
        for row in range(0, len(button_list), buttons_per_row):
            row_frame = ttk.Frame(buttons_frame)
            row_frame.pack(fill=tk.X, pady=2)
            
            row_buttons = button_list[row:row + buttons_per_row]
            
            for text, command, btn_style in row_buttons:
                style_name = f'Custom.{btn_style}.TButton'
                
                ttk.Button(
                    row_frame, 
                    text=text, 
                    command=command, 
                    style=style_name,
                    width=button_width
                ).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        # УПРАВЛЕНИЕ СЛОЯМИ
        layers_frame = ttk.LabelFrame(parent, text="УПРАВЛЕНИЕ СЛОЯМИ", padding="8")
        layers_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        
        # Кнопки управления слоями
        layers_control = ttk.Frame(layers_frame)
        layers_control.pack(fill=tk.X, pady=(0, 5))
        
        # Стиль для кнопок слоев
        style.configure('Layers.TButton',
                       font=(button_font_family, layers_button_font_size),
                       background='#e0e0e0',
                       foreground='black')
        style.configure('Active.TButton',
                       font=(button_font_family, layers_button_font_size),
                       background='green',  
                       foreground='black',
                       relief='solid',
                       borderwidth=2,
                       focusthickness=0)
        style.configure('Inactive.TButton',
                       font=(button_font_family, layers_button_font_size),
                       background='grey',  
                       foreground='black',
                       relief='solid',
                       borderwidth=1,
                       focusthickness=0)
        
        ttk.Button(
            layers_control,
            text="Показать всё",
            command=self.select_all_layers,
            style='Layers.TButton',
            width=layers_button_width
        ).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        ttk.Button(
            layers_control,
            text="Скрыть всё",
            command=self.deselect_all_layers,
            style='Layers.TButton',
            width=layers_button_width
        ).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        
        # Область со скроллом для слоев
        self.setup_layers_scroll(layers_frame)

    def _get_boundary_description(self):
        """Формирует описание граничных условий для подписи на графике"""
        bc_type = self.bc_type.get()
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())
        
        if bc_type == "dirichlet":
            return f"ГУ: Дирихле, u(0,t)={left_val}, u(L,t)={right_val}"
        elif bc_type == "neumann":
            return f"ГУ: Нейман, ∂u/∂x(0,t)=0, ∂u/∂x(L,t)=0"
        elif bc_type == "reflecting":
            u_conv = float(self.u_var.get())
            if u_conv > 0:
                return f"ГУ: Отражающие (справа), u(0,t)={left_val}, ∂u/∂x(L,t)=0"
            elif u_conv < 0:
                return f"ГУ: Отражающие (слева), ∂u/∂x(0,t)=0, u(L,t)={right_val}"
            else:
                return f"ГУ: Отражающие (обе), ∂u/∂x=0 на границах"
        return ""

    def setup_layers_scroll(self, parent):
        """
        Настройка области прокрутки для слоев
        
        Параметры:
        ----------
        parent : ttk.Frame
            Родительский элемент
        """
        # Контейнер для скролла
        scroll_container = ttk.Frame(parent)
        scroll_container.pack(fill=tk.BOTH, expand=True)
        
        # Canvas для прокрутки
        self.layers_canvas = tk.Canvas(scroll_container, height=150, bg='#f0f0f0')
        scrollbar = ttk.Scrollbar(scroll_container, orient="vertical", command=self.layers_canvas.yview)
        
        # Фрейм для кнопок слоев
        self.layers_frame = ttk.Frame(self.layers_canvas)
        
        # Настройка canvas
        self.layers_canvas.create_window((0, 0), window=self.layers_frame, anchor="nw")
        self.layers_canvas.configure(yscrollcommand=scrollbar.set)
        
        # Размещение
        self.layers_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Обновление области прокрутки при изменении содержимого
        self.layers_frame.bind("<Configure>", self.on_frame_configure)
        
        # Привязка колесика мыши
        self.layers_canvas.bind("<MouseWheel>", self.on_mousewheel)
        
    def on_frame_configure(self, event):
        """Обновление области прокрутки"""
        self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))
        
    def on_mousewheel(self, event):
        """Обработка колесика мыши"""
        self.layers_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
    def setup_plot_panel(self, parent):
        """
        Настройка панели графиков с поддержкой масштабирования
        
        Параметры:
        ----------
        parent : ttk.Frame
            Родительский элемент для панели графиков
        """
        self.plot_frame = parent
        
        # Создание фигуры matplotlib
        self.fig = Figure(figsize=(10, 6.5), dpi=100, facecolor='white')
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        
        # Подключаем стандартные инструменты навигации matplotlib
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        
        # Создаем панель инструментов
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        
        # Размещаем панель инструментов над графиком
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        
        
        # Привязываем события мыши для дополнительного контроля
        self.canvas.mpl_connect('scroll_event', self.on_mouse_scroll)
        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_motion)
        
        # Переменные для перетаскивания
        self._drag_start = None
        self._drag_pan = False

    def on_mouse_scroll(self, event):
        """Обработка колесика мыши для масштабирования"""
        if event.inaxes is None:
            return
        
        ax = event.inaxes
        scale_factor = 1.2 if event.button == 'up' else 0.8
        
        # Получаем текущие границы
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        # Вычисляем новые границы с центром в точке курсора
        x_center = event.xdata
        y_center = event.ydata
        
        x_range = (xlim[1] - xlim[0]) / scale_factor
        y_range = (ylim[1] - ylim[0]) / scale_factor
        
        ax.set_xlim([x_center - x_range/2, x_center + x_range/2])
        ax.set_ylim([y_center - y_range/2, y_center + y_range/2])
        
        self.canvas.draw_idle()

    def on_mouse_press(self, event):
        """Обработка нажатия кнопки мыши"""
        if event.button == 1 and event.inaxes is not None:  # Левая кнопка
            self._drag_start = (event.xdata, event.ydata)
            self._drag_pan = True

    def on_mouse_release(self, event):
        """Обработка отпускания кнопки мыши"""
        if event.button == 1:
            self._drag_start = None
            self._drag_pan = False

    def on_mouse_motion(self, event):
        """Обработка движения мыши для перетаскивания"""
        if not self._drag_pan or self._drag_start is None or event.inaxes is None:
            return
        
        ax = event.inaxes
        
        # Вычисляем смещение
        dx = event.xdata - self._drag_start[0]
        dy = event.ydata - self._drag_start[1]
        
        # Получаем текущие границы
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        # Сдвигаем границы
        ax.set_xlim([xlim[0] - dx, xlim[1] - dx])
        ax.set_ylim([ylim[0] - dy, ylim[1] - dy])
        
        self.canvas.draw_idle()
        
    def validate_input(self):
        """
        Проверка корректности входных параметров
        
        Возвращает:
        -----------
        tuple
            Кортеж проверенных параметров (L, nx, u, a, T, dt, layers)
            
        Исключения:
        -----------
        ValueError
            При некорректных значениях параметров
        """
        try:
            L = float(self.L_var.get())
            nx = int(self.nx_var.get())
            u = float(self.u_var.get())
            a = float(self.a_var.get())
            T = float(self.T_var.get())
            dt = float(self.dt_var.get())
            
            # Проверка положительности
            if L <= 0:
                raise ValueError("Длина области должна быть положительной")
            if nx < 2:
                raise ValueError("Число участков должно быть не менее 2")
            if a <= 0:
                raise ValueError("Коэффициент диффузии γ² должен быть положительным")
            if T <= 0:
                raise ValueError("Время моделирования должно быть положительным")
            if dt <= 0:
                raise ValueError("Шаг по времени должен быть положительным")
                
            # Проверка параметров схем
            scheme = self.scheme_var.get()
            q = self.q_var.get()
            
            if "4-точечная" in scheme:
                if q <= 0:
                    raise ValueError("Параметр q должен быть положительным")
                
            # Проверка слоев
            layers_str = self.layers_var.get()
            layers = [int(x.strip()) for x in layers_str.split(',')]
            
            if not layers:
                raise ValueError("Не указаны слои для отображения")
                
            for layer in layers:
                if layer < 0:
                    raise ValueError(f"Номер слоя не может быть отрицательным: {layer}")

            # Вычисляем ожидаемое количество шагов по времени
            nt = int(T / dt) + 1
            max_layer = nt - 1 
            
            # Проверяем, существуют ли запрошенные слои
            valid_layers = []
            for layer in layers:
                if layer <= max_layer:
                    valid_layers.append(layer)
            
            if not valid_layers:
                raise ValueError("Нет корректных слоев для отображения")
            
            # Вычисляем число Куранта для информации
            dx = L / nx
            CFL = abs(u) * dt / dx
            
            return L, nx, u, a, T, dt, valid_layers, q, CFL
            
        except ValueError as e:
            if "could not convert" in str(e):
                raise ValueError("Неверный формат числовых данных")
            else:
                raise e
                
    def check_stability(self, scheme, u, a, dt, dx, delta=None):
        """
        Проверка устойчивости численной схемы
        
        Параметры:
        ----------
        scheme : str
            Название схемы
        a : float
            Скорость конвекции
        γ² : float
            Коэффициент диффузии
        dt : float
            Шаг по времени
        dx : float
            Шаг по пространству

            
        Возвращает:
        -----------
        tuple
            (is_stable, message, recommended_params)
        """
        s = a * dt / dx**2
        C = abs(u) * dt / dx
        R_cell = abs(u) * dx / a if a > 0 else float('inf')
        
        message = ""
        recommended = {}
        is_stable = True
        
        if "Явная" in scheme or "FTCS" in scheme:
            cfl_ok = (C <= 1)
            diff_ok = (s <= 0.5)
            
            if not cfl_ok and not diff_ok:
                is_stable = False
                message = "Явная схема неустойчива!"

            elif not cfl_ok:
                is_stable = False
                message = "Явная схема неустойчива!"
                
            elif not diff_ok:
                is_stable = False
                message = "Явная схема неустойчива!"
        
        elif "Кранка-Николсона" in scheme:

            if R_cell > 2:
                message = f"СХЕМА КРАНКА-НИКОЛСОНА: ВОЗМОЖНЫ ОСЦИЛЛЯЦИИ!\n\n"
        
        elif "4-точечная" in scheme:
            is_stable = True
            warnings_list = []
            
            # 1. Проверка фундаментальной устойчивости
            q = self.q_var.get()
            q_min = -3.0 / R_cell if R_cell > 0 else float('-inf')
            if q < q_min:
                warnings_list.append(f"• q = {q:.3f} < q_min = {q_min:.3f} (нарушение устойчивости!)")
                is_stable = False
            
            # 2. Проверка R_cell (монотонность)
            if R_cell > 2:
                warnings_list.append(f"• R_cell = {R_cell:.2f} > 2 (возможны осцилляции)")
            
            # 3. Проверка C (число Куранта)
            if C > 2:
                warnings_list.append(f"• C = {C:.2f} > 2 (возможны осцилляции)")
            
            # 4. Проверка оптимальности q
            # Для схемы против потока оптимальное q ≈ 0.5 (второй порядок)
            if q < 0.3 or q > 0.7:
                warnings_list.append(f"• q = {q:.3f} — рекомендуется q ≈ 0.5 для оптимальной точности")
                recommended['q'] = 0.5
            
            if warnings_list:
                if is_stable:
                    message = "ЧЕТЫРЕХТОЧЕЧНАЯ СХЕМА: ВОЗМОЖНЫ ОСЦИЛЛЯЦИИ!\n" + "\n".join(warnings_list)
                else:
                    message = "ЧЕТЫРЕХТОЧЕЧНАЯ СХЕМА: НЕУСТОЙЧИВА!\n" + "\n".join(warnings_list)
                    
        
        return is_stable, message, recommended

    def debug_boundary(self, step, bc_type):
        """Отладка граничных условий"""
        n = len(self.x) - 1
    
    def solve(self):
        """Решение уравнения конвекции-диффузии"""
        try:
            # Получение параметров
            L, nx, u, a, T, dt, layers_to_show, q, CFL = self.validate_input()
            
            # Расчет шага по пространству
            dx = L / nx
            nt = int(T / dt) + 1
            
            # параметры
            s = a * dt / dx**2           # диффузионное число
            C = abs(u) * dt / dx          # число Куранта
            R_cell = abs(u) * dx / a if a > 0 else float('inf')  # число Пекле ячейки

            C_num = abs(u) * dt / dx  # число Куранта
            optimal_q = 0.5 + 0.25 * (C_num**2)  # оптимальный q по формуле из книги
            
            # Получаем выбранную схему
            scheme = self.scheme_var.get()
            
            # Проверка устойчивости
            is_stable, stability_msg, recommendations = self.check_stability(scheme, u, a, dt, dx)
            
            # Если есть предупреждение, показываем его
            if stability_msg:
                response = messagebox.askyesno(
                    "Проверка устойчивости",
                    stability_msg + "\n\nПродолжить расчет с текущими параметрами?"
                )
                if not response:
                    return
                    

            
            # Создание сеток
            self.x = np.linspace(0, L, nx+1)  
            self.t = np.linspace(0, T, nt)
            
            # Инициализация поля температуры
            self.u = np.zeros((nx+1, nt))
            
            # Начальное условие - температурный фронт
            front_position = L / 4
            for i in range(nx+1):
                if self.x[i] <= front_position:
                    self.u[i, 0] = 1.0
                else:
                    self.u[i, 0] = 0.0

            # Получаем тип граничных условий ДО использования
            bc_type = self.bc_type.get()
            left_val = float(self.left_bc.get())
            right_val = float(self.right_bc.get())

            if bc_type == "dirichlet":
                self.u[0, 0] = left_val
                self.u[-1, 0] = right_val
                      
            
            # Решение в зависимости от выбранной схемы
            try:
                if "FTCS" in scheme:
                    self.ftcs_solution(u, a, dt, dx, nt)
                elif "Кранка-Николсона" in scheme and "4-точечная" not in scheme:
                    self.crank_nicolson_solution(u, a, dt, dx, nt)
                elif "4-точечная" in scheme:
                    self.four_point_solution(u, a, dt, dx, nt, q)
                else:
                    self.crank_nicolson_solution(u, a, dt, dx, nt)
            except Exception as e:
                messagebox.showerror(
                    "Ошибка расчета",
                    f"Произошла ошибка при численном решении:\n{str(e)}\n\n"
                    f"Попробуйте:\n"
                    f"• Уменьшить шаг по времени dt\n"
                    f"• Увеличить число участков сетки nx"
                )
                return

            # Расчет экстремумов
            self.calculate_extremes()
            
            # Создание кнопок слоев
            self.create_layer_buttons(layers_to_show)
            
            # Отображение результата
            self.show_2d()
            
            # Проверка на некорректные значения
            if np.any(np.isnan(self.u)) or np.any(np.isinf(self.u)):
                messagebox.showwarning(
                    "Предупреждение",
                    "Решение содержит некорректные значения (NaN или Inf).\n"
                    "Схема неустойчива при данных параметрах."
                )
            else:
                success_msg = f"Расчет завершен!\n"
                if "Crank" in scheme and R_cell > 2:
                    success_msg += f"R_cell = {R_cell:.2f} > 2 (возможны осцилляции)"
                    
                messagebox.showinfo("Успешно", success_msg)

            print(f"t = {self.t[-1]:.2f}")
            print(f"u(0) = {self.u[0, -1]:.6f}, u(L) = {self.u[-1, -1]:.6f}")
            print(f"max|du/dt| ≈ {np.max(np.abs(np.diff(self.u, axis=1))) / dt:.6f}")

            # Проверка стационарности
            du_dt_max = np.max(np.abs(self.u[:, -1] - self.u[:, -2])) / dt
            print(f"t = {self.t[-1]:.2f}")
            print(f"u(0) = {self.u[0, -1]:.6f}, u(L) = {self.u[-1, -1]:.6f}")
            print(f"max|du/dt| ≈ {du_dt_max:.6f}")
                
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при расчете:\n{str(e)}")
            
    def ftcs_solution(self, u, a, dt, dx, nt):
        """
        Решение по схеме FTCS (явная)
        """
        s = a * dt / dx**2  # диффузионное число
        C = u * dt / dx     # число Куранта со знаком
        n = len(self.x)
        
        bc_type = self.bc_type.get()
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())
        
        for j in range(nt - 1):
            # Создаем новый массив для следующего слоя
            u_new = np.zeros(n)
            
            # Расчет внутренних точек
            for i in range(1, n - 1):
                if u >= 0:
                    u_new[i] = (
                        self.u[i, j] +
                        s * (self.u[i-1, j] - 2*self.u[i, j] + self.u[i+1, j]) -
                        C * (self.u[i+1, j] - self.u[i-1, j]) / 2
                    )
                else:
                    u_new[i] = (
                        self.u[i, j] +
                        s * (self.u[i-1, j] - 2*self.u[i, j] + self.u[i+1, j]) +
                        C * (self.u[i+1, j] - self.u[i-1, j]) / 2
                    )
            
            # Применение граничных условий
            if bc_type == "dirichlet":
                u_new[0] = left_val
                u_new[-1] = right_val
                
            elif bc_type == "neumann":
                u_new[0] = u_new[1]      # левая граница = соседняя точка
                u_new[-1] = u_new[-2]     # правая граница = соседняя точка
                
            elif bc_type == "reflecting":
                if u > 0:  # волна направо
                    u_new[0] = left_val
                    u_new[-1] = u_new[-2]  # отражение справа
                elif u < 0:  # волна налево
                    u_new[0] = u_new[1]    # отражение слева
                    u_new[-1] = right_val
                else:  # u = 0 (нет конвекции)
                    u_new[0] = u_new[1]
                    u_new[-1] = u_new[-2]
            
            # Сохраняем новый слой
            self.u[:, j+1] = u_new

        
    def crank_nicolson_solution(self, u_conv, a, dt, dx, nt):
        """
        Решение по схеме Кранка-Николсона (неявная, 2-й порядок)
        ИСПРАВЛЕННАЯ ВЕРСИЯ
        """
        import numpy as np
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve

        
        s = a * dt / (2 * dx**2)  # диффузионное число для КН
        C = u_conv * dt / (4 * dx)  # число Куранта для КН 
        n = len(self.x)
        
        bc_type = self.bc_type.get()
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())
        
        for j in range(nt - 1):
            # Формируем трёхдиагональную матрицу
            main_diag = np.ones(n)
            lower_diag = np.zeros(n-1)
            upper_diag = np.zeros(n-1)
            rhs = np.zeros(n)
            
            # Внутренние точки
            for i in range(1, n-1):
                # Левая часть (u^{n+1})
                lower_diag[i-1] = -s - C      # u_{i-1}
                main_diag[i] = 1 + 2*s        # u_i
                upper_diag[i] = -s + C        # u_{i+1}
                
                # Правая часть (u^n)
                rhs[i] = ((s + C) * self.u[i-1, j] +
                          (1 - 2*s) * self.u[i, j] +
                          (s - C) * self.u[i+1, j])
            
            # Граничные условия
            if bc_type == "dirichlet":
                # Левая граница
                main_diag[0] = 1.0
                upper_diag[0] = 0.0
                rhs[0] = left_val
                
                # Правая граница
                main_diag[-1] = 1.0
                lower_diag[-1] = 0.0
                rhs[-1] = right_val
                
            elif bc_type == "neumann":
                
                main_diag[0] = 1.0 + 2.0*s
                upper_diag[0] = -2.0*s
                rhs[0] = (1.0 - 2.0*s) * self.u[0, j] + 2.0*s * self.u[1, j]
                
                # Правая граница (i=n-1)
                # u_n = u_{n-2}
                # D_x^2 u_{n-1} = (u_{n-2} - 2u_{n-1} + u_n)/dx^2 = (2u_{n-2} - 2u_{n-1})/dx^2
                # D_x u_{n-1} = (u_n - u_{n-2})/(2dx) = 0
                # => (1 + 2s)u_{n-1}^{n+1} - 2s*u_{n-2}^{n+1} = (1 - 2s)u_{n-1}^n + 2s*u_{n-2}^n
                
                main_diag[-1] = 1.0 + 2.0*s
                lower_diag[-1] = -2.0*s
                rhs[-1] = 2.0*s * self.u[-2, j] + (1.0 - 2.0*s) * self.u[-1, j]
                
            elif bc_type == "reflecting":
                if u_conv > 0:
                    # Левая - Дирихле
                    main_diag[0] = 1.0
                    upper_diag[0] = 0.0
                    rhs[0] = left_val
                    # Правая - Нейман
                    main_diag[-1] = 1.0
                    lower_diag[-1] = -1.0
                    rhs[-1] = 0.0
                elif u_conv < 0:
                    # Левая - Нейман
                    main_diag[0] = 1.0
                    upper_diag[0] = -1.0
                    rhs[0] = 0.0
                    # Правая - Дирихле
                    main_diag[-1] = 1.0
                    lower_diag[-1] = 0.0
                    rhs[-1] = right_val
                else:
                    # Обе - Нейман
                    main_diag[0] = 1.0
                    upper_diag[0] = -1.0
                    rhs[0] = 0.0
                    main_diag[-1] = 1.0
                    lower_diag[-1] = -1.0
                    rhs[-1] = 0.0
            
            # Решаем систему
            A = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1])
            self.u[:, j+1] = spsolve(A.tocsr(), rhs)

    def solve_four_diagonal_downwind(self, a, b, c, d, f, n):
        """
        Решение четырехдиагональной системы методом прогонки для случая u < 0.
        Шаблон: b[i]*u[i-1] + c[i]*u[i] + d[i]*u[i+1] + a[i]*u[i+2] = f[i]
        """
        # Прямая прогонка (преобразование к трехдиагональному виду)
        alpha = np.zeros(n)  # коэффициент при u[i+1]
        beta = np.zeros(n)   # коэффициент при u[i+2]
        gamma = np.zeros(n)  # правая часть
        
        # Начальные значения для i=0
        denom = c[0]
        if abs(denom) < 1e-12:
            denom = 1e-12
        alpha[0] = -d[0] / denom
        beta[0] = -a[0] / denom
        gamma[0] = f[0] / denom
        
        # i=1
        denom = c[1] + b[1] * alpha[0]
        if abs(denom) < 1e-12:
            denom = 1e-12
        alpha[1] = -(d[1] + b[1] * beta[0]) / denom
        beta[1] = -a[1] / denom
        gamma[1] = (f[1] - b[1] * gamma[0]) / denom
        
        # Прямой ход для i от 2 до n-1
        for i in range(2, n):
            denom = c[i] + b[i] * alpha[i-1] + a[i-2] * beta[i-2] 

            
            if i < n-1:
                denom = c[i] + b[i] * alpha[i-1] + (a[i-2] if i >= 2 else 0) * beta[i-2]
                if abs(denom) < 1e-12:
                    denom = 1e-12 * np.sign(denom) if denom != 0 else 1e-12
                
                alpha[i] = -(d[i] + b[i] * beta[i-1]) / denom
                beta[i] = -a[i] / denom
                gamma[i] = (f[i] - b[i] * gamma[i-1] - (a[i-2] if i >= 2 else 0) * gamma[i-2]) / denom
            else: # Последняя точка i=n-1
                denom = c[i] + b[i] * alpha[i-1] + (a[i-2] if i >= 2 else 0) * beta[i-2]
                if abs(denom) < 1e-12:
                    denom = 1e-12 * np.sign(denom) if denom != 0 else 1e-12
                alpha[i] = 0
                beta[i] = 0
                gamma[i] = (f[i] - b[i] * gamma[i-1] - (a[i-2] if i >= 2 else 0) * gamma[i-2]) / denom

        # Обратный ход
        u = np.zeros(n)
        u[n-1] = gamma[n-1]
        if n > 1:
            u[n-2] = alpha[n-2] * u[n-1] + gamma[n-2]
        for i in range(n-3, -1, -1):
            u[i] = alpha[i] * u[i+1] + beta[i] * u[i+2] + gamma[i]
            
        return u


    def four_point_solution(self, u_conv, a, dt, dx, nt, q):
        """
        4-точечная схема против потока — ИСПРАВЛЕННАЯ ВЕРСИЯ
        """
        n = len(self.x)
        
        # Безразмерные параметры
        C = u_conv * dt / dx          # число Куранта
        s = a * dt / (dx * dx)        # диффузионное число
        
        bc_type = self.bc_type.get()
        left_val = float(self.left_bc.get())
        right_val = float(self.right_bc.get())

        for j in range(nt - 1):
            # Массивы для 4-диагональной матрицы
            a_arr = np.zeros(n)
            b_arr = np.zeros(n)
            c_arr = np.zeros(n)
            d_arr = np.zeros(n)
            f_arr = np.zeros(n)
            
            if u_conv >= 0:  # поток слева направо
                
                q3 = q / 3.0
                C = u_conv * dt / dx  
                C_half = 0.5 * C

                for i in range(2, n-1):
                    a_arr[i] = C_half * q3                             # u_{i-2}
                    b_arr[i] = C_half * (-0.5 - q) - s/2               # u_{i-1}
                    c_arr[i] = 1.0 + C_half * q + s                    # u_i
                    d_arr[i] = C_half * (0.5 - q3) - s/2               # u_{i+1}
                    
                    f_arr[i] = (-C_half * q3) * self.u[i-2, j] + \
                               (C_half * (0.5 + q) + s/2) * self.u[i-1, j] + \
                               (1.0 - C_half * q - s) * self.u[i, j] + \
                               (C_half * (q3 - 0.5) + s/2) * self.u[i+1, j]
                
                # Точка i=1 (использует граничное условие для u[0])
                a_arr[1] = 0.0
                c_arr[1] = 1.0 + q * C + s
                d_arr[1] = -s/2

                if bc_type == "dirichlet":
                    b_arr[1] = 0.0
                    u0_val = left_val
                    f_arr[1] = ((1-q) * C + s/2) * u0_val + (1.0 - (1-q) * C - s) * self.u[1, j] + (s/2) * self.u[2, j] + (q * C + s/2) * u0_val
                else:
                    b_arr[1] = -q * C - s/2
                    f_arr[1] = ((1-q) * C + s/2) * self.u[0, j] + (1.0 - (1-q) * C - s) * self.u[1, j] + (s/2) * self.u[2, j]
                        
                # Точка i=0 (левая граница)
                if bc_type == "dirichlet":
                    a_arr[0] = 0.0
                    b_arr[0] = 0.0
                    c_arr[0] = 1.0
                    d_arr[0] = 0.0
                    f_arr[0] = left_val
                elif bc_type == "neumann":
                    
                    a_arr[0] = 0.0
                    b_arr[0] = 0.0
                    c_arr[0] = 1.0
                    d_arr[0] = -1.0
                    f_arr[0] = 0.0
                elif bc_type == "reflecting":
                    if u_conv > 0:
                        
                        a_arr[0] = 0.0
                        b_arr[0] = 0.0
                        c_arr[0] = 1.0
                        d_arr[0] = 0.0
                        f_arr[0] = left_val
                    else:
                        
                        a_arr[0] = 0.0
                        b_arr[0] = 0.0
                        c_arr[0] = 1.0
                        d_arr[0] = -1.0
                        f_arr[0] = 0.0
                
                if bc_type == "dirichlet":
                    a_arr[n-1] = 0.0
                    b_arr[n-1] = 0.0
                    c_arr[n-1] = 1.0
                    d_arr[n-1] = 0.0
                    f_arr[n-1] = right_val
                elif bc_type == "neumann":
                    a_arr[n-1] = 0.0 
                    b_arr[n-1] = -1.0
                    c_arr[n-1] = 1.0
                    d_arr[n-1] = 0.0
                    f_arr[n-1] = 0.0
                elif bc_type == "reflecting":
                    if u_conv > 0:
                        b_arr[n-1] = -1.0
                        c_arr[n-1] = 1.0
                        d_arr[n-1] = 0.0
                        f_arr[n-1] = 0.0
                    else:
                        c_arr[n-1] = 1.0
                        d_arr[n-1] = 0.0
                        f_arr[n-1] = right_val
                else:
                    c_arr[n-1] = 1.0
                    d_arr[n-1] = 0.0
                    f_arr[n-1] = self.u[n-1, j]
                
                # Точка i=n-2 (предграничная)
                a_arr[n-2] = 0.0
                b_arr[n-2] = -q * C - s/2
                c_arr[n-2] = 1.0 + q * C + s

                if bc_type == "dirichlet":
                    f_arr[n-2] = ((1-q) * C + s/2) * self.u[n-3, j] + \
                                 (1.0 - (1-q) * C - s) * self.u[n-2, j] + \
                                 (s/2) * self.u[n-1, j] + \
                                 (s/2) * right_val  
                else:
                    d_arr[n-2] = -s/2
                    f_arr[n-2] = ((1-q) * C + s/2) * self.u[n-3, j] + \
                                 (1.0 - (1-q) * C - s) * self.u[n-2, j] + \
                                 (s/2) * self.u[n-1, j]
                
                # Решаем систему
                u0_known = left_val if bc_type == "dirichlet" else None
                un_known = right_val if bc_type == "dirichlet" else None
                self.u[:, j+1] = self.solve_four_diagonal(a_arr, b_arr, c_arr, d_arr, f_arr, n, u0_known, un_known)
                
                # Проверка на выход за физические пределы
                u_max = np.max(self.u[:, j+1])
                u_min = np.min(self.u[:, j+1])
                if u_max > 1.0 + 1e-8 or u_min < -1e-8:
                    if j == 0 or (u_max > 1.1 or u_min < -0.1):
                        print(f"Выход за [0,1] на шаге {j+1}: max={u_max:.6f}, min={u_min:.6f}")
                        
            else:  # u_conv < 0 — поток справа налево
                
                u_rev = np.flip(self.u[:, j])
                
                # Сохраняем и меняем ГУ
                orig_left = self.left_bc.get()
                orig_right = self.right_bc.get()
                self.left_bc.set(str(right_val))
                self.right_bc.set(str(left_val))
                
                self.u[:, j] = u_rev
                self.four_point_solution(-u_conv, a, dt, dx, 2, q)
                
                # Отражаем результат обратно
                self.u[:, j+1] = np.flip(self.u[:, j+1])
                
                # Восстанавливаем
                self.u[:, j] = np.flip(u_rev)
                self.left_bc.set(orig_left)
                self.right_bc.set(orig_right)


    def solve_four_diagonal(self, a, b, c, d, f, n, u0_known=None, un_known=None):
        """
        Прогонка для 4-диагональной системы в обозначениях кода.
        Уравнение: a[i]*u[i-2] + b[i]*u[i-1] + c[i]*u[i] + d[i]*u[i+1] = f[i]
        (c[i] здесь БЕЗ минуса, в отличие от текста)
        """
        alpha = np.zeros(n)
        beta = np.zeros(n)
        
        # Прямой ход
        # i = 0
        denom = c[0]
        if abs(denom) < 1e-15:
            denom = 1e-15
        alpha[0] = -d[0] / denom if n > 1 else 0.0
        beta[0] = f[0] / denom
        
        # i = 1
        if n > 1:
            denom = c[1] + b[1] * alpha[0]
            if abs(denom) < 1e-15:
                denom = 1e-15
            alpha[1] = -d[1] / denom if n > 2 else 0.0
            beta[1] = (f[1] - b[1] * beta[0]) / denom
        
        # i = 2..n-1
        for i in range(2, n):
            if i < n - 1:
                denom = c[i] + b[i] * alpha[i-1] + a[i] * alpha[i-2] * alpha[i-1]
                
                denom = c[i] + b[i] * alpha[i-1] + a[i] * alpha[i-2]
                if abs(denom) < 1e-15:
                    denom = 1e-15
                alpha[i] = -d[i] / denom
                beta[i] = (f[i] - b[i] * beta[i-1] - a[i] * beta[i-2]) / denom
            else:
                # i = n-1
                denom = c[i] + b[i] * alpha[i-1] + (a[i] * alpha[i-2] if i >= 2 else 0.0)
                if abs(denom) < 1e-15:
                    denom = 1e-15
                alpha[i] = 0.0
                beta[i] = (f[i] - b[i] * beta[i-1] - (a[i] * beta[i-2] if i >= 2 else 0.0)) / denom
        
        # Обратный ход
        u = np.zeros(n)
        
        if un_known is not None:
            u[n-1] = un_known
        else:
            u[n-1] = beta[n-1]
        
        if n > 1:
            u[n-2] = alpha[n-2] * u[n-1] + beta[n-2]
        
        for i in range(n-3, -1, -1):
            u[i] = alpha[i] * u[i+1] + beta[i]
        
        if u0_known is not None:
            u[0] = u0_known
        
        return u
        
    def calculate_extremes(self):
        """Расчет экстремумов решения по времени"""
        self.u_min_per_time = np.min(self.u, axis=0)
        self.u_max_per_time = np.max(self.u, axis=0)
        self.x_min_indices = np.argmin(self.u, axis=0)
        self.x_max_indices = np.argmax(self.u, axis=0)
        
    def create_layer_buttons(self, layers):
        """
        Создание кнопок для выбора слоев
        
        Параметры:
        ----------
        layers : list
            Список номеров слоев для отображения
        """
        # Очистка старых кнопок
        for widget in self.layers_frame.winfo_children():
            widget.destroy()
        self.layer_buttons = []
        
        # Выбор активных слоев
        self.selected_layers = set()
        
        for i, layer in enumerate(layers):
            if 0 <= layer < len(self.t):
                if i < 20:  # Первые 10 слоев активны по умолчанию
                    self.selected_layers.add(layer)
                    style = 'Active.TButton'
                    prefix = "●"
                else:
                    style = 'Inactive.TButton'
                    prefix = "○"
                    
                btn = ttk.Button(
                    self.layers_frame,
                    text=f"{prefix} Слой {layer} (t={self.t[layer]:.2f})",
                    command=lambda l=layer: self.toggle_layer(l),
                    style=style
                )
                btn.pack(fill=tk.X, pady=1)
                self.layer_buttons.append(btn)
                
        # Обновление области прокрутки
        self.layers_frame.update_idletasks()
        self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))
        
    def toggle_layer(self, layer):
        """
        Переключение видимости слоя
        
        Параметры:
        ----------
        layer : int
            Номер слоя
        """
        if layer in self.selected_layers:
            self.selected_layers.remove(layer)
            # Меняем стиль кнопки на неактивный
            for btn in self.layer_buttons:
                if f"Слой {layer}" in btn.cget('text'):
                    btn.config(style='Inactive.TButton')
                    # Меняем текст, убирая закрашенный кружок
                    current_text = btn.cget('text')
                    new_text = current_text.replace('●', '○')
                    btn.config(text=new_text)
                    break
        else:
            self.selected_layers.add(layer)
            # Меняем стиль кнопки на активный
            for btn in self.layer_buttons:
                if f"Слой {layer}" in btn.cget('text'):
                    btn.config(style='Active.TButton')
                    # Меняем текст, добавляя закрашенный кружок
                    current_text = btn.cget('text')
                    new_text = current_text.replace('○', '●')
                    btn.config(text=new_text)
                    break
        
        # Обновление отображения
        if self.current_view == "2D":
            self.show_2d()
        elif self.current_view == "3D":
            self.show_3d()
        elif self.current_view == "HEATMAP":
            self.show_heatmap()
            
    def select_all_layers(self):
        """Выбор всех слоев"""
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        self.selected_layers = set(l for l in layers if 0 <= l < len(self.t))
        
        # Обновляем стили кнопок
        for btn in self.layer_buttons:
            btn.config(style='Active.TButton')
            current_text = btn.cget('text')
            new_text = current_text.replace('○', '●')
            btn.config(text=new_text)
        
        if self.current_view == "2D":
            self.show_2d()
        elif self.current_view == "3D":
            self.show_3d()
            
    def deselect_all_layers(self):
        """Снятие выбора со всех слоев"""
        self.selected_layers.clear()
        
        # Обновляем стили кнопок
        for btn in self.layer_buttons:
            btn.config(style='Inactive.TButton')
            current_text = btn.cget('text')
            new_text = current_text.replace('●', '○')
            btn.config(text=new_text)
        
        if self.current_view == "2D":
            self.show_2d()
        elif self.current_view == "3D":
            self.show_3d()
            

    def show_2d(self):
        """Отображение 2D графика с кэшированием и аналитическим стационарным решением"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "2D"
        
        # Проверяем валидность кэша
        current_hash = self.get_params_hash()
        current_layers = tuple(sorted(self.selected_layers))
        
        if (self.plot_cache['2D'] is not None and 
            self.cache_valid and 
            self.last_params_hash == current_hash and
            hasattr(self, '_cached_layers') and 
            self._cached_layers == current_layers):
            # Восстанавливаем из кэша
            self.fig.clear()
            self.fig = self.plot_cache['2D']
            self.canvas.draw()
            return
        
        # Очищаем фигуру
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_xlabel('Длина стержня', fontsize=12)
        ax.set_ylabel('Температура u(x,t)', fontsize=12)
        
        # Получаем название схемы для заголовка
        scheme = self.scheme_var.get()
        ax.set_title(f'{scheme}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
        
        #  ДОБАВЛЯЕМ АНАЛИТИЧЕСКОЕ СТАЦИОНАРНОЕ РЕШЕНИЕ 
        x_smooth = np.linspace(0, float(self.L_var.get()), 500)
        u_analytical = self.analytical_steady_state(x_smooth)
        ax.plot(x_smooth, u_analytical, 'k--', linewidth=2.5, 
                label='Аналитическое стационарное решение', 
                zorder=5, alpha=0.8)
        
        
        # Получение списка слоев
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        colors = plt.cm.tab10(np.linspace(0, 1, len(layers)))
        
        layers_displayed = False
        
        # Строим только активные слои
        for idx, layer in enumerate(layers):
            if 0 <= layer < len(self.t):
                if layer in self.selected_layers:
                    ax.plot(
                        self.x,
                        self.u[:, layer],
                        color=colors[idx],
                        linewidth=2,
                        label=f't = {self.t[layer]:.2f}',
                        zorder=10,
                        rasterized=True
                    )
                    layers_displayed = True
        
        # Добавляем начальное условие
        ax.plot(self.x, self.u[:, 0], 'r--', linewidth=1, 
                label=f'Начальное условие (t=0)', zorder=20, rasterized=True)
        
        if layers_displayed:
            all_values = []
            for layer in self.selected_layers:
                if layer < len(self.t):
                    layer_data = self.u[:, layer]
                    if not np.any(np.isnan(layer_data)) and not np.any(np.isinf(layer_data)) and np.max(np.abs(layer_data)) <= 100:
                        all_values.extend(layer_data)
            
            if all_values:
                y_min = max(-0.05, np.min(all_values) - 0.1)
                y_max = min(1.05, np.max(all_values) + 0.1)
                ax.set_ylim([y_min, y_max])
        
        if self.selected_layers and layers_displayed:
            ax.legend(loc='best', fontsize=9)
        
        self.fig.tight_layout()
        
        # Сохраняем в кэш
        self.plot_cache['2D'] = self.fig
        self.cache_valid = True
        self.last_params_hash = current_hash
        self._cached_layers = current_layers
        
        self.canvas.draw()
        
    def show_3d(self):
        """Отображение 3D графика"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "3D"
        self.fig.clear()
        
        # Создание 3D подграфика
        ax = self.fig.add_subplot(111, projection='3d')
        
        # Прореживание данных для производительности
        step_x = max(1, len(self.x) // 50)
        step_t = max(1, len(self.t) // 50)
        
        X = self.x[::step_x]
        T = self.t[::step_t]
        U = self.u[::step_x, ::step_t]
        
        # Создание сетки
        X_grid, T_grid = np.meshgrid(X, T)
        U_grid = U.T
        
        # Построение поверхности
        surf = ax.plot_surface(
            X_grid,
            T_grid,
            U_grid,
            cmap='plasma',
            alpha=0.6,
            linewidth=0,
            antialiased=True
        )
        
        # Добавление цветовой шкалы
        self.fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Температура')
        
        # Линии для выбранных слоев
        layers = [int(x.strip()) for x in self.layers_var.get().split(',')]
        colors = plt.cm.tab10(np.linspace(0, 1, len(layers)))
        
        for idx, layer in enumerate(layers):
            if layer in self.selected_layers and 0 <= layer < len(self.t):
                ax.plot(
                    self.x,
                    [self.t[layer]] * len(self.x),
                    self.u[:, layer],
                    color=colors[idx],
                    linewidth=2,
                    label=f't = {self.t[layer]:.2f}'
                )

        # Выделяем начальное условие жирной красной линией
        ax.plot(self.x, [0] * len(self.x), self.u[:, 0], 
                'r-', linewidth=1, label='Начальное условие (t=0)')
    
        # Настройка осей
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('t', fontsize=10)
        ax.set_zlabel('T(x,t)', fontsize=10)
        
        # Получаем название схемы для заголовка
        scheme = self.scheme_var.get()
        if "4-точечная" in scheme:
            q = self.q_var.get()
            scheme_title = f"{scheme}"
        else:
            scheme_title = scheme
            
        ax.set_title(
            f'3D визуализация конвекции\n{scheme_title}',
            fontsize=12,
            fontweight='bold'
        )
        
        # Легенда
        if self.selected_layers:
            ax.legend(loc='upper left', bbox_to_anchor=(0, 1), fontsize=8)
        
        # Угол обзора
        ax.view_init(elev=25, azim=-60)
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def show_heatmap(self):
        """Отображение тепловой карты"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "HEATMAP"
        self.fig.clear()
        
        ax = self.fig.add_subplot(111)
        
        # Построение тепловой карты
        im = ax.imshow(
            self.u.T,
            aspect='auto',
            extent=[self.x[0], self.x[-1], self.t[0], self.t[-1]],
            cmap='hot',
            origin='lower',
            interpolation='bilinear'
        )
        
        # Цветовая шкала
        cbar = self.fig.colorbar(im, ax=ax)
        cbar.set_label('Температура u(x,t)', fontsize=10)
        
        # Отметка выбранных слоев
        for layer in self.selected_layers:
            if 0 <= layer < len(self.t):
                ax.axhline(
                    y=self.t[layer],
                    color='cyan',
                    linestyle='--',
                    alpha=0.5,
                    linewidth=1
                )
                
        # Настройка осей
        ax.set_xlabel('Координата x', fontsize=12)
        ax.set_ylabel('Время t', fontsize=12)
        
        # Получаем название схемы для заголовка
        scheme = self.scheme_var.get()
        if "4-точечная" in scheme:
            q = self.q_var.get()
            scheme_title = f"{scheme}"
        else:
            scheme_title = scheme
            
        ax.set_title(
            f'Тепловая карта конвекции фронта\n{scheme_title}',
            fontsize=14,
            fontweight='bold'
        )
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def show_minmax_plot(self):
        """Отображение графика минимумов и максимумов"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "MINMAX"
        self.fig.clear()
        
        ax = self.fig.add_subplot(111)
        
        # Построение графиков
        ax.plot(self.t, self.u_min_per_time, 'b-', linewidth=2, label='Минимум')
        ax.plot(self.t, self.u_max_per_time, 'r-', linewidth=2, label='Максимум')
        
        # Заливка области между минимумом и максимумом
        ax.fill_between(
            self.t,
            self.u_min_per_time,
            self.u_max_per_time,
            alpha=0.2,
            color='green',
            label='Диапазон'
        )
        
        # Глобальные экстремумы
        global_min = np.min(self.u_min_per_time)
        global_max = np.max(self.u_max_per_time)
        t_min = self.t[np.argmin(self.u_min_per_time)]
        t_max = self.t[np.argmax(self.u_max_per_time)]
        
        ax.plot(t_min, global_min, 'bo', markersize=10, label=f'Глобальный мин: {global_min:.3f}')
        ax.plot(t_max, global_max, 'ro', markersize=10, label=f'Глобальный макс: {global_max:.3f}')
        
        # Настройка осей
        ax.set_xlabel('Время t', fontsize=12)
        ax.set_ylabel('Температура', fontsize=12)
        
        # Получаем название схемы для заголовка
        scheme = self.scheme_var.get()
        if "4-точечная" in scheme:
            q = self.q_var.get()
            scheme_title = f"{scheme}"
        else:
            scheme_title = scheme
            
        ax.set_title(
            f'Экстремумы температуры во времени\n{scheme_title}',
            fontsize=14,
            fontweight='bold'
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def save_current_plot_data(self):
        """Сохранение данных текущего графика с выбором слоев"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения!")
            return
        
        # Создаем диалог выбора режима
        choice_window = tk.Toplevel(self.root)
        choice_window.title("Выбор режима сохранения")
        choice_window.geometry("400x200")
        choice_window.transient(self.root)
        choice_window.grab_set()
        self.center_child_window(choice_window, 400, 200)
        
        main_frame = ttk.Frame(choice_window, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, 
                 text="Выберите режим сохранения:",
                 font=('Arial', 11, 'bold')).pack(pady=(0, 15))
        
        choice_var = tk.StringVar(value="all")
        
        ttk.Radiobutton(main_frame, 
                       text="Все доступные слои",
                       variable=choice_var,
                       value="all").pack(anchor=tk.W, pady=5)
        
        ttk.Radiobutton(main_frame, 
                       text="Только выбранные слои",
                       variable=choice_var,
                       value="selected").pack(anchor=tk.W, pady=5)
        
        if self.selected_layers:
            layers_list = sorted(list(self.selected_layers))[:5]
            layers_str = ', '.join([str(l) for l in layers_list])
            info_text = f"Выбрано слоёв: {len(self.selected_layers)} ({layers_str}...)"
        else:
            info_text = "Нет выбранных слоёв"
        
        ttk.Label(main_frame, 
                 text=info_text,
                 font=('Arial', 9),
                 foreground='blue' if self.selected_layers else 'gray').pack(pady=10)
        
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        def on_ok():
            choice_window.destroy()
            self._save_with_choice(choice_var.get())
        
        ttk.Button(button_frame, text="OK", command=on_ok, width=10).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="Отмена", command=choice_window.destroy, width=10).pack(side=tk.RIGHT, padx=5)

    def _save_with_choice(self, choice):
        """Внутренняя функция сохранения с выбранным режимом"""
        try:
            # Диалог выбора файла
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[
                    ("Текстовые файлы", "*.txt"),
                    ("CSV файлы", "*.csv"),
                    ("Все файлы", "*.*")
                ],
                initialfile=f"data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            )
            
            if not filename:
                return
            
            # Определяем, какие слои сохранять
            if choice == "all":
                layers_to_save = range(len(self.t))
                mode_text = "ВСЕ СЛОИ"
            else:
                layers_to_save = sorted(list(self.selected_layers))
                mode_text = "ТОЛЬКО ВЫБРАННЫЕ СЛОИ"
            
            # Сохранение данных
            with open(filename, 'w', encoding='utf-8') as f:
                # Заголовок
                f.write("=" * 80 + "\n")
                f.write("РЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ КОНВЕКЦИИ ТЕМПЕРАТУРНОГО ФРОНТА\n")
                f.write("=" * 80 + "\n\n")
                
                # Параметры расчета
                f.write("ПАРАМЕТРЫ РАСЧЕТА:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Длина области L: {self.L_var.get()}\n")
                f.write(f"Число участков nx: {self.nx_var.get()}\n")
                f.write(f"Скорость a: {self.u_var.get()}\n")
                f.write(f"Температуропроводность γ²: {self.a_var.get()}\n")
                f.write(f"Время T: {self.T_var.get()}\n")
                f.write(f"Шаг по времени dt: {self.dt_var.get()}\n")
                f.write(f"Схема: {self.scheme_var.get()}\n")
                
                if "4-точечная" in self.scheme_var.get():
                    f.write(f"")
                
                f.write(f"Граничные условия: {self.bc_type.get()}\n")
                f.write(f"Левая граница: {self.left_bc.get()}\n")
                f.write(f"Правая граница: {self.right_bc.get()}\n")
                f.write(f"Режим сохранения: {mode_text}\n\n")
                
                # Данные по слоям
                f.write("ДАННЫЕ ПО СЛОЯМ:\n")
                f.write("-" * 80 + "\n")
                
                for layer in layers_to_save:
                    if 0 <= layer < len(self.t):
                        f.write(f"\nСлой {layer}: t = {self.t[layer]:.6f}\n")
                        f.write(" " * 4 + "x" + " " * 12 + "T(x,t)\n")
                        f.write(" " * 4 + "-" * 25 + "\n")
                        
                        for i in range(len(self.x)):
                            f.write(f"  {self.x[i]:10.6f}  {self.u[i, layer]:15.8f}\n")
                
                f.write("\n" + "=" * 80 + "\n")
                f.write(f"Сохранено слоёв: {len(layers_to_save)}\n")
            
            messagebox.showinfo("Успех", f"Данные сохранены в файл:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")
                
    def center_child_window(self, window, width, height):
        """
        Центрирование дочернего окна относительно родительского
        
        Параметры:
        ----------
        window : tk.Toplevel
            Дочернее окно
        width : int
            Ширина окна
        height : int
            Высота окна
        """
        parent_x = self.root.winfo_x()
        parent_y = self.root.winfo_y()
        parent_width = self.root.winfo_width()
        parent_height = self.root.winfo_height()
        
        x = parent_x + (parent_width - width) // 2
        y = parent_y + (parent_height - height) // 2
        
        window.geometry(f"{width}x{height}+{x}+{y}")
        
    def show_help(self):
            """Отображение окна справки"""
            help_window = tk.Toplevel(self.root)
            help_window.title("Справка по программе")
            help_window.geometry("800x700")
            self.center_child_window(help_window, 800, 700)
            
            # Текстовое поле с прокруткой
            text_frame = ttk.Frame(help_window)
            text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            text_widget = tk.Text(
                text_frame,
                wrap=tk.WORD,
                font=('Courier New', 10),
                bg='#f8f9fa',
                padx=15,
                pady=15
            )
            scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text_widget.yview)
            text_widget.configure(yscrollcommand=scrollbar.set)
            
            text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            
            help_text = """
        СПРАВКА О ЗАДАЧЕ И ПРОГРАММЕ

        Программа предназначена для численного моделирования процесса распространения тепла в стержне
        с учетом конвекции (перенос тепла движущейся средой) и диффузии (теплопроводность). 

                                        ПОСТАНОВКА ЗАДАЧИ

        Основное уравнение:
        ∂u/∂t + a·∂u/∂x - γ²·∂²u/∂x² = 0

        где:
        • u(x,t) - температура в точке x в момент времени t
        • a - скорость конвекции (может быть положительной или отрицательной)
        • γ² - коэффициент температуропроводности

        ГЕОМЕТРИЧЕСКАЯ ПОСТАНОВКА:
        • Стержень длиной L (x ∈ [0, L])
        • Время изменяется от 0 до T (t ∈ [0, T])

        НАЧАЛЬНОЕ УСЛОВИЕ:
        • В начальный момент времени (t=0) температура распределена следующим образом:

          u(x,0) = 1.0, x ≤ L/4
          u(x,0) = 0.0, x > L/4
          
          Это моделирует температурный фронт — горячая область в левой части стержня, холодная справа

        ГРАНИЧНЫЕ УСЛОВИЯ:

        1. Дирихле
           • u(0,t) = 1.0  (постоянная температура на левом конце)
           • u(L,t) = 0.0  (постоянная температура на правом конце)
           Границы являются источниками или стоками тепла
           
        2. Нейман
           • ∂u/∂x(0,t) = 0  (нулевой тепловой поток через левую границу)
           • ∂u/∂x(L,t) = 0  (нулевой тепловой поток через правую границу)
           Границы не обмениваются теплом с внешней средой
           
        3. Гибридные
             
           ------------------------------------------------------------
           | Направление | Левая граница (x=0) | Правая граница (x=L) |
           ------------------------------------------------------------
           |  Вправо     | Дирихле:            | Нейман:              |
           |  (a > 0)    | u(0,t) = 1.0        | ∂u/∂x = 0            |
           ------------------------------------------------------------
           |  Влево      | Нейман:             | Дирихле:             |
           |  (a < 0)    | ∂u/∂x = 0           | u(L,t) = 0.0         |
           ------------------------------------------------------------
           |  Нет потока | Нейман:             | Нейман:              |
           |  (a = 0)    | ∂u/∂x = 0           | ∂u/∂x = 0            |
           ------------------------------------------------------------

                                            ЧИСЛЕННЫЕ МЕТОДЫ

        ОБОЗНАЧЕНИЯ:
        • dx - шаг по пространству: dx = L/n
        • dt - шаг по времени

        1. ЯВНАЯ СХЕМА FTCS (Forward Time Central Space):
           
           Свойства:
           • Условно устойчива
           • Условие устойчивости: (C_d)² ≤ 2·s_d ≤ 1
           • Первый порядок по времени, второй по пространству

        2. СХЕМА КРАНКА-НИКОЛСОНА (2-й порядок точности):
           
           Свойства:
           • Безусловно устойчива
           • Второй порядок точности по времени и пространству
           • Для отсутствия осцилляций рекомендуется R_cell = |a|·dx/γ² ≤ 2

        3. ЧЕТЫРЕХТОЧЕЧНАЯ СХЕМА ПРОТИВ ПОТОКА:
           
           Свойства:
           • Безусловно устойчива
           • Второй порядок точности по пространству для гладких решений
           • Аппроксимация конвективного члена против потока улучшает устойчивость
           • Меньше осцилляций при больших числах Пекле по сравнению со схемой Кранка-Николсона

        БЕЗРАЗМЕРНЫЕ ПАРАМЕТРЫ:

        1. Число Куранта: CFL = |a|·dt/dx
           Характеризует, на сколько ячеек перемещается фронт за один шаг по времени

        2. Диффузионное число: s = γ²·dt/dx²
           Характеризует соотношение диффузионного и конвективного переноса

        3. Число Пекле ячейки: R_cell = |a|·dx/γ²
           Определяет соотношение конвективного и диффузионного переноса на масштабе ячейки
           • R_cell < 2 - диффузия доминирует, решение гладкое
           • R_cell > 2 - конвекция доминирует, возможны осцилляции

                                            ИНСТРУКЦИЯ ПОЛЬЗОВАТЕЛЯ

        ОСНОВНЫЕ КНОПКИ УПРАВЛЕНИЯ:
        • ВЫЧИСЛИТЬ - Запуск расчета
        • 2D ГРАФИК - Показать графики распределения температуры по координате x в выбранные моменты времени
        • 3D ГРАФИК - Показать 3D поверхность распределения температуры
        • ТЕПЛОВАЯ КАРТА - Отображение распределения температуры в координатах (x,t)
        • ГРАФИК МИН/МАКС - Анализ экстремальных значений температуры во времени
        • СОХРАНИТЬ ДАННЫЕ - Экспорт численных результатов в файл
        • ПРОВЕРКА СХОДИМОСТИ - Анализ точности при последовательном сгущении сетки

        ПОСЛЕДОВАТЕЛЬНОСТЬ РАБОТЫ:

        ШАГ 1: ВЫБОР ГРАНИЧНЫХ УСЛОВИЙ
        1. Выберите тип граничных условий:
           • Дирихле: u(0,t) = значение, u(L,t) = значение
           • Нейман: ∂u/∂x(0,t) = 0, ∂u/∂x(L,t) = 0
           • Гибридные: зависит от направления потока

        2. Для условий Дирихле можно задать значения на границах

        ШАГ 2: ЗАДАНИЕ ПАРАМЕТРОВ РАСЧЕТА
        1. L (длина области)
        2. n (число разбиений по x)
        3. a (скорость конвекции) - положительная или отрицательная
        4. γ² (температуропроводность)
        5. T (время расчета)
        6. dt (шаг по времени)
        7. Выбор численной схемы
        8. Слои для отображения (номера через запятую)

        ШАГ 3: ВЫЧИСЛЕНИЕ
        1. Нажмите кнопку "ВЫЧИСЛИТЬ"
        2. Дождитесь завершения расчета
        3. Если условия устойчивости нарушены, программа предупредит об этом
        4. Автоматически отобразится 2D график решения

        ШАГ 4: УПРАВЛЕНИЕ СЛОЯМИ
        В панели "Управление слоями":
        • ● - слой отображается на графике
        • ○ - слой скрыт
        • "Показать всё" - отобразить все слои
        • "Скрыть всё" - скрыть все слои
        • Клик по кнопке слоя переключает его видимость

        ШАГ 5: ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
        • 2D ГРАФИК - отображает выбранные слои разными цветами
        • 3D ГРАФИК - показывает всю поверхность решения
        • ТЕПЛОВАЯ КАРТА - показывает распределение температуры в координатах (x,t)
        • ГРАФИК МИН/МАКС - отслеживает экстремумы во времени

        ШАГ 6: ПРОВЕРКА СХОДИМОСТИ:
        • Нажмите "ПРОВЕРКА СХОДИМОСТИ"
        • Задайте параметры базовой сетки: n (по x), m (по t), T, слои
        • Программа выполнит расчет на последовательности сгущающихся сеток
        • Определит порядок сходимости метода
        • Сохранит полные значения решения для всех сеток

        ШАГ 7: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
        1. Нажмите "СОХРАНИТЬ ДАННЫЕ"
        2. Выберите режим сохранения:
           • Все слои (полный вывод всех значений)
           • Только выбранные (активные) слои
        3. Укажите имя файла

        ТЕХНИЧЕСКАЯ ИНФОРМАЦИЯ:

        • Язык программирования: Python
        • Библиотеки: NumPy, Matplotlib, SciPy, Tkinter
        • Численные методы: явные и неявные разностные схемы
        • Формат сохранения: текстовые файлы с полными значениями решения
        """
            
            text_widget.insert(tk.END, help_text)
            text_widget.config(state=tk.DISABLED)
            
            # Кнопка закрытия
            close_button = ttk.Button(
                help_window,
                text="Закрыть",
                command=help_window.destroy,
                style='Action.TButton'
            )
            close_button.pack(pady=10)
            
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
        
        # n (разбиений по x)
        ttk.Label(base_frame, text="n (разбиений по x):", font=('Arial', 10)).grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        n_var = tk.StringVar(value="50")
        ttk.Entry(base_frame, textvariable=n_var, width=10, font=('Arial', 10)).grid(row=0, column=1, padx=5, pady=5)
        
        # m (разбиений по t)
        ttk.Label(base_frame, text="m (разбиений по t):", font=('Arial', 10)).grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        m_var = tk.StringVar(value="400")
        ttk.Entry(base_frame, textvariable=m_var, width=10, font=('Arial', 10)).grid(row=1, column=1, padx=5, pady=5)
        
        # T (время)
        ttk.Label(base_frame, text="T (время):", font=('Arial', 10)).grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        T_var = tk.StringVar(value="20.0")
        ttk.Entry(base_frame, textvariable=T_var, width=10, font=('Arial', 10)).grid(row=2, column=1, padx=5, pady=5)
        
        # Слои (через запятую)
        ttk.Label(base_frame, text="Слои (через запятую):", font=('Arial', 10)).grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
        layers_var = tk.StringVar(value="0,100,200,300,400")
        ttk.Entry(base_frame, textvariable=layers_var, width=20, font=('Arial', 10)).grid(row=3, column=1, padx=5, pady=5)
        
        # Кнопки
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        def on_start():
            try:
                # Получаем значения из полей ввода
                n = int(n_var.get())
                m = int(m_var.get())
                T = float(T_var.get())
                layers = [int(x.strip()) for x in layers_var.get().split(',')]
                
                # Проверка корректности
                if n < 2:
                    raise ValueError("n должно быть не менее 2")
                if m < 2:
                    raise ValueError("m должно быть не менее 2")
                if T <= 0:
                    raise ValueError("T должно быть положительным")
                
                # Формируем параметры для проверки сходимости
                params = {
                    'base_nx': n,
                    'base_m': m,
                    'base_T': T,
                    'base_layers': layers,
                    # Добавляем остальные параметры из основного окна
                    'L': float(self.L_var.get()),
                    'u': float(self.u_var.get()),
                    'a': float(self.a_var.get()),
                    'scheme': self.scheme_var.get(),
                    'bc_type': self.bc_type.get(),
                    'left_bc': float(self.left_bc.get()),
                    'right_bc': float(self.right_bc.get()),
                    'q': self.q_var.get()
                }
                
                dialog.destroy()
                
                # Запускаем проверку сходимости с этими параметрами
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
        """
        Запускает проверку сходимости с параметрами из диалога
        
        Параметры:
        ----------
        params : dict
            Словарь с параметрами: base_nx, base_m, base_T, base_layers, и т.д.
        """
        try:
            # Получаем базовые параметры
            base_nx = params['base_nx']
            base_m = params['base_m']
            base_T = params['base_T']
            base_layers = params['base_layers']
            scheme = params['scheme']
            
            # Вычисляем базовый шаг по времени
            base_dt = base_T / (base_m - 1) if base_m > 1 else base_T
            
            # Параметры сгущения
            space_refine = 2  # сгущение по пространству всегда ×2
            max_iter = 3      
            
            if "Явная" in scheme or "FTCS" in scheme:
                time_refine = 4  # τ ~ h² (требование устойчивости явной схемы)
            elif "4-точечная" in scheme:
                time_refine = 4  # τ ~ h (схема второго порядка)
            else:
                time_refine = 2  # Кранка–Николсона: τ ~ h
            
            # Добавляем в params нужные поля
            params['base_dt'] = base_dt
            params['space_refine'] = space_refine
            params['time_refine'] = time_refine
            params['max_iter'] = max_iter
            
            # Вызываем проверку сходимости
            self.check_convergence(params)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при проверке сходимости:\n{str(e)}")
            
    def solve_silent(self, nx, T, dt, fixed_times=None):
        """
        Тихий расчет без сообщений и диалогов с фиксированными моментами времени
        """
        try:
            # Получаем параметры ДО их использования
            L = float(self.L_var.get())
            u = float(self.u_var.get())  # скорость СО ЗНАКОМ
            a = float(self.a_var.get())
            scheme = self.scheme_var.get()
            bc_type = self.bc_type.get()
            left_val = float(self.left_bc.get())
            right_val = float(self.right_bc.get())
            q = self.q_var.get()
            
            # Вычисляем шаг по пространству
            dx = L / nx
            
           
            nt_full = int(T / dt) + 1
            t_full = np.linspace(0, T, nt_full)
            
            
            if fixed_times is None:
                step = max(1, nt_full // 100)
                save_indices = list(range(0, nt_full, step))
                if save_indices[-1] != nt_full - 1:
                    save_indices.append(nt_full - 1)
                times_to_save = t_full[save_indices]
            else:
                times_to_save = np.array(fixed_times)
                save_indices = []
                for target_time in times_to_save:
                    idx = np.argmin(np.abs(t_full - target_time))
                    save_indices.append(idx)
                    times_to_save[save_indices.index(idx)] = t_full[idx]
            
            
            u_saved = np.zeros((nx+1, len(save_indices)))
            
            # Начальное условие
            x = np.linspace(0, L, nx+1)
            front_position = L / 4
            u_current = np.zeros(nx+1)
            for i in range(nx+1):
                if x[i] <= front_position:
                    u_current[i] = 1.0
                else:
                    u_current[i] = 0.0
            
            # Граничные условия для начального момента
            if bc_type == "dirichlet":
                u_current[0] = left_val
                u_current[-1] = right_val
            
            # Сохраняем начальное условие
            if 0 in save_indices:
                u_saved[:, save_indices.index(0)] = u_current.copy()
            
            # Пошаговый расчет
            for j in range(nt_full - 1):
                u_next = np.zeros(nx+1)
                
                if "Явная" in scheme or "FTCS" in scheme:
                    
                    s = a * dt / (dx * dx)
                    C = u * dt / dx
                    
                    if j == 0:
                        print(f"  FTCS: dx={dx:.6f}, dt={dt:.6f}, s={s:.6f}, C={C:.6f}")
                        if s > 0.5:
                            print(f"  ПРЕДУПРЕЖДЕНИЕ: s={s:.6f} > 0.5")
                        if abs(C) > 1.0:
                            print(f"  ПРЕДУПРЕЖДЕНИЕ: |C|={abs(C):.6f} > 1.0")
                    
                    for i in range(1, nx):
                        u_next[i] = (u_current[i] + s * (u_current[i-1] - 2*u_current[i] + u_current[i+1]) - 0.5 * C * (u_current[i+1] - u_current[i-1]))
                    
                    if bc_type == "dirichlet":
                        u_next[0] = left_val
                        u_next[-1] = right_val
                    elif bc_type == "neumann":
                        u_next[0] = u_next[1]
                        u_next[-1] = u_next[-2]
                    elif bc_type == "reflecting":
                        if u > 0:
                            u_next[0] = left_val
                            u_next[-1] = u_next[-2]
                        elif u < 0:
                            u_next[0] = u_next[1]
                            u_next[-1] = right_val
                        else:
                            u_next[0] = u_next[1]
                            u_next[-1] = u_next[-2]
                            
                elif "Кранка-Николсона" in scheme and "4-точечная" not in scheme:
                    
                    from scipy.sparse import diags
                    from scipy.sparse.linalg import spsolve
                    
                    n = nx + 1
                    s_imp = a * dt / (2 * dx * dx)
                    C_imp = u * dt / (4 * dx)
                    
                    main_diag = np.ones(n)
                    lower_diag = np.zeros(n-1)
                    upper_diag = np.zeros(n-1)
                    rhs = np.zeros(n)
                    
                    for i in range(1, n-1):
                        lower_diag[i-1] = -s_imp - C_imp
                        main_diag[i] = 1 + 2*s_imp
                        upper_diag[i] = -s_imp + C_imp
                        rhs[i] = ((s_imp + C_imp) * u_current[i-1] + (1 - 2*s_imp) * u_current[i] + (s_imp - C_imp) * u_current[i+1])
                    
                    if bc_type == "dirichlet":
                        main_diag[0] = 1.0
                        upper_diag[0] = 0.0
                        rhs[0] = left_val
                        main_diag[-1] = 1.0
                        lower_diag[-1] = 0.0
                        rhs[-1] = right_val
                    elif bc_type == "neumann":
                        main_diag[0] = 1.0 + 2.0*s_imp
                        upper_diag[0] = -2.0*s_imp
                        rhs[0] = (1.0 - 2.0*s_imp) * u_current[0] + 2.0*s_imp * u_current[1]
                        main_diag[-1] = 1.0 + 2.0*s_imp
                        lower_diag[-1] = -2.0*s_imp
                        rhs[-1] = 2.0*s_imp * u_current[-2] + (1.0 - 2.0*s_imp) * u_current[-1]
                    
                    A = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1])
                    u_next = spsolve(A.tocsr(), rhs)
                                    
                elif "4-точечная" in scheme:
                    
                    n = nx + 1
                    C = u * dt / dx
                    s = a * dt / (dx * dx)
                    q_val = q
                    
                    a_arr = np.zeros(n)
                    b_arr = np.zeros(n)
                    c_arr = np.zeros(n)
                    d_arr = np.zeros(n)
                    f_arr = np.zeros(n)
                    
                    if u >= 0:
                        for i in range(2, n-1):
                            a_arr[i] = 0.0
                            b_arr[i] = -q_val * C - s/2
                            c_arr[i] = 1.0 + q_val * C + s
                            d_arr[i] = -s/2
                            f_arr[i] = ((1-q_val) * C + s/2) * u_current[i-1] + (1.0 - (1-q_val) * C - s) * u_current[i] + (s/2) * u_current[i+1]
                        
                        a_arr[1] = 0.0
                        c_arr[1] = 1.0 + q_val * C + s
                        d_arr[1] = -s/2
                        
                        if bc_type == "dirichlet":
                            b_arr[1] = 0.0
                            f_arr[1] = ((1-q_val) * C + s/2) * left_val + (1.0 - (1-q_val) * C - s) * u_current[1] + (s/2) * u_current[2] + (q_val * C + s/2) * left_val
                        else:
                            b_arr[1] = -q_val * C - s/2
                            f_arr[1] = ((1-q_val) * C + s/2) * u_current[0] + (1.0 - (1-q_val) * C - s) * u_current[1] + (s/2) * u_current[2]
                        
                        if bc_type == "dirichlet":
                            a_arr[0] = 0.0
                            b_arr[0] = 0.0
                            c_arr[0] = 1.0
                            d_arr[0] = 0.0
                            f_arr[0] = left_val
                            
                            a_arr[n-1] = 0.0
                            b_arr[n-1] = 0.0
                            c_arr[n-1] = 1.0
                            d_arr[n-1] = 0.0
                            f_arr[n-1] = right_val
                        elif bc_type == "neumann":
                            a_arr[0] = 0.0
                            b_arr[0] = 0.0
                            c_arr[0] = 1.0
                            d_arr[0] = -1.0
                            f_arr[0] = 0.0
                            
                            a_arr[n-1] = 0.0
                            b_arr[n-1] = -1.0
                            c_arr[n-1] = 1.0
                            d_arr[n-1] = 0.0
                            f_arr[n-1] = 0.0
                        
                        a_arr[n-2] = 0.0
                        b_arr[n-2] = -q_val * C - s/2
                        c_arr[n-2] = 1.0 + q_val * C + s
                        
                        if bc_type == "dirichlet":
                            d_arr[n-2] = 0.0
                            f_arr[n-2] = ((1-q_val) * C + s/2) * u_current[n-3] + (1.0 - (1-q_val) * C - s) * u_current[n-2] + (s/2) * u_current[n-1] + (s/2) * right_val
                        else:
                            d_arr[n-2] = -s/2
                            f_arr[n-2] = ((1-q_val) * C + s/2) * u_current[n-3] + (1.0 - (1-q_val) * C - s) * u_current[n-2] + (s/2) * u_current[n-1]
                    
                    u_next = self.solve_four_diagonal(
                        a_arr, b_arr, c_arr, d_arr, f_arr, n,
                        u0_known=left_val if bc_type == "dirichlet" else None,
                        un_known=right_val if bc_type == "dirichlet" else None
                    )
                
                # Обновляем решение
                u_current = u_next.copy()
                
               
                # Проверка на взрыв
                if np.max(np.abs(u_current)) > 1e10:
                    print(f"  ВЗРЫВ на шаге {j+1}!")
                    return None
                
                # Сохраняем, если этот слой нужен
                if j+1 in save_indices:
                    u_saved[:, save_indices.index(j+1)] = u_current.copy()
            
            # Проверка на некорректные значения
            if np.any(np.isnan(u_saved)) or np.any(np.isinf(u_saved)) or np.max(np.abs(u_saved)) > 1e10:
                print("  Решение содержит некорректные значения!")
                return None
            final_heat = np.sum(u_saved[:, -1]) * dx
            return {
                'nx': nx,
                'x': x,
                't': times_to_save,
                'u': u_saved,
                'space_factor': 1,
                'time_factor': 1
            }

        except Exception as e:
            print(f"  ОШИБКА в solve_silent: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def check_convergence(self, params):
        """
        Проверка сеточной сходимости с фиксированными моментами времени
        
        Параметры:
        ----------
        params : dict
            Словарь с параметрами проверки
        """
        try:
            # Сохраняем исходные параметры
            original_nx = int(self.nx_var.get())
            original_T = float(self.T_var.get())
            original_dt = float(self.dt_var.get())
            original_scheme = self.scheme_var.get()
            original_a = float(self.a_var.get())
            self.a_var.set(str(params['a']))
            
            # Параметры сгущения
            space_refine = params['space_refine']
            # Коэффициент сгущения по времени зависит от схемы
            scheme = params['scheme']
            if "Явная" in scheme or "FTCS" in scheme:
                time_refine = 4  # τ ~ h² (требование устойчивости явной схемы)
            elif "4-точечная" in scheme:
                time_refine = 2  # τ ~ h (схема второго порядка)
            else:
                time_refine = 2  # Кранка–Николсона: τ ~ h
            
            # Получаем базовые слои
            base_layers = params['base_layers']
            base_dt = params['base_dt']
            
            # Сначала решаем на самой грубой сетке, чтобы получить физические времена
            base_result = self.solve_silent(
                params['base_nx'], 
                params['base_T'], 
                base_dt,
                None
            )
            
            if base_result is None:
                messagebox.showerror("Ошибка", "Не удалось рассчитать базовую сетку")
                return
            
            # Получаем физические времена из базовых слоев
            # Вычисляем dt для базовой сетки
            base_dt_calc = params['base_T'] / (params['base_m'] - 1) if params['base_m'] > 1 else params['base_T']
            fixed_times = []
            for layer in base_layers:
                t_exact = layer * base_dt_calc
                if t_exact <= params['base_T']:
                    fixed_times.append(t_exact)
            
            # Прогресс-бар
            progress_window = tk.Toplevel(self.root)
            progress_window.title("Проверка сходимости...")
            progress_window.geometry("400x150")
            progress_window.transient(self.root)
            
            ttk.Label(progress_window, text="Выполняется проверка сеточной сходимости...", 
                     font=('Arial', 10, 'bold')).pack(pady=10)
            
            info_label = ttk.Label(progress_window, text="", font=('Arial', 9))
            info_label.pack(pady=5)
            
            progress = ttk.Progressbar(progress_window, orient=tk.HORIZONTAL,
                                     length=300, mode='determinate')
            progress.pack(pady=10)
            progress['maximum'] = params['max_iter']
            
            progress_window.update_idletasks()
            x = (self.root.winfo_screenwidth() - progress_window.winfo_width()) // 2
            y = (self.root.winfo_screenheight() - progress_window.winfo_height()) // 2
            progress_window.geometry(f"+{x}+{y}")
            
            # ОСНОВНОЙ ЦИКЛ - расчет всех сеток
            solutions = []

            # Инициализация переменных перед циклом
            current_dt = 0
            current_nx = 0
            space_factor = 1
            scheme = params['scheme']  # ДОБАВЬТЕ ЭТУ СТРОКУ

            for iteration in range(params['max_iter']):
                space_factor = space_refine ** iteration
                
                if "Явная" in scheme or "FTCS" in scheme:
                    time_factor = (space_refine ** 2) ** iteration  # τ ~ h²
                elif "4-точечная" in scheme:
                    time_factor = (space_refine) ** iteration  # τ ~ h (четырёхточечная)
                else:
                    time_factor = (space_refine) ** iteration  # τ ~ h (Кранка–Николсона)
                
                current_nx = params['base_nx'] * space_factor
                current_dt = base_dt / time_factor
                
                # ДОБАВЬТЕ ЭТО:
                print(f"Сетка {iteration+1}: nx={current_nx}, dx={params['L']/current_nx:.6f}, dt={current_dt:.8f}, time_factor={time_factor}")
                
                
                info_label.config(
                    text=f"Расчет сетки {iteration+1}: nx={current_nx}, "
                         f"h/h₀=1/{space_factor}, dt/dt₀=1/{time_factor}, dt={current_dt:.6f}"
                )
                progress_window.update()
                progress['value'] = iteration + 1
                progress_window.update()
                
                result = self.solve_silent(
                    current_nx, 
                    params['base_T'], 
                    current_dt,
                    fixed_times
                )
                
                if result is not None:
                    result['space_factor'] = space_factor
                    result['time_factor'] = time_factor
                    result['dt'] = current_dt
                    solutions.append(result)

                self.root.update()
            
            progress_window.destroy()
            
            if len(solutions) < 2:
                messagebox.showerror("Ошибка", "Недостаточно данных для анализа сходимости")
                return
            
            # ФОРМИРУЕМ РЕЗУЛЬТАТЫ
            results = []
            reference = solutions[-1]  # самая мелкая сетка - эталон
            
            for i, sol in enumerate(solutions):
                if i == len(solutions) - 1:  # последняя сетка - эталон
                    results.append({
                        'sequence_name': f'Сетка {i+1} (эталон)',
                        'params': {
                            'nx': sol['nx'], 
                            'T': params['base_T'],
                            'dt': sol['dt'],
                            'space_factor': sol['space_factor']
                        },
                        'total_max_diff': 0,
                        'solution': sol
                    })
                else:
                    
                    max_diff = 0
                    for t_idx in range(len(fixed_times)):
                        if t_idx >= sol['u'].shape[1] or t_idx >= reference['u'].shape[1]:
                            continue
                        
                        ref_interp = np.interp(sol['x'], reference['x'], reference['u'][:, t_idx])
                        mask = (sol['x'] >= 10.0) & (sol['x'] <= 25.0)
                        diff = np.max(np.abs(sol['u'][mask, t_idx] - ref_interp[mask]))
                        
                        print(f"  Сетка {i+1} vs Эталон, время {fixed_times[t_idx]:.4f}: diff = {diff:.8f}")
                        
                        if diff > max_diff:
                            max_diff = diff
                    
                    print(f"  СРАВНЕНИЕ {i+1}: МАКС. РАЗНОСТЬ С ЭТАЛОНОМ = {max_diff:.8f}")
                    
                    results.append({
                        'sequence_name': f'Сетка {i+1}',
                        'params': {
                            'nx': sol['nx'], 
                            'T': params['base_T'],
                            'dt': sol['dt'],
                            'space_factor': sol['space_factor']
                        },
                        'total_max_diff': max_diff,
                        'solution': sol
                    })
            
            # Восстанавливаем исходные параметры
            self.nx_var.set(str(original_nx))
            self.T_var.set(str(original_T))
            self.dt_var.set(str(original_dt))
            self.scheme_var.set(original_scheme)
            self.a_var.set(str(original_a))
            
            # Показываем результаты
            self.show_convergence_results_fixed(results, params, fixed_times)
            
        except Exception as e:
            if 'progress_window' in locals():
                progress_window.destroy()
            messagebox.showerror("Ошибка", f"Ошибка при проверке сходимости:\n{str(e)}")
            import traceback
            traceback.print_exc()
    
    def save_convergence_data(self, results, params):
        """Сохраняет ПОЛНЫЕ ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) для проверки сходимости"""
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            
            if 'scheme' in params:
                scheme_clean = params['scheme'].split()[0]
            else:
                scheme_clean = "unknown"
            
            # Формируем имя файла
            default_filename = f"Значения_решения_сходимость_{scheme_clean}_{timestamp}.txt"
            
            # Показываем диалог выбора режима
            self._save_choice = {"value": None}
            self._save_filename = None
            self._save_results = results
            self._save_params = params
            
            # Создаем диалог выбора режима
            choice_window = tk.Toplevel(self.root)
            choice_window.title("Выбор режима сохранения")
            choice_window.geometry("500x250")
            choice_window.transient(self.root)
            choice_window.grab_set()
            choice_window.resizable(False, False)
            
            # Центрируем окно
            choice_window.update_idletasks()
            x = self.root.winfo_x() + (self.root.winfo_width() - choice_window.winfo_width()) // 2
            y = self.root.winfo_y() + (self.root.winfo_height() - choice_window.winfo_height()) // 2
            choice_window.geometry(f"+{x}+{y}")
            
            # Основной фрейм
            main_frame = ttk.Frame(choice_window, padding="20")
            main_frame.pack(fill=tk.BOTH, expand=True)
            
            # Заголовок
            ttk.Label(main_frame, 
                     text="Выберите режим сохранения:",
                     font=('Arial', 12, 'bold')).pack(pady=(0, 15))
            
            # Переменная для выбора
            choice_var = tk.StringVar(value="all")
            
            # Варианты выбора
            ttk.Radiobutton(main_frame, 
                           text="Все слои (полный вывод)",
                           variable=choice_var,
                           value="all").pack(anchor=tk.W, pady=5)
            
            ttk.Radiobutton(main_frame, 
                           text="Только выбранные слои",
                           variable=choice_var,
                           value="selected").pack(anchor=tk.W, pady=5)
            
            # Информация о выбранных слоях
            if hasattr(self, 'selected_layers') and self.selected_layers:
                selected_count = len(self.selected_layers)
                if selected_count > 0:
                    layers_list = sorted(list(self.selected_layers))[:5]
                    layers_str = ', '.join([str(l) for l in layers_list])
                    info_text = f"Выбрано слоёв: {selected_count} ({layers_str}...)"
                else:
                    info_text = "Нет выбранных слоёв"
            else:
                info_text = "Нет выбранных слоёв"
            
            ttk.Label(main_frame, 
                     text=info_text,
                     font=('Arial', 9),
                     foreground='blue' if self.selected_layers else 'gray',
                     justify=tk.LEFT).pack(pady=10)
            
            # Кнопки
            button_frame = ttk.Frame(main_frame)
            button_frame.pack(fill=tk.X, pady=(10, 0))
            
            def on_ok():
                self._save_choice["value"] = choice_var.get()
                choice_window.destroy()
                # После закрытия окна выбора, показываем диалог выбора файла
                self.root.after(100, self._show_file_save_dialog)
            
            def on_cancel():
                self._save_choice["value"] = None
                choice_window.destroy()
            
            def on_close():
                self._save_choice["value"] = None
                choice_window.destroy()
            
            choice_window.protocol("WM_DELETE_WINDOW", on_close)
            
            ttk.Button(button_frame, text="OK", command=on_ok, width=10).pack(side=tk.RIGHT, padx=5)
            ttk.Button(button_frame, text="Отмена", command=on_cancel, width=10).pack(side=tk.RIGHT, padx=5)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")

    def _show_file_save_dialog(self):
        """Показывает диалог сохранения файла с учетом выбранного режима"""
        try:
            if not hasattr(self, '_save_choice') or self._save_choice["value"] is None:
                return
            
            choice = self._save_choice["value"]
            results = self._save_results
            params = self._save_params
            
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            
            if 'scheme' in params:
                scheme_clean = params['scheme'].split()[0]
            else:
                scheme_clean = "unknown"
            
            # Формируем имя файла с учетом режима
            if choice == "all":
                mode_part = "все_слои"
            else:
                mode_part = "выбранные_слои"
            
            default_filename = f"Значения_решения_сходимость_{scheme_clean}_{mode_part}_{timestamp}.txt"
            
            # Показываем диалог сохранения файла
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
                initialfile=default_filename,
                title="Сохранить данные сходимости как"
            )
            
            if filename:
                self._save_convergence_data_with_choice(filename, results, params, choice)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")

    def _save_convergence_data_with_choice(self, filename, results, params, choice):
        """
        Внутренняя функция сохранения данных с учетом выбора пользователя
        
        Параметры:
        ----------
        filename : str
            Имя файла для сохранения
        results : list
            Список результатов расчетов на разных сетках
        params : dict
            Параметры расчета
        choice : str
            Выбор режима сохранения ("all" или "selected")
        """
        try:
            # Словарь для названий граничных условий
            bc_names = {
                "dirichlet": "Дирихле",
                "neumann": "Нейман",
                "reflecting": "Отражающие"
            }

            with open(filename, 'w', encoding='utf-8') as f:

                f.write("ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) ДЛЯ ПРОВЕРКИ СХОДИМОСТИ\n")
                f.write("=" * 100 + "\n")
                f.write(f"Время создания: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Граничные условия: {bc_names.get(params['bc_type'], params['bc_type'])}\n")
                f.write(f"Левая граница: u(0,t) = {params['left_bc']}\n")
                f.write(f"Правая граница: u(L,t) = {params['right_bc']}\n")
                f.write(f"T = {params['base_T']}\n")
                f.write("=" * 100 + "\n\n")

                for grid_num, result in enumerate(results):
                    if 'solution' not in result:
                        continue
                        
                    sol = result['solution']
                    x = sol['x']
                    t = sol['t']
                    u = sol['u']
                    nx = result['params']['nx']
                    nt = len(t)
                    
                    # Заголовок сетки
                    f.write(f"\nСЕТКА {grid_num+1} (n={nx}, m={nt})\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"Координаты x: {len(x)} точек\n")
                    f.write(f"Временные слои t: {nt} шагов\n")
                    f.write(f"Шаг по пространству h = L/{nx} = {params['L']/nx:.6f}\n")
                    f.write(f"Шаг по времени dt = {result['params']['dt']:.6f}\n\n")

                    if choice == "all":
                        # Режим 1: Сохраняем ВСЕ временные слои
                        f.write("ВСЕ ВРЕМЕННЫЕ СЛОИ:\n")
                        f.write("-" * 80 + "\n")
                        layers_to_save = range(nt)
                        f.write(f"(сохранено {nt} слоёв)\n\n")
                    else:
                        # Режим 2: Сохраняем только ВЫБРАННЫЕ слои
                        f.write("ТОЛЬКО ВЫБРАННЫЕ ВРЕМЕННЫЕ СЛОИ:\n")
                        f.write("-" * 80 + "\n")
                        
                        # Получаем базовые слои из params
                        base_layers = params.get('base_layers', [])
                        
                        # Сохраняем все слои, которые есть в решении (они соответствуют базовым)
                        layers_to_save = list(range(nt))
                        
                        f.write(f"(сохранено {len(layers_to_save)} слоёв с номерами: {base_layers[:nt]})\n\n")
                    

                    for layer_idx in layers_to_save:
                        if layer_idx >= len(t):
                            continue
                            
                        # Для информации показываем, какому базовому слою соответствует этот индекс
                        if choice == "selected" and 'base_layers' in params and layer_idx < len(params['base_layers']):
                            f.write(f"\nСлой {params['base_layers'][layer_idx]}: t = {t[layer_idx]:.8f}\n")
                        else:
                            f.write(f"\nСлой {layer_idx}: t = {t[layer_idx]:.8f}\n")
                        f.write("-" * 60 + "\n")
                        f.write("        x        \t      u(x,t)      \n")
                        f.write("-" * 60 + "\n")
                        
                        # Выводим все точки x для этого слоя
                        for i in range(len(x)):
                            f.write(f"{x[i]:12.8f}\t{u[i, layer_idx]:18.12f}\n")
                        
                        # Статистика по слою
                        f.write(f"\nСтатистика слоя:\n")
                        f.write(f"  min(u) = {np.min(u[:, layer_idx]):.12f}\n")
                        f.write(f"  max(u) = {np.max(u[:, layer_idx]):.12f}\n")
                        f.write(f"  Всего точек: {len(x)}\n")
                    
                    f.write("\n")

                if len(results) > 1:
                    f.write("\n" + "=" * 100 + "\n")
                    f.write("СРАВНЕНИЕ ЗНАЧЕНИЙ МЕЖДУ СЕТКАМИ\n")
                    f.write("=" * 100 + "\n")
                    
                    reference = results[-1]['solution']  # самая мелкая сетка - эталон
                    
                    for i in range(len(results) - 1):
                        curr = results[i]
                        
                        if 'solution' not in curr:
                            continue
                        
                        f.write(f"\nСравнение {i+1}: Сетка {i+1} → Сетка {len(results)} (эталон)\n")
                        f.write("-" * 80 + "\n")
                        
                        curr_sol = curr['solution']
                        
                        # Определяем слои для сравнения (все, которые есть в решении)
                        comparison_layers = range(len(curr_sol['t']))
                        
                        # Сравниваем для всех временных слоёв
                        for layer_idx in comparison_layers:
                            if layer_idx >= len(curr_sol['t']) or layer_idx >= len(reference['t']):
                                continue
                                
                            base_time = curr_sol['t'][layer_idx]
                            control_time = reference['t'][layer_idx]
                            
                            # Информация о соответствии базовым слоям
                            if 'base_layers' in params and layer_idx < len(params['base_layers']):
                                f.write(f"\nВремя: {base_time:.8f} (сетка {i+1}, базовый слой {params['base_layers'][layer_idx]}) → {control_time:.8f} (эталон)\n")
                            else:
                                f.write(f"\nВремя: {base_time:.8f} (сетка {i+1}) → {control_time:.8f} (эталон)\n")
                            f.write("        x        \t   u_сетка    \t   u_эталон   \t    разность    \n")
                            f.write("-" * 100 + "\n")
                            
                            base_x = curr_sol['x']
                            base_u = curr_sol['u'][:, layer_idx]
                            control_x = reference['x']
                            control_u = reference['u'][:, layer_idx]
                            
                            # Интерполируем эталонное решение на сетку сравниваемой
                            control_interp = np.interp(base_x, control_x, control_u)
                            
                            # Выводим значения для всех точек
                            diffs = []
                            for idx in range(len(base_x)):
                                x_val = base_x[idx]
                                u_base = base_u[idx]
                                u_control = control_interp[idx]
                                diff = u_base - u_control
                                abs_diff = abs(diff)
                                diffs.append(abs_diff)
                                
                                f.write(f"{x_val:12.8f}\t{u_base:12.8f}\t{u_control:12.8f}\t{abs_diff:12.2e}\n")
                            
                            # Максимальная разность для слоя
                            if diffs:
                                max_diff = np.max(diffs)
                                avg_diff = np.mean(diffs)
                                f.write(f"\nСтатистика слоя:\n")
                                f.write(f"  Максимальная разность: {max_diff:.2e}\n")
                                f.write(f"  Средняя разность: {avg_diff:.2e}\n")
                

                f.write("\n" + "=" * 100 + "\n")
                f.write("СВОДНАЯ ТАБЛИЦА СХОДИМОСТИ\n")
                f.write("=" * 100 + "\n")
                f.write(f"{'Сетка':<6} {'n×m':<12} {'h':<15} {'dt':<15} {'Макс.отличие':<20}\n")
                f.write("-" * 100 + "\n")
                
                for i, result in enumerate(results):
                    nx = result['params']['nx']
                    m = len(result['solution']['t'])
                    h = params['L'] / nx
                    dt = result['params']['dt']
                    
                    if i == len(results) - 1:  # эталон
                        f.write(f"{i+1:<6} {nx}×{m:<9} {h:<15.2e} {dt:<15.2e} {'—':<20}\n")
                    else:
                        max_diff = result.get('total_max_diff', 0)
                        if max_diff < 1e-10:
                            error_str = "< 1e-10"
                        else:
                            error_str = f"{max_diff:<15.2e}"
                        f.write(f"{i+1:<6} {nx}×{m:<9} {h:<15.2e} {dt:<15.2e} {error_str}\n")
                
                f.write("-" * 100 + "\n")
                f.write("\n" + "=" * 100 + "\n")
                
                # Финальное сообщение в зависимости от режима сохранения
                if choice == "all":
                    f.write("СОХРАНЕНЫ ВСЕ ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) ДЛЯ ПРОВЕРКИ СХОДИМОСТИ\n")
                else:
                    f.write("СОХРАНЕНЫ ТОЛЬКО ВЫБРАННЫЕ ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) ДЛЯ ПРОВЕРКИ СХОДИМОСТИ\n")
                
                messagebox.showinfo("Успех", f"Данные сходимости сохранены:\n{filename}")
                
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def show_convergence_results_fixed(self, results, params, fixed_times):
        """Показывает результаты проверки сходимости с фиксированными временами"""
        result_window = tk.Toplevel(self.root)
        result_window.title("Результаты проверки сеточной сходимости")
        result_window.geometry("1000x650")
        
        main_frame = ttk.Frame(result_window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Информация о параметрах
        bc_names = {
            "dirichlet": "Дирихле",
            "neumann": "Нейман",
            "reflecting": "Отражающие"
        }
        
        info_text = f"""
    Параметры задачи:
    • L = {params['L']}, a = {params['u']}
    • γ² (температуропроводность) = {params['a']}, T = {params['base_T']}
    • Схема: {params['scheme']}
    • Граничные условия: {bc_names.get(params['bc_type'], params['bc_type'])} (левая={params['left_bc']}, правая={params['right_bc']})
    • Фиксированные моменты времени: {[f'{t:.2f}' for t in fixed_times]}
    """
            
        info_frame = ttk.LabelFrame(main_frame, text="Параметры", padding="5")
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        info_label = ttk.Label(info_frame, text=info_text, font=('Arial', 10), justify=tk.LEFT)
        info_label.pack(anchor=tk.W, padx=5, pady=5)

        
        # ТАБЛИЦА СХОДИМОСТИ
        table_frame = ttk.LabelFrame(main_frame, text="Таблица сходимости", padding="5")
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Создаем Treeview с прокруткой
        columns = ('compare', 'type', 'name', 'grid', 'h', 'dt', 'total_steps', 'max_error', 'ratio')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=8)
        
        tree.heading('compare', text='Сравнение')
        tree.heading('type', text='Тип сетки')
        tree.heading('name', text='Название сетки')
        tree.heading('grid', text='n (точек по x)')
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
        base = results[0]
        base_nx = base['params']['nx']
        base_dt = base['params']['dt']
        base_h = params['L'] / base_nx
        # Вычисляем общее количество шагов: T / dt
        base_total_steps = int(params['base_T'] / base_dt) + 1
        
        tree.insert('', tk.END, values=(
            "—",
            "БАЗОВАЯ",
            "Сетка 1",
            str(base_nx),
            f"{base_h:.6e}",
            f"{base_dt:.6e}",
            str(base_total_steps),
            "—",
            "—"
        ), tags=('base',))
        
        # Сравниваем каждую следующую сетку с предыдущей
        prev_error = None
        
        for i in range(1, len(results)):
            curr = results[i]['solution']
            prev = results[i-1]['solution']
            
            curr_nx = results[i]['params']['nx']
            curr_dt = results[i]['params']['dt']
            curr_h = params['L'] / curr_nx
            curr_total_steps = int(params['base_T'] / curr_dt) + 1
            
            # Вычисляем максимальную разность между текущей и предыдущей сеткой
            max_diff = 0
            for t_idx in range(len(fixed_times)):
                if t_idx >= curr['u'].shape[1] or t_idx >= prev['u'].shape[1]:
                    continue
                
                # Интерполируем решение текущей сетки на сетку предыдущей
                curr_interp = np.interp(prev['x'], curr['x'], curr['u'][:, t_idx])
                prev_sol = prev['u'][:, t_idx]
                
                diff = np.max(np.abs(prev_sol - curr_interp))
                if diff > max_diff:
                    max_diff = diff
            
            error_str = f"{max_diff:.6e}"
            
            # Вычисляем отношение ошибок
            if prev_error is not None and prev_error > 0 and max_diff > 0:
                ratio = prev_error / max_diff
                ratio_str = f"{ratio:.3f}"
            else:
                ratio_str = "—"
            
            tree.insert('', tk.END, values=(
                f"Сравнение {i}",
                "Контрольная",
                f"Сетка {i+1}",
                str(curr_nx),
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
        if len(results) >= 3:
            # Берём ошибки относительно эталона
            err1 = results[0]['total_max_diff']  # ошибка самой грубой сетки
            err2 = results[1]['total_max_diff']  # ошибка средней сетки
            
            if err1 is not None and err2 is not None and err1 > 0 and err2 > 0:
                h1 = params['L'] / results[0]['params']['nx']  # шаг грубой сетки
                h2 = params['L'] / results[1]['params']['nx']  # шаг средней сетки
                
                # Порядок сходимости: p = log(e1/e2) / log(h1/h2)
                order = np.log(err1 / err2) / np.log(h1 / h2)
                
                conclusion_frame = ttk.LabelFrame(main_frame, text="Анализ сходимости", padding="5")
                conclusion_frame.pack(fill=tk.X, pady=(10, 5))
                
                scheme = params['scheme']
                expected = 1.0 if ("Явная" in scheme or "FTCS" in scheme) else 2.0
                
                if abs(order - expected) < 0.3:
                    status = "✓ Соответствует теоретическому"
                elif abs(order - expected) < 0.5:
                    status = "≈ Близко к теоретическому"
                else:
                    status = "⚠ Отличается от теоретического"
                
                conclusion_text = f"Порядок сходимости: p ≈ {order:.3f} (ожидаемый {expected}) — {status}"
                ttk.Label(conclusion_frame, text=conclusion_text, font=('Arial', 10, 'bold')).pack(pady=5)

                # Кнопки
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)
        
        def save_results():
            self.save_convergence_data(results, params)
        
        ttk.Button(button_frame, text="Сохранить результаты", 
                  command=save_results).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Закрыть", 
                  command=result_window.destroy).pack(side=tk.RIGHT, padx=5)
        
        result_window.update_idletasks()
        x = (self.root.winfo_screenwidth() - result_window.winfo_width()) // 2
        y = (self.root.winfo_screenheight() - result_window.winfo_height()) // 2
        result_window.geometry(f"+{x}+{y}")

    
    def show_analytical_only(self):
        """Отображение только аналитического стационарного решения"""
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        
        L = float(self.L_var.get())
        a = float(self.u_var.get())
        gamma2 = float(self.a_var.get())
        bc_type = self.bc_type.get()
        
        x_smooth = np.linspace(0, L, 500)
        u_analytical = self.analytical_steady_state(x_smooth)
        
        # Проверяем, есть ли NaN
        if np.all(np.isnan(u_analytical)):
            # Если всё NaN — стационарного решения нет
            ax.text(0.5, 0.5, 
                    f'Аналитическое стационарное решение\n'
                    f'НЕ СУЩЕСТВУЕТ\n'
                    f'при ГУ Неймана и a = {a} ≠ 0',
                    transform=ax.transAxes,
                    ha='center', va='center',
                    fontsize=14, color='red',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            ax.plot(x_smooth, u_analytical, 'b-', linewidth=2.5, 
                    label='Аналитическое стационарное решение')
            ax.legend(loc='best')
        
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.axhline(y=1, color='k', linestyle='--', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.3, linewidth=0.5)
        ax.axvline(x=L, color='k', linestyle='-', alpha=0.3, linewidth=0.5)
        
        ax.set_xlabel('Длина стержня', fontsize=12)
        ax.set_ylabel('Температура u(x)', fontsize=12)
        
        ax.set_title(f'Аналитическое стационарное решение\n'
                     f'ГУ: {bc_type}, a={a}, γ²={gamma2}', 
                     fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, L])
        ax.set_ylim([-0.05, 1.05])
        
        self.fig.tight_layout()
        self.canvas.draw()

    def show_time_evolution(self):
        """
        График изменения температуры во времени в точках x=5 и x=10
        Наглядно показывает монотонность/немонотонность
        """
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
        
        # Находим индексы ближайших точек к x=5 и x=10
        idx_5 = np.argmin(np.abs(self.x - 5.0))
        idx_10 = np.argmin(np.abs(self.x - 10.0))
        
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        
        # График для x=5 (немонотонный)
        ax.plot(self.t, self.u[idx_5, :], 'b-', linewidth=2.5, 
                label=f'x = {self.x[idx_5]:.1f} (левее фронта)')
        
        # График для x=10 (монотонный)
        ax.plot(self.t, self.u[idx_10, :], 'r-', linewidth=2.5, 
                label=f'x = {self.x[idx_10]:.1f} (правее фронта)')
        
        # Отмечаем начальные значения
        ax.scatter([0, 0], [self.u[idx_5, 0], self.u[idx_10, 0]], 
                   color=['blue', 'red'], s=60, zorder=5)
        
        # Находим и отмечаем минимум для x=5
        min_idx = np.argmin(self.u[idx_5, :])
        t_min = self.t[min_idx]
        u_min = self.u[idx_5, min_idx]
        ax.scatter([t_min], [u_min], s=100, color='blue', 
                   marker='o', facecolors='none', edgecolors='blue', 
                   linewidths=2.5, zorder=10, label=f'Минимум x=5: t={t_min:.1f}')
        
        # Стационарные значения (пунктирные линии)
        u_stat_5 = self.analytical_steady_state(np.array([self.x[idx_5]]))[0]
        u_stat_10 = self.analytical_steady_state(np.array([self.x[idx_10]]))[0]
        ax.axhline(y=u_stat_5, color='blue', linestyle=':', alpha=0.5, linewidth=1.5)
        ax.axhline(y=u_stat_10, color='red', linestyle=':', alpha=0.5, linewidth=1.5)
        
        ax.set_xlabel('Время t', fontsize=12)
        ax.set_ylabel('Температура u(x,t)', fontsize=12)
        ax.set_title(f'Изменение температуры в точках x=5 и x=10\n{self.scheme_var.get()}', 
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, self.t[-1]])
        ax.set_ylim([-0.05, 1.05])
        ax.legend(loc='best', fontsize=10)
        
        self.fig.tight_layout()
        self.canvas.draw()


    
def main():
    """
    Главная функция запуска приложения
    """
    root = tk.Tk()
    app = ConvectionDiffusionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
