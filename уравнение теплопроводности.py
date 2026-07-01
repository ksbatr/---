import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import tkinter as tk
from tkinter import ttk, messagebox, filedialog 
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import patches
import platform
import datetime  
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

class HeatEquationSolver:
    def __init__(self, root):
        self.root = root
        self.root.title("Модельная задача")
        
        # Определяем тип устройства
        self.is_mobile = self.detect_mobile_device()
        self.setup_window_size()
        
        self.x = None
        self.t = None
        self.u = None
        self.current_view = "2D"
        self.layer_lines = []
        self.layer_annotations = []
        self.selected_layers = set()
        self.layer_buttons = []
        
        self.boundary_conditions = tk.StringVar(value="standard")  
        self.alpha = tk.DoubleVar(value=2.0)  # коэффициент альфа
        self.beta = tk.DoubleVar(value=7.0)   # коэффициент бета
        self.mu = tk.DoubleVar(value=70.0)    # параметр мю
        self.theta = tk.DoubleVar(value=10.0) # температура окружающей среды
        
        self.gamma_var = tk.StringVar(value="2.0")
        self.T_var = tk.StringVar(value="50.0")
        self.n_var = tk.StringVar(value="10")
        self.m_var = tk.StringVar(value="25000")
        self.layers_var = tk.StringVar(value="0,100,500,1000,2000")
        
        self.setup_ui()
    
    def detect_mobile_device(self):
        try:
            if platform.system() in ['Windows', 'Linux', 'Darwin']:
                temp_root = tk.Tk()
                screen_width = temp_root.winfo_screenwidth()
                temp_root.destroy()
                return screen_width < 1200
            return False
        except:
            return False
    
    def setup_window_size(self):
        """Настраивает размер окна в зависимости от устройства"""
        if self.is_mobile:
            self.root.attributes('-fullscreen', True)
        else:
            self.root.geometry("1400x900")
    
    def setup_ui(self):
        if self.is_mobile:
            main_container = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        else:
            main_container = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        
        main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        control_frame = ttk.LabelFrame(main_container, text="Управление", padding="5")

        plot_frame = ttk.Frame(main_container)
        
        if self.is_mobile:
            main_container.add(control_frame, weight=1)
            main_container.add(plot_frame, weight=2)
        else:
            main_container.add(control_frame, weight=1)
            main_container.add(plot_frame, weight=3)

        self.setup_control_panel(control_frame)

        self.setup_plot_panel(plot_frame)

        self.setup_styles()
    
    def setup_control_panel(self, parent):
        """Настраивает адаптивную панель управления с новыми параметрами"""
        title_font_size = 14 if self.is_mobile else 12
        label_font_size = 10 if self.is_mobile else 9
        button_font_size = 11 if self.is_mobile else 10
        
        # Кнопка справки
        help_button = ttk.Button(parent, text="Справка", command=self.show_help,
                                style='Mobile.TButton' if self.is_mobile else 'Black.TButton')
        help_button.pack(anchor=tk.NW, pady=(0, 10), fill=tk.X)
        
        # Заголовок
        title_label = ttk.Label(parent, 
                               text="Решение уравнения теплопроводности", 
                               font=('Arial', title_font_size, 'bold'))
        title_label.pack(pady=(0, 15))
        
        bc_frame = ttk.LabelFrame(parent, text="Граничные условия", padding="5")
        bc_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Radiobutton(bc_frame, text="Дирихле: u(0)=1, u(1)=4", 
                       variable=self.boundary_conditions, value="standard").pack(anchor=tk.W, pady=2)
        #ttk.Radiobutton(bc_frame, text="Нейман: u'(0)=0, u(1)=4", 
                       #variable=self.boundary_conditions, value="insulation_left").pack(anchor=tk.W, pady=2)
        #ttk.Radiobutton(bc_frame, text="Робин: u(0)=1, αu'(1)+βu(1)=μ", 
                       #variable=self.boundary_conditions, value="convection_right").pack(anchor=tk.W, pady=2)
        #ttk.Radiobutton(bc_frame, text="Смешанные: u'(0)=0, αu'(1)+βu(1)=μ", 
                       #variable=self.boundary_conditions, value="mixed").pack(anchor=tk.W, pady=2)
        
        # Параметры для граничных условий
        bc_params_frame = ttk.Frame(bc_frame)
        bc_params_frame.pack(fill=tk.X, pady=5)

        def update_mu():
            try:
                beta_val = self.beta.get()
                theta_val = self.theta.get()
                self.mu.set(beta_val * theta_val)
            except:
                pass

        params_frame = ttk.LabelFrame(parent, text="Параметры расчета", padding="8")
        params_frame.pack(fill=tk.X, pady=(0, 10))

        if self.is_mobile:
            self.setup_mobile_params(params_frame, label_font_size)
        else:
            self.setup_desktop_params(params_frame, label_font_size)

        self.setup_control_buttons(parent, button_font_size)

        self.setup_layers_control(parent)
    
    def setup_mobile_params(self, parent, font_size):
        ttk.Label(parent, text="γ² (температуропроводность):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(parent, textvariable=self.gamma_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(parent, text="T (время):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(parent, textvariable=self.T_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(parent, text="n (число разбиений по x):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(parent, textvariable=self.n_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(parent, text="m (число разбиений по t):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(parent, textvariable=self.m_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(parent, text="Слои показа:", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(parent, textvariable=self.layers_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
    
    def setup_desktop_params(self, parent, font_size):
        params_frame_inner = ttk.Frame(parent)
        params_frame_inner.pack(fill=tk.X)
        
        left_frame = ttk.Frame(params_frame_inner)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        right_frame = ttk.Frame(params_frame_inner)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Левая колонка
        ttk.Label(left_frame, text="γ² (температуропроводность):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(left_frame, textvariable=self.gamma_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(left_frame, text="T (время):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(left_frame, textvariable=self.T_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(left_frame, text="n (число разбиений по x):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(left_frame, textvariable=self.n_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        # Правая колонка
        ttk.Label(right_frame, text="m (число разбиений по t):", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(right_frame, textvariable=self.m_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
        
        ttk.Label(right_frame, text="Слои показа:", font=('Arial', font_size)).pack(anchor=tk.W, pady=2)
        ttk.Entry(right_frame, textvariable=self.layers_var, font=('Arial', font_size)).pack(fill=tk.X, pady=2)
    
    def setup_control_buttons(self, parent, font_size):
        """Настраивает кнопки управления"""
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, pady=10)
        
        buttons = [
            ("ВЫЧИСЛИТЬ", self.solve),
            ("2D", self.show_2d),
            ("3D", self.show_3d),
            ("СОХРАНИТЬ ДАННЫЕ", self.save_current_plot_data),
            ("ПРОВЕРКА СХОДИМОСТИ", self.show_convergence_dialog)
        ]
        
        for text, command in buttons:
            btn = ttk.Button(button_frame, text=text, command=command,
                           style='Mobile.TButton' if self.is_mobile else 'Black.TButton')
            btn.pack(fill=tk.X, pady=3)
    
    def setup_layers_control(self, parent):
        """Настраивает управление показом слоев"""
        layers_frame = ttk.LabelFrame(parent, text="Управление показом", padding="5")
        layers_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        
        
        control_buttons_frame = ttk.Frame(layers_frame)
        control_buttons_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Button(control_buttons_frame, text="Показать всё", 
                  command=self.select_all_layers,
                  style='Mobile.TButton' if self.is_mobile else 'Black.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(control_buttons_frame, text="Погасить всё", 
                  command=self.deselect_all_layers,
                  style='Mobile.TButton' if self.is_mobile else 'Black.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        
  
        title_label = ttk.Label(layers_frame, text="Активные слои", 
                               font=('Arial', 10, 'bold'),
                               foreground='#2C3E50')
        title_label.pack(pady=(5, 8))
        
 
        self.setup_layers_scroll_area(layers_frame)
    
    def setup_layers_scroll_area(self, parent):
        """Настраивает область прокрутки для слоев"""
        layers_container = ttk.Frame(parent)
        layers_container.pack(fill=tk.BOTH, expand=True)
        
        canvas_height = 150 if self.is_mobile else 200
        
        self.layers_canvas = tk.Canvas(layers_container, height=canvas_height)
        scrollbar = ttk.Scrollbar(layers_container, orient="vertical", command=self.layers_canvas.yview)
        self.layers_scrollable_frame = ttk.Frame(self.layers_canvas)
        
        self.layers_scrollable_frame.bind(
            "<Configure>",
            lambda e: self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))
        )
        
        self.layers_canvas.create_window((0, 0), window=self.layers_scrollable_frame, anchor="nw")
        self.layers_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.layers_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.enable_scroll_binding()
    
    def setup_plot_panel(self, parent):
        """Настраивает панель графика"""
        self.plot_frame = ttk.LabelFrame(parent, text="График решения", padding="5")
        self.plot_frame.pack(fill=tk.BOTH, expand=True)
        
        figsize = (8, 6) if self.is_mobile else (10, 8)
        self.fig = plt.Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.toolbar = None
    
    def setup_styles(self):
        """Настраивает стили для разных устройств"""
        style = ttk.Style()

        style.configure('Black.TButton', 
                       font=('Arial', 10, 'bold'),
                       background='#000000',
                       foreground='black')

        style.configure('Mobile.TButton',
                       font=('Arial', 12, 'bold'),
                       background='#2C2C2C',
                       foreground='black',
                       padding=(10, 8))

        style.configure('Active.TButton',
                       font=('Arial', 10),
                       background='#4CAF50',
                       foreground='black',
                       padding=(5, 3))

        style.configure('Inactive.TButton',
                       font=('Arial', 10),
                       background='#B0B0B0',
                       foreground='black',
                       padding=(5, 3))
    
    def enable_scroll_binding(self):
        """Включает прокрутку колесиком мыши"""
        def _on_mousewheel(event):
            self.layers_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        self.layers_canvas.bind("<MouseWheel>", _on_mousewheel)
        self.layers_scrollable_frame.bind("<MouseWheel>", _on_mousewheel)

    def validate_input(self, gamma, T, n, m, layers_str):
        """Валидация ввода"""
        # Проверка gamma
        if gamma <= 0:
            raise ValueError("Коэффициент температуропроводности γ² должен быть положительным числом")
        
        # Проверка T
        if T <= 0:
            raise ValueError("Время T должно быть положительным числом")
        if T > 1000:
            raise ValueError("Время T не должно превышать 1000 для устойчивости расчета")
        
        # Проверка n
        if n < 2:
            raise ValueError("Число разбиений по пространству n должно быть не менее 2")
        if n > 1000:
            raise ValueError("Число разбиений по пространству n не должно превышать 1000")
        
        # Проверка m
        if m < 2:
            raise ValueError("Число разбиений по времени m должно быть не менее 2")
        if m > 1000000:
            raise ValueError("Число разбиений по времени m не должно превышать 1,000,000")
        
        # Проверка параметров граничных условий
        bc_type = self.boundary_conditions.get()
        if bc_type in ["convection_right", "mixed"]:
            alpha = self.alpha.get()
            beta = self.beta.get()
            if alpha <= 0:
                raise ValueError("Коэффициент α должен быть положительным")
            if beta <= 0:
                raise ValueError("Коэффициент β должен быть положительным")
        
        # Проверка формата слоев
        try:
            layers = [int(x.strip()) for x in layers_str.split(',')]
            if not layers:
                raise ValueError("Должен быть указан хотя бы один слой")
            
            for layer in layers:
                if layer < 0:
                    raise ValueError(f"Номер слоя не может быть отрицательным: {layer}")
                if layer > m:
                    raise ValueError(f"Номер слоя {layer} превышает максимальное количество шагов по времени m={m}")
            
            if len(layers) != len(set(layers)):
                raise ValueError("Номера слоев должны быть уникальными")
                
            if len(layers) > 20:
                raise ValueError("Количество слоев не должно превышать 20")
                
        except ValueError as e:
            if "invalid literal" in str(e):
                raise ValueError("Неверный формат слоев. Используйте формат: 0,100,500,1000")
            else:
                raise e
        
        return layers

    def show_help(self):
        """Показывает окно справки с информацией о граничных условиях"""
        help_text = """
СПРАВКА О ЗАДАЧЕ И ПРОГРАММЕ

Программа решает уравнение теплопроводности численным методом 
с различными граничными условиями.

                                    ПОСТАНОВКА ЗАДАЧИ

Основное уравнение:
∂u/∂t = γ²·∂²u/∂x² + g(x,t)

где:
• u(x,t) - температура в точке x в момент времени t
• γ² - коэффициент температуропроводности
• g(x,t) = x·cos(t) - функция источника тепла

ГЕОМЕТРИЧЕСКАЯ ПОСТАНОВКА:
• Стержень длиной 1 (x ∈ [0, 1])
• Время изменяется от 0 до T (t ∈ [0, T])

НАЧАЛЬНОЕ УСЛОВИЕ:
• u(x,0) = -x² + 4x + 1  (начальное распределение температуры)

ГРАНИЧНЫЕ УСЛОВИЯ:

1. Дирихле:
   • u(0,t) = 1  (постоянная температура на левом конце)
   • u(1,t) = 4  (постоянная температура на правом конце)
   
   Физическая интерпретация:
   Концы стержня поддерживаются при постоянных температурах
   1°C и 4°C соответственно.

2. Нейман:
   • u'(0,t) = 0  (нулевой тепловой поток через левую границу)
   • u(1,t) = 4   (постоянная температура на правом конце)
   
   Физическая интерпретация:
   Левый конец идеально изолирован (нет теплообмена с окружающей средой),
   правый конец поддерживается при температуре 4°C.

3. Робин:
   • u(0,t) = 1                       (постоянная температура слева)
   • α·u'(1,t) + β·u(1,t) = μ         (условие теплообмена справа)
   где μ = β·θ
   
   Физическая интерпретация:
   Левый конец поддерживается при температуре 1°C,
   на правом конце происходит теплообмен с окружающей средой
   по закону Ньютона.

4. СМЕШАННЫЕ УСЛОВИЯ:
   • u'(0,t) = 0                      (теплоизоляция слева)
   • α·u'(1,t) + β·u(1,t) = μ         (конвекция справа (условие Робина))
   
   Физическая инетрпретация: Комбинация случаев 2 и 3.
   Левый конец изолирован — тепло не уходит;
   Правый конец обменивается теплом со средой


ПАРАМЕТРЫ ГРАНИЧНЫХ УСЛОВИЙ:

α (альфа) - коэффициент теплопроводности материала
β (бета) - коэффициент теплообмена с окружающей средой
θ (тета) - температура окружающей среды
μ (мю) - правая часть условия конвекции

                                    ИНСТРУКЦИЯ ПОЛЬЗОВАТЕЛЮ

Используется явная разностная схема для решения уравнения теплопроводности:

u_i^{j+1} = u_i^j + γ²·(τ/h²)·(u_{i-1}^j - 2u_i^j + u_{i+1}^j) + τ·g(x_i, t_j)

где:
• h = 1/n - шаг по пространству
• τ = T/m - шаг по времени

УСЛОВИЕ УСТОЙЧИВОСТИ СХЕМЫ:

τ ≤ h²/(2γ²)

Если это условие нарушено, программа предупредит пользователя
и перестанет работать.


ОСНОВНЫЕ КНОПКИ УПРАВЛЕНИЯ:
• ВЫЧИСЛИТЬ - Запуск расчета уравнения теплопроводности 
• 2D - Показать график распределения температуры по координате X в выбранные моменты времени
• 3D - Показать 3D поверхность распределения температуры с выделением слоев
• СОХРАНИТЬ ДАННЫЕ - Экспорт численных результатов в файл 
• ПРОВЕРКА СХОДИМОСТИ - Анализ точности решения при последовательном сгущении сетки

ПОСЛЕДОВАТЕЛЬНОСТЬ РАБОТЫ:

ШАГ 1: ВЫБОР ГРАНИЧНЫХ УСЛОВИЙ
1. Выберите тип граничных условий:
   • Дирихле
   • Нейман  
   • Робин
   • Смешанные

2. Для условий с конвекцией задайте параметры:
   • α, β, θ
   • Нажмите кнопку "μ = β·θ" для расчета μ

ШАГ 2: ЗАДАНИЕ ПАРАМЕТРОВ РАСЧЕТА
1. γ² (температуропроводность)
2. T (время расчета)
3. n (число разбиений по x)
4. m (число разбиений по t)
5. Слои показа

ШАГ 3: ВЫЧИСЛЕНИЕ
1. Нажмите кнопку "ВЫЧИСЛИТЬ"
2. Дождитесь завершения расчета
3. Если схема неустойчива, программа сообщит об этом


ШАГ 4: УПРАВЛЕНИЕ СЛОЯМИ
В панели "Активные слои":
• (●) - слой отображается
• (○) - слой скрыт
• "Показать всё" - отобразить все слои
• "Погасить всё" - скрыть все слои

ШАГ 5: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
1. Нажмите "СОХРАНИТЬ ДАННЫЕ"
2. Выберите какие слои сохранить:
   • Только выбранные (активные) слои
   • Все слои 

ДОПОЛНИТЕЛЬНЫЕ ВОЗМОЖНОСТИ:

1. АНАЛИЗ УСЛОВИЙ:
   • Нажмите "АНАЛИЗ УСЛОВИЙ"
   • Получите подробную информацию о выбранных
     граничных условиях и их физической интерпретации

2. ПРОВЕРКА СХОДИМОСТИ:
   • Нажмите "ПРОВЕРКА СХОДИМОСТИ"
   • Программа выполнит расчет на последовательности
     сгущающихся сеток
   • Определит порядок сходимости метода
   • Покажет, достигается ли требуемая точность


ТЕХНИЧЕСКАЯ ИНФОРМАЦИЯ:

• Язык программирования: Python
• Библиотеки: NumPy, Matplotlib, Tkinter
• Метод: явная разностная схема
"""
        
        help_window = tk.Toplevel(self.root)
        help_window.title("Справка по граничным условиям")
        help_window.geometry("1000x800")
        
        text_frame = ttk.Frame(help_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=('Arial', 11),
                             padx=10, pady=10, bg='#f8f9fa')
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)
        
        close_button = ttk.Button(help_window, text="Закрыть", 
                                 command=help_window.destroy,
                                 style='Black.TButton')
        close_button.pack(pady=10)

    def create_layer_buttons(self, layers_to_show):
        """Создает кнопки для выбора слоев"""
        for widget in self.layers_scrollable_frame.winfo_children():
            widget.destroy()
        self.layer_buttons = []
        
        if hasattr(self, 't') and self.t is not None:
            self.selected_layers = set(layer for layer in layers_to_show if 0 <= layer < len(self.t))
        else:
            self.selected_layers = set()
        
        for i, layer in enumerate(layers_to_show):
            if hasattr(self, 't') and self.t is not None and 0 <= layer < len(self.t):
                if layer in self.selected_layers:
                    btn_style = 'Active.TButton'
                    btn_text = f"● Слой {layer} (t={self.t[layer]:.3f})"
                else:
                    btn_style = 'Inactive.TButton' 
                    btn_text = f"○ Слой {layer} (t={self.t[layer]:.3f})"
                
                btn = ttk.Button(
                    self.layers_scrollable_frame,
                    text=btn_text,
                    command=lambda l=layer, idx=i: self.toggle_layer(l, idx),
                    style=btn_style
                )
                btn.pack(fill=tk.X, pady=2)
                self.layer_buttons.append(btn)
        
        self.layers_canvas.configure(scrollregion=self.layers_canvas.bbox("all"))

    def toggle_layer(self, layer, button_index):
        """Переключает видимость слоя"""
        if layer in self.selected_layers:
            self.selected_layers.remove(layer)
            self.layer_buttons[button_index].configure(
                text=f"○ Слой {layer} (t={self.t[layer]:.3f})",
                style='Inactive.TButton'
            )
        else:
            self.selected_layers.add(layer)
            self.layer_buttons[button_index].configure(
                text=f"● Слой {layer} (t={self.t[layer]:.3f})",
                style='Active.TButton'
            )

        if self.current_view == "3D":
            self.update_3d_highlight()
        elif self.current_view == "2D":
            self.update_2d_highlight()
    
    def select_all_layers(self):
        """Выбирает все слои"""
        layers_to_show = [int(x.strip()) for x in self.layers_var.get().split(',')]
        if hasattr(self, 't') and self.t is not None:
            self.selected_layers = set(layer for layer in layers_to_show if 0 <= layer < len(self.t))
        else:
            self.selected_layers = set()

        for i, btn in enumerate(self.layer_buttons):
            if i < len(layers_to_show):
                btn.configure(
                    text=f"● Слой {layers_to_show[i]} (t={self.t[layers_to_show[i]]:.3f})",
                    style='Active.TButton'
                )

        if self.current_view == "3D":
            self.update_3d_highlight()
        elif self.current_view == "2D":
            self.update_2d_highlight()

    def deselect_all_layers(self):
        """Отменяет выбор всех слоев"""
        layers_to_show = [int(x.strip()) for x in self.layers_var.get().split(',')]
        self.selected_layers.clear()

        for i, btn in enumerate(self.layer_buttons):
            if i < len(layers_to_show):
                btn.configure(
                    text=f"○ Слой {layers_to_show[i]} (t={self.t[layers_to_show[i]]:.3f})",
                    style='Inactive.TButton'
                )

        if self.current_view == "3D":
            self.update_3d_highlight()
        elif self.current_view == "2D":
            self.update_2d_highlight()
    
    def check_stability(self, gamma, T, n, m):
        """Проверяет условие устойчивости"""
        h = 1.0 / n
        tau = T / m
        stability_condition = h**2 / (2 * gamma)
        
        is_stable = tau <= stability_condition
        
        if not is_stable:
            recommended_m = int(np.ceil(T * (2 * gamma) / h**2))
        else:
            recommended_m = m
        
        stability_info = {
            'is_stable': is_stable,
            'tau': tau,
            'stability_condition': stability_condition,
            'ratio': tau / stability_condition if stability_condition > 0 else float('inf'),
            'recommended_m': recommended_m
        }
        
        return stability_info

    def show_stability_warning(self, stability_info, gamma, T, n, m):
        """Показывает предупреждение о неустойчивости"""
        warning_text = f"""
ВНИМАНИЕ: Схема может быть неустойчива!

Параметры:
• γ² = {gamma}
• T = {T}
• n = {n}
• m = {m}

Вычисления:
• h = 1/{n} = {1.0/n:.6f}
• τ = T/m = {T}/{m} = {T/m:.6e}
• τ_max = h²/(2γ²) = {stability_info['stability_condition']:.6e}

Условие устойчивости: τ ≤ τ_max
Текущее значение: {stability_info['ratio']:.2f} > 1

"""
        
        warning_window = tk.Toplevel(self.root)
        warning_window.title("Предупреждение об устойчивости")
        warning_window.geometry("600x400")
        
        text_widget = tk.Text(warning_window, wrap=tk.WORD, font=('Arial', 10),
                             padx=10, pady=10, bg='#fff3cd')
        scrollbar = ttk.Scrollbar(warning_window, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget.insert(tk.END, warning_text)
        text_widget.config(state=tk.DISABLED)
        
        button_frame = ttk.Frame(warning_window)
        button_frame.pack(fill=tk.X, pady=10)
        
        continue_calc = [False]
        
        def on_continue():
            continue_calc[0] = True
            warning_window.destroy()
        
        def on_cancel():
            continue_calc[0] = False
            warning_window.destroy()
        
        ttk.Button(button_frame, text="ПРОДОЛЖИТЬ", command=on_continue).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="ОТМЕНА", command=on_cancel).pack(side=tk.RIGHT, padx=5)
        
        warning_window.transient(self.root)
        warning_window.grab_set()
        self.root.wait_window(warning_window)
        
        return continue_calc[0]

    def solve_heat_equation(self, gamma, g, T, n, m, layers_to_show):
        """Решает уравнение теплопроводности с различными граничными условиями"""
        h = 1.0 / n
        tau = T / m

        x = np.linspace(0, 1, n + 1)
        t = np.linspace(0, T, m + 1)
        u = np.zeros((n + 1, m + 1))
        
        
        phi = lambda x: -x**2 + 4*x + 1
        u[:, 0] = phi(x)
        
        
        bc_type = self.boundary_conditions.get()
        alpha_val = self.alpha.get()
        beta_val = self.beta.get()
        mu_val = self.mu.get()
        
        
        if bc_type == "standard":
            u[0, 0] = 1.0
            u[n, 0] = 4.0
        elif bc_type == "insulation_left":
            
            u[0, 0] = u[1, 0]
            u[n, 0] = 4.0
        elif bc_type == "convection_right":
            u[0, 0] = 1.0
            
            u[n, 0] = (mu_val + (alpha_val/h) * u[n-1, 0]) / (beta_val + alpha_val/h)
        elif bc_type == "mixed":
            u[0, 0] = u[1, 0]
            u[n, 0] = (mu_val + (alpha_val/h) * u[n-1, 0]) / (beta_val + alpha_val/h)
        
        
        gamma_tau_h2 = gamma * tau / h**2
        
        
        for j in range(m):
            
            u[1:n, j+1] = (u[1:n, j] + 
                          gamma_tau_h2 * (u[0:n-1, j] - 2*u[1:n, j] + u[2:n+1, j]) + 
                          tau * g(x[1:n], t[j]))
            
            
            self.apply_boundary_conditions(u, x, t[j+1], j+1, h, bc_type, 
                                          alpha_val, beta_val, mu_val)
        
        return x, t, u
    
    def apply_boundary_conditions(self, u, x, t, j, h, bc_type, alpha, beta, mu):
        """Применяет выбранные граничные условия"""
        n = len(x) - 1
        
        if bc_type == "standard":
            
            u[0, j] = 1.0
            u[n, j] = 4.0
            
        elif bc_type == "insulation_left":
            
            u[0, j] = u[1, j]
            u[n, j] = 4.0
            
        elif bc_type == "convection_right":
            
            u[0, j] = 1.0
            u[n, j] = (mu + (alpha/h) * u[n-1, j]) / (beta + alpha/h)
            
        elif bc_type == "mixed":
            
            u[0, j] = u[1, j]  
            u[n, j] = (mu + (alpha/h) * u[n-1, j]) / (beta + alpha/h)

    def solve(self):
        """Основная функция решения"""
        try:
            gamma = float(self.gamma_var.get())
            T = float(self.T_var.get())
            n = int(self.n_var.get())
            m = int(self.m_var.get())
            layers_str = self.layers_var.get()
            
            layers_to_show = self.validate_input(gamma, T, n, m, layers_str)
            
            stability_info = self.check_stability(gamma, T, n, m)
            
            g = lambda x, t: x * np.cos(t)
            
            if not stability_info['is_stable']:
                continue_calc = self.show_stability_warning(stability_info, gamma, T, n, m)
                if not continue_calc:
                    return
            
            self.x, self.t, self.u = self.solve_heat_equation(gamma, g, T, n, m, layers_to_show)
            
            self.create_layer_buttons(layers_to_show)
            self.show_2d()
            
            bc_type = self.boundary_conditions.get()
            bc_info = {
                "standard": "Дирихле: u(0)=1, u(1)=4",
                "insulation_left": f"Нейман: u'(0)=0, u(1)=4",
                "convection_right": f"Робин: u(0)=1, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}",
                "mixed": f"Смешанные: u'(0)=0, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}"
            }
            
            messagebox.showinfo("Успех", 
                              f"Расчет завершен!\n\n"
                              f"Граничные условия: {bc_info[bc_type]}\n"
                              f"Устойчивость: {'ДА' if stability_info['is_stable'] else 'НЕТ'}")
            
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
        except Exception as e:
            messagebox.showerror("Ошибка", f"Произошла ошибка:\n{str(e)}")

    def show_2d(self):
        """Показывает 2D график"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "2D"
        layers_to_show = [int(x.strip()) for x in self.layers_var.get().split(',')]
        
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(layers_to_show)))
        
        for idx, layer in enumerate(layers_to_show):
            if 0 <= layer < len(self.t):
                if layer in self.selected_layers:
                    linewidth = 2
                    alpha = 1.0
                    linestyle = '-'
                    marker = 'o'
                    markersize = 6
                    markevery_val = 0.05
                    color = colors[idx]
                    zorder = 10
                else:
                    linewidth = 1
                    alpha = 0.2
                    linestyle = '--'
                    marker = ''
                    markersize = 0
                    markevery_val = None
                    color = 'gray'
                    zorder = 1
            
                ax.plot(self.x, self.u[:, layer], 
                       color=color,
                       linewidth=linewidth,
                       alpha=alpha,
                       linestyle=linestyle,
                       marker=marker,
                       markersize=markersize,
                       markevery=markevery_val,
                       label=f't = {self.t[layer]:.3f} (слой {layer})',
                       zorder=zorder)
        
        # Настройка графика
        bc_type = self.boundary_conditions.get()
        bc_titles = {
            "standard": "Дирихле: u(0)=1, u(1)=4",
            "insulation_left": "Нейман: u'(0)=0, u(1)=4",
            "convection_right": f"Робин: u(0)=1, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}",
            "mixed": f"Смешанные: u'(0)=0, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}"
        }
        
        ax.set_xlabel('Координата x', fontsize=14, fontweight='bold')
        ax.set_ylabel('Температура u(x, t)', fontsize=14, fontweight='bold')
        ax.set_title(f'Распределение температуры\n{bc_titles[bc_type]}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
        
        self.fig.tight_layout()
        self.canvas.draw()
        self.plot_frame.configure(text="2D График")

    def show_3d(self):
        """Показывает 3D график"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните расчет!")
            return
            
        self.current_view = "3D"
        layers_to_show = [int(x.strip()) for x in self.layers_var.get().split(',')]
        
        self.fig.clear()
        ax = self.fig.add_subplot(111, projection='3d')
        
        
        step_x = max(1, len(self.x) // 20)
        step_t = max(1, len(self.t) // 50)
        
        X = self.x[::step_x]
        T_reduced = self.t[::step_t]
        U_reduced = self.u[::step_x, ::step_t]
        
        X_grid, T_grid = np.meshgrid(X, T_reduced)
        U_grid = U_reduced.T
        
       
        surf = ax.plot_surface(X_grid, T_grid, U_grid, 
                              cmap='plasma',
                              alpha=0.3,
                              linewidth=0.05,
                              antialiased=True,
                              edgecolor='lightgray')
        
       
        colors = plt.cm.tab10(np.linspace(0, 1, len(layers_to_show)))
        
        for idx, layer in enumerate(layers_to_show):
            if 0 <= layer < len(self.t):
                if layer in self.selected_layers:
                    linewidth = 3
                    alpha = 1.0
                    linestyle = '-'
                    color = colors[idx]
                else:
                    linewidth = 1
                    alpha = 0.3
                    linestyle = '--'
                    color = 'gray'
                
                ax.plot(self.x, 
                       np.full_like(self.x, self.t[layer]), 
                       self.u[:, layer],
                       color=color,
                       linewidth=linewidth,
                       linestyle=linestyle,
                       alpha=alpha,
                       label=f't = {self.t[layer]:.3f}')
        
        # Настройка графика
        bc_type = self.boundary_conditions.get()
        bc_titles = {
            "standard": "Дирихле: u(0)=1, u(1)=4",
            "insulation_left": "Нейман: u'(0)=0, u(1)=4",
            "convection_right": f"Робин: u(0)=1, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}",
            "mixed": f"Смешанные: u'(0)=0, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}"
        }
        
        ax.set_xlabel('Координата x', fontsize=12)
        ax.set_ylabel('Время t', fontsize=12)
        ax.set_zlabel('Температура u(x,t)', fontsize=12)
        ax.set_title(f'3D распределение температуры\n{bc_titles[bc_type]}', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.legend(fontsize=10)
        ax.view_init(elev=25, azim=-60)
        
        self.fig.tight_layout()
        self.canvas.draw()
        self.plot_frame.configure(text="3D График")

    def update_2d_highlight(self):
        """Обновляет 2D график"""
        if self.current_view == "2D" and self.u is not None:
            self.show_2d()

    def update_3d_highlight(self):
        """Обновляет 3D график"""
        if self.current_view == "3D" and self.u is not None:
            self.show_3d()

    def save_current_plot_data(self):
        """Сохраняет данные текущего графика с выбором слоев"""
        if self.u is None:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения!")
            return
        
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Определяем тип текущего графика (2D или 3D)
            view_type = "2D" if self.current_view == "2D" else "3D"
            
            # Определяем фактическое количество слоев
            total_calculated = len(self.t) if hasattr(self, 't') and self.t is not None else 0
            layers_from_settings = [int(x.strip()) for x in self.layers_var.get().split(',')]
            selected_count = len(self.selected_layers)
            
            # Получаем название граничных условий для имени файла
            bc_type = self.boundary_conditions.get()
            bc_names = {
                "standard": "Дирихле",
                "insulation_left": "Нейман", 
                "convection_right": "Робин",
                "mixed": "Смешанные"
            }
            bc_name = bc_names.get(bc_type, "Неизвестно")
            
            # Диалог выбора типа сохранения
            choice_window = tk.Toplevel(self.root)
            choice_window.title(f"Сохранение данных - {bc_name} ({view_type})")
            choice_window.geometry("300x200")
            choice_window.resizable(False, False)
            choice_window.transient(self.root)
            choice_window.grab_set()
            
            ttk.Label(choice_window, text="Выберите, какие слои сохранить:", 
                     font=('Arial', 13, 'bold')).pack(pady=10)
            
            save_choice = tk.StringVar(value="only_selected")
            
            def on_save():
                choice_window.destroy()
                self._perform_save(save_choice.get(), timestamp, total_calculated, bc_name, view_type)
            
            frame = ttk.Frame(choice_window)
            frame.pack(pady=10, fill=tk.X, expand=True)
            
            # Три варианта сохранения:
            ttk.Radiobutton(frame, text="Только выбранные слои", 
                           variable=save_choice, value="only_selected").pack(anchor=tk.W, pady=5)
            
            ttk.Radiobutton(frame, text="Все слои", 
                           variable=save_choice, value="all_calculated").pack(anchor=tk.W, pady=5)
            
            # Кнопки
            btn_frame = ttk.Frame(choice_window)
            btn_frame.pack(pady=20)
            
            ttk.Button(btn_frame, text="Сохранить", command=on_save,
                      style='Black.TButton').pack(side=tk.LEFT, padx=10)
            ttk.Button(btn_frame, text="Отмена", 
                      command=choice_window.destroy).pack(side=tk.LEFT, padx=10)
            
            # Центрируем диалог
            choice_window.update_idletasks()
            x = (self.root.winfo_screenwidth() - choice_window.winfo_width()) // 2
            y = (self.root.winfo_screenheight() - choice_window.winfo_height()) // 2
            choice_window.geometry(f"+{x}+{y}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть диалог сохранения:\n{str(e)}")

    def _perform_save(self, save_choice, timestamp, total_calculated, bc_name, view_type):
        """Выполняет сохранение данных в зависимости от выбора"""
        try:
            # Определяем, какие слои сохранять
            if save_choice == "only_selected":
                # Только выбранные (активные) слои
                layers_to_save = sorted(list(self.selected_layers))
                layers_type_description = "выбранные_слои"
            else:  
                # ВСЕ рассчитанные слои
                layers_to_save = list(range(total_calculated))
                layers_type_description = "все_слои"
            
            # Проверяем, есть ли слои для сохранения
            if not layers_to_save:
                messagebox.showwarning("Предупреждение", 
                                     "Нет слоев для сохранения!")
                return
            
            # Формируем имя файла с указанием типа графика (2D/3D)
            filename_suffix = f"{bc_name}_{view_type}_{layers_type_description}_{timestamp}"
            
            # Диалог сохранения файла
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[
                    ("Текстовые файлы", "*.txt"), 
                    ("CSV файлы", "*.csv"), 
                    ("Все файлы", "*.*")
                ],
                initialfile=f"{filename_suffix}.txt"
            )
            
            if not filename:
                return
            
            # Сохраняем данные в текстовом формате
            with open(filename, 'w', encoding='utf-8') as f:
                # Заголовок файла
                bc_type = self.boundary_conditions.get()
                bc_info = {
                    "standard": "Дирихле: u(0)=1, u(1)=4",
                    "insulation_left": f"Нейман: u'(0)=0, u(1)=4",
                    "convection_right": f"Робин: u(0)=1, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}",
                    "mixed": f"Смешанные: u'(0)=0, {self.alpha.get()}u'(1)+{self.beta.get()}u(1)={self.mu.get()}"
                }
                
                f.write("ДАННЫЕ РЕШЕНИЯ УРАВНЕНИЯ ТЕПЛОПРОВОДНОСТИ\n")
                f.write("="*80 + "\n")
                f.write(f"Время сохранения: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Граничные условия: {bc_info[bc_type]}\n")
                f.write(f"Тип графика: {view_type}\n")  # Добавляем информацию о типе графика
                f.write(f"Параметры: γ²={self.gamma_var.get()}, T={self.T_var.get()}, "
                       f"n={self.n_var.get()}, m={self.m_var.get()}\n")
                
                # Только для условий Робин и Смешанные добавляем дополнительные параметры
                if bc_type in ["convection_right", "mixed"]:
                    f.write(f"Параметры граничных условий: α={self.alpha.get()}, β={self.beta.get()}, "
                           f"μ={self.mu.get()}, θ={self.theta.get()}\n")
                
                f.write(f"Режим сохранения: {layers_type_description.upper()}\n")
                f.write(f"Всего сохранено слоев: {len(layers_to_save)} из {total_calculated}\n")
                f.write("="*80 + "\n\n")
                
                # Сохраняем данные для каждого слоя в ТОЧНОМ требуемом формате
                saved_count = 0
                
                for layer in layers_to_save:
                    if 0 <= layer < len(self.t):
                        
                        f.write(f"Слой {layer}: t = {self.t[layer]:.8f}\n")
                        f.write("-" * 60 + "\n")  
                        f.write("x\t\tu(x,t)\n")  
                        f.write("-" * 60 + "\n")
                        
                        # Данные для каждой пространственной точки
                        for i in range(len(self.x)):
                            x_str = f"{self.x[i]:.8f}"
                            u_str = f"{self.u[i, layer]:.12f}"
                            f.write(f"{x_str}\t{u_str}\n")
                        
                        f.write("\n")  
                        saved_count += 1
            
            # Сообщение об успехе
            success_message = f"Данные сохранены в файл:\n{filename}\n\n"
            success_message += f"Тип графика: {view_type}\n"
            success_message += f"Граничные условия: {bc_name}\n"
            success_message += f"Сохранено слоев: {saved_count}"
            
            if save_choice == "all_calculated":
                success_message += f" из {total_calculated} рассчитанных"
                success_message += f"\nВременной диапазон: {self.t[0]:.3f} - {self.t[-1]:.3f}"
                success_message += f"\nШаг по времени: {self.t[1]-self.t[0]:.6f}"
            
            messagebox.showinfo("Успех", success_message)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")
    
             
    def show_convergence_dialog(self):
        """Показывает диалог для ввода параметров проверки сходимости"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Параметры проверки сеточной сходимости")
        dialog.geometry("650x200")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        uniform_font = ('Arial', 12)
        uniform_font1 = ('Arial', 11, 'bold')

        style = ttk.Style()
        style.configure('Uniform.TLabel', font=uniform_font)
        style.configure('Uniform.TButton', font=uniform_font1)
        style.configure('Uniform.TLabelframe', font=uniform_font)
        style.configure('Uniform.TLabelframe.Label', font=uniform_font)

        main_frame = ttk.Frame(dialog, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="ПАРАМЕТРЫ БАЗОВОЙ СЕТКИ", 
                 font=('Arial', 12, 'bold')).pack(anchor=tk.W, pady=(0, 10))
        
        # Параметры базовой сетки
        base_frame = ttk.LabelFrame(main_frame, text="Базовая сетка", padding="5", style='Uniform.TLabelframe')
        base_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(base_frame, text="n (разбиений по x):", style='Uniform.TLabel').grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        base_n_var = tk.StringVar(value="10")
        ttk.Entry(base_frame, textvariable=base_n_var, width=10, font=uniform_font).grid(row=0, column=1, padx=5, pady=2)
        
        ttk.Label(base_frame, text="m (разбиений по t):", style='Uniform.TLabel').grid(row=0, column=2, sticky=tk.W, padx=5, pady=2)
        base_m_var = tk.StringVar(value="500")
        ttk.Entry(base_frame, textvariable=base_m_var, width=10, font=uniform_font).grid(row=0, column=3, padx=5, pady=2)
        
        ttk.Label(base_frame, text="T (время):", style='Uniform.TLabel').grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        base_T_var = tk.StringVar(value="1.0")
        ttk.Entry(base_frame, textvariable=base_T_var, width=10, font=uniform_font).grid(row=1, column=1, padx=5, pady=2)
        
        ttk.Label(base_frame, text="Слои (через запятую):", style='Uniform.TLabel').grid(row=1, column=2, sticky=tk.W, padx=5, pady=2)
        base_layers_var = tk.StringVar(value="0,100,200,300,400")
        ttk.Entry(base_frame, textvariable=base_layers_var, width=15, font=uniform_font).grid(row=1, column=3, padx=5, pady=2)
                    
        # Кнопки
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        def on_start():
            try:
                # Собираем параметры
                params = {
                    'base_n': int(base_n_var.get()),
                    'base_m': int(base_m_var.get()),
                    'base_T': float(base_T_var.get()),
                    'base_layers': [int(x.strip()) for x in base_layers_var.get().split(',')],
                    'space_refine': 2,
                    'time_refine': 4,
                    'max_iter': 5,
                    'target_accuracy': 1e-6
                }
                
                dialog.destroy()
                self.check_convergence(params)
                
            except ValueError as e:
                messagebox.showerror("Ошибка ввода", f"Некорректные параметры:\n{str(e)}")
        
        def on_cancel():
            dialog.destroy()

        ttk.Button(button_frame, text="ЗАПУСТИТЬ ПРОВЕРКУ", 
                  command=on_start, style='Uniform.TButton').pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="ОТМЕНА", 
                  command=on_cancel, style='Uniform.TButton').pack(side=tk.RIGHT, padx=5)

        dialog.update_idletasks()
        x = (self.root.winfo_screenwidth() - dialog.winfo_width()) // 2
        y = (self.root.winfo_screenheight() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{x}+{y}")
    
    def check_convergence(self, params):
        """Проверка сеточной сходимости с последовательным сравнением сеток"""
        try:
            gamma = float(self.gamma_var.get())
            
            results = []
            current_n = params['base_n']
            current_m = params['base_m']
            base_layers_indices = params['base_layers']

            base_layers_indices = [int(layer) for layer in base_layers_indices]

            progress_window = tk.Toplevel(self.root)
            progress_window.title("Проверка сходимости...")
            progress_window.geometry("400x100")
            progress_window.transient(self.root)
            
            ttk.Label(progress_window, text="Выполняется проверка сеточной сходимости...", 
                     font=('Arial', 10)).pack(pady=10)
            
            progress = ttk.Progressbar(progress_window, orient=tk.HORIZONTAL,
                                     length=300, mode='determinate')
            progress.pack(pady=10)
            progress['maximum'] = params['max_iter']

            progress_window.update_idletasks()
            x = (self.root.winfo_screenwidth() - progress_window.winfo_width()) // 2
            y = (self.root.winfo_screenheight() - progress_window.winfo_height()) // 2
            progress_window.geometry(f"+{x}+{y}")
            
            # Функция для источника тепла
            g = lambda x, t: x * np.cos(t)

            progress['value'] = 1
            progress_window.update()

            x_base, t_base, u_base = self.solve_heat_equation(
                gamma, g, params['base_T'], current_n, current_m, base_layers_indices  
            )

            target_times = []
            for layer_idx in base_layers_indices:
                if layer_idx < len(t_base):
                    target_times.append(t_base[layer_idx])

            if not target_times:
                num_targets = min(5, len(base_layers_indices))
                for i in range(num_targets):
                    rel_time = i / max(1, num_targets - 1)
                    target_times.append(rel_time * params['base_T'])
            
            # Сохраняем базовое решение
            base_result = {
                'x': x_base, 't': t_base, 'u': u_base,
                'params': {'n': current_n, 'm': current_m, 'T': params['base_T'], 'layers': base_layers_indices}
            }
            
            results.append({
                'sequence_name': f'Сетка 1 (базовая)',
                'params': {'n': current_n, 'm': current_m, 'T': params['base_T'], 'layers': base_layers_indices},
                'solution': base_result,
                'total_max_diff': 0,
                'convergence_rate': 0,
                'comparison_details': "БАЗОВАЯ СЕТКА"
            })
            
            prev_result = base_result
            iteration = 2
            self._prev_max_diff = None

            while iteration <= params['max_iter']:
                try:
                    # Сгущаем сетку
                    current_n *= params['space_refine']
                    current_m *= params['time_refine']
                    
                    print(f"\n--- Сетка {iteration} (n={current_n}, m={current_m}) ---")

                    progress['value'] = iteration
                    progress_window.update()

                    x_temp, t_fine, u_temp = self.solve_heat_equation(
                        gamma, g, params['base_T'], current_n, current_m, [0]  
                    )

                    new_layers_indices = []
                    for target_time in target_times:
                        idx = np.argmin(np.abs(t_fine - target_time))

                        time_diff = abs(t_fine[idx] - target_time)
                        time_tolerance = 0.001 * params['base_T'] 
                        
                        if time_diff <= time_tolerance:
                            if idx not in new_layers_indices:
                                new_layers_indices.append(idx)
                                print(f"  Время {target_time:.4f} → слой {idx} (t={t_fine[idx]:.4f}, разница={time_diff:.6f})")
                        else:
                            if idx not in new_layers_indices:
                                new_layers_indices.append(idx)
                                print(f"  Время {target_time:.4f} → ПРИБЛИЖЕННО слой {idx} (t={t_fine[idx]:.4f}, разница={time_diff:.6f})")
                    
                    # Убеждаемся, что есть хотя бы один слой
                    if not new_layers_indices:
                        new_layers_indices = [0]

                    new_layers_indices = sorted([int(idx) for idx in new_layers_indices])
                    print(f"  Итоговые слои для сетки {iteration}: {new_layers_indices}")
                    
                    #Теперь решаем уравнение с найденными слоями
                    progress['value'] = iteration
                    progress_window.update()
                    
                    x, t, u = self.solve_heat_equation(
                        gamma, g, params['base_T'], current_n, current_m, new_layers_indices  # Только 6 аргументов
                    )
                    
                    control_result = {
                        'x': x, 't': t, 'u': u,
                        'params': {
                            'n': current_n, 
                            'm': current_m, 
                            'T': params['base_T'], 
                            'layers': new_layers_indices
                        }
                    }
                    
                    #Сравниваем с предыдущей сеткой
                    comparison = self.compare_solutions(
                        prev_result, 
                        control_result, 
                        {'name': f'Сетка {iteration-1} → Сетка {iteration}'}
                    )
                    
                    if comparison['total_max_diff'] == float('inf'):
                        raise ValueError("Сравнение сеток не удалось")
                    
                    results.append({
                        'sequence_name': f'Сетка {iteration}',
                        'params': {'n': current_n, 'm': current_m, 'T': params['base_T'], 'layers': new_layers_indices},
                        'solution': control_result,
                        'total_max_diff': comparison['total_max_diff'],
                        'convergence_rate': comparison.get('convergence_rate', 0),
                        'comparison_details': comparison['comparison_details']
                    })
                    
                    # Проверяем условие остановки
                    if comparison['total_max_diff'] < params['target_accuracy']:
                        print(f"Достигнута целевая точность {params['target_accuracy']:.1e}")
                        break
                    
                    prev_result = control_result
                    iteration += 1
                    
                except Exception as e:
                    print(f"Ошибка на итерации {iteration}: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    messagebox.showwarning("Предупреждение", 
                                        f"Итерация {iteration} пропущена из-за ошибки:\n{str(e)}")
                    iteration += 1
                    continue
            
            progress_window.destroy()
            self.show_convergence_results(results, params)
            
        except Exception as e:
            if 'progress_window' in locals():
                progress_window.destroy()
            messagebox.showerror("Ошибка", f"Ошибка при проверке сходимости:\n{str(e)}")

    def compare_solutions(self, base, control, sequence_info):
        """Сравнивает решения на двух сетках"""
        try:
            # Проверяем наличие необходимых данных
            if base is None or control is None:
                raise ValueError("Отсутствуют данные для сравнения")
            
            if 'x' not in base or 't' not in base or 'u' not in base:
                raise ValueError("Некорректная базовая сетка")
                
            if 'x' not in control or 't' not in control or 'u' not in control:
                raise ValueError("Некорректная контрольная сетка")
            
            # Получаем параметры сеток
            base_params = base.get('params', {})
            control_params = control.get('params', {})
            
            base_n = base_params.get('n', 0)
            base_m = base_params.get('m', 0)
            control_n = control_params.get('n', 0)
            control_m = control_params.get('m', 0)
            
            if base_n == 0 or base_m == 0 or control_n == 0 or control_m == 0:
                raise ValueError("Некорректные параметры сеток")
            
            # Получаем слои для сравнения
            base_layers = base_params.get('layers', [])
            control_layers = control_params.get('layers', [])
            
            if not base_layers:
                if len(base['t']) > 0:
                    num_layers = min(5, len(base['t']))
                    step = max(1, len(base['t']) // num_layers)
                    base_layers = [i * step for i in range(num_layers)]
                    if base_layers and base_layers[-1] >= len(base['t']):
                        base_layers[-1] = len(base['t']) - 1
                else:
                    base_layers = [0]
            
            # Находим общие моменты времени
            common_time_points = []
            
            for base_layer in base_layers:
                if base_layer >= len(base['t']):
                    continue
                
                base_time = base['t'][base_layer]
                
                if len(control['t']) == 0:
                    continue
                
                # Находим индекс слоя с ближайшим временем
                control_layer = np.argmin(np.abs(control['t'] - base_time))
                control_time = control['t'][control_layer]
                
                # Проверяем, что времена достаточно близки
                time_tolerance = 0.05 * max(abs(base_time), 1e-10)
                if abs(base_time - control_time) > time_tolerance and base_time > 1e-10:
                    continue
                
                common_time_points.append({
                    'base_layer': base_layer,
                    'base_time': base_time,
                    'control_layer': control_layer,
                    'control_time': control_time,
                    'time_diff': abs(base_time - control_time)
                })
            
            if not common_time_points:
                if len(base['t']) > 0 and len(control['t']) > 0:
                    common_time_points.append({
                        'base_layer': min(0, len(base['t']) - 1),
                        'base_time': base['t'][0],
                        'control_layer': min(0, len(control['t']) - 1),
                        'control_time': control['t'][0],
                        'time_diff': abs(base['t'][0] - control['t'][0])
                    })
                else:
                    raise ValueError("Не удалось найти общие моменты времени для сравнения")
            
            # Проверяем массивы
            if base['u'].size == 0 or control['u'].size == 0:
                raise ValueError("Пустые массивы решений")
            
            # Сравниваем решения
            max_layer_diff = 0
            total_l2_norm = 0
            layer_differences = []
            
            for time_point in common_time_points:
                base_layer = time_point['base_layer']
                control_layer = time_point['control_layer']
                
                # Проверяем границы
                if (base_layer >= base['u'].shape[1] or 
                    control_layer >= control['u'].shape[1]):
                    continue
                
                # Получаем решения для этих слоев
                base_solution = base['u'][:, base_layer]
                control_solution = control['u'][:, control_layer]
                
                # Интерполируем контрольное решение на узлы базовой сетки
                control_interpolated = np.interp(
                    base['x'],
                    control['x'],
                    control_solution
                )
                
                # Вычисляем разности
                differences = base_solution - control_interpolated
                abs_differences = np.abs(differences)
                
                # Находим статистику
                max_diff = np.max(abs_differences)
                max_diff_idx = np.argmax(abs_differences)
                avg_diff = np.mean(abs_differences)
                
                # Вычисляем нормы ошибки
                l2_norm = np.sqrt(np.sum(differences**2))
                l1_norm = np.sum(abs_differences)
                rel_error = max_diff / max(np.max(np.abs(base_solution)), 1e-10)
                
                # Сохраняем информацию
                layer_info = {
                    'base_layer': base_layer,
                    'control_layer': control_layer,
                    'base_time': time_point['base_time'],
                    'control_time': time_point['control_time'],
                    'max_diff': max_diff,
                    'max_diff_x': base['x'][max_diff_idx] if max_diff_idx < len(base['x']) else 0,
                    'max_diff_base_value': base_solution[max_diff_idx] if max_diff_idx < len(base_solution) else 0,
                    'max_diff_control_value': control_interpolated[max_diff_idx] if max_diff_idx < len(control_interpolated) else 0,
                    'avg_diff': avg_diff,
                    'l2_norm': l2_norm,
                    'l1_norm': l1_norm,
                    'rel_error': rel_error,
                    'num_points_compared': len(base['x'])
                }
                
                layer_differences.append(layer_info)
                
                # Обновляем глобальный максимум
                if max_diff > max_layer_diff:
                    max_layer_diff = max_diff
                
                # Суммируем L2 нормы
                total_l2_norm += l2_norm
            
            if not layer_differences:
                raise ValueError("Не удалось выполнить ни одного сравнения")
            
            # Вычисляем среднюю L2 норму
            avg_l2_norm = total_l2_norm / len(layer_differences) if layer_differences else 0
            
            # Вычисляем порядок сходимости
            convergence_rate = 0
            
            if (hasattr(self, '_prev_max_diff') and 
                self._prev_max_diff is not None and 
                self._prev_max_diff > 0 and 
                max_layer_diff > 0 and
                max_layer_diff < self._prev_max_diff and
                control_n > base_n):
                
                h_ratio = control_n / base_n
                convergence_rate = np.log(self._prev_max_diff / max_layer_diff) / np.log(h_ratio)
            
            # Обновляем предыдущую разницу
            self._prev_max_diff = max_layer_diff
            
            # Формируем итоговое описание
            comparison_details = (
                f"Сравнение {base_n}×{base_m} → {control_n}×{control_m}. "
                f"Макс. отличие: {max_layer_diff:.3e}, "
                f"Сравнений: {len(layer_differences)}"
            )
            
            return {
                'sequence_name': sequence_info.get('name', 'Неизвестное сравнение'),
                'layer_differences': layer_differences,
                'total_max_diff': max_layer_diff,
                'avg_l2_norm': avg_l2_norm,
                'convergence_rate': convergence_rate,
                'grid_ratio': control_n / base_n if base_n > 0 else 0,
                'comparison_details': comparison_details,
                'num_comparisons': len(layer_differences)
            }
        
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            
            return {
                'sequence_name': sequence_info.get('name', 'Ошибочное сравнение'),
                'layer_differences': [],
                'total_max_diff': float('inf'),
                'avg_l2_norm': float('inf'),
                'convergence_rate': 0,
                'grid_ratio': 0,
                'comparison_details': f"Ошибка: {str(e)}",
                'num_comparisons': 0
            }
    
    def show_convergence_results(self, results, params):
        """Показывает красивые результаты проверки сходимости в виде таблицы"""
        result_window = tk.Toplevel(self.root)
        result_window.title("Результаты проверки сеточной сходимости")
        
        # ШРИФТЫ
        title_font = ('Arial', 13, 'bold')
        header_font = ('Arial', 12, 'bold')
        table_font = ('Arial', 11)
        explanation_font = ('Arial', 10)
        status_font = ('Arial', 11)
        
        # Основной контейнер с прокруткой
        main_frame = ttk.Frame(result_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Пояснение (компактное)
        explanation_frame = ttk.LabelFrame(main_frame, text="Пояснение", padding="5")
        explanation_frame.pack(fill=tk.X, pady=(0, 10))
        
        explanation_text = """Базовая сетка - исходная сетка, заданная пользователем
Контрольные сетки - созданы автоматически при сгущении для проверки сходимости
Сравнение 1: Базовая сетка → Контрольная Сетка 2 (вдвое сгущенная)
Сравнение 2: Контрольная Сетка 2 → Контрольная Сетка 3 (четырежды сгущенная) и т.д.
"""
        
        explanation_label = ttk.Label(
            explanation_frame, 
            text=explanation_text,
            font=explanation_font,
            wraplength=800,
            justify=tk.LEFT
        )
        explanation_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Таблица результатов
        table_frame = ttk.LabelFrame(main_frame, text="Таблица сходимости", padding="5")
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Создаем Treeview
        columns = ('comparison', 'grid_type', 'grid_name', 'points', 'h_step', 'tau_step', 'max_error', 'error_ratio')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=8)
        
        # Настраиваем заголовки (ОРИГИНАЛЬНЫЕ НАЗВАНИЯ)
        tree.heading('comparison', text='Сравнение')
        tree.heading('grid_type', text='Тип сетки')
        tree.heading('grid_name', text='Название сетки')
        tree.heading('points', text='n×m (точек)')
        tree.heading('h_step', text='Шаг h')
        tree.heading('tau_step', text='Шаг τ')
        tree.heading('max_error', text='Макс. ошибка')
        tree.heading('error_ratio', text='Отношение макс. ошибок')
        
        # Настраиваем ширину колонок
        tree.column('comparison', width=100, anchor=tk.CENTER)
        tree.column('grid_type', width=100, anchor=tk.CENTER)
        tree.column('grid_name', width=110, anchor=tk.CENTER)
        tree.column('points', width=100, anchor=tk.CENTER)
        tree.column('h_step', width=90, anchor=tk.CENTER)
        tree.column('tau_step', width=90, anchor=tk.CENTER)
        tree.column('max_error', width=110, anchor=tk.CENTER)
        tree.column('error_ratio', width=130, anchor=tk.CENTER)
        
        # Стиль
        style = ttk.Style()
        style.configure("Treeview", font=table_font, rowheight=25)
        style.configure("Treeview.Heading", font=header_font)
        
        # Добавляем данные
        for i, result in enumerate(results):
            params_curr = result['params']
            h_curr = 1.0 / params_curr['n']
            tau_curr = params['base_T'] / params_curr['m']
            
            if i == 0:
                comparison = "—"
                grid_type = "БАЗОВАЯ"
                grid_name = "Сетка 1"
                points = f"{params_curr['n']}×{params_curr['m']}"
                h_formatted = f"{h_curr:.6e}"
                tau_formatted = f"{tau_curr:.6e}"
                max_error = "—"
                error_ratio = "—"
                tags = ('base_grid',)
            else:
                comparison = f"Сравнение {i}"
                grid_type = "Контрольная"
                grid_name = f"Сетка {i+1}"
                points = f"{params_curr['n']}×{params_curr['m']}"
                h_formatted = f"{h_curr:.6e}"
                tau_formatted = f"{tau_curr:.6e}"
                max_error = f"{result['total_max_diff']:.6e}"
                
                prev_diff = results[i-1]['total_max_diff']
                if prev_diff > 0 and result['total_max_diff'] > 0:
                    error_ratio = f"{prev_diff / result['total_max_diff']:.6f}"
                else:
                    error_ratio = "—"
                tags = ('control_grid',)
            
            tree.insert('', tk.END, values=(
                comparison, grid_type, grid_name, points, 
                h_formatted, tau_formatted, 
                max_error, error_ratio
            ), tags=tags)
        
        tree.tag_configure('base_grid', background='#f0f0f0')
        
        # Прокрутка для таблицы
        table_scrollbar_y = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        table_scrollbar_x = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=table_scrollbar_y.set, xscrollcommand=table_scrollbar_x.set)
        
        # Размещаем
        tree.grid(row=0, column=0, sticky='nsew')
        table_scrollbar_y.grid(row=0, column=1, sticky='ns')
        table_scrollbar_x.grid(row=1, column=0, sticky='ew')
        
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        
        # Нижняя панель: статус и кнопки
        bottom_panel = ttk.Frame(main_frame)
        bottom_panel.pack(fill=tk.X, pady=(10, 0))
        
        # Статус сходимости (компактный)
        status_text = self._generate_analysis(results, params)
        status_label = ttk.Label(
            bottom_panel, 
            text=status_text,
            font=status_font,
            anchor=tk.CENTER,
            padding=(10, 5),
            relief=tk.RIDGE
        )
        status_label.pack(fill=tk.X, expand=True, pady=(0, 10))
        
        # Кнопки
        button_frame = ttk.Frame(bottom_panel)
        button_frame.pack(fill=tk.X)
        
        def save_table_data():
            self._save_table_data(results, params)
        
        ttk.Button(button_frame, text="Сохранить данные", 
                  command=save_table_data).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Закрыть", 
                  command=result_window.destroy).pack(side=tk.RIGHT, padx=5)
        
        # Автоматическая настройка размера окна
        result_window.update_idletasks()
        
        # Получаем размеры экрана
        screen_width = result_window.winfo_screenwidth()
        screen_height = result_window.winfo_screenheight()
        
        # Рассчитываем оптимальный размер окна
        window_width = min(1200, int(screen_width * 0.85))
        window_height = min(700, int(screen_height * 0.8))
        
        # Центрируем окно
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        result_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
        
        # Делаем окно ресайзибельным
        result_window.minsize(900, 600)
    
    def _generate_analysis(self, results, params):
        """Генерирует простой анализ результатов - сходится или нет"""
        if len(results) < 2:
            return "Недостаточно данных для анализа. Выполните хотя бы 2 итерации."
        
        # Проверяем уменьшение ошибки
        has_convergence = all(results[i]['total_max_diff'] <= results[i-1]['total_max_diff'] 
                             for i in range(2, len(results)))
        
        if has_convergence:
            return "СХОДИМОСТЬ ДОСТИГНУТА"
        else:
            return "СХОДИМОСТЬ ОТСУТСТВУЕТ"
    
    def _save_table_data(self, results, params):
        """Сохраняет ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) в точках сетки для проверки"""
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                initialfile=f"Значения_решения_сходимость{timestamp}.txt"
            )
            
            if not filename:
                return
                
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) ДЛЯ ПРОВЕРКИ СХОДИМОСТИ\n")
                f.write("=" * 100 + "\n")
                f.write(f"Время создания: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"γ² = {self.gamma_var.get()}, T = {params['base_T']}\n")
                f.write("=" * 100 + "\n\n")
                
                # ЗНАЧЕНИЯ РЕШЕНИЯ ДЛЯ КАЖДОЙ СЕТКИ
                for grid_num, result in enumerate(results):
                    if 'solution' not in result:
                        continue
                        
                    sol = result['solution']
                    x = sol['x']
                    t = sol['t']
                    u = sol['u']
                    params_curr = result['params']
                    
                    f.write(f"СЕТКА {grid_num+1} (n={params_curr['n']}, m={params_curr['m']})\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"Координаты x: {len(x)} точек\n")
                    f.write(f"Временные слои t: {len(t)} шагов\n")
                    f.write(f"Анализируемые слои: {params_curr['layers']}\n\n")
                    
                    # ЗНАЧЕНИЯ В КЛЮЧЕВЫХ ТОЧКАХ И СЛОЯХ
                    for layer in params_curr['layers']:
                        if layer >= len(t):
                            continue
                            
                        f.write(f"Слой {layer}: t = {t[layer]:.8f}\n")
                        f.write("-" * 60 + "\n")
                        f.write("x\t\tu(x,t)\n")
                        f.write("-" * 60 + "\n")
                        
                        # Выводим все точки x для этого слоя
                        for i in range(len(x)):
                            f.write(f"{x[i]:.8f}\t{u[i, layer]:.12f}\n")
                        
                        f.write(f"Всего точек: {len(x)}\n")
                        f.write(f"min(u) = {np.min(u[:, layer]):.12f}, max(u) = {np.max(u[:, layer]):.12f}\n")
                        f.write("\n")
                    
                    f.write("\n")
                
                # СРАВНЕНИЕ ЗНАЧЕНИЙ МЕЖДУ СЕТКАМИ
                if len(results) > 1:
                    f.write("СРАВНЕНИЕ ЗНАЧЕНИЙ МЕЖДУ СЕТКАМИ\n")
                    f.write("=" * 100 + "\n")
                    
                    for comp_num in range(1, len(results)):
                        curr = results[comp_num]
                        prev = results[comp_num-1]
                        
                        if 'solution' not in curr or 'solution' not in prev:
                            continue
                        
                        f.write(f"\nСравнение {comp_num}: Сетка {comp_num} → Сетка {comp_num+1}\n")
                        f.write("-" * 80 + "\n")
                        
                        # Сравниваем в общих точках времени
                        base_layers = prev['params']['layers']
                        control_layers = curr['params']['layers']
                        
                        for base_layer in base_layers:
                            if base_layer >= len(prev['solution']['t']):
                                continue
                                
                            base_time = prev['solution']['t'][base_layer]
                            
                            # Находим ближайший слой в контрольной сетке
                            control_layer = np.argmin(np.abs(curr['solution']['t'] - base_time))
                            if control_layer >= len(curr['solution']['t']):
                                continue
                                
                            control_time = curr['solution']['t'][control_layer]
                            
                            f.write(f"Время: {base_time:.8f} (слой {base_layer}) → {control_time:.8f} (слой {control_layer})\n")
                            f.write("x\t\tu_предыдущ\tu_текущ\t\tразность\n")
                            f.write("-" * 80 + "\n")
                            
                            base_x = prev['solution']['x']
                            base_u = prev['solution']['u'][:, base_layer]
                            control_x = curr['solution']['x']
                            control_u = curr['solution']['u'][:, control_layer]
                            
                            # Интерполируем контрольное решение на базовую сетку
                            control_u_interp = np.interp(base_x, control_x, control_u)
                            
                            # Выводим значения в нескольких ключевых точках
                            indices = [0, len(base_x)//4, len(base_x)//2, 3*len(base_x)//4, len(base_x)-1]
                            for idx in range(len(base_x)):
                                x_val = base_x[idx]
                                u_base = base_u[idx]
                                u_control = control_u_interp[idx]
                                diff = u_base - u_control
                                abs_diff = abs(diff)
                                
                                f.write(f"{x_val:.6f}\t{u_base:.10f}\t{u_control:.10f}\t{abs_diff:.2e}\n")                            
                            # Максимальная разность
                            max_diff = np.max(np.abs(base_u - control_u_interp))
                            f.write(f"Максимальная разность: {max_diff:.2e}\n\n")
                
                # ТАБЛИЦА СВОДКИ
                f.write("\nСВОДНАЯ ТАБЛИЦА СХОДИМОСТИ\n")
                f.write("=" * 100 + "\n")
                f.write(f"{'Сетка':<6} {'n×m':<12} {'h':<12} {'τ':<15} {'Макс.отличие':<15}\n")
                f.write("-" * 100 + "\n")
                
                for i, result in enumerate(results):
                    params_curr = result['params']
                    n, m = params_curr['n'], params_curr['m']
                    h = 1.0 / n
                    tau = params['base_T'] / m
                    
                    if i == 0:
                        f.write(f"{i+1:<6} {n}×{m:<9} {h:<12.2e} {tau:<15.2e} {'—':<15}\n")
                    else:
                        max_diff = result.get('total_max_diff', 0)
                        f.write(f"{i+1:<6} {n}×{m:<9} {h:<12.2e} {tau:<15.2e} {max_diff:<15.2e}\n")
                
                f.write("-" * 100 + "\n")
                
                f.write("\n" + "=" * 100 + "\n")
                f.write("СОХРАНЕНЫ ВСЕ ЗНАЧЕНИЯ РЕШЕНИЯ u(x,t) ДЛЯ ПРОВЕРКИ\n")
            
            messagebox.showinfo("Успех", f"Значения решения сохранены:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить данные:\n{str(e)}")

def main():
    root = tk.Tk()
    app = HeatEquationSolver(root)   
    root.mainloop()

if __name__ == "__main__":
    main()
