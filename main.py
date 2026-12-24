"""Запуск программы моделирования движения плоского тела."""

from math import log2
from pathlib import Path

import matplotlib.pyplot as plt

import config
from models.point import Point
from models.square import Square
from operations.runge_kutta import RungeKutta
from operations.velocity_field import VelocityField
from operations.verification import SolutionCheck
from operations.visualization import Visualization


def check_center(solver: RungeKutta, center: Point):
    """Рассчитать движение центра и оценить порядок сходимости при делении шага пополам."""
    print("\nПроверка движения центра квадрата")
    previous_error = None
    for factor in (1, 2, 4):
        steps = config.NUM_STEPS * factor
        path = solver.integrate(center, config.START_TIME, config.END_TIME, steps)
        check = SolutionCheck(path)
        errors = check.errors()
        max_error = max(errors)

        if factor == 1:
            exact = check.exact_position(config.END_TIME)
            peak_time, _ = check.samples[errors.index(max_error)]
            print(f"Центр в конце движения — ({path.end.x1:.9f}, {path.end.x2:.9f})")
            print(f"Точное положение       — ({exact.x1:.9f}, {exact.x2:.9f})")
            print(f"Ошибка в конце движения — {errors[-1]:.6e}")
            print(f"Максимум ошибки на основной сетке при t = {peak_time:g}")
            print("  Шагов    Макс. ошибка    Порядок")

        order = "—"
        if previous_error is not None and previous_error > 0 and max_error > 0:
            order = f"{log2(previous_error / max_error):.4f}"
        print(f"{steps:7d}    {max_error:.6e}    {order:>7}")
        previous_error = max_error


def main():
    print("Теория упругости. Движение и деформация плоского тела")
    print(f"Вариант № {config.VARIANT}")
    print(f"Квадрат со стороной {config.SIDE_LENGTH} и центром {config.CENTER}")
    print(f"Метод Рунге — Кутты, таблица Бутчера № {config.BUTCHER_TABLE}")
    print(f"Интервал времени от {config.START_TIME} до {config.END_TIME}")
    print(f"Число шагов — {config.NUM_STEPS}, шаг по времени — {config.TIME_STEP}")
    print(f"Моменты для построения графиков — {config.SNAPSHOT_TIMES}")

    center = Point(*config.CENTER)
    square = Square(center, config.SIDE_LENGTH, config.SIDE_DIVISIONS)
    for name, point in zip("ABCD", square.vertices):
        print(f"{name} = ({point.x1:g}, {point.x2:g})")

    field = VelocityField(config.a, config.b)
    solver = RungeKutta(field, config.BUTCHER_TABLE)
    check_center(solver, center)

    # Сохраняем рисунок рядом с программой независимо от папки запуска.
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    figure = Visualization.initial_square(square)
    figure.savefig(results / "initial_square.png", dpi=300)
    print("График сохранён в results/initial_square.png")
    # В режиме Agg доступно только сохранение в файл.
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
