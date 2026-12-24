"""Запуск программы моделирования движения плоского тела."""

from math import log2
from pathlib import Path

import matplotlib.pyplot as plt

import config
from models.point import Point
from models.square import Square
from models.trajectory import Trajectory
from operations.flow_plots import FlowPlots
from operations.runge_kutta import RungeKutta
from operations.simulation import Simulation
from operations.velocity_field import VelocityField
from operations.verification import SolutionCheck
from operations.visualization import Visualization


def check_center(solver: RungeKutta, center_path: Trajectory):
    """Оценить порядок сходимости по траектории центра."""
    print("\nПроверка движения центра квадрата")
    previous_error = None
    for factor in (1, 2, 4):
        steps = config.NUM_STEPS * factor
        if factor == 1:
            path = center_path
        else:
            path = solver.integrate(center_path.start, config.START_TIME, config.END_TIME, steps)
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


def describe_motion(simulation: Simulation):
    """Проверить все траектории и вывести размеры прямоугольника."""
    print(f"\nКоличество траекторий — {len(simulation.paths)}")
    max_error = 0.0
    for path in simulation.paths.values():
        errors = SolutionCheck(path).errors()
        max_error = max(max_error, max(errors))
    print(f"Максимальная ошибка по всем точкам и моментам сетки — {max_error:.6e}")

    print("  Время     Ширина     Высота    Площадь")
    for time in (config.START_TIME, *config.SNAPSHOT_TIMES):
        width, height = simulation.size_at(time)
        area = width * height
        print(f"{time:7.2f} {width:10.5f} {height:10.5f} {area:10.5f}")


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
    simulation = Simulation(
        square, solver, config.START_TIME, config.END_TIME, config.NUM_STEPS
    )
    center_path = simulation.paths.get(center)
    if center_path is None:  # При нечётном числе делений центр лежит между узлами.
        center_path = solver.integrate(center, config.START_TIME, config.END_TIME, config.NUM_STEPS)
    check_center(solver, center_path)
    describe_motion(simulation)

    time = config.COMPARISON_TIME
    point = center_path.position_at(time)
    v1, v2 = field.velocity(time, (point.x1, point.x2))
    print(f"\nПри t = {time:g} центр находится в P = ({point.x1:.6f}, {point.x2:.6f})")
    print(f"Скорость в P задаёт общую касательную — ({v1:.6f}, {v2:.6f})")

    # Сохраняем рисунки рядом с программой независимо от папки запуска.
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    times = (config.START_TIME, *config.SNAPSHOT_TIMES)
    flow = FlowPlots(field, simulation)
    figures = {
        "initial_square.png": Visualization.initial_square(square),
        "trajectories.png": Visualization.trajectories(square, simulation),
        "deformation.png": Visualization.deformation(simulation),
        "snapshots.png": Visualization.snapshots(simulation, times),
        "velocity_fields.png": flow.velocity_fields(config.SNAPSHOT_TIMES),
    }
    for time in config.SNAPSHOT_TIMES:
        figures[f"flow_{time:g}.png"] = flow.pair(time)
    figures["comparison.png"] = flow.comparison(center_path, config.COMPARISON_TIME)
    for filename, figure in figures.items():
        figure.savefig(results / filename, dpi=300)
        print(f"График сохранён в results/{filename}")
    # В режиме Agg доступно только сохранение в файл.
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
