"""Запуск программы моделирования движения плоского тела."""

from pathlib import Path

import matplotlib.pyplot as plt

import config
from models.point import Point
from models.square import Square
from operations.visualization import Visualization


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
