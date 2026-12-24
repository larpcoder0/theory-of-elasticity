"""Запуск программы моделирования движения плоского тела."""

import config


def main():
    print("Теория упругости. Движение и деформация плоского тела")
    print(f"Вариант № {config.VARIANT}")
    print(f"Квадрат со стороной {config.SIDE_LENGTH} и центром {config.CENTER}")
    print(f"Метод Рунге — Кутты, таблица Бутчера № {config.BUTCHER_TABLE}")
    print(f"Интервал времени от {config.START_TIME} до {config.END_TIME}")
    print(f"Число шагов — {config.NUM_STEPS}, шаг по времени — {config.TIME_STEP}")
    print(f"Моменты для построения графиков — {config.SNAPSHOT_TIMES}")


if __name__ == "__main__":
    main()
