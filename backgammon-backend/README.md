# bgbackend — общий бэкенд нард (backgammon) для проекта

Тонкая обёртка над движком backgammon из [OpenSpiel](https://github.com/google-deepmind/open_spiel),
заточенная под поиск: позиции неизменяемые и хешируемые, ход — это целый ход на бросок,
одинаковые итоговые позиции уже склеены.

## Установка

```bash
pip install -r requirements.txt     # open_spiel, pytest
python -m pytest -q                 # ~280 тестов, ~3 с
```

Нужен Python 3.10+. OpenSpiel ставится через pip на Linux и macOS; на Windows — через WSL.

## Главное за минуту

```python
import random
from bgbackend import start_game, sample_roll, legal_moves, is_terminal, result, evaluate

rng = random.Random(0)
s = start_game(rng)                 # позиция ДО броска игрока s.turn
while not is_terminal(s):
    roll = sample_roll(s, rng)      # (d1, d2), d1 <= d2
    moves = legal_moves(s, roll)    # список различных позиций после полного хода
    s = max(moves, key=evaluate) if s.turn == 0 else rng.choice(moves)
print(result(s))                    # +1/+2/+3 — победа/гаммон/бэкгаммон игрока 0, минус — игрока 1
```

### Соглашения

| Что | Как |
| --- | --- |
| Игроки | `0` (x) и `1` (o) |
| `State` | позиция перед броском игрока `state.turn`; frozen, хешируется — можно класть в dict / таблицу транспозиций |
| `state.board` | 24 числа в абсолютных координатах: `>0` шашки игрока 0, `<0` игрока 1. Игрок 0 идёт от 0 к 23, игрок 1 — от 23 к 0 |
| `state.checkers(p)` | шашки игрока `p` по его собственной нумерации: индекс 0 = его 1-пункт, 23 = 24-пункт |
| `state.bar`, `state.off` | пары (игрок 0, игрок 1) |
| `state.pip_count(p)` | сколько пипсов осталось пройти игроку `p` |
| Ход | целый ход на бросок (2 шага, на дубле 4). Если ходить нельзя — единственный вариант «пас» |
| Значения | `result` и `evaluate` всегда с точки зрения игрока 0; `evaluate_for(s, p)` — с точки зрения `p` |

### API

| Функция | Что делает |
| --- | --- |
| `start_game(rng, first_player=None)` | начальная позиция; кто ходит первым — случайно |
| `chance_outcomes(s)` | распределение бросков: 21 бросок, а для первого хода 15 (дубли невозможны) |
| `sample_roll(s, rng)` | случайный бросок |
| `legal_moves(s, roll)` | различные позиции после хода; результат кэшируется по `(s, roll)` |
| `legal_moves_with_notation(s, roll)` | то же + запись хода вида `24/23 13/8`, `*` — бой |
| `is_terminal(s)`, `result(s)` | конец игры и очки |
| `evaluate(s)`, `features(s, p)` | эвристика в [-1, 1] (заглушка, см. ниже) |
| `render(s)` / `print(s)` | ASCII-доска |
| `clear_cache()` | очистить кэш ходов (если растёт память) |

Скорость на одном ядре: `legal_moves` ≈ 0,5 мс на вызов (~20 позиций), поиск на 2 полухода
(наш ход → 21 бросок → ответ соперника) ≈ 0,15 с на ход.

## Как написать своего агента

```python
# myteam/my_agent.py
from bgbackend import Agent, register, legal_moves, chance_outcomes, evaluate_for

@register("my_agent")
class MyAgent(Agent):
    def __init__(self, time_limit: float = 1.0, seed: int | None = None):
        super().__init__(seed)
        self.time_limit = time_limit

    def choose(self, state, roll):
        moves = legal_moves(state, roll)
        # ... поиск: позиции после хода, chance_outcomes(...) для бросков соперника,
        # evaluate_for(s, state.turn) для оценки листьев
        return moves[0]
```

Готовые примеры — `RandomAgent` и `GreedyAgent` в `bgbackend/agents.py`.

Правила для агентов:

* `choose` возвращает **один из элементов** `legal_moves(state, roll)`; раннер это проверяет.
* Случайность — только через `self.rng`, не через глобальный `random` и не через rng игры:
  тогда в зеркальных партиях у обоих агентов одинаковые кубики.
* `reset()` вызывается перед каждой партией — там очищайте дерево MCTS, таблицы и т.п.
* Терминальные позиции: `evaluate` возвращает `result / 3`, так что значения остаются в [-1, 1].

## Турниры

```bash
python -m bgbackend.tournament greedy random -n 200 -j 4
python -m bgbackend.tournament "my_agent:time_limit=0.5" greedy -n 500 -j 8 -m myteam.my_agent --csv my_vs_greedy.csv
```

* Партии идут зеркальными парами: один и тот же seed кубиков, агенты меняются местами.
  Поэтому два одинаковых детерминированных агента дают ровно 0 очков за партию — так и должно быть.
* `-m` импортирует модуль, где зарегистрированы ваши агенты; `-j` — число процессов.
* Параметры агента: `"name:key=value,key=value"`.
* Вывод: доля побед с 95% доверительным интервалом (Wilson), очки за партию с 95% CI,
  среднее время на ход. `--csv` сохраняет каждую партию.
* Партия обрезается после 1000 полуходов (в OpenSpiel — после 500 ходов каждого) и
  считается ничьёй (`points = 0`); в сводке это `unfinished`.

Из Python: `from bgbackend.tournament import play_game, play_match, summarize`.

## Графический интерфейс (браузер)

```bash
python -m bgbackend.gui                          # откроет http://localhost:8765
python -m bgbackend.gui -m myteam.my_agent       # чтобы ваши агенты появились в списке
python -m bgbackend.gui --port 9000 --no-browser
```

* Сверху выбираете, кто играет за x (белые) и o (чёрные): `human` или любой агент, и жмёте **New game**.
  Можно задать seed, чтобы повторить ту же партию.
* **Человек против агента:** кубики бросаются сами, справа список ваших ходов. Наведите на ход —
  доска покажет результат; клик по пункту доски оставляет только ходы с этого пункта; клик по ходу — сделать ход.
* **Агент против агента:** ходы идут автоматически (галочка *auto*, задержка — ползунок) или по кнопке **Next move**.
* Последний ход подсвечен: оранжевым — откуда, зелёным — куда. Клик по строке в логе показывает доску после того хода.
* Номера пунктов — с точки зрения человека (или x, если людей нет); запись хода — с точки зрения ходившего.

Только стандартная библиотека Python, сервер слушает лишь `127.0.0.1`.

## Сыграть в терминале

```bash
python -m bgbackend.play greedy
python -m bgbackend.play random --human 1
```

## Эвристика

`bgbackend/evaluation.py` — простая заглушка, чтобы всё работало с первого дня:
разница пипсов, блоты, шашки на баре, закрытые пункты в доме, выброшенные шашки,
взвешенная сумма через `tanh`. Владелец эвристики меняет `features` и `WEIGHTS`,
сигнатуру `evaluate(state) -> float` в [-1, 1] не трогаем.

## Структура

```
bgbackend/
  engine.py      State, броски, legal_moves, result, render — обёртка над OpenSpiel
  evaluation.py  эвристика h(s)
  agents.py      Agent, register, random, greedy
  tournament.py  play_game, play_match, summarize, CLI
  play.py        игра человека против агента в терминале
  gui.py         графический интерфейс в браузере
tests/
  test_engine.py инварианты, дубли, первый ход, конец игры, турнир
```

Правила — стандартный backgammon без куба удвоения; гаммон 2 очка, бэкгаммон 3.
