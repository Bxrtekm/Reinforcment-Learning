# Kurier z baterią i bramą

Projekt z przedmiotu *Uczenie się ze wzmocnieniem* (WEiI PRz, 2026/2027).
Autor: Bartosz Mroczek (EF/AI).

## Opis
Agent-kurier porusza się po gridzie z przeszkodami i pułapkami. Ma ograniczoną
baterię (każdy krok kosztuje 1 jednostkę), którą uzupełnia na stacjach
ładowania. Brama blokująca drogę do celu otwiera się dopiero po zebraniu
wymaganej liczby ogniw energii. Agent musi zaplanować trasę: zebrać ogniwa,
w odpowiednim momencie się doładować, ominąć pułapki i dotrzeć do celu.

## Formalizacja (MDP)
- **Stan:** (x, y, bateria, maska zebranych ogniw)
- **Akcje:** góra, dół, lewo, prawo
- **Nagroda:** kara za krok, nagrody za ogniwo, otwarcie bramy i cel, kara za pułapkę lub rozładowanie
- **Koniec epizodu:** cel, pułapka, bateria 0, limit kroków

## Mapy
| Mapa | Rozmiar | Ogniwa M | Wymagane N | B_max | T_max | Uwagi |
|------|---------|----------|------------|-------|-------|-------|
| `test` | 7×5 | 0 | 0 (brama otwarta) | 10 | 30 | mapa kontrolna: cel w 8 krokach, stacja ładowania niepotrzebna |
| `easy` | 9×7 | 3 | 2 | 8 | 60 | cel osiągalny objazdem (7 kroków) lub przez bramę z doładowaniem (13 kroków) |

## Plan
- Środowisko w Gymnasium, kilka map o rosnącej trudności
- Agenci bazowi: losowy, zachłanny, optimum z programowania dynamicznego
- Agent uczący się: Q-learning tablicowy (γ = 0,99, α = 0,1, ε 1,0 → 0,05 przez 80% epizodów,
  5000 epizodów uczenia na mapę, 5 ziaren); rozszerzenie: DQN

## Plan eksperymentów
| | Co jest zmieniane | Co jest mierzone |
|---|---|---|
| E1 | Q-learning vs agent losowy (i optimum z DP) | skuteczność, średni zwrot, długość, struktura porażek, krzywa uczenia |
| E2 | nagroda podstawowa vs z potencjałowym shapingiem | epizody do 90% skuteczności, końcowy wynik |
| E3 | α ∈ {0,1; 0,5}, tempo spadku ε (50% / 80% epizodów) | szybkość i stabilność uczenia, rozrzut między ziarnami |

Ewaluacja zachłanna co 250 epizodów uczenia (100 epizodów). Punkty odniesienia:
agent losowy (dolna granica) i zwrot optymalny 13,87 (`easy`) / 9,92 (`test`).

## Struktura repozytorium
```
src/courier/
  env.py          środowisko CourierEnv (Gymnasium): parser mapy, transition, reset, step, render
  maps.py         mapy i ich parametry (MapSpec)
  evaluation.py   pętla epizodu (run_episode), evaluate, summarize, save_csv
  agents/
    base.py           interfejs agenta: act, update, reset
    agent_random.py   agent losowy (baseline)
experiments/
  evaluate_baselines.py   ewaluacja agentów bazowych na wszystkich mapach i ziarnach
results/
  baseline_episodes.csv   wynik każdego epizodu
  baseline_summary.csv    podsumowanie dla każdej pary mapa × ziarno
tests/
  test_env.py          specyfikacje map, CourierEnv.from_spec
  test_parser.py       parser mapy i jego walidacja
  test_step.py         reset, step, transition, przypadki brzegowe
  test_render.py       renderowanie planszy (ansi, human)
  test_evaluation.py   run_episode, evaluate, summarize, save_csv, agent losowy
  test_experiments.py  skrypt evaluate_baselines.py
report/           sprawozdanie w LaTeX-u
```

## Uruchomienie
Wymagany Python 3.10 lub nowszy.

```
git clone https://github.com/Bxrtekm/Reinforcment-Learning.git
cd Reinforcment-Learning
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
pip install -e .
```

Krok `pip install -e .` instaluje pakiet `courier` z katalogu `src/` w trybie
edytowalnym; bez niego importy `courier.*` (w testach i skryptach) nie zadziałają.

Testy:
```
pytest
```

Przykład użycia środowiska:
```python
from courier.env import CourierEnv
from courier.maps import MAPS

env = CourierEnv.from_spec(MAPS["easy"])   # parametry N, B_max, T_max z MapSpec
obs, info = env.reset(seed=0)               # obs = [x, y, bateria, bity ogniw...]
obs, reward, terminated, truncated, info = env.step(3)   # 0 góra, 1 dół, 2 lewo, 3 prawo
print(info["outcome"], info["events"])
```

Ewaluacja agentów bazowych (wyniki trafiają do `results/`):
```
python experiments/evaluate_baselines.py
```
Skrypt uruchamia agenta losowego na mapach `test` i `easy` dla ziaren 0–4,
po 200 epizodów na ziarno. Ustawienia są stałymi na początku skryptu.

## Wyniki bazowe
Agent losowy, 5 ziaren × 200 epizodów (średnia ± odchylenie std między ziarnami):

| Mapa | Skuteczność | Średni zwrot | Średnia długość | goal / trap / battery / timeout |
|------|-------------|--------------|-----------------|---------------------------------|
| `test` | 0,000 ± 0,000 | −10,07 ± 0,04 | 10,1 ± 0,1 | 0 / 0 / 997 / 3 |
| `easy` | 0,001 ± 0,002 | −9,59 ± 0,04 | 8,0 ± 0,1 | 1 / 44 / 955 / 0 |

## Status
Etap E2: środowisko zaimplementowane i przetestowane, agent losowy oceniony,
wyniki bazowe zapisane w `results/`. Plan eksperymentów opisany w raporcie.
W przygotowaniu: agent Q-learning, agenci bazowi zachłanny i z programowania dynamicznego.
