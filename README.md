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
- Agenci uczący się: Q-learning tablicowy i DQN
- Eksperymenty: warianty nagrody (z shapingiem i bez), hiperparametry, uogólnianie na losowe mapy

## Struktura repozytorium
- `src/` kod środowiska i agentów
- `experiments/` skrypty eksperymentów
- `results/` wyniki
- `report/` sprawozdanie w LaTeX-u

## Uruchomienie
Instrukcja zostanie uzupełniona po implementacji środowiska.

## Status
Etap E1: temat i formalizacja problemu (parametry map `test` i `easy` ustalone). Następny krok: parser mapy i środowisko Gymnasium.
