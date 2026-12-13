from dataclasses import dataclass
"""
Legenda mapy:
    #  ściana          .  wolne pole       S  start
    E  ogniwo energii  D  stacja ładowania T  pułapka
    G  brama           X  cel
"""
@dataclass(frozen=True)
class MapSpec:
    name: str
    rows: tuple[str, ...]
    cells_required: int
    battery_max: int
    max_steps: int


MAPS = {
    "test": MapSpec(
        name="test",
        rows=(
            "#######",
            "#S..#X#",
            "###.#.#",
            "#D....#",
            "#######",
        ),
        cells_required=0,
        battery_max=10,
        max_steps=30,
    ),

    "easy": MapSpec(
        name="easy",
        rows=(
            "#########",
            "#S..E..D#",
            "#.##.##.#",
            "#E.T...E#",
            "##.#G#.##",
            "#...X...#",
            "#########",
        ),
        cells_required=2,
        battery_max=8,
        max_steps=60,
    ),
}

