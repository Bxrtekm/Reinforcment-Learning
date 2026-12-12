from courier.maps import MAPS

def test_maps_rectangular():
    for name, rows in MAPS.items():
        assert len({len(r) for r in rows}) == 1, name