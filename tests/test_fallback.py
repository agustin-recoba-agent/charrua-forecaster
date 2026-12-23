from charrua_forecaster import fallback


def test_the_last_base_rate_line_wins_and_decimals_work():
    assert fallback.base_rate("Base rate: 40%. After thought:\nBase rate: 12.5%") == 0.125
    assert fallback.base_rate("no estimate here") is None
