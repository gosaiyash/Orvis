from orvis.core.power import is_idle, record_activity

def test_power_idle():
    record_activity()
    assert not is_idle(120)
    assert is_idle(-1)  # forcing idle
