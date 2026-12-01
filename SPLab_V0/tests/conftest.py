"""Markers for tests that need a built simulator or a free CUDA device."""


def pytest_configure(config):
    for name, description in (
        ("native_lol", "requires the LoL C++ arena"),
        ("native_cr", "requires crforge, Java and the CR card tables"),
        ("gpu", "requires a free CUDA device"),
    ):
        config.addinivalue_line("markers", f"{name}: {description}")
