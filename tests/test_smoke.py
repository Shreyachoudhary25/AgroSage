"""Smoke test: proves the package is installed and importable.

If this fails, the environment is broken (not the application logic),
so fix the setup before looking at any other test.
"""

import agrosage


def test_package_imports_and_has_version():
    assert agrosage.__version__ == "0.1.0"
