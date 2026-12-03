"""Integration resources are opt-in, including Docker-only contract checks."""

import pytest


@pytest.fixture(autouse=True)
def require_integration_opt_in(request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--run-tvcache-integration"):
        pytest.skip("requires --run-tvcache-integration")
