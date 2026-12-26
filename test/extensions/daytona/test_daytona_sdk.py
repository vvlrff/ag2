# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from pathlib import Path

import pytest

from test.extensions._helpers import run_sdk_cases
from test.extensions.daytona import sdk_env


@pytest.mark.skipif(find_spec("daytona") is None, reason="Daytona SDK is not installed")
@pytest.mark.parametrize("suite", ["environment", "sandbox"])
def test_daytona_sdk(suite: str, tmp_path: Path) -> None:
    run_sdk_cases(tmp_path, Path(__file__).with_name(f"daytona_{suite}.py"), env=sdk_env())
