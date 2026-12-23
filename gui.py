# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import sys

from gui import configs
from gui.app import main

if __name__ in {"__main__", "__mp_main__"}:
    configs.settings["demo"] = "--demo" in sys.argv[1:]
    main()
