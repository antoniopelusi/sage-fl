# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import sys

from validation import Validation

ctx = Validation(sys.argv[1])
ctx.setup()
ctx.load_data()
ctx.fidelity()
ctx.utility()
ctx.privacy()
ctx.save_results()
