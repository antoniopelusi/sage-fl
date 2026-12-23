# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import sys

from generation import Generation

ctx = Generation(sys.argv[1])
ctx.setup()
ctx.load_model()
ctx.load_data()
ctx.build_prompt()
ctx.setup_finetuning()
ctx.train()
ctx.generate()
