# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from results import AggregateResults, PairResults, PDFResults

pair = PairResults()
pair.setup()
for model, dataset in pair.pairs:
    pair.model = model
    pair.dataset = dataset
    pair.load_data()
    pair.fidelity()
    pair.utility()
    pair.privacy()
    pair.save_results()

aggregate = AggregateResults()
aggregate.setup()
aggregate.load_data()
aggregate.fidelity()
aggregate.utility()
aggregate.privacy()
aggregate.save_results()

pdf = PDFResults()
pdf.setup()
pdf.build()
