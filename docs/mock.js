// Copyright 2026 Antonio Pelusi
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// Mock of a SAGE run (demo config). Same log the GUI shows for a real run,
// replayed with artificial timing.
//
// lines[]    each item is one of:
//   "text"              a log line, shown after `delay` ms
//   [ms, "text"]        a log line, shown after `ms` ms
//   "\rtext"            (as [ms, "\rtext"]) a live line (progress bar): it is
//                       replaced in place by the next "\r" line and removed by
//                       the next normal line
//
// results    what the Results card shows once the run completes.
//   ratings  [title, value]: numbers get the red-to-green colour scale
//            (0-100), strings are shown as they are.
//   details  [title, value]
// ---------------------------------------------------------------------------

const kv = (key, value, ms) => [ms ?? 120, `  ${key.padEnd(16)}: ${value}`];

// Progress bar. The bar fills up first (live frames, without the trailing
// values); once it is full, the line is kept in the log with the values that
// follow it (time, rate, loss...).
//   bar("epoch 1/3", 10, "[00:05<00:00,  1.92batch/s, loss=0.5084]", 2500)
// `ms` is the time the bar takes to fill, `hold` the pause at 100% before the
// trailing values appear.
function bar(desc, total, tail, ms = 1500, hold = 450, frames = 14) {
  const head = (n) => {
    const pct = Math.round((100 * n) / total);
    const fill = Math.round((20 * n) / total);
    return `  ${desc.padEnd(16)}: ${String(pct).padStart(3)}%|${"█".repeat(fill).padEnd(20)}| ${n}/${total}`;
  };
  // Uneven steps, so the bar does not advance like a metronome.
  const weights = Array.from({ length: frames }, (_, i) => 0.55 + (((i * 7) % 5) / 5) * 0.9);
  const sum = weights.reduce((a, b) => a + b, 0);
  const out = [];
  let done = 0;
  weights.forEach((w, i) => {
    done += w;
    const n = i === frames - 1 ? total : Math.max(1, Math.round((total * done) / sum));
    out.push([Math.round((ms * w) / sum), `\r${head(n)}`]);
  });
  out.push([hold, `${head(total)} ${tail}`]);
  return out;
}

const banner = (phase, pause = 120) => [
  [pause, "===========================|"],
  " (\\ SAGE                   |",
  " (c) 2026 Antonio Pelusi   |",
  " Apache-2.0                |",
  "---------------------------|",
  ` ${phase.padEnd(25)}|`,
  "===========================|",
];

// One stage. `pause` is the wait before it starts, `work` the wait before it
// is marked as completed (the last bit of "computation").
const stage = (name, pause, body, work = 500) => [
  [pause, `===========================| ${name} started...`],
  ...body,
  [work, `===========================| ${name} completed.`],
];

window.SAGE_MOCK = {
  delay: 120,
  lines: [
    ...banner("GENERATION", 300),

    ...stage(
      "Setup",
      450,
      [
        kv("model", "SmolLM2-135M-Instruct"),
        kv("dataset", "cardio"),
        kv("epochs", "3"),
        kv("fl", "disabled           (fl=null)"),
        kv("few_shot", "disabled           (few_shot=null)"),
        kv("epsilon", "disabled           (epsilon=null)"),
        kv("num_samples", "100"),
        kv("seed", "42"),
        kv("device", "cuda"),
        kv("gpu", "NVIDIA H100 80GB HBM3 (driver 610.57.04)"),
        kv("memory", "0.0 / 80 GB"),
        kv("utilization", "0 %"),
        kv("temperature", "23 °C"),
        kv("power", "69 / 700 W"),
      ],
      280,
    ),

    ...stage(
      "LoadModel",
      660,
      [
        ...bar("loading weights", 272, "[00:00<00:00, 1763.68it/s]", 840, 380),
      ],
      360,
    ),

    ...stage(
      "LoadData",
      600,
      [
        kv("train", "not found", 210),
        ...bar(
          "downloading",
          44800,
          "[00:00<00:00, 1723897423.85rec/s]",
          720,
          300,
        ),
        kv("test", "not found", 210),
        ...bar(
          "downloading",
          14000,
          "[00:00<00:00, 343393309.94rec/s]",
          600,
          300,
        ),
      ],
      360,
    ),

    ...stage("BuildPrompt", 570, [kv("fields", "12", 180)], 360),

    ...stage(
      "SetupFinetuning",
      600,
      [
        kv("adapter", "not found", 210),
        ...bar("tokenizing", 10, "[00:00<00:00, 22.12examples/s]", 900, 340),
      ],
      360,
    ),

    ...stage(
      "Train",
      690,
      [
        ...bar(
          "epoch 1/3",
          10,
          "[00:05<00:00,  1.92batch/s, loss=0.5084, vram=0.3/18G]",
          1440,
          300,
        ),
        ...bar(
          "epoch 2/3",
          10,
          "[00:05<00:00,  1.95batch/s, loss=0.2999, vram=0.3/18G]",
          1440,
          300,
        ),
        ...bar(
          "epoch 3/3",
          10,
          "[00:04<00:00,  2.02batch/s, loss=0.2599, vram=0.3/18G]",
          1380,
          300,
        ),
      ],
      440,
    ),

    ...stage(
      "Generate",
      720,
      [
        kv("synthetic", "not found", 210),
        ...bar(
          "generating",
          100,
          "[00:22<00:00,  4.38rec/s, failed=3, valid=100, vram=0.3/18G]",
          4480,
          380,
          22,
        ),
      ],
      480,
    ),
    [300, "---------------------------|"],

    ...banner("VALIDATION", 400),

    ...stage(
      "Setup",
      200,
      [
        kv(
          "synthetic",
          "demo+SmolLM2-135M-Instruct_cardio_synthetic.json",
          100,
        ),
      ],
      140,
    ),

    ...stage(
      "LoadData",
      240,
      [kv("synthetic", "100 records", 50)],
      140,
    ),

    ...stage(
      "Fidelity",
      260,
      [kv("tvd", "done", 140), kv("correlation", "done", 160)],
      140,
    ),

    ...stage(
      "Utility",
      270,
      [
        kv("tstr_tree", "done", 100),
        kv("tstr_lr", "done", 120),
        kv("tstr_rf", "done", 160),
        kv("tstr_mlp", "done", 200),
        kv("trtr_tree", "done", 100),
        kv("trtr_lr", "done", 120),
        kv("trtr_rf", "done", 160),
        kv("trtr_mlp", "done", 200),
      ],
      160,
    ),

    ...stage(
      "Privacy",
      270,
      [
        kv("dcr", "done", 140),
        kv("qi", "done", 180),
        kv("dcr_mia", "done", 150),
        kv("dcr_mia_num", "done", 140),
        kv("dcr_mia_cat", "done", 140),
      ],
      160,
    ),

    ...stage(
      "SaveResults",
      280,
      [
        kv(
          "saved",
          "demo+SmolLM2-135M-Instruct_cardio_synthetic.json",
          100,
        ),
      ],
      180,
    ),
  ],

  results: {
    ratings: [
      ["Reliability", 97.09],
      ["Fidelity", 76.17],
      ["Utility", 97.46],
      ["Privacy", 98],
      ["Eps. achieved", "off"],
      ["Time", "45s"],
    ],
    details: [
      ["Valid records", 100],
      ["Discarded records", 3],
      ["TSTR score (mean)", 0.4189],
      ["TRTR score (mean)", 0.4298],
      ["TVD (numerical)", 0.43],
      ["TVD (categorical)", 0.1014],
      ["TVD (total)", 0.2383],
      ["Correlation error (max)", 0.6602],
      ["DCR ratio", 0.6912],
      ["Quasi-identifiers (train)", 6],
      ["Quasi-identifiers (synthetic)", 6],
      ["MIA AUC", 0.51],
    ],
  },
};
