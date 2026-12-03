### RollMetrics Scoreboard-v2 Benchmark Summary (`calibration` split)

Baseline comparator: `Consensus Global-VAR` (Dual Gate: `Delta MAE < 0` with paired bootstrap `p < 0.05` AND `Winner Acc >= baseline`).

| Strategy | Mode | n | Points MAE (95% Boot CI) | Winner Acc (95% Wilson CI) | Exact Final Pts (95% Wilson CI) | Mean Cost | Delta MAE vs Baseline | p-value | Dual Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Local Gemma ($0) | Ref-Visible | 11 | 2.68 [1.55, 3.86] | 27.3% [9.8%, 56.6%] | 27.3% [9.8%, 56.6%] | $0.000 | +2.23 [1.23, 3.36] (n=11) | 0.0087 | FAIL |
| Hydrogen Whole-Video | Ref-Visible | 14 | 1.32 [0.64, 2.07] | 71.4% [45.4%, 88.3%] | 42.9% [21.4%, 67.4%] | $0.0100 | +0.64 [0.14, 1.25] (n=14) | 0.0592 | FAIL |
| Hydrogen Ref-Masked | Ref-Masked | 9 | 1.11 [0.22, 2.44] | 77.8% [45.3%, 93.7%] | 55.6% [26.7%, 81.1%] | $0.0080 | +0.39 [-0.72, 1.56] (n=9) | 0.6231 | FAIL |
| Neon Whole-Video | Ref-Visible | 11 | 0.91 [0.09, 2.09] | 81.8% [52.3%, 94.9%] | 63.6% [35.4%, 84.8%] | $0.073 | +0.45 [-0.23, 1.27] (n=11) | 0.3805 | FAIL |
| Consensus Global-VAR | Ref-Visible | 40 | 0.82 [0.51, 1.18] | 87.5% [73.9%, 94.5%] | 55.0% [39.8%, 69.3%] | $0.205 | Baseline | 1.0000 | BASE |
| Global-VAR Ref-Masked | Ref-Masked | 39 | 1.27 [0.87, 1.69] | 89.7% [76.4%, 95.9%] | 38.5% [24.9%, 54.1%] | $0.205 | Baseline | 1.0000 | BASE |
| agentic_consensus (gemini-4-neon) | Ref-Visible | 39 | 0.72 [0.41, 1.05] | 89.7% [76.4%, 95.9%] | 59.0% [43.4%, 72.9%] | $0.349 | -0.13 [-0.50, 0.24] (n=39) | 0.5496 | FAIL |
| agentic_consensus (gemini-4-neon) | Ref-Masked | 40 | 0.66 [0.35, 1.02] | 90.0% [77.0%, 96.0%] | 62.5% [47.0%, 75.8%] | $0.359 | -0.59 [-0.97, -0.21] (n=39) | 0.0050 | PASS |
