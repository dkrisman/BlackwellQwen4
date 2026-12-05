## Per benchmark (paired vs base; delta in points, CI = paired bootstrap over questions)

| variant | benchmark | n | base % | variant % | delta | 95% CI | base-only : variant-only | McNemar p | answers changed % |
|---|---|---|---|---|---|---|---|---|---|
| vllm-dflash | gpqa | 198 | 70.8 | 71.6 | +0.8 | [-2.7, +4.2] | 19:18 | 1 | 100 |
| vllm-dflash | ifbench | 300 | 30.2 | 30.5 | +0.3 | [-2.7, +3.3] | 17:17 | 1 | 98 |
| vllm-dflash | ifeval | 541 | 78.7 | 77.8 | -0.9 | [-4.3, +2.4] | 42:37 | 0.653 | 99 |
| vllm-dflash | math | 500 | 91.2 | 92.6 | +1.4 | [-0.8, +3.6] | 12:19 | 0.281 | 98 |
| vllm-dflash | mmlu_pro | 2002 | 79.6 | 79.4 | -0.2 | [-1.6, +1.2] | 113:109 | 0.84 | 99 |

## Macro (mean of per-benchmark deltas; non-inferior if CI lower bound > -1.5)

| variant | macro delta | 95% CI | Holm-adjusted p (variant worse) | non-inferior |
|---|---|---|---|---|
| vllm-dflash | +0.27 | [-0.92, +1.52] | 0.673 | yes |

## Health (all items)

| run | items | truncated % | empty answer % | median out tokens | p90 out tokens | median reasoning chars |
|---|---|---|---|---|---|---|
| base | 4435 | 1.2 | 0.0 | 493 | 1149 | 0 |
| vllm-dflash | 4435 | 0.8 | 0.0 | 481 | 1110 | 0 |
