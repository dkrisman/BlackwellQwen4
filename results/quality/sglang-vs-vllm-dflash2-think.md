## Per benchmark (paired vs base; delta in points, CI = paired bootstrap over questions)

| variant | benchmark | n | base % | variant % | delta | 95% CI | base-only : variant-only | McNemar p | answers changed % |
|---|---|---|---|---|---|---|---|---|---|
| vllm-dflash | gpqa | 198 | 81.8 | 81.3 | -0.5 | [-4.0, +2.5] | 6:5 | 1 | 94 |

## Macro (mean of per-benchmark deltas; non-inferior if CI lower bound > -1.5)

| variant | macro delta | 95% CI | Holm-adjusted p (variant worse) | non-inferior |
|---|---|---|---|---|
| vllm-dflash | -0.51 | [-4.04, +2.53] | 0.443 | NO |

## Health (all items)

| run | items | truncated % | empty answer % | median out tokens | p90 out tokens | median reasoning chars |
|---|---|---|---|---|---|---|
| base | 198 | 7.1 | 7.1 | 1358 | 20599 | 2732 |
| vllm-dflash | 198 | 9.1 | 9.1 | 1283 | 24959 | 2146 |
