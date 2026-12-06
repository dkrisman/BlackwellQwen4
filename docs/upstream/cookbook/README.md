# SGLang cookbook: Playground verified-cell submission (Qwen4-35B-A3B, rtxpro6000 / fp8 / dflash2)

Community changes to verified cells go through the issue form `.github/ISSUE_TEMPLATE/3-playground-verified-cell.yml`;
a maintainer reproduces the cell and opens the PR. Fields:

- `submit-url.txt`: GitHub new-issue URL with every field prefilled (the same thing the Playground's Submit button builds).
  Open it, tick the three attestations, submit.
- `proposed-cell.js` / `existing-cell.js`: cell snippets (main @ f60e7c7194, `docs/src/snippets/configs/Qwen/qwen4.jsx:1019-1045`).
- `bench-result.txt`, `notes.md`: the optional fields.

Evidence: run18 on stock `lmsysorg/sglang:qwen4` (`results/raw/repro/gap-sglq4-cell-{A,B}.*`): A = published cell (BF16 pool
893,248, 1M refused), B = proposed (FP4 pool 3,718,848, 1M + needle OK, func 4/4).
