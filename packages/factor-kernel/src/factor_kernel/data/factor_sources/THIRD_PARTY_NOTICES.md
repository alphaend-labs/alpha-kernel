# Third-party notices for `factor_kernel/data/factor_sources`

## DolphinDBModules (Apache License 2.0)

The following files are copied from
[dolphindb/DolphinDBModules](https://github.com/dolphindb/DolphinDBModules),
Copyright DolphinDB, licensed under the Apache License, Version 2.0. The full
license text is in [`LICENSE-DolphinDBModules`](LICENSE-DolphinDBModules) in
this directory.

| File here | Upstream path | Upstream commit |
|---|---|---|
| `wq101alpha.dos` | `wq101alpha/src/wq101alpha.dos` | `43ace2cc4b81d048864ec2e40c25728d5d464e05` |
| `gtja191Alpha.dos` | `gtja191Alpha/src/gtja191Alpha.dos` | `43ace2cc4b81d048864ec2e40c25728d5d464e05` |
| `gtja191Prepare.dos` | `gtja191Alpha/helper/gtja191Prepare.dos` | `43ace2cc4b81d048864ec2e40c25728d5d464e05` |

Upstream later moved these files under `<module>/1.0.0/` (commit `f2f2e4bb`,
2026-10-12); the paths above are the ones at the pinned commit.

The original DolphinDB header (author, modification time, file name) is kept
at the top of each file. Changes made in this repository:

- All three files: a two-line comment pointing to this notice was added
  above the original header. Otherwise whitespace only: indentation was
  collapsed, and trailing whitespace and blank lines were removed. No code or
  comment text was changed.
- `gtja191Alpha.dos`: an earlier copy had truncated the block for alpha 182
  (the formula comment and the `gtjaAlpha182` definition were merged into one
  comment line). It has been restored from the pinned upstream commit, so up
  to whitespace this file matches upstream.

`factor_kernel` only reads these files as text and parses the formula comments
and function bodies into factor definitions; it does not run DolphinDB.

## Formula sources

The factor formulas implemented by these files come from:

- **WorldQuant 101**: Zura Kakushadze, "101 Formulaic Alphas", *Wilmott*
  2016(84), 72-81. arXiv:1601.00991.
- **GTJA 191**: Guotai Junan Securities research report
  《基于短周期价量特征的多因子选股体系》 (2017).

The formulas are included for research use. AlphaEnd Labs is not affiliated
with WorldQuant, Guotai Junan Securities, or DolphinDB.

## Other files in this directory

`talib_functions.json` is a function manifest generated in this repository
from the metadata of the TA-Lib Python package (function names, groups,
inputs, default parameters). It contains no TA-Lib source code.
