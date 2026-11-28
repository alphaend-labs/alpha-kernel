English | [简体中文](README.zh-CN.md)

# packages/model-bench/configs/local/

Machine-specific config overlays go here. **The directory's contents are not checked in** (see `.gitignore` at the repository root); only this README (both languages) and
`*.example.yaml` are.

## Why a separate layer

These configs are full of personal absolute paths (`/Users/<you>/...`, a local qlib mirror, a local artifact root).
They mean nothing to anyone else and should not take up the namespace of `packages/model-bench/configs/experiment/`: that directory holds the team's shared experiment definitions,
and CI's structural validation scans every file in it (`packages/model-bench/configs/experiment/*.yaml` in `.github/workflows/ci.yml`).

## Making your own

Copy the template and change the paths:

```bash
cp packages/model-bench/configs/local/local_mac.example.yaml packages/model-bench/configs/local/local_mac.yaml
# replace every /Users/CHANGE_ME inside with your own directory
```

Paths in shared configs are written as `${data_root}/...`. The root is taken from `--set paths.data_root=...`,
then the `ALPHA_KERNEL_DATA_ROOT` environment variable, and finally `paths.data_root` in the config. The template already sets
`paths.data_root` to a local directory, so every path not overridden on its own lands under it. To change only the root without writing an overlay,
set the environment variable. The root does not enter the digest, so changing it does not change the digest.

`extends` points back to shared configs with relative paths, for example `- ../experiment/daily_alpha158_patchtst_1d.yaml`
or `- ../profiles/daily_alpha158_csi500_2018_2024_h123.yaml`.

## Validation

CI does not scan this directory; run it yourself:

```bash
uv run model-bench validate packages/model-bench/configs/local/*.yaml          # structural
uv run model-bench validate packages/model-bench/configs/local/*.yaml --deep   # plus semantic and existence checks
```

## An easy trap

**Do not share `outputs.*` between overlays.** A full run and a `debug_small_sample` run differ in `dataset.lookback`
and in the number of stocks. Pointing both at one `dataset_path` silently overwrites one with the other, and the file name stops matching the contents
(it has happened: a file named `lookback40` actually held lookback 20).
Give every overlay its own `outputs.*`, with a clearly distinguishing suffix in the names.
