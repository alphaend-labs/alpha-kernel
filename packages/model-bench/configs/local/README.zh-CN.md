[English](README.md) | 简体中文

# packages/model-bench/configs/local/

本机专用的配置覆盖放这里。**目录内容不入库**（见仓库根 `.gitignore`），只有本 README（中英两版）和
`*.example.yaml` 例外。

## 为什么单独一层

这类配置里全是个人绝对路径(`/Users/<you>/...`、本地 qlib 镜像目录、本机 artifact 根)，
对别人没有意义，也不该占用 `packages/model-bench/configs/experiment/` 的命名空间——那里是团队共享的实验定义，
并且会被 CI 的结构校验逐个扫描(`.github/workflows/ci.yml` 的 `packages/model-bench/configs/experiment/*.yaml`)。

## 怎么建自己的

复制模板改路径即可：

```bash
cp packages/model-bench/configs/local/local_mac.example.yaml packages/model-bench/configs/local/local_mac.yaml
# replace every /Users/CHANGE_ME inside with your own directory
```

共享配置里的路径写成 `${data_root}/...`。根目录的取值顺序：`--set paths.data_root=...`，
其次环境变量 `ALPHA_KERNEL_DATA_ROOT`，最后是配置里的 `paths.data_root`。模板里已经把
`paths.data_root` 设成本机目录，没有单独覆盖的路径都会落在这个目录下。只想换根、不写 overlay
时，设置环境变量即可。根目录不参与 digest 计算，换根不会改变 digest。

`extends` 用相对路径回指共享配置，例如 `- ../experiment/daily_alpha158_patchtst_1d.yaml`
或 `- ../profiles/daily_alpha158_csi500_2018_2024_h123.yaml`。

## 校验

CI 不扫这个目录，本机自己跑：

```bash
uv run model-bench validate packages/model-bench/configs/local/*.yaml          # structural
uv run model-bench validate packages/model-bench/configs/local/*.yaml --deep   # plus semantic and existence checks
```

## 一条容易踩的坑

**不同 overlay 不要共用 `outputs.*`。** 完整跑和 `debug_small_sample` 跑的 `dataset.lookback`
和股票数都不一样，共用一个 `dataset_path` 会静默互相覆盖，而且文件名会和内容对不上
(曾经出现过文件名写 `lookback40`、内容其实是 lookback 20 的情况)。
每个 overlay 写自己的 `outputs.*`，名字里带上区分度高的后缀。
