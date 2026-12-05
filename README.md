# 木笔 Mubi

木笔是一款 Mac 五笔输入法。你可以照常打单字和词组，也可以把几个字或词的编码连着打，最后一次选出整句。木笔会记住你的选词习惯，记录只保存在这台 Mac 上。

木笔使用 [rime-wubi86-jidian](https://github.com/KyleBing/rime-wubi86-jidian) 的 86 版极点五笔码表。连打时，木笔用 [fcitx/libime 的 lm_sc.arpa](https://github.com/fcitx/libime/blob/master/data/CMakeLists.txt) 找出常见的词语搭配，再用 [chinese-ime-lm 的整句重排模型 v1](https://github.com/metasequoiaime/chinese-ime-lm/releases/tag/model-v1) 给候选句排序。

## 安装

需要 macOS 14 或更高版本。在 GitHub Releases 下载安装包时，M 系列芯片的 Mac 选 `arm64.pkg` 结尾的文件，Intel Mac 选 `x86_64.pkg` 结尾的文件。当前安装包尚未通过 Apple 公证。

安装后在系统设置的「键盘 → 文本输入 → 编辑」中添加「木笔五笔」。空格选词，回车提交原始编码。`z` 后接全拼可反查单字和词组，例如 `zni` 选「你」、`znihao` 选「你好」、`zxi'an` 选「西安」。词组在五笔码表中有对应编码时，候选旁会显示整词的五笔码。连打时，如果一个候选只和首选差一个词，候选窗会显示这个词的位置和「原词 → 备选词」。按该行数字即可替换这一处并上屏整句。

## 自定义码表

应用启动时读取包内字典。通过输入菜单的「编辑配置」可修改 `~/Library/Application Support/Mubi/config.toml`，将 `table` 或 `pinyin_table` 指向外部文件，重启木笔后生效。
自定义五笔主表的 `import_tables` 依赖应放在同目录。换五笔表时移除 `ranker` 配置，避免加载为默认表训练的纠错权重。

## 本地开发

需要 Rust 1.88+。Apple Silicon 默认用 MLX 加速，构建时还需要 CMake 和 Xcode Metal 工具链。Intel Mac 使用 CPU。

```sh
git submodule update --init
cargo test --locked --all-targets --features macos-ime
./tools/install-macos
```

极点五笔码表取自仓库锁定的子模块提交。要跟进上游 `master`，运行 `git submodule update --remote third_party/rime-wubi86-jidian`，再运行 `./build/prepare-resources` 验证新码表。
构建时会下载并校验 `lm_sc.arpa-20260629.tar.zst` 和 `sentence-model.safetensors`。后者是 `chinese-ime-lm` 在 `model-v1` 中发布的 425 万参数版本。已有的模型资源会复用。五笔主表、导入词条、模型、训练或验证样本以及训练代码发生变化时，构建会重新训练纠错权重，通过独立验证后才替换。码表和模型随 App 分发。可用 `./tools/build-macos --cpu` 在本地验证纯 CPU 构建。
终端评测使用 `cargo run --locked --release --features tiny -- benchmark` 或 `replay`，固定样本位于 `tests/fixtures/`。

### 外部整句回归

水杉 2,484 句和万象 246 句使用固定的极点五笔词组编码。测试按原始上文整串解码，检查原先正确的首选，以及原先排在前十的答案是否仍能找到。另有 107 条固定用例验证菜单数字选词，其中水杉的一条四码用例直接选择整个词条，其余 106 条验证换词后左右文字原样保留。样本仅用于评测。[数据来源与许可](tests/fixtures/NOTICE)

```sh
./build/prepare-resources
./tools/prepare-external-regression
cargo test --locked --release --features tiny --lib external_baseline -- --ignored --nocapture
```

基线逐句结果和汇总写入 `target/external-regression/`。

## 发布

GitHub Actions 在分支推送和 PR 上执行测试，并使用锁定的码表训练、验证纠错权重。推送匹配 Cargo 版本的 `v*` 标签时，同一标签的发布任务串行执行。如果该版本已发布，就跳过构建。发布工作流生成一份模型资源，供 Apple Silicon 和 Intel 两个打包任务共用。Apple Silicon 还需通过 Metal 与 CPU 的模型评分对照测试。两个架构都需通过 App 内置的原生输入测试，才会发布 PKG 和 SHA-256 校验文件。手动运行工作流可预检构建并下载产物。

## 第三方项目与致谢

感谢以下项目的作者和贡献者。木笔的码表、候选排序和 macOS 输入法集成使用了他们的工作。

| 上游项目 | 木笔使用的部分 | 对应许可 |
| --- | --- | --- |
| [KyleBing/rime-wubi86-jidian](https://github.com/KyleBing/rime-wubi86-jidian) | 86 版极点五笔主码表及扩展词库 | MIT |
| [Rime 袖珍简化字拼音](https://github.com/rime/rime-pinyin-simp) · [Android PinyinIME](https://android.googlesource.com/platform/packages/inputmethods/PinyinIME/) | 随极点五笔分发的 `pinyin_simp.dict.yaml`，用于按 `z` 后用拼音反查五笔编码 | Apache-2.0 |
| [Fcitx/libime](https://github.com/fcitx/libime) | CSSlayer 发布的语言模型 `lm_sc.arpa`，木笔将其转换为 `word-model.bin`，用于连打时寻找常见词语搭配 | LGPL-2.1-or-later |
| [chinese-ime-lm](https://github.com/metasequoiaime/chinese-ime-lm) | [整句重排模型 v1](https://github.com/metasequoiaime/chinese-ime-lm/releases/tag/model-v1) 的 `sentence-model.safetensors` 权重，以及用于 CPU 推理的 `reference/` Rust 库 | 权重和推理库均为 Apache-2.0 |
| [chinese-ime-lm 整句评测集](https://github.com/metasequoiaime/chinese-ime-lm/blob/f4a3fc007fba051695ae8300de917bb824d458ba/eval/sentences-v1.tsv) | 木笔为样本添加五笔编码，用于训练和验证随包分发的纠错权重 `word-ranker.json` | 五笔评测样本与纠错权重均为 GPL-3.0 |
| [MLX](https://github.com/ml-explore/mlx) · [MLX C](https://github.com/ml-explore/mlx-c) · [mlx-rs](https://github.com/oxiglade/mlx-rs) | 在 Apple Silicon 上加速模型推理 | MLX、MLX C 为 MIT，mlx-rs 为 MIT 或 Apache-2.0 |
| [objc2](https://github.com/madsmtm/objc2) | 从 Rust 调用 macOS 的 InputMethodKit 和 AppKit，接收按键并显示候选窗口 | MIT |

## 许可

木笔源码采用 [MIT 许可](LICENSE)。第三方资源各自沿用上游许可。版权署名和模型训练语料来源见 [NOTICE](NOTICE)，许可原文见 [third_party/](third_party/)，五笔评测样本的来源见[评测数据声明](tests/fixtures/NOTICE)。安装包内也保留了随包资源的许可，位于 `Mubi.app/Contents/Resources/licenses/`。
