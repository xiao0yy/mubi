# chinese-ime-lm 许可核对

上游：https://github.com/metasequoiaime/chinese-ime-lm
固定代码提交：`0609e880e9363571e10e9536049a7c69fe0b4189`（Rust reference 0.2.1）

仓库根 LICENSE 是 GPL-3.0，不能把整个仓库称为 Apache-2.0。
reference/ 的 Rust 推理库通过该目录 LICENSE 与 Cargo.toml 单独授权为 Apache-2.0；
木笔依赖此子目录，不使用上游 GPL 训练脚本。完整许可原文见 LICENSE-APACHE，原始声明见 NOTICE。

上游该提交 README 的“许可按目录区分”说明权重单独使用 Apache-2.0。
当前 4.25M model-v1 权重的 license 与 attribution 字段及文件哈希记录在 model-v1.metadata.json，
权重来自 https://github.com/metasequoiaime/chinese-ime-lm/releases/tag/model-v1 。
再分发必须保留权重头中的署名以及许可与声明；打包直接复制原权重，不删除元数据。
C4 中文部分标明 ODC-BY，LCCC 标明 MIT；原始署名完整保留在 NOTICE 和权重中。
源码检出不包含权重。安装包包含校验过的原始权重。

此说明与元数据记录由木笔添加；LICENSE-APACHE 和 NOTICE 为未修改的上游文件。
换用其它权重或代码目录时，需要重新核对该资源的许可，不能沿用这里的结论。
