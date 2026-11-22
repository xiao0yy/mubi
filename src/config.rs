//! 解码参数。

use std::{fs, io, path::Path};

use serde::{Deserialize, Serialize};

/// 可独立调节并参与实验记录的解码参数。
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct DecoderConfig {
    /// 每个键位置最多保留的搜索状态数。
    pub beam_width: usize,

    /// 默认返回的整句候选数量。
    pub top_k: usize,

    /// 单条编码最多消费的按键数。
    pub max_code_length: usize,

    /// 字符语言模型分数的权重。
    pub language_model_weight: f64,

    /// 同码候选名次的对数惩罚权重。
    pub rank_penalty: f64,

    /// 码表词频 `ln(1 + frequency)` 的权重。
    pub frequency_weight: f64,

    /// 多字词组编码中，每个额外字符的分数；基线使用负值抑制偶然跨边界匹配。
    pub phrase_extra_character_score: f64,

    /// 一码边的先验分数。
    pub length_1_score: f64,

    /// 二码边的先验分数。
    pub length_2_score: f64,

    /// 三码边的先验分数。
    pub length_3_score: f64,

    /// 四码边的先验分数。
    pub length_4_score: f64,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            beam_width: 64,
            top_k: 10,
            max_code_length: 4,
            language_model_weight: 0.5,
            rank_penalty: 0.35,
            frequency_weight: 0.05,
            phrase_extra_character_score: -2.0,
            length_1_score: -0.45,
            length_2_score: -0.25,
            length_3_score: -0.10,
            length_4_score: 0.0,
        }
    }
}

impl DecoderConfig {
    /// 从 TOML 文件读取配置。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path)?;
        Ok(toml::from_str(&text)?)
    }

    /// 写出一份包含当前参数的 TOML 配置。
    pub fn write_to_path(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    pub(crate) fn length_score(&self, length: usize) -> f64 {
        match length {
            1 => self.length_1_score,
            2 => self.length_2_score,
            3 => self.length_3_score,
            4 => self.length_4_score,
            _ => 0.0,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if self.beam_width == 0 {
            return Err(ConfigError::Invalid("beam_width 必须大于 0"));
        }
        if self.top_k == 0 {
            return Err(ConfigError::Invalid("top_k 必须大于 0"));
        }
        if self.max_code_length == 0 {
            return Err(ConfigError::Invalid("max_code_length 必须大于 0"));
        }
        Ok(())
    }
}

/// 配置读取或校验错误。
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read or write config: {0}")]
    Io(#[from] io::Error),

    #[error("invalid TOML config: {0}")]
    TomlDecode(#[from] toml::de::Error),

    #[error("cannot encode TOML config: {0}")]
    TomlEncode(#[from] toml::ser::Error),

    #[error("invalid decoder config: {0}")]
    Invalid(&'static str),
}
