//! The desktop only communicates with the local service. Provider secrets are write-only.
use crate::client::{Client, Result, bounded};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Origin {
    Saved,
    Environment,
    None,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub url: String,
    pub model: String,
    pub has_key: bool,
    pub source: Origin,
}

#[derive(Serialize)]
pub struct Input {
    pub url: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    pub ok: bool,
    pub message: String,
}

impl Client {
    fn llm_request<T: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<&Input>,
    ) -> Result<T> {
        let req = self.request(method, path).timeout(Duration::from_secs(35));
        let response = match body {
            Some(input) => req
                .set("Content-Type", "application/json")
                .send_bytes(&serde_json::to_vec(input).map_err(|_| "无法编码配置")?),
            None => req.call(),
        };
        // Do not echo validation errors: an older service may include its received input.
        let reply = match response {
            Ok(r) if r.status() == 200 && r.content_type() == "application/json" => r,
            Err(ureq::Error::Status(code, _)) => {
                return Err(match code {
                    401 | 403 => "请使用本机管理员身份重新连接。",
                    404 | 405 => "当前服务不支持模型设置，请启动新版 API。",
                    409 => "无法复用原密钥，请重新输入并检查配置。",
                    400 | 422 => "请核对完整公网 HTTPS 地址、模型名称及独立密钥。",
                    503 => "配置服务不可用，请检查 Windows 服务账户和工作区权限。",
                    _ => "本机服务无法处理配置，请检查服务状态。",
                }
                .into());
            }
            _ => return Err("连接本机服务失败或超时，请重新读取配置。".into()),
        };
        serde_json::from_slice(&bounded(reply, 16 * 1024)?)
            .map_err(|_| "模型配置响应与本机接口不匹配。".into())
    }
    pub fn llm_settings(&self) -> Result<Settings> {
        self.llm_request("GET", "/llm-settings", None)
    }
    pub fn save_llm(&self, input: &Input) -> Result<Settings> {
        self.llm_request("PUT", "/llm-settings", Some(input))
    }
    pub fn clear_llm(&self) -> Result<Settings> {
        self.llm_request("DELETE", "/llm-settings", None)
    }
    pub fn probe_llm(&self, input: &Input) -> Result<Probe> {
        self.llm_request("POST", "/llm-settings/test", Some(input))
    }
}
