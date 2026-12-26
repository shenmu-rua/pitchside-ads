use serde::Deserialize;
use std::{
    io::Read,
    net::{Ipv4Addr, SocketAddrV4},
    time::Duration,
};

#[allow(dead_code)]\n#[derive(Debug, Deserialize)]\npub struct Health {
    pub status: String,
    pub version: String,
    pub core_version: String,
    pub current_model: Option<Model>,
}

#[allow(dead_code)]\n#[derive(Debug, Deserialize)]\npub struct Model {
    pub display_name: String,
    pub backend: String,
    pub classes: Vec<String>,
}

pub fn endpoint(port: u16) -> String {
    format!(
        "http://{}/api/v1/health",
        SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)
    )
}

pub fn probe(port: u16) -> Result<Health, String> {
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout(Duration::from_secs(3))
        .build();
    let response = agent.get(&endpoint(port)).call().map_err(|e| match e {
        ureq::Error::Status(code, _) => format!("服务返回 HTTP {code}"),
        _ => "连接失败，请检查本地 API 是否启动及端口是否一致。".into(),
    })?;
    if response.status() != 200 {
        return Err(format!("服务返回 HTTP {}", response.status()));
    }
    let mut data = Vec::new();
    response
        .into_reader()
        .take(65537)
        .read_to_end(&mut data)
        .map_err(|_| "无法读取服务响应")?;
    if data.len() > 65536 {
        return Err("服务响应过大".into());
    }
    let health: Health = serde_json::from_slice(&data).map_err(|_| "服务响应与接口定义不符")?;
    if health.status != "ok" {
        return Err("服务尚未就绪".into());
    }
    Ok(health)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, net::TcpListener, thread};

    fn reply(body: &'static str) -> Result<Health, String> {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        let worker = thread::spawn(move || {
            let (mut stream, _) = server.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(4)))
                .unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            assert!(request.starts_with(b"GET /api/v1/health "));
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
        });
        let result = probe(port);
        worker.join().unwrap();
        result
    }

    #[test]
    fn online_without_model() {
        assert!(
            reply(r#"{"status":"ok","version":"1","core_version":"2","current_model":null}"#)
                .unwrap()
                .current_model
                .is_none()
        );
    }

    #[test]
    fn reads_active_model() {
        let health=reply(r#"{"status":"ok","version":"1","core_version":"2","current_model":{"display_name":"场边","backend":"onnx","classes":["board"]}}"#).unwrap();
        assert_eq!(health.current_model.unwrap().display_name, "场边");
    }

    #[test]
    fn rejects_bad_responses() {
        assert!(reply("no json").is_err());
        assert!(
            reply(r#"{"status":"error","version":"1","core_version":"2","current_model":null}"#)
                .is_err()
        );
    }
}
