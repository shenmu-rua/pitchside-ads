//! A published snapshot can contain Python binary64 results. Relay the exact JSON bytes
//! for verification instead of re-encoding and potentially rounding them in the GUI.
use crate::{
    client::{Client, Result, bounded, json_response, path, receive},
    wire::Acceptance,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Export {
    job_id: String,
    revision: u64,
    version: u64,
    seq: u64,
    sha256: String,
    status: String,
}
#[derive(Deserialize, Debug)]
struct Checked {
    job_id: String,
    revision: u64,
    version: u64,
    sha256: String,
    status: String,
    valid: bool,
    current: bool,
    current_status: String,
}
#[derive(Debug)]
pub struct Proof {
    pub job: String,
    pub revision: u64,
    pub version: u64,
    pub seq: u64,
    pub sha256: String,
    pub status: String,
    pub current: bool,
}
impl Proof {
    pub fn for_current(&self, a: &Acceptance) -> bool {
        self.current
            && self.job == a.job_id
            && self.seq == a.seq
            && self.revision == a.revision
            && self.status == a.state
            && a.current.as_ref().is_some_and(|p| {
                p["version"] == self.version
                    && p["sha256"] == self.sha256
                    && p["revision"] == self.revision
                    && p["state"] == a.state
            })
    }
}
impl Export {
    fn read(data: &[u8], job: &str, version: u64) -> Result<Self> {
        let s: Self = serde_json::from_slice(data).map_err(|_| "发布快照格式不完整")?;
        if s.job_id != job
            || s.version != version
            || s.version == 0
            || s.revision == 0
            || s.seq == 0
            || s.sha256.len() != 64
            || !s
                .sha256
                .bytes()
                .all(|b| matches!(b,b'a'..=b'f'|b'0'..=b'9'))
        {
            return Err("发布记录不属于当前任务与版次，或摘要格式不符".into());
        }
        Ok(s)
    }
    fn reconcile(self, other: Checked) -> Result<Proof> {
        if !other.valid
            || other.job_id != self.job_id
            || other.revision != self.revision
            || other.version != self.version
            || other.sha256 != self.sha256
            || other.status != self.status
            || (other.current && other.current_status != self.status)
        {
            return Err("本机核验与所读快照不一致，请刷新后核查".into());
        }
        Ok(Proof {
            job: self.job_id,
            revision: self.revision,
            version: self.version,
            seq: self.seq,
            sha256: self.sha256,
            status: self.status,
            current: other.current,
        })
    }
}
impl Client {
    pub fn check_publication(&self, job: &str, version: u64) -> Result<Proof> {
        if version == 0 {
            return Err("请选择已发布的版次".into());
        }
        let route = format!("{}/publication?version={version}", path(job)?);
        let response = receive(self.request("GET", &route).call())?;
        if response.content_type() != "application/json" {
            return Err("发布包格式不符".into());
        }
        let bytes = bounded(response, 128 * 1024 * 1024)?;
        let record = Export::read(&bytes, job, version)?;
        let check = receive(
            self.request("POST", "/verify")
                .set("Content-Type", "application/json")
                .send_bytes(&bytes),
        )?;
        record.reconcile(json_response(check)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> (Vec<u8>, Checked, Acceptance) {
        let digest = "d".repeat(64);
        let v = json!({"job_id":"j","version":2,"revision":1,"seq":4,"sha256":digest,"status":"pending"});
        let c = Checked {
            job_id: "j".into(),
            revision: 1,
            version: 2,
            sha256: digest.clone(),
            status: "pending".into(),
            current: true,
            current_status: "pending".into(),
            valid: true,
        };
        let a = serde_json::from_value(json!({
            "job_id":"j","version":2,"revision":1,"seq":4,"ready":true,"state":"pending",
            "current":{"version":2,"revision":1,"state":"pending","sha256":digest},
            "events":[],"history":[],"disputes":[],"limitations":[]
        }))
        .unwrap();
        (serde_json::to_vec(&v).unwrap(), c, a)
    }
    #[test]
    fn same_digest_does_not_excuse_a_new_vote_or_another_job() {
        let (v, c, mut a) = fixture();
        assert!(Export::read(&v, "other", 2).is_err());
        assert!(Export::read(&v, "j", 1).is_err());
        let proof = Export::read(&v, "j", 2).unwrap().reconcile(c).unwrap();
        assert!(proof.for_current(&a));
        a.seq += 1;
        assert!(!proof.for_current(&a));
        a.seq -= 1;
        a.state = "stale".into();
        assert!(!proof.for_current(&a));
    }
    #[test]
    fn history_cannot_be_mistaken_for_current_or_a_different_publication() {
        let (v, mut c, a) = fixture();
        c.current = false;
        c.current_status = "accepted".into();
        let old = Export::read(&v, "j", 2).unwrap().reconcile(c).unwrap();
        assert!(!old.for_current(&a));
        let (v, mut c, _) = fixture();
        c.sha256 = "b".repeat(64);
        assert!(Export::read(&v, "j", 2).unwrap().reconcile(c).is_err());
    }
}
