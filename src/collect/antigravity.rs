//! Antigravity CLI (agy): ~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/logs/.
//!
//! transcript_full.jsonl holds one step per line: USER_INPUT (the request inside <USER_REQUEST>),
//! PLANNER_RESPONSE (assistant text and tool_calls; thinking is left out) and GENERIC (one tool
//! output per call, in call order). A command sent to the background answers later in a
//! SYSTEM_MESSAGE ("Task id … finished with result"), which replaces the call's running notice.
//! A long output is only a preview there, naming the whole of it in ../steps/<n>/output.txt,
//! which is read instead. transcript.jsonl is the same with outputs cut short and each argument
//! JSON-encoded once more; it is read only when the full one is missing. Titles and workspaces
//! come from conversation_summaries.db (opened read-only); history.jsonl fills in workspaces.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::common::{has_table, is_self_tool, iso_ts, open_ro, repo_name, str_of, tool_input};
use crate::model::{Candidate, Event, Session};

const FULL: &str = "transcript_full.jsonl";
const SHORT: &str = "transcript.jsonl";
/// An output slot whose call is not indexed (an ilji call, or older than the retention window).
const DROPPED: usize = usize::MAX;
/// Bytes read from a full-output file; ingest then keeps index.max_output characters of it.
const MAX_FULL_OUTPUT: u64 = 4 << 20;

/// The timing lines agy puts (twice) before every tool output.
static STAMPS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A(?:(?:Created|Completed) At: [^\n]*\n)+").unwrap());
static TASK_ID: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"task id: (\S+)").unwrap());
static TASK_DONE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\bsender=(\S+) .*?finished with result:\n(.*?)\s*(?:</SYSTEM_MESSAGE>\s*)?\z").unwrap());
static PREVIEW: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\AThe tool's output was truncated .*? full output in a file at (file://\S+?)\.?\s").unwrap());

/// What conversation_summaries.db and history.jsonl say about a conversation.
#[derive(Debug, Default, Clone)]
pub struct Meta {
    pub title: String,
    pub cwd: String,
}

impl Meta {
    /// Part of the change signature, so a title given after the last step is picked up.
    fn signature(&self) -> String {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in self.title.bytes().chain([0]).chain(self.cwd.bytes()) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        format!("{h:016x}")
    }
}

pub fn scan(root: &Path, since: f64) -> anyhow::Result<Vec<Candidate>> {
    let brain = root.join("brain");
    if !brain.is_dir() {
        return Ok(vec![]);
    }
    let meta = summaries(root);
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&brain)?.flatten() {
        let native = entry.file_name().to_string_lossy().into_owned();
        let logs = entry.path().join(".system_generated/logs");
        let Some(path) = [FULL, SHORT].iter().map(|n| logs.join(n)).find(|p| p.is_file()) else { continue };
        let Ok(fm) = path.metadata() else { continue };
        let mtime = fm.modified().ok().and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok()).unwrap_or_default();
        if mtime.as_secs_f64() < since {
            continue;
        }
        let m = meta.get(&native).cloned().unwrap_or_default();
        out.push(Candidate {
            id: format!("antigravity:{native}"),
            signature: format!("{}:{}:{}", fm.len(), mtime.as_nanos(), m.signature()),
            load: Box::new(move || load(&path, &native, &m, since)),
        });
    }
    Ok(out)
}

/// Titles and workspaces by conversation id. Missing or unreadable stores leave them empty.
pub fn summaries(root: &Path) -> HashMap<String, Meta> {
    let mut out: HashMap<String, Meta> = HashMap::new();
    if let Ok(conn) = open_ro(&root.join("conversation_summaries.db"))
        && has_table(&conn, "conversation_summaries")
        && let Ok(mut st) = conn.prepare("SELECT conversation_id, title, workspace_uris FROM conversation_summaries")
        && let Ok(rows) = st.query_map([], |r| {
            let text = |i| r.get_ref(i).ok().and_then(|v| v.as_str().ok()).unwrap_or("").to_string();
            Ok((text(0), text(1), text(2)))
        })
    {
        for (id, title, uris) in rows.flatten() {
            let first = serde_json::from_str::<Vec<String>>(&uris).ok().and_then(|v| v.into_iter().next());
            out.insert(id, Meta { title, cwd: first.map(|u| uri_path(&u)).unwrap_or_default() });
        }
    }
    if let Ok(f) = File::open(root.join("history.jsonl")) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            let (id, ws) = (str_of(&v, "conversationId"), str_of(&v, "workspace"));
            if id.is_empty() || ws.is_empty() {
                continue;
            }
            let m = out.entry(id.to_string()).or_default();
            if m.cwd.is_empty() {
                m.cwd = ws.to_string();
            }
        }
    }
    out
}

pub fn load(path: &Path, native_id: &str, meta: &Meta, since: f64) -> anyhow::Result<Option<Session>> {
    let double_encoded = path.file_name().is_some_and(|n| n == SHORT);
    // <conversation>/.system_generated/logs/<transcript> → <conversation>/.system_generated/steps
    let steps = path.parent().and_then(Path::parent).map(|d| d.join("steps"));
    let full = |out: String| match &steps {
        Some(dir) => full_output(out, dir),
        None => out,
    };
    let mut events: Vec<Event> = Vec::new();
    // Calls of the last planner step still waiting for their GENERIC output, in order.
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut tasks: HashMap<String, usize> = HashMap::new();
    let mut first_user = String::new();
    for (n, line) in BufReader::new(File::open(path)?).split(b'\n').map_while(Result::ok).enumerate() {
        let Ok(step) = serde_json::from_slice::<Value>(&line) else { continue };
        let Some(ts) = iso_ts(str_of(&step, "created_at")) else { continue };
        let keep = ts >= since;
        let source_ref = format!("{}:{}", path.display(), n + 1);
        let content = str_of(&step, "content");
        match str_of(&step, "type") {
            "USER_INPUT" => {
                pending.clear();
                let text = user_request(content);
                if !keep || text.is_empty() {
                    continue;
                }
                if first_user.is_empty() {
                    first_user = text.clone();
                }
                events.push(Event::msg(ts, "user", text, source_ref));
            }
            "PLANNER_RESPONSE" => {
                pending.clear();
                if keep && !content.trim().is_empty() {
                    events.push(Event::msg(ts, "assistant", content, source_ref.clone()));
                }
                for call in tool_calls(&step) {
                    let name = str_of(&call, "name");
                    if !keep || is_self_tool(name) {
                        pending.push_back(DROPPED);
                        continue;
                    }
                    pending.push_back(events.len());
                    let input = call_input(call.get("args").unwrap_or(&Value::Null), double_encoded);
                    events.push(Event::tool(ts, name, input, "", source_ref.clone()));
                }
            }
            "GENERIC" => {
                let out = STAMPS.replace(content, "").into_owned();
                match pending.pop_front() {
                    Some(DROPPED) => {}
                    Some(i) => {
                        if let Some(c) = TASK_ID.captures(&out).filter(|_| str_of(&step, "status") == "RUNNING") {
                            tasks.insert(c[1].to_string(), i);
                        }
                        events[i].output = full(out);
                    }
                    None if keep && !out.trim().is_empty() => events.push(Event::tool(ts, "output", "", full(out), source_ref)),
                    None => {}
                }
            }
            // Hook context and plan hand-offs are system text; only background results are kept.
            "SYSTEM_MESSAGE" => {
                if let Some(c) = TASK_DONE.captures(content)
                    && let Some(&i) = tasks.get(&c[1])
                {
                    events[i].output = full(c[2].to_string());
                }
            }
            _ => {}
        }
    }
    if events.is_empty() {
        return Ok(None);
    }
    let title = if meta.title.trim().is_empty() { &first_user } else { &meta.title };
    Ok(Some(Session {
        id: format!("antigravity:{native_id}"),
        source: "antigravity",
        title: title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect(),
        repo: repo_name(&meta.cwd, None),
        cwd: meta.cwd.clone(),
        source_ref: path.display().to_string(),
        events,
    }))
}

/// The user's words: the <USER_REQUEST> block, without the metadata agy sends alongside.
fn user_request(content: &str) -> String {
    const OPEN: &str = "<USER_REQUEST>";
    match (content.find(OPEN), content.find("</USER_REQUEST>")) {
        (Some(a), Some(b)) if b > a => content[a + OPEN.len()..b].trim().to_string(),
        _ => content.trim().to_string(),
    }
}

/// The whole output when `out` is a preview of a file in this conversation's own steps
/// directory; `out` itself otherwise, or when the file cannot be read.
fn full_output(out: String, steps: &Path) -> String {
    let Some(c) = PREVIEW.captures(&out) else { return out };
    let file = uri_path(&c[1]);
    let file = Path::new(&file);
    if !file.starts_with(steps) || file.components().any(|p| p == Component::ParentDir) {
        return out;
    }
    let mut buf = Vec::new();
    match File::open(file).and_then(|f| f.take(MAX_FULL_OUTPUT).read_to_end(&mut buf)) {
        Ok(_) if !buf.is_empty() => String::from_utf8_lossy(&buf).into_owned(),
        _ => out,
    }
}

fn tool_calls(step: &Value) -> Vec<Value> {
    match step.get("tool_calls") {
        Some(Value::Array(calls)) => calls.clone(),
        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_default(),
        _ => vec![],
    }
}

/// agy calls the shell command CommandLine and its summary toolSummary; renamed, `tool_input`
/// shows the command alone. The wait hint is dropped.
fn call_input(args: &Value, double_encoded: bool) -> String {
    let Value::Object(map) = args else { return tool_input(args) };
    let mut m = Map::new();
    for (k, v) in map {
        let key = match k.as_str() {
            "CommandLine" => "command",
            "toolSummary" => "description",
            "WaitMsBeforeAsync" => continue,
            other => other,
        };
        let v = match v {
            Value::String(s) if double_encoded => serde_json::from_str::<Value>(s).unwrap_or_else(|_| v.clone()),
            v => v.clone(),
        };
        m.insert(key.to_string(), v);
    }
    tool_input(&Value::Object(m))
}

/// file:///home/u/my%20repo → /home/u/my repo
fn uri_path(uri: &str) -> String {
    let p = uri.strip_prefix("file://").unwrap_or(uri).as_bytes();
    let mut out = Vec::with_capacity(p.len());
    let mut i = 0;
    while i < p.len() {
        let hex = (p[i] == b'%' && i + 3 <= p.len())
            .then(|| std::str::from_utf8(&p[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()))
            .flatten();
        match hex {
            Some(b) => {
                out.push(b);
                i += 3;
            }
            None => {
                out.push(p[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(v: serde_json::Value) -> String {
        v.to_string()
    }

    #[test]
    fn loads_an_agy_conversation() {
        use serde_json::json;
        let lines = [
            step(json!({"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-01-01T00:00:00Z",
                "content":"<USER_REQUEST>\nfix the build\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nlocal time\n</ADDITIONAL_METADATA>"})),
            step(json!({"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-01-01T00:00:01Z",
                "thinking":"hmm","tool_calls":[
                    {"name":"run_command","args":{"CommandLine":"cargo build","WaitMsBeforeAsync":5000,"toolSummary":"Build"}},
                    {"name":"read_file","args":{"Path":"/w/demo/src/main.rs"}},
                    {"name":"mcp_ilji_search","args":{"query":"x"}}]})),
            step(json!({"step_index":2,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-01-01T00:00:02Z",
                "content":"Created At: 2026-01-01T09:00:02+09:00\nCompleted At: 2026-01-01T09:00:03+09:00\nCreated At: 2026-01-01T09:00:02+09:00\nCompleted At: 2026-01-01T09:00:03+09:00\nCommand exited with code 101.\n\nCommand output:\nerror[E0425]"})),
            step(json!({"step_index":3,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-01-01T00:00:02Z",
                "content":"Created At: x\nCompleted At: y\n1: fn main() {}"})),
            step(json!({"step_index":4,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-01-01T00:00:02Z",
                "content":"3 hits for 'x'"})),
            step(json!({"step_index":5,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-01-01T00:00:04Z",
                "tool_calls":[{"name":"run_command","args":{"CommandLine":"cargo test","WaitMsBeforeAsync":500}}]})),
            step(json!({"step_index":6,"source":"MODEL","type":"GENERIC","status":"RUNNING","created_at":"2026-01-01T00:00:05Z",
                "content":"Created At: x\nTool is running as a background task with task id: conv/task-6\nTask Description: cargo test"})),
            step(json!({"step_index":7,"source":"SYSTEM","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"2026-01-01T00:00:09Z",
                "content":"The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n<SYSTEM_MESSAGE>\n[Message] timestamp=2026-01-01T00:00:09Z sender=conv/task-6 priority=MESSAGE_PRIORITY_HIGH content=Task id \"conv/task-6\" finished with result:\nCommand exited with code 0.\n\nCommand output:\n3 passed\n</SYSTEM_MESSAGE>"})),
            step(json!({"step_index":8,"source":"SYSTEM_SDK","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"2026-01-01T00:00:09Z",
                "content":"Context added by a SessionStart hook"})),
            step(json!({"step_index":9,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-01-01T00:00:10Z",
                "content":"Fixed; tests pass."})),
        ];
        let dir = std::env::temp_dir().join(format!("ilji-agy-{}", std::process::id()));
        let logs = dir.join("brain/conv/.system_generated/logs");
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::write(logs.join(FULL), lines.join("\n")).unwrap();
        std::fs::write(logs.join(SHORT), "").unwrap();
        std::fs::write(
            dir.join("history.jsonl"),
            r#"{"display":"fix the build","timestamp":1,"workspace":"/w/demo","conversationId":"conv"}"#,
        )
        .unwrap();

        let found = scan(&dir, 0.0).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "antigravity:conv");
        let s = found.into_iter().next().unwrap();
        let s = (s.load)().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!((s.title.as_str(), s.cwd.as_str(), s.repo.as_str()), ("fix the build", "/w/demo", "demo"));
        let view: Vec<(&str, &str, &str, &str)> =
            s.events.iter().map(|e| (e.role.as_str(), e.tool.as_str(), e.text.as_str(), e.output.as_str())).collect();
        assert_eq!(
            view,
            vec![
                ("user", "", "fix the build", ""),
                ("tool", "run_command", "cargo build", "Command exited with code 101.\n\nCommand output:\nerror[E0425]"),
                ("tool", "read_file", "Path: /w/demo/src/main.rs", "1: fn main() {}"),
                ("tool", "run_command", "cargo test", "Command exited with code 0.\n\nCommand output:\n3 passed"),
                ("assistant", "", "Fixed; tests pass.", ""),
            ]
        );
    }

    #[test]
    fn short_transcript_args_are_decoded_once() {
        let args = serde_json::json!({"CommandLine": "\"ls -la\"", "WaitMsBeforeAsync": "5000", "toolSummary": "\"List\""});
        assert_eq!(call_input(&args, true), "ls -la");
        assert_eq!(call_input(&serde_json::json!({"CommandLine": "\"quoted\""}), false), "\"quoted\"");
    }

    #[test]
    fn previews_are_replaced_by_their_steps_file_only() {
        let dir = std::env::temp_dir().join(format!("ilji-agy-steps-{}", std::process::id()));
        let steps = dir.join("conv/.system_generated/steps");
        std::fs::create_dir_all(steps.join("7")).unwrap();
        std::fs::write(steps.join("7/output.txt"), "line 1\nline 2\nline 3").unwrap();
        std::fs::write(dir.join("secret.txt"), "not this").unwrap();
        let preview = |p: &Path| {
            format!(
                "The tool's output was truncated due to being too long. You can find the full output in a file at file://{}.\n\nHere is a preview with the middle of the output removed:\nline 1\n…",
                p.display()
            )
        };
        let inside = full_output(preview(&steps.join("7/output.txt")), &steps);
        let outside = preview(&dir.join("secret.txt"));
        let climbing = preview(&steps.join("7/../../../../secret.txt"));
        let missing = preview(&steps.join("8/output.txt"));
        let results = [full_output(outside.clone(), &steps), full_output(climbing.clone(), &steps), full_output(missing.clone(), &steps)];
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(inside, "line 1\nline 2\nline 3");
        assert_eq!(results, [outside, climbing, missing]);
        assert_eq!(full_output("plain".into(), &steps), "plain");
    }

    #[test]
    fn workspace_uris_become_paths() {
        assert_eq!(uri_path("file:///home/u/my%20repo"), "/home/u/my repo");
        assert_eq!(uri_path("file:///home/u/%ED%95%9C"), "/home/u/한");
        assert_eq!(uri_path("/plain/100%"), "/plain/100%");
    }

    #[test]
    fn summaries_give_title_and_workspace() {
        let dir = std::env::temp_dir().join(format!("ilji-agy-sum-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let conn = rusqlite::Connection::open(dir.join("conversation_summaries.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE conversation_summaries (conversation_id text, title text NOT NULL DEFAULT '', \
             workspace_uris text NOT NULL, last_modified_time datetime NOT NULL);
             INSERT INTO conversation_summaries VALUES ('a', 'Deploy check', '[\"file:///w/infra\"]', '2026-01-01 00:00:00+00:00');
             INSERT INTO conversation_summaries VALUES ('b', '', '', '2026-01-01 00:00:00+00:00');",
        )
        .unwrap();
        drop(conn);
        std::fs::write(dir.join("history.jsonl"), r#"{"workspace":"/w/api","conversationId":"b"}"#).unwrap();
        let m = summaries(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((m["a"].title.as_str(), m["a"].cwd.as_str()), ("Deploy check", "/w/infra"));
        assert_eq!((m["b"].title.as_str(), m["b"].cwd.as_str()), ("", "/w/api"));
    }
}
