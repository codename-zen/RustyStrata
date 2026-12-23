//! Muse Glimmer 1.5 (`muse-glimmer`): its chat template and its reply format. The forward is the main engine's
//! (`ModelConfig`), images go through the `muse-glimmer-1.5` projector and drafts through its DFlash2 file.
use crate::chat::{IMAGE_MARK, Json, Msg};
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};

pub const ARCH: &str = "muse-glimmer";

const BOS: &str = "<|begin_of_text|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
/// The special tokens around an image and the one each of its rows takes the place of.
pub const IMAGE_TOKENS: [&str; 3] = ["<|image_start|>", "<|image_end|>", "<|patch|>"];

/// Refuse a conversion whose tensors do not have the shapes the metadata gives, before any weight is loaded.
pub fn check_shapes(g: &Gguf, n_layer: usize) -> Result<()> {
    let u = |k: &str| -> Result<u64> { g.get(&format!("{ARCH}.{k}"))?.as_u64().with_context(|| k.to_string()) };
    let (n, f, d) = (u("embedding_length")?, u("feed_forward_length")?, u("attention.key_length")?);
    let (nh, nkv) = (u("attention.head_count")?, u("attention.head_count_kv")?);
    ensure!(nh > 0 && nkv > 0 && nh % nkv == 0 && d > 0 && d % 2 == 0, "bad attention shape: {nh}/{nkv} heads of {d}");
    ensure!(u("attention.value_length")? == d, "key and value head widths differ");
    let check = |name: &str, dims: &[u64]| -> Result<()> {
        let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(t.dims.strip_prefix(dims).is_some_and(|tail| tail.iter().all(|&d| d == 1)), "{name}: expected {dims:?}, got {:?}", t.dims);
        Ok(())
    };
    let v = *g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1)).context("expected a token_embd.weight matrix")?;
    check("token_embd.weight", &[n, v])?;
    check("output.weight", &[n, v])?;
    check("output_norm.weight", &[n])?;
    for i in 0..n_layer {
        for name in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] { check(&format!("blk.{i}.{name}.weight"), &[n])?; }
        for name in ["attn_q_norm", "attn_k_norm"] { check(&format!("blk.{i}.{name}.weight"), &[d])?; }
        for (name, cols, rows) in [("attn_q", n, nh * d), ("attn_k", n, nkv * d), ("attn_v", n, nkv * d), ("attn_gate", n, nh * d),
            ("attn_output", nh * d, n), ("ffn_gate", n, f), ("ffn_up", n, f), ("ffn_down", f, n)] {
            check(&format!("blk.{i}.{name}.weight"), &[cols, rows])?;
        }
    }
    Ok(())
}

fn escape(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn escape_header(s: &str) -> String { escape(s).replace('\r', " ").replace('\n', " ") }
fn escape_attr(s: &str) -> String {
    escape_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Current UTC date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`).
fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86_400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn render_content(content: &str) -> String {
    // `Msg::from_json` joins typed content parts with newlines; the template adds none around an image.
    let mark = IMAGE_MARK;
    let parts: Vec<&str> = content.split(mark).collect();
    parts.iter().enumerate().map(|(i, p)| {
        let p = if i > 0 { p.strip_prefix('\n').unwrap_or(p) } else { p };
        escape(if i + 1 < parts.len() { p.strip_suffix('\n').unwrap_or(p) } else { p })
    }).collect::<Vec<_>>().join(mark)
}

fn json_str(s: &str) -> String { Json::Str(s.to_string()).dump() }

fn fn_line(name: &str, f: &Json, deferred: bool) -> String {
    let desc = f.get("description").as_str().unwrap_or("");
    let p = f.get("parameters");
    if deferred {
        let desc = format!("{} [deferred: use tool_search to load full schema]", if desc.is_empty() { String::new() } else { format!("{desc} ") });
        return format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", escape(&json_str(name)), escape(&json_str(&desc)));
    }
    let pj = match p {
        Json::Obj(o) => {
            let v = Json::Obj(o.clone());
            let has_ap = o.iter().any(|(k, _)| k == "additionalProperties");
            if o.is_empty() {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
            } else if !has_ap {
                let mut s = v.dump();
                s.pop();
                format!("{s}, \"additionalProperties\": false}}")
            } else {
                v.dump()
            }
        }
        Json::Null => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        other => other.dump(),
    };
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", escape(&json_str(name)), escape(&json_str(desc)), escape(&pj))
}

fn render_tool_defs(tools: &[Json]) -> String {
    let mut s = String::new();
    s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");
    let (mut meta, mut fns) = (String::new(), String::new());
    let mut loose = false;
    for tool in tools {
        if tool.get("type").as_str() == Some("namespace") {
            let ns_deferred = matches!(tool.get("defer_loading"), Json::Bool(true));
            let ns_desc = tool.get("description").as_str().unwrap_or("");
            let members: &[Json] = match tool.get("tools") { Json::Arr(a) => a.as_slice(), _ => &[] };
            let (mut t, mut f) = (false, false);
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                match mfn.get("defer_loading") {
                    Json::Bool(false) => f = true,
                    _ => t = true,
                }
            }
            let ns_desc = if ns_deferred {
                format!("{}[deferred: use tool_search to discover functions]", if ns_desc.is_empty() { String::new() } else { format!("{ns_desc} ") })
            } else { ns_desc.to_string() };
            if ns_deferred {
                meta += &format!("\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            } else {
                meta += &format!("\n{{\"name\": {}, \"description\": {}}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            }
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                let d = mfn.get("defer_loading");
                let eager = t && f && matches!(d, Json::Bool(false));
                if !ns_deferred || eager {
                    let name = format!("{}.{}", tool.get("name").as_str().unwrap_or(""), mfn.get("name").as_str().unwrap_or(""));
                    let deferred = if ns_deferred { !eager } else { matches!(d, Json::Bool(true)) };
                    fns += &fn_line(&name, mfn, deferred);
                }
            }
        } else {
            let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
            if !loose {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += &fn_line(f.get("name").as_str().unwrap_or(""), f, matches!(f.get("defer_loading"), Json::Bool(true)));
        }
    }
    s.push_str("// Tool metadata");
    s.push_str(&meta);
    s.push_str("\n// Function schemas");
    s.push_str(&fns);
    s.push_str("\n\n");
    s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: &[Json]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n");
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut first = false;
        for tool in tools {
            if tool.get("type").as_str() == Some("namespace") {
                names.push(format!("{}.*", tool.get("name").as_str().unwrap_or("")));
            } else if !first {
                let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
                let name = f.get("name").as_str().unwrap_or("");
                first = true;
                names.push(format!("[func_name] (e.g., {name})"));
            }
        }
        names.sort();
        names.dedup();
        for n in &names { recipients.push(format!("\"{}\"", escape_header(n))); }
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    s.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    s
}

fn render_atem(name: &str, args: &Json) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", escape_attr(name));
    if let Json::Obj(o) = args {
        for (k, v) in o {
            s += &format!("<atem:parameter name=\"{}\">", escape_attr(k));
            match v {
                Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                Json::Null => s.push_str("null"),
                Json::Arr(_) | Json::Obj(_) => s.push_str(&escape(&v.dump())),
                Json::Str(x) => s.push_str(&escape(x)),
                Json::Num(_) => s.push_str(&escape(&v.dump())),
            }
            s += "</atem:parameter>\n";
        }
    }
    s += "</atem:invoke>\n</atem:function_calls>";
    s
}

/// The GGUF's chat template. Images stay `IMAGE_MARK`s, which the caller replaces.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str, generate: bool) -> String {
    let effort_n = match effort { "low" => 8, "medium" => 32, "high" => 256, _ => 512 };
    let mut s = String::from(BOS);
    let first_sys = msgs.first().is_some_and(|m| m.role == "system" || m.role == "developer");
    let instructions = if first_sys {
        let c = render_content(&msgs[0].content);
        c.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
    } else { String::new() };
    let rest = if first_sys { &msgs[1..] } else { msgs };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", today()),
    ];
    if !instructions.is_empty() { parts.push(instructions.clone()); }
    if !tools.is_empty() { parts.push(render_tool_defs(tools).trim().to_string()); }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {effort_n}."));
    }
    parts.push(render_valid_recipients(tools));
    s += START; s += "system"; s += MESSAGE;
    s += &parts.join("\n\n");
    s += EOT;

    let mut tool_names: std::collections::VecDeque<String> = Default::default();
    for (i, m) in rest.iter().enumerate() {
        let next_same = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        let end_token = if next_same { EOM } else { EOT };
        match m.role.as_str() {
            "system" | "developer" => {
                s += START; s += &m.role; s += MESSAGE;
                s += &render_content(&m.content);
                s += EOT;
            }
            "user" => {
                s += START; s += "user"; s += MESSAGE;
                s += &render_content(&m.content);
                s += EOT;
            }
            "tool" => {
                let name = tool_names.pop_front().unwrap_or_else(|| "tool".into());
                s += START; s += "tool "; s += &escape_header(&name); s += MESSAGE;
                s += &format!("<tool_output name=\"{}\">\n", escape_attr(&name));
                s += &render_content(&m.content);
                s += "\n</tool_output>"; s += EOT;
            }
            "assistant" => {
                let reasoning = m.reasoning.as_deref().unwrap_or("");
                let body = render_content(&m.content);
                if !reasoning.is_empty() {
                    s += START; s += "assistant to=self"; s += MESSAGE;
                    s += &escape(reasoning); s += EOM;
                }
                if !m.calls.is_empty() {
                    if !body.is_empty() {
                        s += START; s += "assistant to=commentary"; s += MESSAGE;
                        s += &body; s += EOM;
                    }
                    for (ci, c) in m.calls.iter().enumerate() {
                        s += START; s += "assistant to="; s += &escape_header(&c.name); s += MESSAGE;
                        s += &render_atem(&c.name, &c.args);
                        s += if ci + 1 == m.calls.len() { end_token } else { EOM };
                        tool_names.push_back(c.name.clone());
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    s += START; s += "assistant to=user"; s += MESSAGE;
                    s += &body; s += EOT;
                }
            }
            _ => {}
        }
    }
    if generate { s += START; s += "assistant"; }
    s
}

/// Reasoning effort for a request/CLI flag. Muse's levels are low/medium/high/xhigh; `none` maps to low.
pub fn effort_for(think: Option<bool>, requested: Option<&str>) -> &'static str {
    let e = requested.map(str::trim).filter(|s| !s.is_empty());
    match e {
        Some("low") | Some("minimal") | Some("none") | Some("off") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") | Some("max") => "xhigh",
        Some(other) => other.parse::<f32>().map_or("xhigh", |n| if n < 0.2 { "low" } else if n < 0.5 { "medium" } else if n < 0.8 { "high" } else { "xhigh" }),
        None => match think {
            Some(false) => "low",
            _ => "xhigh",
        },
    }
}

/// Marks `Reply` puts around the parts of a reply, from a private Unicode plane so that no text a model writes is taken
/// for one: reasoning is OPEN .. CLOSE, a tool call CALL name ARGS markup END, everything else is the answer.
pub const OPEN: char = '\u{F0000}';
pub const CLOSE: char = '\u{F0001}';
pub const CALL: &str = "\u{F0002}";
const ARGS: char = '\u{F0003}';
const END: char = '\u{F0004}';

const CALLS: &str = "<atem:function_calls>";

#[derive(Clone, PartialEq)]
enum Part { Header, Think, Text, /** Of this recipient, until its body shows whether it is a call. */ Tool(String), Call }

/// Turns the messages of a streamed reply (`to=self` reasoning, `to=user` and `to=commentary` text, `to=<tool>` calls)
/// into text with the marks above.
pub struct Reply { buf: String, part: Part, tools: bool, text: bool, gap: bool, any: bool }

impl Reply {
    /// `tools`: calls are wanted (else they are text). `answering`: the prompt ends inside a message to the user.
    pub fn new(tools: bool, answering: bool) -> Reply {
        Reply { buf: String::new(), part: if answering { Part::Text } else { Part::Header }, tools, text: false, gap: false, any: answering }
    }

    pub fn feed(&mut self, piece: &str) -> String {
        self.buf += piece;
        let mut out = String::new();
        loop {
            if self.part == Part::Header {
                let Some(p) = self.buf.find(MESSAGE) else { return out };
                let header = &self.buf[..p];
                let to = header.rfind("to=").map_or("", |at| header[at + 3..].trim()).to_string();
                self.buf.drain(..p + MESSAGE.len());
                self.any = true;
                self.gap = self.text;
                self.part = match to.as_str() {
                    "self" => { out.push(OPEN); Part::Think }
                    // A header without a recipient is a reply to the user, as in llama.cpp.
                    "" | "user" | "commentary" => Part::Text,
                    _ if self.tools => Part::Tool(to),
                    _ => Part::Text,
                };
            }
            if let Part::Tool(name) = &self.part {
                let body = self.buf.trim_start();
                if body.len() < CALLS.len() && CALLS.starts_with(body) && !body.contains("<|") { return out; }
                self.part = if body.starts_with(CALLS) { out += &format!("{CALL}{name}{ARGS}"); Part::Call } else { Part::Text };
            }
            let end = [EOM, EOT, START].iter().filter_map(|t| self.buf.find(t).map(|p| (p, t.len()))).min();
            let cut = end.map_or_else(|| self.buf.len() - held(&self.buf, &[EOM, EOT, START]), |e| e.0);
            let body: String = self.buf.drain(..cut).collect();
            if self.part == Part::Text && !body.is_empty() {
                if std::mem::take(&mut self.gap) { out += "\n\n"; }
                self.text = true;
            }
            out += &body;
            let Some((_, n)) = end else { return out };
            self.buf.drain(..n);
            out += &self.close();
        }
    }

    fn close(&mut self) -> String {
        match std::mem::replace(&mut self.part, Part::Header) { Part::Think => CLOSE.into(), Part::Call => END.into(), _ => String::new() }
    }

    /// What is still held when the reply ends, and the mark that closes its last part.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.buf);
        // A half-written header is not text, unless the model never wrote one.
        let rest = if self.part == Part::Header && self.any { String::new() } else { rest };
        rest + &self.close()
    }
}

/// The longest end of `s` that could be the start of one of `tags`.
fn held(s: &str, tags: &[&str]) -> usize {
    tags.iter().filter_map(|t| (1..t.len()).rev().find(|&n| s.ends_with(&t[..n]))).max().unwrap_or(0)
}

/// The calls of a reply marked by `Reply`, and the text around them. `open`: also the call still being written, with the
/// arguments so far; each is then a prefix of what the finished reply gives. Without it, None when a call is malformed.
pub fn calls(text: &str, tools: &[Json], open: bool) -> Option<(String, Vec<(String, String)>)> {
    let mut content = String::new();
    let (mut calls, mut rest) = (Vec::new(), text);
    while let Some((before, after)) = rest.split_once(CALL) {
        content += before;
        let (seg, after) = after.split_once(END).unwrap_or((after, ""));
        rest = after;
        let (name, body) = seg.split_once(ARGS)?;
        let mut body = body.trim_start().strip_prefix(CALLS)?;
        let first = calls.len();
        while let Some(b) = body.trim_start().strip_prefix("<atem:invoke name=\"") {
            let Some((n, b)) = b.split_once("\">") else { break };
            let n = if n.is_empty() { name.to_string() } else { unescape_attr(n) };
            let (args, b) = arguments(b, &n, tools);
            match (args, b) {
                (Some(a), Some(b)) => { calls.push((n, a)); body = b; }
                (Some(a), None) if open => { calls.push((n, a)); break }
                _ => break,
            }
        }
        if calls.len() == first && !open { return None; }
    }
    content += rest;
    (!calls.is_empty()).then_some((content, calls))
}

fn unescape_attr(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// The JSON arguments written by the `<atem:parameter>`s of one invoke, and the text after its `</atem:invoke>` (None:
/// it is still open, and the JSON is a prefix; no JSON before its first parameter).
fn arguments<'a>(mut r: &'a str, name: &str, tools: &[Json]) -> (Option<String>, Option<&'a str>) {
    const CLOSE_PARAM: &str = "</atem:parameter>";
    let null = Json::Null;
    let props = tools.iter().map(|t| if matches!(t.get("function"), Json::Obj(_)) { t.get("function") } else { t })
        .find(|f| f.get("name").as_str() == Some(name)).map_or(&null, |f| f.get("parameters").get("properties"));
    let quoted = |s: &str| Json::Str(s.to_string()).dump();
    let mut s = String::from("{");
    loop {
        r = r.trim_start();
        if let Some(after) = r.strip_prefix("</atem:invoke>") { return (Some(s + "}"), Some(after)); }
        let Some((key, v)) = r.strip_prefix("<atem:parameter name=\"").and_then(|p| p.split_once("\">")) else { break };
        let (key, prop) = (unescape_attr(key), props.get(&unescape_attr(key)));
        let sep = if s.len() > 1 { ", " } else { "" };
        // The value is taken as it is: the model is told that spaces are not stripped.
        if let Some((v, after)) = v.split_once(CLOSE_PARAM) {
            s += &format!("{sep}{}: {}", quoted(&key), value(v, prop).tool_args());
            r = after;
            continue;
        }
        if is_text(prop) {
            let q = quoted(&v[..v.len() - held(v, &[CLOSE_PARAM])]);
            s += &format!("{sep}{}: {}", quoted(&key), &q[..q.len() - 1]);
        }
        break;
    }
    ((s.len() > 1).then_some(s), None)
}

fn is_text(prop: &Json) -> bool { prop.get("type").as_str() == Some("string") }

/// A parameter's value: text where the schema says so, else JSON, else text.
fn value(v: &str, prop: &Json) -> Json {
    if is_text(prop) { return Json::Str(v.into()); }
    serde_json::from_str(v.trim()).unwrap_or_else(|_| Json::Str(v.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_system_and_user_turns() {
        let p = render(&[Msg::new("user", "hi")], &[], "high", true);
        assert!(p.starts_with(BOS));
        assert!(p.contains("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"));
        assert!(p.contains("Reasoning strength: 256."));
        assert!(p.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert!(p.contains("<|start|>user<|message|>hi<|eot|>"));
        assert!(p.ends_with("<|start|>assistant"));
    }

    #[test]
    fn renders_image_marker_without_extra_newlines() {
        let m = Msg::new("user", &format!("look\n{IMAGE_MARK}\ncloser"));
        assert!(render(&[m], &[], "low", true).contains(&format!("look{IMAGE_MARK}closer")));
    }

    fn tools() -> Vec<Json> {
        serde_json::from_str(r#"[{"type":"function","function":{"name":"write","description":"Write a file","parameters":{"type":"object","properties":
            {"path":{"type":"string"},"n":{"type":"integer"},"tags":{"type":"array"},"content":{"type":"string"}},"required":["path"]}}},
            {"type":"function","function":{"name":"now","description":"","parameters":{}}}]"#).unwrap()
    }

    /// `text` through `Reply` in pieces of `n` bytes at most, and whole.
    fn marked(text: &str, tools: bool, n: usize) -> String {
        let mut f = Reply::new(tools, false);
        let mut out = String::new();
        let mut at = 0;
        while at < text.len() {
            let mut end = (at + n).min(text.len());
            while !text.is_char_boundary(end) { end += 1; }
            out += &f.feed(&text[at..end]);
            at = end;
        }
        out + &f.finish()
    }

    const CALL_REPLY: &str = " to=self<|message|>plan </think> <atem:function_calls><|eom|><|start|>assistant to=commentary<|message|>I write é.<|eom|>\
        <|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">007</atem:parameter>\n\
        <atem:parameter name=\"n\">3</atem:parameter>\n<atem:parameter name=\"tags\">[\"a\", 1]</atem:parameter>\n\
        <atem:parameter name=\"content\">  fn main() {\n\t\"</parameter>\"; // é\n}\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
        <|start|>assistant to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";

    #[test]
    fn a_reply_splits_the_same_in_any_pieces() {
        let whole = marked(CALL_REPLY, true, usize::MAX);
        assert!(whole.starts_with(&format!("{OPEN}plan </think> <atem:function_calls>{CLOSE}I write é.{CALL}write{ARGS}")), "{whole:?}");
        for n in [1, 2, 3, 7, 20] { assert_eq!(marked(CALL_REPLY, true, n), whole, "{n}"); }
        assert_eq!(marked(" to=commentary<|message|>a<|eom|><|start|>assistant to=user<|message|>b<|eot|>", true, 4), "a\n\nb");
        // No recipient, no header at all, a cut-off header, and a call nobody asked for.
        assert_eq!(marked("<|message|>hi", true, 3), "hi");
        assert_eq!(marked("just text", true, 3), "just text");
        assert_eq!(marked(" to=user<|message|>a<|eom|><|start|>assist", true, 3), "a");
        assert_eq!(marked(" to=now<|message|>{}", true, 1), "{}");
        assert!(marked(CALL_REPLY, false, 5).contains("<atem:invoke name=\"write\">"));
        assert_eq!(Reply::new(false, true).feed("{\"a\": 1}"), "{\"a\": 1}");
    }

    #[test]
    fn calls_keep_values_and_grow_as_prefixes() {
        let text = marked(CALL_REPLY, true, usize::MAX);
        let (content, done) = calls(&text, &tools(), false).unwrap();
        assert!(content.ends_with("I write é."), "{content:?}");
        assert_eq!(done, [("write".to_string(), r#"{"path": "007", "n": 3, "tags": ["a", 1], "content": "  fn main() {\n\t\"</parameter>\"; // é\n}\n"}"#.to_string()), ("now".into(), "{}".into())]);
        serde_json::from_str::<Json>(&done[0].1).unwrap();
        let mut grew = false;
        for (p, _) in text.char_indices() {
            for (k, (f, a)) in calls(&text[..p], &tools(), true).map_or(vec![], |c| c.1).iter().enumerate() {
                assert_eq!(f, &done[k].0);
                assert!(done[k].1.starts_with(a.as_str()), "at {p}: {a:?}");
                grew |= a.contains("fn main") && !a.contains("parameter");
            }
        }
        assert!(grew);
        assert!(calls("plain", &tools(), false).is_none());
    }

    /// Against the template of a model file (`STRATA_TEST_MUSE_TEMPLATE`: its `tokenizer.chat_template` as a file).
    #[test]
    fn render_matches_the_models_template() {
        let Some(path) = std::env::var_os("STRATA_TEST_MUSE_TEMPLATE") else { eprintln!("SKIPPED: STRATA_TEST_MUSE_TEMPLATE is not set"); return };
        let j = crate::chat::Jinja::new("muse", std::fs::read_to_string(path).unwrap(), BOS, "<|eot|>", true).unwrap();
        let msgs: Vec<Msg> = serde_json::from_str::<Vec<Json>>(r#"[{"role":"system","content":"Be brief. Reasoning effort matters <|x|>."},{"role":"user","content":"hi"},
            {"role":"assistant","content":"hello","reasoning_content":"think"},{"role":"user","content":"a"},{"role":"user","content":"write it"},
            {"role":"assistant","content":"Sure.","tool_calls":[{"id":"1","type":"function","function":{"name":"write","arguments":"{\"path\":\"a \\\"b\\\"\",\"n\":3,\"tags\":[1,\"x\"],\"ok\":true,\"no\":null}"}},
            {"id":"2","type":"function","function":{"name":"now","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"1","name":"write","content":"done"},{"role":"tool","tool_call_id":"2","name":"now","content":"12:00"},{"role":"assistant","content":"All done."},{"role":"user","content":"thanks"}]"#)
            .unwrap().iter().map(|m| Msg::from_json(m).unwrap()).collect();
        for effort in ["low", "medium", "high", "xhigh"] {
            for n in 1..=msgs.len() {
                // The template finds a tool's name by its call id, which `Msg` does not keep: no tool results here.
                if msgs[..n].iter().any(|m| m.role == "tool") { continue; }
                for t in [vec![], tools()] {
                    assert_eq!(render(&msgs[..n], &t, effort, true), j.render(&msgs[..n], &t, true, true, Some(effort), true).unwrap(), "{n} messages, {} tools", t.len());
                }
            }
        }
        let full = render(&msgs, &tools(), "high", false);
        assert!(full.contains("<|start|>tool write<|message|><tool_output name=\"write\">\ndone\n</tool_output><|eot|><|start|>tool now<|message|>"));
        assert!(full.starts_with(&render(&msgs[..5], &tools(), "high", false)));
    }

    /// The GPU forward against the CPU one past the short caches' end (`WinKv`: the prompt and the decode both move the
    /// window), a saved state taken back after the window moved on, every size of a verify, and copied drafts.
    #[test]
    fn gpu_matches_cpu_past_the_window() {
        use crate::{gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, ops::Sampler};
        let path = std::env::temp_dir().join(format!("strata_muse_{}.gguf", std::process::id()));
        crate::testutil::make_muse(&path);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let Ok(gpu) = crate::vulkan::Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
        let mut gm = GpuModel::load_part_snap(&m, Box::new(gpu), 4096, 64, 0, 0, 0..m.cfg.n_layer, 1, None, true).unwrap();
        assert!(gm.has_short_kv(), "the sliding layers keep their whole cache");
        let toks: Vec<u32> = (0..1800u32).map(|i| (i * i * 7 + i / 5) % 64).collect();
        let near = |a: &[f32], b: &[f32], what: &str| {
            let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(worst < 0.05, "{what}: logits off by {worst}");
        };
        // The prompt in chunks, then single steps, against the CPU.
        let mut st = State::new(&m.cfg);
        let n = 1500;
        near(&gm.prefill(&toks[..n]).unwrap(), &m.prefill(&mut st, &toks[..n], &mut |_| {}), "prompt");
        gm.save_state().unwrap();
        let mut cpu = Vec::new();
        for &t in &toks[n..] { cpu.push(m.step(&mut st, t)); }
        for (i, &t) in toks[n..n + 40].iter().enumerate() { near(&gm.step(t).unwrap(), &cpu[i], "step"); }
        // On past the end of the short caches, so that the saved window is no longer in them.
        for ch in toks.iter().cycle().take(1400).copied().collect::<Vec<_>>().chunks(64) { gm.prefill(ch).unwrap(); }
        gm.restore_state().unwrap();
        // Verifies of every size from the restored state.
        let mut at = 0;
        for nt in (1..=17).chain([3, 16, 8]) {
            for (i, l) in gm.verify(&toks[n + at..n + at + nt]).unwrap().iter().enumerate() { near(l, &cpu[at + i], &format!("verify of {nt}, row {i}")); }
            at += nt;
        }
        // Copied drafts give the greedy reply. A repeating prompt, so that there is something to copy.
        gm.restore_state().unwrap();
        let mut greedy = vec![toks[n]];
        for _ in 0..60 { let t = gm.step_greedy(*greedy.last().unwrap()).unwrap(); greedy.push(t); }
        gm.restore_state().unwrap();
        assert!(gm.copies_alone());
        let mut copy = crate::draft_policy::CopyDrafts::new(vec![], gm.draft_steps().0, true);
        copy.push(&toks[..n]);
        copy.push(&greedy);
        copy.push(&greedy);
        gm.copy = Some(copy);
        let (mut out, mut next, mut smp) = (vec![], toks[n], Sampler::greedy());
        while out.len() < 60 {
            let (fed, nx, _) = gm.copy_spec_step(next, 0, 60, &mut smp).unwrap();
            out.extend(fed);
            next = nx;
        }
        assert_eq!(out[..60], greedy[..60]);
        assert!(gm.drafts.1 > 0, "no copy was accepted");
        drop(gm);
        std::fs::remove_file(&path).ok();
    }
}
