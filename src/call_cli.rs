//! `narsil-xref call` subcommand: call one MCP tool on the running server.

use crate::git::GitRepo;
use crate::stdio_proxy::{Forward, ProxySession};
use crate::tool_metadata::TOOL_METADATA;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use std::path::PathBuf;

#[derive(Debug, clap::Args)]
#[command(disable_help_flag = true, trailing_var_arg = true)]
pub struct CallArgs {
    /// Tool name, e.g. get_callers.
    #[arg(allow_hyphen_values = true)]
    pub tool: Option<String>,

    /// Tool arguments as key=value; a value that parses as JSON is sent as JSON.
    #[arg(allow_hyphen_values = true)]
    pub arguments: Vec<String>,
}

/// One `key=value` argument as a JSON member. A value that parses as JSON is
/// sent as JSON, else as a string; an array argument also takes `a,b,c`.
fn parse_argument(text: &str, input_schema: &Value) -> Result<(String, Value)> {
    let (key, value) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("argument '{text}' is not key=value"))?;
    let is_array = input_schema["properties"][key]["type"] == "array";
    let value = match serde_json::from_str(value) {
        Ok(Value::Array(items)) => Value::Array(items),
        Ok(parsed) if !is_array => parsed,
        _ if is_array => Value::Array(value.split(',').map(json_or_string).collect()),
        _ => Value::String(value.to_string()),
    };
    Ok((key.to_string(), value))
}

fn json_or_string(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

fn is_help_flag(text: &str) -> bool {
    text == "--help" || text == "-h"
}

const EXAMPLES: &[&str] = &[
    "list_repos",
    "find_symbols pattern='xyz_*'",
    "find_symbols file_pattern=src/xyz.c",
    "get_symbol_definition symbol=xyz_open",
    "get_callers function=xyz_open transitive=true",
    "get_callees function=xyz_open",
    "find_references symbol=xyz_open",
    "get_file path=src/xyz.c start_line=10 end_line=40",
    "get_excerpt path=src/xyz.c lines=120,180",
    "search_code query='xyz_open' mode=regex",
    "get_commit_range message='fix|bug' paths=src/xyz.c limit=10",
    "get_blame path=src/xyz.c",
    "get_callers function=xyz_open repo=/path/to/other/repo",
];

/// The text up to the end of the first sentence.
fn first_sentence(text: &str) -> &str {
    let bytes = text.as_bytes();
    for (index, _) in text.match_indices(". ") {
        if bytes.get(index + 2).is_some_and(u8::is_ascii_uppercase) {
            return &text[..=index];
        }
    }
    text.lines().next().unwrap_or("")
}

fn push_examples(text: &mut String, tool: Option<&str>) {
    let mut header = "\nExamples:\n";
    for example in EXAMPLES {
        if tool.is_some_and(|name| example.split(' ').next() != Some(name)) {
            continue;
        }
        text.push_str(header);
        header = "";
        text.push_str(&format!("  narsil-xref call {example}\n"));
    }
}

/// Usage, examples and the tool names.
fn general_help() -> String {
    let mut text = String::from(
        "Usage: narsil-xref call <tool> [key=value ...]\n       \
         narsil-xref call <tool> --help\n\
         A required repo= defaults to the git repository of the current directory.\n",
    );
    push_examples(&mut text, None);
    text.push_str("\nTools:\n");
    let mut names: Vec<&&str> = TOOL_METADATA.keys().collect();
    names.sort();
    let mut line = String::from(" ");
    for name in names {
        if line.len() + 1 + name.len() > 80 {
            text.push_str(&line);
            text.push('\n');
            line = String::from(" ");
        }
        line.push(' ');
        line.push_str(name);
    }
    text.push_str(&line);
    text.push('\n');
    text
}

/// Usage with the required arguments, the first sentence of each description,
/// and the examples that use the tool.
fn tool_help(tool: &str, description: &str, input_schema: &Value) -> String {
    let required: Vec<&str> = input_schema["required"]
        .as_array()
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut usage = format!("Usage: narsil-xref call {tool}");
    let mut lines: Vec<(bool, String)> = Vec::new();
    if let Some(properties) = input_schema["properties"].as_object() {
        for (key, property) in properties {
            let kind = property["type"].as_str().unwrap_or("any");
            let is_required = required.contains(&key.as_str());
            if is_required && key != "repo" {
                usage.push_str(&format!(" {key}=<{kind}>"));
            }
            let mut property_description =
                first_sentence(property["description"].as_str().unwrap_or(""));
            if is_required && key == "repo" {
                property_description = "Default: the git repository of the current directory.";
            }
            let line = format!("  {key}=<{kind}>  {property_description}");
            lines.push((is_required, line.trim_end().to_string()));
        }
    }
    lines.sort_by_key(|(is_required, _)| !is_required);
    let mut text = format!(
        "{usage} [key=value ...]\n{}\n\n",
        first_sentence(description)
    );
    for (_, line) in lines {
        text.push_str(&line);
        text.push('\n');
    }
    push_examples(&mut text, Some(tool));
    text
}

/// The JSON reply in a response body, which is plain JSON or one SSE `data:` event.
fn reply_json(body: &[u8]) -> Result<Value> {
    let text = String::from_utf8_lossy(body);
    if let Ok(value) = serde_json::from_str(&text) {
        return Ok(value);
    }
    let data = text
        .lines()
        .find_map(|line| line.strip_prefix("data:"))
        .ok_or_else(|| anyhow!("unreadable server reply: {text}"))?;
    serde_json::from_str(data).context("parsing the server reply")
}

async fn send(session: &mut ProxySession, request: Value) -> Result<Option<Value>> {
    match session.forward(&request.to_string()).await? {
        Forward::Body(body) => Ok(Some(reply_json(&body)?)),
        Forward::Accepted => Ok(None),
    }
}

/// Call the tool and print its text content; errors go to stderr with exit code 1.
pub async fn handle_call_command(args: CallArgs) -> Result<()> {
    let tool = match args.tool.as_deref() {
        None => {
            print!("{}", general_help());
            return Ok(());
        }
        Some(text) if is_help_flag(text) => {
            print!("{}", general_help());
            return Ok(());
        }
        Some(tool) => tool,
    };
    let Some(metadata) = TOOL_METADATA.get(tool) else {
        eprintln!("narsil-xref call: unknown tool {tool}");
        std::process::exit(1);
    };
    if args.arguments.iter().any(|text| is_help_flag(text)) {
        print!(
            "{}",
            tool_help(tool, metadata.description, &metadata.input_schema)
        );
        return Ok(());
    }

    let mut arguments = Map::new();
    for text in &args.arguments {
        let (key, value) = parse_argument(text, &metadata.input_schema)?;
        arguments.insert(key, value);
    }

    let repo_required = metadata.input_schema["required"]
        .as_array()
        .is_some_and(|names| names.iter().any(|name| name == "repo"));
    let repo = match arguments.get("repo").and_then(Value::as_str) {
        None if !repo_required => None,
        None | Some(".") => Some(
            GitRepo::new(&std::env::current_dir()?)?
                .root()
                .to_path_buf(),
        ),
        Some(path) => Some(PathBuf::from(path).canonicalize()?),
    };
    let mut lookup = Vec::new();
    if let Some(repo) = repo {
        arguments.insert("repo".into(), Value::String(repo.to_string_lossy().into()));
        lookup.push(repo);
    }

    let repos = lookup.clone();
    let found =
        tokio::task::spawn_blocking(move || crate::sse_discovery::find_server_for_repos(&repos))
            .await?;
    let Some((url, missing)) = found else {
        eprintln!("narsil-xref call: no running narsil-xref server found");
        std::process::exit(1);
    };
    crate::sse_discovery::adopt_repos(&url, &missing).await?;

    let mut session = ProxySession::new(&url, &lookup)?;
    let initialize = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "narsil-xref-call", "version": env!("CARGO_PKG_VERSION")},
    }});
    send(&mut session, initialize).await?;
    let initialized = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
    send(&mut session, initialized).await?;
    let call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments}});
    let reply = send(&mut session, call)
        .await?
        .ok_or_else(|| anyhow!("server sent no reply to tools/call"))?;

    if let Some(error) = reply.get("error") {
        bail!(
            "{}",
            error["message"].as_str().unwrap_or(&error.to_string())
        );
    }
    let result = &reply["result"];
    let texts: Vec<&str> = result["content"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item["text"].as_str())
                .collect()
        })
        .unwrap_or_default();
    if result["isError"].as_bool() == Some(true) {
        eprintln!("{}", texts.join("\n"));
        std::process::exit(1);
    }
    for text in texts {
        println!("{text}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argument_value_is_json_when_it_parses_else_a_string() {
        let schema = json!({"properties": {"lines": {"type": "array"}}});
        let parse = |text| parse_argument(text, &schema).unwrap();
        assert_eq!(parse("depth=2"), ("depth".into(), json!(2)));
        assert_eq!(parse("exact=true"), ("exact".into(), json!(true)));
        assert_eq!(parse("name=xyz_a"), ("name".into(), json!("xyz_a")));
        assert_eq!(parse("pattern=[a-z"), ("pattern".into(), json!("[a-z")));
        assert_eq!(parse("pattern=a=b"), ("pattern".into(), json!("a=b")));
        assert_eq!(parse("lines=3"), ("lines".into(), json!([3])));
        assert_eq!(parse("lines=3,9"), ("lines".into(), json!([3, 9])));
        assert!(parse_argument("novalue", &schema).is_err());
    }

    #[test]
    fn tool_help_lists_required_arguments_first() {
        let schema = json!({
            "type": "object",
            "properties": {
                "depth": {"type": "integer", "description": "Maximum depth. Default 5."},
                "function": {"type": "string", "description": "Function name (e.g. xyz_a)"}
            },
            "required": ["function"]
        });
        let text = tool_help("xyz_tool", "Find callers. Requires a flag.", &schema);
        let expected = "Usage: narsil-xref call xyz_tool function=<string> [key=value ...]\nFind callers.\n\n  function=<string>  Function name (e.g. xyz_a)\n  depth=<integer>  Maximum depth.\n";
        assert_eq!(text, expected);
    }

    #[test]
    fn every_example_names_a_tool_and_its_arguments() {
        for example in EXAMPLES {
            let mut words = example.split(' ');
            let tool = words.next().unwrap();
            let schema = &TOOL_METADATA[tool].input_schema;
            for word in words {
                let key = word.split('=').next().unwrap();
                assert!(schema["properties"].get(key).is_some(), "{example}: {key}");
            }
        }
    }
}
