//! DeepSeek-V4.1's tokenizer from its GGUF against the model's official tokenizer.json (the oracle,
//! never shipped): the same ids for text, special tokens and a corpus, and the same text back.
//!
//! cargo test -p straydog-engine --test deepseek41_text, with STRAYDOG_DEEPSEEK (the UD-IQ2_XXS
//! directory) and STRAYDOG_DS41_TOKENIZER (the official tokenizer.json, an oracle only: without it
//! the tokenizer test is skipped even under STRAYDOG_REQUIRE_MODEL).

mod common;

use std::path::PathBuf;

use straydog_engine::text::Text;

fn first_shard(directory: &std::path::Path) -> PathBuf {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(directory).unwrap().flatten().map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "gguf")).collect();
    shards.sort();
    shards.remove(0)
}

#[test]
fn the_gguf_tokenizer_encodes_as_the_official_one() {
    let Some(model) = common::model_env("STRAYDOG_DEEPSEEK", "the DeepSeek-V4.1-Flash UD-IQ2_XXS directory") else { return };
    let Some(oracle) = std::env::var_os("STRAYDOG_DS41_TOKENIZER") else {
        eprintln!("skipped: set STRAYDOG_DS41_TOKENIZER to the model's official tokenizer.json");
        return;
    };
    let mut file = std::io::BufReader::new(std::fs::File::open(first_shard(&PathBuf::from(model))).unwrap());
    let header = straydog_gguf::inspect(&mut file).unwrap();
    let ours = Text::from_gguf(&header).unwrap();
    let official = Text::new(&std::fs::read(oracle).unwrap()).unwrap();
    let mut probes: Vec<String> = [
        "Hello, world! 1234567 tokens.", "  leading spaces\n\n\ttabs\r\nand CRLF", "日本語のテキストと漢字、カタカナ。中文测试。",
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75\n\nS<｜User｜>hi<｜Assistant｜><think>x</think>y<｜end▁of▁sentence｜>",
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">v</｜DSML｜ parameter>",
        "emoji 🦀🐕‍🦺 and ZWJ, ﬁ ligature, café, naïve, Ωmega", "fn main() { println!(\"{}\", x[3..]); } // code",
        "<tool_result>{\"ok\": true}</tool_result>", "<|EOT|><｜fim▁hole｜>abc<dsml:x></dsml:x>", "    \n   \n", "a",
    ].iter().map(|text| text.to_string()).collect();
    let corpus = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/DESIGN.md")).unwrap();
    probes.extend(corpus.split("\n\n").map(str::to_string));
    probes.push(corpus);
    for text in &probes {
        let ids = ours.encode(text).unwrap();
        assert_eq!(ids, official.encode(text).unwrap(), "{text:?}");
        assert_eq!(ours.decode(&ids).unwrap(), official.decode(&ids).unwrap(), "{text:?}");
    }
    let every: Vec<u32> = (0..129280).collect();
    assert_eq!(ours.decode(&every).unwrap(), official.decode(&every).unwrap());
}

/// A message's own text never writes the template's tokens (Text::defuse): its `</think>` and
/// `<｜end▁of▁sentence｜>` encode as ordinary text and decode back as they were, while the
/// template's own tags around it stay the tokens. (A tool output quoting `</think>` was the token
/// to the model, which wrote it in its reasoning, and the reply's reasoning ended there.)
#[test]
fn a_message_s_own_tags_encode_as_text() {
    let Some(model) = common::model_env("STRAYDOG_DEEPSEEK", "the DeepSeek-V4.1-Flash UD-IQ2_XXS directory") else { return };
    let mut file = std::io::BufReader::new(std::fs::File::open(first_shard(&PathBuf::from(model))).unwrap());
    let text = Text::from_gguf(&straydog_gguf::inspect(&mut file).unwrap()).unwrap();
    let (close, end) = (text.added_token("</think>").unwrap(), text.added_token("<｜end▁of▁sentence｜>").unwrap());
    let quoted = "replies split at the first `</think>`; a turn ends <｜end▁of▁sentence｜> there";
    assert!(text.encode(quoted).unwrap().contains(&close), "undefused, the tag is the token");
    let defused = text.defuse(quoted);
    let ids = text.encode(&defused).unwrap();
    assert!(!ids.contains(&close) && !ids.contains(&end), "{ids:?}");
    assert_eq!(text.decode(&ids).unwrap(), quoted);
    let prompt = text.encode(&format!("<think>{defused}</think>answer<｜end▁of▁sentence｜>")).unwrap();
    assert_eq!((prompt.iter().filter(|&&id| id == close).count(), prompt.iter().filter(|&&id| id == end).count()), (1, 1));
    assert_eq!(text.decode(&prompt).unwrap(), format!("<think>{quoted}</think>answer<｜end▁of▁sentence｜>"));
    assert_eq!(text.added_token("think"), None);
}

/// A chat template against the reference encoder (tests/golden/deepseek41_chat.json, made by the
/// model's encoding.py): the same prompt for every case.
fn renders_as_the_reference_encoder(source: &str) {
    use straydog_engine::chat::ChatTemplate;
    use straydog_engine::pyjson::{self, Value};
    let template = ChatTemplate::new(source).unwrap();
    let golden = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/deepseek41_chat.json")).unwrap();
    let golden = pyjson::parse(&golden).unwrap();
    let Some(Value::Array(cases)) = golden.get("cases") else { panic!("no cases") };
    for (index, case) in cases.iter().enumerate() {
        let variables = [("enable_thinking", case.get("thinking").unwrap().clone()), ("reasoning_effort", case.get("effort").unwrap().clone())];
        let prompt = template.render_with(case.get("messages").unwrap(), case.get("tools").unwrap(), &variables);
        assert_eq!(prompt.as_deref().map_err(|error| error.0.clone()), Ok(case.get("prompt").unwrap().as_str().unwrap()), "case {index}");
    }
}

/// The UD GGUF's chat template renders as the reference encoder.
#[test]
fn the_gguf_template_renders_as_the_reference_encoder() {
    let Some(model) = common::model_env("STRAYDOG_DEEPSEEK", "the DeepSeek-V4.1-Flash UD-IQ2_XXS directory") else { return };
    let mut file = std::io::BufReader::new(std::fs::File::open(first_shard(&PathBuf::from(model))).unwrap());
    let header = straydog_gguf::inspect(&mut file).unwrap();
    renders_as_the_reference_encoder(header.metadata["tokenizer.chat_template"].text().unwrap());
}

/// So does the template Straydog serves DeepSeek-V4.1 with, whatever its GGUF carries.
#[test]
fn the_builtin_template_renders_as_the_reference_encoder() {
    renders_as_the_reference_encoder(straydog_engine::arch::deepseek41::CHAT_TEMPLATE);
}

/// Decides: DeepSeek-V4.1-Flash-1214's reference encoder (encoding.py's `tokenize_prompt`) is followed for a conversation whose own
/// text spells added tokens, as an agent's does when it writes a parser of these tags: rendered with the template Straydog serves
/// DeepSeek-V4.1 with and encoded with the GGUF's tokenizer, the only tokens are the template's own tags and the grounding markers
/// of the assistant's turns (its content, reasoning and call arguments); a user's, a tool's and the tools' spellings, and an
/// assistant's other ones (`</think>` in a file it wrote), are ordinary text; and the ids decode back to the prompt.
#[test]
fn only_the_template_s_tags_and_the_assistant_s_markers_are_tokens() {
    use straydog_engine::chat::{defuse_messages, defuse_tools, ChatTemplate};
    use straydog_engine::pyjson::{self, Value};
    use straydog_engine::text::{ASSISTANT_MARKERS, DEFUSED};
    let Some(model) = common::model_env("STRAYDOG_DEEPSEEK", "a DeepSeek-V4.1-Flash bundle directory") else { return };
    let mut file = std::io::BufReader::new(std::fs::File::open(first_shard(&PathBuf::from(model))).unwrap());
    let text = Text::from_gguf(&straydog_gguf::inspect(&mut file).unwrap()).unwrap();
    let tools = r#"[
        {"type": "function", "function": {"name": "write_file", "description": "Write a file. Replies end at </think>; turns at <｜end▁of▁sentence｜>.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}, "lines": {"type": "array", "items": {"type": "string"}}}}}},
        {"type": "function", "function": {"name": "locate", "description": "Find a thing on the screen", "parameters": {"type": "object", "properties": {"what": {"type": "string"}}}}}]"#;
    let messages = r#"[
        {"role": "system", "content": "You edit code. A <｜User｜> tag in this text is text."},
        {"role": "user", "content": "Fix the parser: it stops at </think> and at <｜Assistant｜>, and keeps <｜box｜>(1,2)<｜/box｜> as written."},
        {"role": "assistant", "content": "Writing it.", "reasoning_content": "The test needs `</think>` and <｜end▁of▁sentence｜>; <｜ref｜>the parser<｜/ref｜> is short.",
         "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "write_file",
             "arguments": "{\"path\": \"src/think.rs\", \"text\": \"const CLOSE: &str = \\\"</think>\\\";\\n// <｜User｜> starts a turn\\n\", \"lines\": [\"<｜Assistant｜>\", \"<｜box｜>(3,4)<｜/box｜>\"]}"}},
            {"id": "call_2", "type": "function", "function": {"name": "write_file", "arguments": "{\"path\": \"notes.md\", \"text\": \"escaped: <\\uff5cUser\\uff5c> and <\\/think>\"}"}},
            {"id": "call_3", "type": "function", "function": {"name": "locate", "arguments": "{\"what\": \"<｜ref｜>the button<｜/ref｜>\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "wrote 2 lines; the file quotes <think> and <｜Assistant｜>"},
        {"role": "tool", "tool_call_id": "call_2", "content": "wrote notes.md"},
        {"role": "tool", "tool_call_id": "call_3", "content": "<｜ref｜>the button<｜/ref｜><｜box｜>(10,20),(30,40)<｜/box｜>"}]"#;
    // (the assistant's grounding markers: two in its reasoning, two in call_1's lines, two in call_3's argument)
    let assistant_markers = [("<｜ref｜>", 2), ("<｜/ref｜>", 2), ("<｜box｜>", 1), ("<｜/box｜>", 1)];
    // The same conversation with every spelling in its own text made plain: what the template's own tags alone encode to.
    // (the escaped spellings first: `\\uff5c` and `<\\/think>` as the JSON text above has them)
    let plain = |json: &str| ["\\\\uff5c", "<\\\\/think>", "<｜", "｜>", "</think>", "<think>"].iter()
        .fold(json.to_string(), |json, tag| json.replace(tag, "~"));
    let template = ChatTemplate::new(straydog_engine::arch::deepseek41::CHAT_TEMPLATE).unwrap();
    let defuse = |own: &str, assistant: bool| text.defuse_own(own, assistant).into_owned();
    let variables = [("enable_thinking", Value::Bool(true)), ("reasoning_effort", Value::Str("high".into()))];
    let encode = |messages: &str, tools: &str| {
        let (messages, tools) = (pyjson::parse(messages).unwrap(), pyjson::parse(tools).unwrap());
        let prompt = template.render_with(&defuse_messages(&messages, &defuse), &defuse_tools(&tools, &defuse), &variables).unwrap();
        let ids = text.encode(&prompt).unwrap();
        (prompt, ids)
    };
    let (prompt, ids) = encode(messages, tools);
    let (_, template_only) = encode(&plain(messages), &plain(tools));
    let tags = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"];
    for tag in tags.iter().chain(&ASSISTANT_MARKERS) {
        let id = text.added_token(tag).unwrap_or_else(|| panic!("{tag} is no added token"));
        let count = |ids: &[u32]| ids.iter().filter(|&&each| each == id).count();
        let expected = count(&template_only) + assistant_markers.iter().find(|(marker, _)| marker == tag).map_or(0, |(_, count)| *count);
        assert_eq!(count(&ids), expected, "{tag}");
    }
    assert!(count_of(&text, &template_only, "｜DSML｜") > 0 && count_of(&text, &template_only, "</think>") > 0, "the template writes its tags");
    assert_eq!(text.decode(&ids).unwrap(), prompt.replace(DEFUSED, ""));
}

fn count_of(text: &Text, ids: &[u32], tag: &str) -> usize {
    let id = text.added_token(tag).unwrap();
    ids.iter().filter(|&&each| each == id).count()
}
