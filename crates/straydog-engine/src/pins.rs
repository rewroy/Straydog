//! Where pinned files are downloaded from, when that moved after the release. A release pins every file it downloads by size and
//! SHA-256 (and checks it by them, [`crate::bundle`]), and names where it comes from: a repository and a revision of it on Hugging
//! Face. A repository that rewrites its history takes the revision away, and every download of the file fails until a release
//! names another. A set of moves signed with the release key ([`PUBLIC_KEY`]), published beside the releases ([`URL`]) and kept in
//! Straydog's data folder ([`FILE_NAME`]), names the revision (or repository, or path) where the same files are now. It changes
//! where a download goes, never what it must be: every byte downloaded is still checked against the release's own pins.

use std::path::Path;
use std::sync::OnceLock;

use serde_json::Value;

/// The Ed25519 key a set of moves is signed with (its public half).
pub const PUBLIC_KEY: [u8; 32] = [
    0xb3, 0xb9, 0xaf, 0x1b, 0xee, 0x20, 0x82, 0x6a, 0x7e, 0xc4, 0x05, 0x32, 0xb9, 0xbb, 0xe2, 0x0a,
    0x86, 0xa3, 0x6b, 0xa2, 0xfb, 0x29, 0xc4, 0xcf, 0xc2, 0x24, 0x61, 0x34, 0xcf, 0x6c, 0x8f, 0x51,
];
/// Where the signed set is published: an asset of the first release, replaced in place when the moves change.
pub const URL: &str = "https://github.com/rewroy/Straydog/releases/download/v0.1.0/pins.signed";
/// The signed set's file in Straydog's data folder.
pub const FILE_NAME: &str = "pins.signed";
/// The most a signed set may be.
pub const MOST_BYTES: usize = 1 << 20;
/// The signed set's form: its signature (64 bytes) and then its JSON document, `{"schema": 1, "serial": N, "moves": [...]}`.
pub const SCHEMA: u64 = 1;
const SIGNATURE_BYTES: usize = 64;

/// One move: the files of `repository` at `revision` (only the file at `path`, when given) are now at the `to_` values given (the
/// others as they were).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Move {
    pub repository: String,
    pub revision: String,
    pub path: Option<String>,
    pub to_repository: Option<String>,
    pub to_revision: Option<String>,
    pub to_path: Option<String>,
}

/// A checked set of moves, and its serial: a set replaces another only with a higher one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Moves {
    pub serial: u64,
    pub moves: Vec<Move>,
}

/// Where a pinned file is downloaded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub repository: String,
    pub revision: String,
    pub path: Option<String>,
}

impl Moves {
    /// Where the file `path` of `repository` at `revision` is now (with no `path`: where that revision's files are, as a whole):
    /// a move of that very file first, else a move of the whole revision, else where the release said.
    pub fn locate(&self, repository: &str, revision: &str, path: Option<&str>) -> Location {
        let of = |moved: &&Move| moved.repository == repository && moved.revision == revision;
        let exact = path.and_then(|path| self.moves.iter().filter(of).find(|moved| moved.path.as_deref() == Some(path)));
        let whole = self.moves.iter().filter(of).find(|moved| moved.path.is_none());
        match exact.or(whole) {
            None => Location { repository: repository.into(), revision: revision.into(), path: path.map(str::to_string) },
            Some(moved) => Location {
                repository: moved.to_repository.clone().unwrap_or_else(|| repository.into()),
                revision: moved.to_revision.clone().unwrap_or_else(|| revision.into()),
                path: path.map(|path| moved.to_path.clone().filter(|_| moved.path.is_some()).unwrap_or_else(|| path.into())),
            },
        }
    }
}

/// Check a signed set: its signature with `key`, its form, and every name in it (a repository `owner/name`, a revision of 40 hex
/// digits, a relative path without `..`), so that a URL made of them stays on Hugging Face's `resolve` of a repository.
pub fn check_signed(bytes: &[u8], key: &[u8; 32]) -> Result<Moves, String> {
    if bytes.len() <= SIGNATURE_BYTES || bytes.len() > MOST_BYTES {
        return Err("Straydog pins: not a signed set".into());
    }
    let (signature, body) = bytes.split_at(SIGNATURE_BYTES);
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, key)
        .verify(body, signature)
        .map_err(|_| "Straydog pins: the signature does not match the release key".to_string())?;
    let document: Value = serde_json::from_slice(body).map_err(|exc| format!("Straydog pins: {exc}"))?;
    if document["schema"].as_u64() != Some(SCHEMA) {
        return Err("Straydog pins: a form this release does not read".into());
    }
    let serial = document["serial"].as_u64().filter(|serial| *serial > 0).ok_or("Straydog pins: no serial")?;
    let invalid = |what: &str| format!("Straydog pins: invalid {what}");
    let mut moves = Vec::new();
    for item in document["moves"].as_array().ok_or_else(|| invalid("moves"))? {
        let text = |key: &str| -> Result<Option<String>, String> {
            match &item[key] {
                Value::Null => Ok(None),
                Value::String(text) => Ok(Some(text.clone())),
                _ => Err(invalid(key)),
            }
        };
        let moved = Move {
            repository: text("repository")?.filter(|name| repository(name)).ok_or_else(|| invalid("repository"))?,
            revision: text("revision")?.filter(|name| revision(name)).ok_or_else(|| invalid("revision"))?,
            path: text("path")?.map(|name| Some(name).filter(|name| path(name)).ok_or_else(|| invalid("path"))).transpose()?,
            to_repository: text("to_repository")?.map(|name| Some(name).filter(|name| repository(name)).ok_or_else(|| invalid("to_repository"))).transpose()?,
            to_revision: text("to_revision")?.map(|name| Some(name).filter(|name| revision(name)).ok_or_else(|| invalid("to_revision"))).transpose()?,
            to_path: text("to_path")?.map(|name| Some(name).filter(|name| path(name)).ok_or_else(|| invalid("to_path"))).transpose()?,
        };
        if moved.to_path.is_some() && moved.path.is_none() {
            return Err(invalid("move: a new path for no one path"));
        }
        moves.push(moved);
    }
    Ok(Moves { serial, moves })
}

fn name_part(text: &str) -> bool {
    !text.is_empty() && text != "." && text != ".." && text.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"._-+".contains(&byte))
}
fn repository(text: &str) -> bool {
    matches!(text.split('/').collect::<Vec<_>>()[..], [owner, name] if name_part(owner) && name_part(name))
}
fn revision(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
fn path(text: &str) -> bool {
    text.split('/').all(name_part)
}

static ACTIVE: OnceLock<Moves> = OnceLock::new();

/// Take the set kept at `path` for this run, when it checks; nothing moved otherwise, with why the file was set aside. Once,
/// before anything is downloaded: later calls keep the set first taken.
pub fn install(path: Option<&Path>) -> Option<String> {
    let mut note = None;
    ACTIVE.get_or_init(|| match path.map(read_kept) {
        Some(Ok(moves)) => moves,
        Some(Err(why)) => {
            note = Some(why);
            Moves::default()
        }
        None => Moves::default(),
    });
    note
}

/// The set kept at `path`: none when there is no file.
pub fn read_kept(path: &Path) -> Result<Moves, String> {
    match std::fs::read(path) {
        Ok(bytes) => check_signed(&bytes, &PUBLIC_KEY).map_err(|why| format!("{} set aside: {why}", path.display())),
        Err(exc) if exc.kind() == std::io::ErrorKind::NotFound => Ok(Moves::default()),
        Err(exc) => Err(format!("{}: {exc}", path.display())),
    }
}

/// The moves of this run ([`install`]'s; none when nothing was installed).
pub fn active() -> &'static Moves {
    ACTIVE.get_or_init(Moves::default)
}

/// Where a pinned file is downloaded from now ([`Moves::locate`] of this run's set).
pub fn locate(repository: &str, revision: &str, path: Option<&str>) -> Location {
    active().locate(repository, revision, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    const QWEN4: &str = "unsloth/Qwen4-35B-A3B-GGUF";
    const GONE: &str = "742bc191ff171a5678cc369d5d82436612426e23";
    const THERE: &str = "85a51187d937d87d799be9a10fa30732ee31432c";

    fn key() -> Ed25519KeyPair {
        let document = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        Ed25519KeyPair::from_pkcs8(document.as_ref()).unwrap()
    }
    fn signed(pair: &Ed25519KeyPair, document: &Value) -> Vec<u8> {
        let body = serde_json::to_vec(document).unwrap();
        let mut bytes = pair.sign(&body).as_ref().to_vec();
        bytes.extend(body);
        bytes
    }
    fn public(pair: &Ed25519KeyPair) -> [u8; 32] {
        pair.public_key().as_ref().try_into().unwrap()
    }

    /// A revision a repository took away is downloaded from the one named instead, for every file of it; other repositories
    /// and revisions stay where the release said.
    #[test]
    fn a_signed_move_sends_a_gone_revision_s_files_to_another() {
        let pair = key();
        let bytes = signed(&pair, &serde_json::json!({"schema": 1, "serial": 3, "moves": [
            {"repository": QWEN4, "revision": GONE, "to_revision": THERE}]}));
        let moves = check_signed(&bytes, &public(&pair)).unwrap();
        assert_eq!(moves.serial, 3);
        let file = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
        assert_eq!(moves.locate(QWEN4, GONE, Some(file)),
                   Location { repository: QWEN4.into(), revision: THERE.into(), path: Some(file.into()) });
        assert_eq!(moves.locate(QWEN4, GONE, None).revision, THERE);
        assert_eq!(moves.locate(QWEN4, THERE, Some(file)).revision, THERE);
        assert_eq!(moves.locate("unsloth/other", GONE, None).revision, GONE);
    }

    /// A move of one file (renamed in a later revision) goes before its revision's move, and only for that file.
    #[test]
    fn a_move_of_one_file_goes_before_its_revision_s() {
        let pair = key();
        let bytes = signed(&pair, &serde_json::json!({"schema": 1, "serial": 4, "moves": [
            {"repository": QWEN4, "revision": GONE, "to_revision": THERE},
            {"repository": QWEN4, "revision": GONE, "path": "a/b.gguf", "to_repository": "unsloth/moved", "to_path": "c/b.gguf"}]}));
        let moves = check_signed(&bytes, &public(&pair)).unwrap();
        assert_eq!(moves.locate(QWEN4, GONE, Some("a/b.gguf")),
                   Location { repository: "unsloth/moved".into(), revision: GONE.into(), path: Some("c/b.gguf".into()) });
        assert_eq!(moves.locate(QWEN4, GONE, Some("a/d.gguf")).revision, THERE);
        assert_eq!(moves.locate(QWEN4, GONE, Some("a/d.gguf")).path.as_deref(), Some("a/d.gguf"));
    }

    /// Nothing but the release key's signature over the very bytes is taken: another key, a changed byte, a set cut short.
    #[test]
    fn only_the_release_key_s_signature_over_the_bytes_is_taken() {
        let (pair, other) = (key(), key());
        let bytes = signed(&pair, &serde_json::json!({"schema": 1, "serial": 1, "moves": []}));
        assert!(check_signed(&bytes, &public(&pair)).is_ok());
        assert!(check_signed(&bytes, &public(&other)).unwrap_err().contains("signature"));
        let mut changed = bytes.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert!(check_signed(&changed, &public(&pair)).is_err());
        assert!(check_signed(&bytes[..64], &public(&pair)).is_err());
        // (and the release's key is the one made for it)
        assert_eq!(PUBLIC_KEY[..4], [0xb3, 0xb9, 0xaf, 0x1b]);
    }

    /// A set in another form, without a serial, or naming anything a URL could leave the repository by, is set aside whole.
    #[test]
    fn a_set_naming_anything_but_repositories_revisions_and_paths_is_set_aside() {
        let pair = key();
        let check = |document: Value| check_signed(&signed(&pair, &document), &public(&pair));
        let moved = |extra: Value| {
            let mut item = serde_json::json!({"repository": QWEN4, "revision": GONE, "to_revision": THERE});
            item.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            serde_json::json!({"schema": 1, "serial": 2, "moves": [item]})
        };
        assert!(check(serde_json::json!({"schema": 2, "serial": 2, "moves": []})).is_err());
        assert!(check(serde_json::json!({"schema": 1, "moves": []})).is_err());
        assert!(check(serde_json::json!({"schema": 1, "serial": 0, "moves": []})).is_err());
        assert!(check(moved(serde_json::json!({}))).is_ok());
        for bad in [serde_json::json!({"to_repository": "evil.example/x/y"}), serde_json::json!({"to_repository": "x"}),
                    serde_json::json!({"to_revision": "main"}), serde_json::json!({"to_revision": THERE.to_uppercase()}),
                    serde_json::json!({"path": "../x", "to_path": "y"}), serde_json::json!({"path": "a/b", "to_path": "/etc/x"}),
                    serde_json::json!({"path": "a/b", "to_path": "a/../../x"}), serde_json::json!({"to_path": "x"}),
                    serde_json::json!({"path": "a?b=c"}), serde_json::json!({"to_revision": 5})] {
            assert!(check(moved(bad.clone())).is_err(), "{bad}");
        }
    }

    /// A kept file that does not check (not the release key's, or damaged) moves nothing, and says why; no file moves nothing.
    #[test]
    fn a_kept_set_that_does_not_check_moves_nothing() {
        let directory = std::env::temp_dir().join(format!("straydog-pins-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let file = directory.join(FILE_NAME);
        assert_eq!(read_kept(&file), Ok(Moves::default()));
        let pair = key();
        std::fs::write(&file, signed(&pair, &serde_json::json!({"schema": 1, "serial": 9, "moves": []}))).unwrap();
        assert!(read_kept(&file).unwrap_err().contains("set aside"));
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
