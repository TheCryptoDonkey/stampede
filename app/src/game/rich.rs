//! Rich characters (cargo feature `characters`, on by default): the Nostrich,
//! the rigged bird every racer rides, and the rich rider, a rigged glTF
//! character seated on the player's Nostrich in place of the built-in jockey's body.
//!
//! - The Nostrich and its kit are our own art, compiled in. Every view draws
//!   it, except on the lowest graphics tier and in first person, where the
//!   renderer keeps the procedural bird and the built-in jockeys.
//! - `STAMPEDE_RICH_BIRD=off` (read once; on a phone `adb shell setprop
//!   debug.stampede.rich_bird off`, then restart the game) keeps the
//!   procedural bird everywhere, with the built-in jockeys: today's frames,
//!   byte for byte. The rich rider rides only the Nostrich.
//! - The rich rider is on whenever a character is present, for the player.
//!   With no character the built-in jockey sits on the Nostrich's saddle.
//! - `STAMPEDE_RICH_RIDER=off|player|all` (read once, default `player`): who
//!   rides rich. `off` is today's riders, for A/B timing; `all` gives every
//!   racer the rich rider (a debug option for the 8-on-screen cost). On a
//!   phone: `adb shell setprop debug.stampede.rich_rider off|player|all`, then
//!   restart the game (`am force-stop`); the property lasts until a reboot.
//! - The character is `rider.glb`, in `STAMPEDE_CHARACTERS_DIR` or else
//!   `assets-local/characters/` under the working directory. That folder is
//!   git-ignored: third-party characters never go into the repository. Only a
//!   file whose SHA-256 is listed as `processed_sha256` in `assets/characters.toml`
//!   (compiled in) is used, and the credit logged is the manifest's. Every entry
//!   must also carry a `permission` line, or the manifest is refused. Anything
//!   else, or no file, and the game draws today's jockeys.
//!   On Android the file comes from the APK's `assets/characters/`, which
//!   `tools/build-apk.sh` packs from `assets-local/characters/` when it is
//!   present and listed, and only when the build is run with an explicit
//!   `CHARACTERS=1`; by default nothing is packed.
//! - Garage, podium and the attract race show the Nostrich with the built-in jockeys.

use race_render::OstrichPose;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Player,
    All,
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("off" | "0" | "none") => Mode::Off,
        Some("all" | "8") => Mode::All,
        _ => Mode::Player,
    }
}

/// Who rides rich this run. Always [`Mode::Off`] without the feature.
pub fn mode() -> Mode {
    #[cfg(feature = "characters")]
    {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            #[cfg(target_os = "android")]
            let v = Some(crate::platform::android::system_property("debug.stampede.rich_rider")).filter(|v| !v.is_empty());
            #[cfg(not(target_os = "android"))]
            let v = std::env::var("STAMPEDE_RICH_RIDER").ok();
            let m = parse(v.as_deref());
            log::info!("rich rider: mode {m:?} (switch {v:?})");
            m
        })
    }
    #[cfg(not(feature = "characters"))]
    {
        let _ = parse;
        Mode::Off
    }
}

/// Ask for rich riders on the racers that get one: the player's (`seat`), or
/// everyone's. The renderer ignores the flag unless a character is loaded.
pub fn flag(poses: &mut [OstrichPose], seat: usize) {
    match mode() {
        Mode::Off => {}
        Mode::Player => {
            if let Some(p) = poses.get_mut(seat) {
                p.rich_rider = true;
            }
        }
        Mode::All => poses.iter_mut().for_each(|p| p.rich_rider = true),
    }
}

/// Is the Nostrich wanted this run? `STAMPEDE_RICH_BIRD` / `debug.stampede.rich_bird`
/// set to `off` keeps the procedural bird. Always false without the feature.
pub fn bird() -> bool {
    #[cfg(feature = "characters")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            #[cfg(target_os = "android")]
            let v = Some(crate::platform::android::system_property("debug.stampede.rich_bird")).filter(|v| !v.is_empty());
            #[cfg(not(target_os = "android"))]
            let v = std::env::var("STAMPEDE_RICH_BIRD").ok();
            let on = parse_bird(v.as_deref());
            log::info!("nostrich: {} (switch {v:?})", if on { "on" } else { "off" });
            on
        })
    }
    #[cfg(not(feature = "characters"))]
    {
        let _ = parse_bird;
        false
    }
}

/// The eyes the game draws for `p` (laser beams and glows): the Nostrich's
/// when it is drawn, else the procedural bird's.
pub fn eye_positions(p: &OstrichPose) -> [glam::Vec3; 2] {
    #[cfg(feature = "characters")]
    if let Some((_, eyes)) = nostrich_head(p) {
        return eyes;
    }
    race_render::eye_positions(p)
}

/// The head the game draws for `p` (the mirror camera), as [`eye_positions`].
pub fn head_transform(p: &OstrichPose) -> glam::Mat4 {
    #[cfg(feature = "characters")]
    if let Some((head, _)) = nostrich_head(p) {
        return head;
    }
    race_render::head_transform(p)
}

#[cfg(feature = "characters")]
fn nostrich_head(p: &OstrichPose) -> Option<(glam::Mat4, [glam::Vec3; 2])> {
    // As the renderer: the lowest tier and first person keep the procedural bird.
    let drawn = bird() && !p.hide_head && super::stage::drawn_quality() != race_render::Quality::Battery;
    drawn.then(|| race_render::nostrich_head(p)).flatten()
}

fn parse_bird(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("off" | "0" | "none"))
}

/// Give a newly created renderer the Nostrich and the rich rider, if wanted and present.
#[cfg(feature = "characters")]
pub fn attach(renderer: &mut race_render::Renderer, device: &wgpu::Device, queue: &wgpu::Queue) {
    if !bird() {
        return;
    }
    let t0 = std::time::Instant::now();
    if !renderer.load_nostrich(device, queue) {
        return;
    }
    log::info!("nostrich: uploaded in {:.1} ms", t0.elapsed().as_secs_f32() * 1000.0);
    if mode() == Mode::Off {
        return;
    }
    let Some(found) = loaded() else { return };
    let t0 = std::time::Instant::now();
    let Some(info) = renderer.load_rich_rider(device, queue, &found.asset) else { return };
    log::info!(
        "rich rider: {} ({}), source sha256 {}; {} triangles, {} joints, clip {:?}, base colour {} px; uploaded in {:.1} ms; mode {:?}",
        found.credit.name,
        found.credit.credit,
        found.credit.source_sha256,
        info.triangles,
        info.joints,
        info.clip,
        info.texture_px,
        t0.elapsed().as_secs_f32() * 1000.0,
        mode()
    );
}

#[cfg(not(feature = "characters"))]
pub fn attach(_renderer: &mut race_render::Renderer, _device: &wgpu::Device, _queue: &wgpu::Queue) {}

/// One community character in `assets/characters.toml`: who made it and where it came from.
#[cfg(feature = "characters")]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Credit {
    pub name: String,
    pub credit: String,
    pub source_url: String,
    pub source_sha256: String,
    pub processed_sha256: String,
    /// Who allowed the game to ship the character, and when. Required.
    pub permission: String,
}

/// The committed list of characters the game may use.
#[cfg(feature = "characters")]
const MANIFEST: &str = include_str!("../../../assets/characters.toml");

/// Reads the `[[character]]` tables of the manifest: `key = "string"` lines, `#` comments.
#[cfg(feature = "characters")]
fn parse_manifest(text: &str) -> Result<Vec<Credit>, String> {
    let mut out: Vec<Credit> = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[character]]" {
            out.push(Credit::default());
            continue;
        }
        let (Some(cur), Some((k, v))) = (out.last_mut(), line.split_once('=')) else {
            return Err(format!("line {}: expected [[character]] or key = \"value\"", n + 1));
        };
        let v = v.trim();
        let v = v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).ok_or_else(|| format!("line {}: value is not a quoted string", n + 1))?;
        match k.trim() {
            "name" => cur.name = v.into(),
            "credit" => cur.credit = v.into(),
            "source_url" => cur.source_url = v.into(),
            "source_sha256" => cur.source_sha256 = v.into(),
            "processed_sha256" => cur.processed_sha256 = v.into(),
            "permission" => cur.permission = v.into(),
            other => return Err(format!("line {}: unknown key {other}", n + 1)),
        }
    }
    if let Some(c) = out.iter().find(|c| c.name.is_empty() || c.credit.is_empty() || c.source_sha256.len() != 64 || c.processed_sha256.len() != 64) {
        return Err(format!("character {:?} is missing a field or has a hash that is not 64 hex digits", c.name));
    }
    if let Some(c) = out.iter().find(|c| c.permission.trim().is_empty()) {
        return Err(format!("character {:?} has no permission line: record who allowed it and when", c.name));
    }
    Ok(out)
}

/// The manifest entry whose processed hash is `sha256(bytes)`, if the file is listed.
#[cfg(feature = "characters")]
fn listed(manifest: &[Credit], bytes: &[u8]) -> Result<Credit, String> {
    use sha2::{Digest, Sha256};
    let hash: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    manifest.iter().find(|c| c.processed_sha256.eq_ignore_ascii_case(&hash)).cloned().ok_or(format!("sha256 {hash} is not in assets/characters.toml"))
}

#[cfg(feature = "characters")]
struct Found {
    asset: race_render::character::CharacterAsset,
    credit: Credit,
}

/// The loaded character's credit, kept for as long as the game runs.
#[cfg(feature = "characters")]
pub fn credit() -> Option<Credit> {
    loaded().map(|f| f.credit.clone())
}

/// Decoded once and shared by every renderer the game creates.
#[cfg(feature = "characters")]
fn loaded() -> Option<&'static Found> {
    static FOUND: std::sync::OnceLock<Option<Found>> = std::sync::OnceLock::new();
    FOUND
        .get_or_init(|| {
            #[cfg(target_os = "android")]
            let (glb, bytes) = {
                let glb = std::path::PathBuf::from("assets/characters/rider.glb");
                match crate::platform::android::asset("characters/rider.glb") {
                    Some(b) => (glb, b),
                    None => {
                        log::info!("rich rider: no {} in the APK; the built-in jockeys ride", glb.display());
                        return None;
                    }
                }
            };
            #[cfg(not(target_os = "android"))]
            let (glb, bytes) = {
                let dir = std::env::var_os("STAMPEDE_CHARACTERS_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| "assets-local/characters".into());
                let glb = dir.join("rider.glb");
                if !glb.is_file() {
                    log::info!("rich rider: no {}; the built-in jockeys ride", glb.display());
                    return None;
                }
                match std::fs::read(&glb) {
                    Ok(b) => (glb, b),
                    Err(e) => {
                        log::warn!("rich rider: {} unreadable ({e}); the built-in jockeys ride", glb.display());
                        return None;
                    }
                }
            };
            let credit = match parse_manifest(MANIFEST).and_then(|m| listed(&m, &bytes)) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("rich rider: {} refused ({e}): a character is only used when listed with its credit; the built-in jockeys ride", glb.display());
                    return None;
                }
            };
            let t0 = std::time::Instant::now();
            match race_render::character::CharacterAsset::load_bytes(&bytes, 2048) {
                Ok((asset, st)) => {
                    log::info!("rich rider: loaded {} in {:.0} ms ({:.1} MB of textures)", glb.display(), t0.elapsed().as_secs_f32() * 1000.0, st.texture_bytes as f64 / 1e6);
                    Some(Found { asset, credit })
                }
                Err(e) => {
                    log::warn!("rich rider: {} failed to load ({e}); the built-in jockeys ride", glb.display());
                    None
                }
            }
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_defaults_to_the_player_and_reads_off_and_all() {
        assert_eq!(parse(None), Mode::Player);
        assert_eq!(parse(Some("player")), Mode::Player);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some(" all ")), Mode::All);
    }

    #[test]
    fn the_bird_switch_is_on_unless_off() {
        assert!(parse_bird(None));
        assert!(parse_bird(Some("on")));
        assert!(!parse_bird(Some(" off ")));
        assert!(!parse_bird(Some("0")));
    }

    #[test]
    fn without_the_feature_nobody_is_flagged() {
        let mut poses = vec![OstrichPose::default(); 3];
        flag(&mut poses, 0);
        if cfg!(feature = "characters") {
            return;
        }
        assert!(poses.iter().all(|p| !p.rich_rider));
    }

    #[cfg(feature = "characters")]
    #[test]
    fn the_committed_manifest_parses_and_lists_rootzoll() {
        let m = parse_manifest(MANIFEST).expect("manifest");
        assert!(!m.is_empty());
        assert!(m.iter().any(|c| c.name == "rootzoll" && c.credit.contains("rootzoll") && c.source_url.starts_with("https://") && c.permission.contains("permission")));
    }

    #[cfg(feature = "characters")]
    #[test]
    fn only_a_listed_hash_is_accepted() {
        // sha256 of the bytes b"abc".
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let text = format!("[[character]]\nname = \"x\"\ncredit = \"y\"\nsource_url = \"u\"\nsource_sha256 = \"{0}\"\nprocessed_sha256 = \"{abc}\"\npermission = \"p\"\n", "0".repeat(64));
        let m = parse_manifest(&text).unwrap();
        assert_eq!(listed(&m, b"abc").unwrap().name, "x");
        assert!(listed(&m, b"abd").is_err());
        assert!(listed(&[], b"abc").is_err());
    }

    #[cfg(feature = "characters")]
    #[test]
    fn a_malformed_manifest_is_refused() {
        assert!(parse_manifest("name = \"x\"").is_err());
        assert!(parse_manifest("[[character]]\nname = x").is_err());
        assert!(parse_manifest("[[character]]\nname = \"x\"").is_err());
        assert!(parse_manifest("[[character]]\nbogus = \"x\"").is_err());
    }

    #[cfg(feature = "characters")]
    #[test]
    fn an_entry_without_a_permission_is_refused() {
        let h = "0".repeat(64);
        let entry = |permission: &str| format!("[[character]]\nname = \"x\"\ncredit = \"y\"\nsource_url = \"u\"\nsource_sha256 = \"{h}\"\nprocessed_sha256 = \"{h}\"\n{permission}");
        assert!(parse_manifest(&entry("permission = \"By arrangement, 1 January.\"\n")).is_ok());
        assert!(parse_manifest(&entry("")).unwrap_err().contains("permission"));
        assert!(parse_manifest(&entry("permission = \"  \"\n")).is_err());
    }
}
