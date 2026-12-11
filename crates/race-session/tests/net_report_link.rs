//! `stampede-headless net-report --link`: a link that cannot be read is refused
//! with a message that does not quote it, on stdout or stderr, and nothing is
//! tried over the network.

use std::process::Command;

const HOST: &str = "ab";
const SECRET: &str = "01";

fn run(args: &[&str]) -> (String, String, bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_stampede-headless"))
        .arg("net-report")
        .args(args)
        .output()
        .unwrap();
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    )
}

#[test]
fn a_link_that_cannot_be_read_is_never_quoted() {
    let good = format!("stampede://keep/{}/{}", HOST.repeat(32), SECRET.repeat(32));
    let bad = [
        good[..good.len() - 2].to_string(),
        good.replacen("stampede", "https", 1),
        format!("{good}/extra"),
        format!("stampede://keep/{}/", HOST.repeat(32)),
        format!(
            "stampede://keep/{}/{}z",
            HOST.repeat(32),
            &SECRET.repeat(32)[..63]
        ),
    ];
    for link in bad {
        for args in [
            vec!["--test-identity", "--link", link.as_str()],
            vec!["--link", link.as_str()],
        ] {
            let (out, err, ok) = run(&args);
            assert!(!ok, "{args:?}");
            assert!(out.is_empty(), "stdout: {out}");
            if args.contains(&"--test-identity") {
                assert!(err.contains("The invite link could not be read"), "{err}");
            }
            for text in [&out, &err] {
                let lower = text.to_ascii_lowercase();
                assert!(!lower.contains(&link.to_ascii_lowercase()), "{text}");
                assert!(!lower.contains(&HOST.repeat(32)), "{text}");
                assert!(!lower.contains(&SECRET.repeat(32)), "{text}");
                assert!(!lower.contains("://keep/"), "{text}");
            }
        }
    }
    // The same text where no link belongs, and as a stray argument.
    for args in [
        vec!["--test-identity", "--code", good.as_str()],
        vec!["--test-identity", good.as_str()],
    ] {
        let (out, err, ok) = run(&args);
        assert!(!ok && out.is_empty());
        assert!(
            !err.contains(&HOST.repeat(32)) && !err.contains("://keep/"),
            "{err}"
        );
    }
}

/// The same binary without the subcommand (the older modes): a link that lands in any position is
/// never repeated in an error, on stdout or stderr, whatever the option.
#[test]
fn a_link_is_never_quoted_when_the_subcommand_is_left_out() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let host = HOST.repeat(32);
    let secret = SECRET.repeat(32);
    let link = format!("stampede://keep/{host}/{secret}");
    let bare = format!("{host}/{secret}");
    let link_arg = |option: &str| format!("{option}={link}");

    let mut cases: Vec<(Vec<OsString>, Option<&str>)> = Vec::new();
    let mut add = |args: &[&str], env: Option<&'static str>| {
        cases.push((args.iter().map(OsString::from).collect(), env));
    };
    // The subcommand forgotten: an option with the link attached, a pasted link, a link after a flag.
    let attached = link_arg("--link");
    let attached_other = link_arg("--relay");
    for text in [&link, &bare, &attached, &attached_other] {
        add(&[text], None);
        add(&["--test-identity", text], None);
        add(&["--lan", "--test-identity", text], None);
        add(&["--link", text], None);
    }
    // A link as the value of every option that takes one, in each of the older modes.
    for mode in [&["--bench"][..], &["--smoke"], &["--lan", "--test-identity"], &["--online", "--test-identity"], &[]] {
        for option in [
            "--relay", "--stun", "--relay-ingress", "--name", "--data-dir", "--standby", "--status", "--status-host", "--advertise",
            "--seconds", "--bots", "--players", "--rooms", "--seed", "--laps", "--lan-port",
            "--lobby-seconds", "--quic-port",
        ] {
            // A bare key and secret (no scheme) is not link-shaped, so an option that takes free
            // text (a name, a directory) accepts it; every other option refuses it.
            let free_text = ["--name", "--data-dir", "--standby"].contains(&option);
            for value in [&link, &bare] {
                if free_text && value == &bare {
                    continue;
                }
                let mut args: Vec<&str> = mode.to_vec();
                args.extend([option, value.as_str()]);
                add(&args, None);
            }
        }
    }
    // A link in the environment variable that adds advertised addresses.
    add(&["--online", "--test-identity"], Some("link"));
    add(&["--online", "--test-identity"], Some("bare"));
    // The subcommand's own options with a bare key and secret, which are not shaped like a link.
    add(&["net-report", "--test-identity", "--addr", &bare, "--token", "x"], None);
    add(&["net-report", "--test-identity", "--lan", "--seconds", &bare], None);
    add(&["net-report", "--test-identity", &bare], None);
    add(&["net-report", &attached], None);

    for (args, env) in cases {
        let mut command = Command::new(env!("CARGO_BIN_EXE_stampede-headless"));
        command.args(&args).env_remove("STAMPEDE_ADVERTISE");
        match env {
            Some("link") => command.env("STAMPEDE_ADVERTISE", &link),
            Some(_) => command.env("STAMPEDE_ADVERTISE", &bare),
            None => &mut command,
        };
        let out = command.output().unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout).to_ascii_lowercase(),
            String::from_utf8_lossy(&out.stderr).to_ascii_lowercase(),
        );
        assert!(!out.status.success(), "{args:?} {env:?}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
        for text in [&stdout, &stderr] {
            for hidden in [&host, &secret, "stampede://", "://keep/"] {
                assert!(!text.contains(hidden), "{args:?} {env:?}: {text}");
            }
        }
        assert!(stderr.starts_with("stampede-headless: "), "{args:?}: {stderr}");
    }

    // An argument that is not valid text (here with the link inside it) is refused without being
    // quoted: the standard library would print it in a panic.
    let mut raw = link.clone().into_bytes();
    raw.push(0xff);
    for args in [vec![OsString::from_vec(raw.clone())], vec!["net-report".into(), OsString::from_vec(raw)]] {
        let out = Command::new(env!("CARGO_BIN_EXE_stampede-headless")).args(&args).output().unwrap();
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.status.success());
        assert!(!all.contains(&host) && !all.contains("://keep/"), "{all}");
        assert!(all.contains("not valid text"), "{all}");
    }
}

/// The options the older modes do know are still named in the message, and nothing else is.
#[test]
fn an_unknown_option_is_named_but_nothing_after_an_equals_sign() {
    let run = |arg: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_stampede-headless")).arg(arg).output().unwrap();
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    assert!(run("--frobnicate").contains("Unknown argument: --frobnicate"));
    let shown = run("--frobnicate=abc");
    assert!(shown.contains("Unknown argument: --frobnicate") && !shown.contains("abc"), "{shown}");
    let bare = run("plainword");
    assert!(bare.contains("Unknown argument") && !bare.contains("plainword"), "{bare}");
}
