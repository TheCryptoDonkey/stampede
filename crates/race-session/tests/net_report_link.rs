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
