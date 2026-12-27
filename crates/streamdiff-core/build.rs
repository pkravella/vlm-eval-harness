//! Sets `STREAMDIFF_VERSION` to the crate version, plus the git commit when built from a checkout.

use std::path::Path;
use std::process::Command;

fn main() {
    let version = std::env::var("CARGO_PKG_VERSION").unwrap();
    let commit = git_commit().map(|c| format!(" ({c})")).unwrap_or_default();
    println!("cargo:rustc-env=STREAMDIFF_VERSION={version}{commit}");
}

fn git_commit() -> Option<String> {
    let root = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR")?)
        .join("../..")
        .canonicalize()
        .ok()?;
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    // Rebuild when the code changes, or when a commit or branch switch moves HEAD.
    let sources = ["crates", "Cargo.toml", "Cargo.lock"];
    for source in sources {
        println!("cargo:rerun-if-changed={}", root.join(source).display());
    }
    // A copy inside someone else's repository would otherwise report their commit.
    if Path::new(&git(&["rev-parse", "--show-toplevel"])?)
        .canonicalize()
        .ok()?
        != root
    {
        return None;
    }
    for name in ["HEAD", "logs/HEAD"] {
        let path = root.join(git(&["rev-parse", "--git-path", name])?);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    let commit = git(&["rev-parse", "--short=12", "HEAD"])?;
    let changes = git(&[
        "status",
        "--porcelain",
        "--",
        sources[0],
        sources[1],
        sources[2],
    ])?;
    Some(if changes.is_empty() {
        commit
    } else {
        format!("{commit}, modified")
    })
}
