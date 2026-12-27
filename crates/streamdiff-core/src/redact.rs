/// Hides logins and secrets in every URL in `text`, since logs and reports get shared:
/// `scheme://user:password@host/?api_key=abc` becomes `scheme://***@host/?api_key=***`.
///
/// Settings are only hidden if their name sounds secret, so that the others still show up in diffs.
pub fn hide_passwords(text: &str) -> String {
    let text = hide_logins(text);
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some(start) = rest.find("://").map(|i| i + 3) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest.find(ends_url).unwrap_or(rest.len());
        out.push_str(&hide_secret_settings(&rest[..end]));
        rest = &rest[end..];
    }
    out + rest
}

fn ends_url(c: char) -> bool {
    c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '<' | '>')
}

fn hide_logins(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("://").map(|i| i + 3) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest
            .find(|c: char| matches!(c, '/' | '?' | '#') || c.is_whitespace())
            .unwrap_or(rest.len());
        if let Some(at) = rest[..end].rfind('@') {
            out.push_str("***");
            rest = &rest[at..];
        }
    }
    out + rest
}

/// Looks for `name=value` anywhere in the URL, because some cameras take the login in the path.
fn hide_secret_settings(url: &str) -> String {
    let mut out = String::new();
    let mut rest = url;
    while let Some(eq) = rest.find('=') {
        let (before, value) = (&rest[..eq], &rest[eq + 1..]);
        let name = before
            .rsplit(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
            .next()
            .unwrap_or_default();
        out.push_str(&rest[..=eq]);
        rest = value;
        if is_secret(name) {
            let value = &value[..value.find(['&', '#']).unwrap_or(value.len())];
            // Punctuation after a URL in a sentence isn't part of it.
            let value = value.trim_end_matches([':', ',', '.', ';', ')', ']', '}']);
            out.push_str("***");
            rest = &rest[value.len()..];
        }
    }
    out + rest
}

fn is_secret(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    // Longer words can be joined to others, as in `apikey`. Short ones would match too much.
    [
        "key",
        "token",
        "secret",
        "passw",
        "pwd",
        "signature",
        "credential",
        "auth",
    ]
    .iter()
    .any(|word| name.contains(word))
        || name
            .split(['_', '-', '.'])
            .any(|part| matches!(part, "sig" | "pass" | "pw" | "code"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hides_every_password_and_nothing_else() {
        for (text, expected) in [
            ("http://me:secret@a/v1?x=b@c", "http://***@a/v1?x=b@c"),
            ("rtsp://me:p@ss@cam", "rtsp://***@cam"),
            (
                "tried http://u:one@a/x, then http://u:two@b",
                "tried http://***@a/x, then http://***@b",
            ),
            ("http://a refused; ask me@b", "http://a refused; ask me@b"),
            ("no url, é", "no url, é"),
        ] {
            assert_eq!(hide_passwords(text), expected);
        }
    }
    #[test]
    fn hides_secrets_in_url_settings_and_keeps_the_rest() {
        for (text, expected) in [
            (
                "http://a/v1?api_key=s3cret&model=x",
                "http://a/v1?api_key=***&model=x",
            ),
            (
                "http://me:pw@a/v1?channel=1&Token=ab/cd+e==#top",
                "http://***@a/v1?channel=1&Token=***#top",
            ),
            (
                "https://b/clip.mp4?X-Amz-Credential=id&X-Amz-Date=1&X-Amz-Signature=ff",
                "https://b/clip.mp4?X-Amz-Credential=***&X-Amz-Date=1&X-Amz-Signature=***",
            ),
            // Many cameras take the login in the path.
            (
                "rtsp://cam/user=admin&password=s3cret&channel=1&stream=0.sdp",
                "rtsp://cam/user=admin&password=***&channel=1&stream=0.sdp",
            ),
            (
                "rtsp://cam/user=admin_password=s3cret_channel=1",
                "rtsp://cam/user=admin_password=***",
            ),
            // Error messages carry on after the URL.
            (
                "failed to http://a/v1?key=s3cret: io: refused, monkey=1",
                "failed to http://a/v1?key=***: io: refused, monkey=1",
            ),
            (
                r#"{"url":"http://a?sig=s3cret","n":1} http://b/?code=s3cret"#,
                r#"{"url":"http://a?sig=***","n":1} http://b/?code=***"#,
            ),
            ("http://a/v1?codec=h264&x=1", "http://a/v1?codec=h264&x=1"),
            ("api_key=not a url", "api_key=not a url"),
        ] {
            assert_eq!(hide_passwords(text), expected);
            assert_eq!(hide_passwords(expected), expected);
        }
    }
}
