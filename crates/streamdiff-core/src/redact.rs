/// Turns `scheme://user:password@host` into `scheme://***@host` wherever it appears in `text`,
/// since logs and reports get shared.
pub fn hide_passwords(text: &str) -> String {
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
}
