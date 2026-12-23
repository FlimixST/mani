use thiserror::Error;

pub const MAX_INCLUDE_DEPTH: u8 = 8;

#[derive(Copy, Clone, Debug)]
pub struct IncludeEntry<'a> {
    pub name: &'a str,
    pub source: &'a str,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ComposeError {
    #[error("shader include not found: {0}")]
    IncludeNotFound(String),
    #[error("shader include cycle or depth limit exceeded")]
    IncludeCycleOrDepthExceeded,
}

/// Expands `// #include "name"` directives and prepends prefix snippets.
pub fn compose(
    root_source: &str,
    includes: &[IncludeEntry<'_>],
    prefixes: &[&str],
) -> Result<String, ComposeError> {
    let mut out = String::with_capacity(root_source.len() + 256);
    for prefix in prefixes {
        out.push_str(prefix);
        if !prefix.is_empty() && !prefix.ends_with('\n') {
            out.push('\n');
        }
    }
    expand_source(&mut out, root_source, includes, 0)?;
    Ok(out)
}

fn expand_source(
    out: &mut String,
    source: &str,
    includes: &[IncludeEntry<'_>],
    depth: u8,
) -> Result<(), ComposeError> {
    if depth >= MAX_INCLUDE_DEPTH {
        return Err(ComposeError::IncludeCycleOrDepthExceeded);
    }

    for line in source.split('\n') {
        if let Some(inc_name) = parse_include_directive(line) {
            let inc_src = includes
                .iter()
                .find(|entry| entry.name == inc_name)
                .map(|entry| entry.source)
                .ok_or_else(|| ComposeError::IncludeNotFound(inc_name.to_owned()))?;
            expand_source(out, inc_src, includes, depth + 1)?;
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(())
}

fn parse_include_directive(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("// #include \"")?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_composer_expands_nested_includes_and_prefixes() {
        let includes = [
            IncludeEntry {
                name: "a.wgsl",
                source: "const A = 1;\n// #include \"b.wgsl\"",
            },
            IncludeEntry {
                name: "b.wgsl",
                source: "const B = 2;",
            },
        ];
        let root = "// #include \"a.wgsl\"\nfn main() {}";
        let composed = compose(root, &includes, &["// prefix"]).unwrap();
        assert!(composed.contains("// prefix"));
        assert!(composed.contains("const A = 1;"));
        assert!(composed.contains("const B = 2;"));
        assert!(composed.contains("fn main() {}"));
    }

    #[test]
    fn shader_composer_rejects_include_cycles() {
        let includes = [IncludeEntry {
            name: "loop.wgsl",
            source: "// #include \"loop.wgsl\"",
        }];
        let res = compose("// #include \"loop.wgsl\"", &includes, &[]);
        assert_eq!(res, Err(ComposeError::IncludeCycleOrDepthExceeded));
    }
}
