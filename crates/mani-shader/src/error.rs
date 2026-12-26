use thiserror::Error;

#[derive(Debug, Error)]
pub enum ShaderError {
    #[error("missing shader import `{name}`")]
    MissingImport { name: String },

    #[error("cyclic shader import involving `{name}`")]
    IncludeCycle { name: String },

    #[error("unmatched conditional directive in `{source_name}` at line {line}")]
    UnmatchedDirective { source_name: String, line: usize },

    #[error("WGSL parse error: {message}")]
    WgslParse { message: String },

    #[error("WGSL validation error: {message}")]
    WgslValidation { message: String },

    #[error("shader not found")]
    NotFound,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
