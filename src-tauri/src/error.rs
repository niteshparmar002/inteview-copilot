//! Application-wide error type.
//!
//! Every fallible IPC command returns `Result<T, AppError>`. The error is
//! serialized as `{ "kind": "...", "message": "..." }` so the frontend can
//! branch on `kind` without parsing human-readable text.

use serde::{Serialize, Serializer};

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Secure storage error: {0}")]
    Secrets(String),

    #[error("Audio error: {0}")]
    Audio(String),

    /// The OS denied access (microphone / screen & system-audio recording).
    #[error("Permission denied: {0}")]
    Permission(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

impl AppError {
    pub fn kind(&self) -> &'static str {
        match self {
            AppError::Io(_) => "io",
            AppError::Serialization(_) => "serialization",
            AppError::Secrets(_) => "secrets",
            AppError::Audio(_) => "audio",
            AppError::Permission(_) => "permission",
            AppError::InvalidInput(_) => "invalidInput",
            AppError::Internal(_) => "internal",
        }
    }
}

impl Serialize for AppError {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("AppError", 2)?;
        s.serialize_field("kind", self.kind())?;
        s.serialize_field("message", &self.to_string())?;
        s.end()
    }
}

pub type AppResult<T> = Result<T, AppError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_kind_and_message() {
        let err = AppError::InvalidInput("bad provider".into());
        let json = serde_json::to_value(&err).unwrap();
        assert_eq!(json["kind"], "invalidInput");
        assert_eq!(json["message"], "Invalid input: bad provider");
    }
}
