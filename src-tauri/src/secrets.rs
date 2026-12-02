//! API-key storage in the OS credential store.
//!
//! * macOS: Keychain · Windows: Credential Manager · Linux: Secret Service
//!   (GNOME Keyring / KWallet).
//! * Keys are write-only from the UI's point of view: the frontend can set,
//!   delete, and ask "is one configured?" — it can never read a key back.
//!   Rust forwards them to the Python backend over its private stdin pipe
//!   (see `sidecar.rs`); they never reach disk, env vars, or the WebView.

#[cfg(test)]
use std::{collections::HashMap, sync::Mutex};

use crate::error::{AppError, AppResult};

pub const KEYRING_SERVICE: &str = "com.interviewcopilot.app";

/// Providers that authenticate with an API key. (Ollama is local and keyless.)
pub const KEYED_PROVIDERS: &[&str] = &["openai"];

pub fn is_keyed_provider(p: &str) -> bool {
    KEYED_PROVIDERS.contains(&p)
}

pub trait SecretStore: Send + Sync {
    fn get(&self, account: &str) -> AppResult<Option<String>>;
    fn set(&self, account: &str, secret: &str) -> AppResult<()>;
    fn delete(&self, account: &str) -> AppResult<()>;
}

fn account_for(provider: &str) -> AppResult<String> {
    if !is_keyed_provider(provider) {
        return Err(AppError::InvalidInput(format!("Unsupported provider '{provider}'")));
    }
    Ok(format!("api-key:{provider}"))
}

/// High-level API-key operations on top of any `SecretStore`.
pub struct ApiKeys {
    store: Box<dyn SecretStore>,
}

impl ApiKeys {
    pub fn new(store: Box<dyn SecretStore>) -> Self {
        Self { store }
    }

    pub fn set(&self, provider: &str, key: &str) -> AppResult<()> {
        let key = key.trim();
        if key.is_empty() {
            return Err(AppError::InvalidInput("API key must not be empty".into()));
        }
        if key.len() > 4096 || key.chars().any(char::is_control) {
            return Err(AppError::InvalidInput("API key has an invalid format".into()));
        }
        self.store.set(&account_for(provider)?, key)
    }

    pub fn has(&self, provider: &str) -> AppResult<bool> {
        Ok(self.store.get(&account_for(provider)?)?.is_some())
    }

    pub fn delete(&self, provider: &str) -> AppResult<()> {
        self.store.delete(&account_for(provider)?)
    }

    /// Backend-only (forwarded to the sidecar). Deliberately not an IPC command.
    pub fn get(&self, provider: &str) -> AppResult<Option<String>> {
        self.store.get(&account_for(provider)?)
    }
}

/// Production store backed by the platform credential manager.
pub struct KeyringStore;

impl KeyringStore {
    fn entry(account: &str) -> AppResult<keyring::Entry> {
        keyring::Entry::new(KEYRING_SERVICE, account).map_err(|e| AppError::Secrets(e.to_string()))
    }
}

impl SecretStore for KeyringStore {
    fn get(&self, account: &str) -> AppResult<Option<String>> {
        match Self::entry(account)?.get_password() {
            Ok(v) => Ok(Some(v)),
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(AppError::Secrets(e.to_string())),
        }
    }

    fn set(&self, account: &str, secret: &str) -> AppResult<()> {
        Self::entry(account)?
            .set_password(secret)
            .map_err(|e| AppError::Secrets(e.to_string()))
    }

    fn delete(&self, account: &str) -> AppResult<()> {
        match Self::entry(account)?.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
            Err(e) => Err(AppError::Secrets(e.to_string())),
        }
    }
}

/// In-memory store for tests.
#[cfg(test)]
#[derive(Default)]
pub struct MemoryStore(Mutex<HashMap<String, String>>);

#[cfg(test)]
impl SecretStore for MemoryStore {
    fn get(&self, account: &str) -> AppResult<Option<String>> {
        Ok(self.0.lock().unwrap().get(account).cloned())
    }
    fn set(&self, account: &str, secret: &str) -> AppResult<()> {
        self.0.lock().unwrap().insert(account.into(), secret.into());
        Ok(())
    }
    fn delete(&self, account: &str) -> AppResult<()> {
        self.0.lock().unwrap().remove(account);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys() -> ApiKeys {
        ApiKeys::new(Box::new(MemoryStore::default()))
    }

    #[test]
    fn set_has_get_delete_roundtrip() {
        let k = keys();
        assert!(!k.has("openai").unwrap());
        k.set("openai", "  sk-test-123  ").unwrap();
        assert!(k.has("openai").unwrap());
        assert_eq!(k.get("openai").unwrap().as_deref(), Some("sk-test-123"));
        k.delete("openai").unwrap();
        assert!(!k.has("openai").unwrap());
        k.delete("openai").unwrap(); // idempotent
    }

    #[test]
    fn rejects_unknown_provider_and_bad_keys() {
        let k = keys();
        assert!(matches!(k.set("anthropic", "x"), Err(AppError::InvalidInput(_))));
        assert!(matches!(k.set("openai", "   "), Err(AppError::InvalidInput(_))));
        assert!(matches!(k.set("openai", "a\nb"), Err(AppError::InvalidInput(_))));
    }
}
