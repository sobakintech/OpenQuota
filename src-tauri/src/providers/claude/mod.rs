mod accounts;
pub mod auth;
mod client;
mod local_usage;
mod mapper;

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use chrono::{Duration, Utc};
use reqwest::StatusCode;
use thiserror::Error;

use crate::{
    models::{
        MetricDefinition, MetricSection, ProviderDefinition, ProviderLink, ProviderNotice,
        ProviderNoticeTone, ProviderSnapshot, SnapshotSource, UsagePeriodSelection,
    },
    pricing::{ModelPricing, PricingStore},
    providers::api_key::ApiKeyStore,
    storage::{ClaudeRateLimit, Storage},
};

const RATE_LIMIT_BACKOFF_MINUTES: [i64; 5] = [5, 10, 20, 40, 60];
const WEB_BASE: &str = "https://claude.ai";
const SESSION_KEY_ENVIRONMENT_NAMES: &[&str] = &["CLAUDE_SESSION_KEY"];

pub(crate) fn definition() -> ProviderDefinition {
    definition_for("claude", "Claude", true)
}

fn definition_for(id: &str, display_name: &str, fallback_enabled: bool) -> ProviderDefinition {
    let mut definition = ProviderDefinition {
        id: "claude".into(),
        display_name: display_name.into(),
        short_name: "Cl".into(),
        fallback_enabled,
        local_usage_source_note: Some("From your Claude usage history (estimated)".into()),
        links: vec![
            ProviderLink::new("Status", "https://status.anthropic.com/"),
            ProviderLink::new("Dashboard", "https://claude.ai/settings/usage"),
        ],
        metrics: vec![
            MetricDefinition::quota(
                "claude.session",
                "Session",
                "session",
                true,
                true,
                MetricSection::AlwaysVisible,
                true,
                "S",
            ),
            MetricDefinition::quota(
                "claude.weekly",
                "Weekly",
                "weekly",
                false,
                true,
                MetricSection::AlwaysVisible,
                true,
                "W",
            ),
            MetricDefinition::quota(
                "claude.sonnet",
                "Sonnet",
                "sonnet",
                false,
                false,
                MetricSection::OnDemand,
                false,
                "Sn",
            ),
            MetricDefinition::quota(
                "claude.fable",
                "Fable",
                "fable",
                false,
                false,
                MetricSection::OnDemand,
                false,
                "F",
            ),
            MetricDefinition::quota_or_value(
                "claude.extra",
                "Extra Usage",
                "extra",
                true,
                MetricSection::AlwaysVisible,
                false,
                "E",
            ),
            MetricDefinition::trend("claude.trend"),
            MetricDefinition::usage(
                "claude.today",
                "Today",
                UsagePeriodSelection::Today,
                MetricSection::OnDemand,
                "T",
            ),
            MetricDefinition::usage(
                "claude.yesterday",
                "Yesterday",
                UsagePeriodSelection::Yesterday,
                MetricSection::OnDemand,
                "Y",
            ),
            MetricDefinition::usage(
                "claude.last30",
                "Last 30 Days",
                UsagePeriodSelection::Last30Days,
                MetricSection::OnDemand,
                "M",
            ),
        ],
    };
    if id != "claude" {
        definition.id = id.into();
        for metric in &mut definition.metrics {
            if let Some(suffix) = metric.id.strip_prefix("claude.") {
                metric.id = format!("{id}.{suffix}");
            }
            metric.default_pinned = false;
        }
    }
    definition
}

use self::{
    auth::{
        api_base_and_keychain_suffix, load_candidates, ClaudeCredential,
        ClaudeCredentialGeneration, ClaudeCredentialScope,
    },
    client::{ClaudeClient, UsageEndpoint},
    local_usage::scan_local_usage,
    mapper::map_usage,
};
use crate::providers::{
    log_usage::scan_or_cached_usage, CacheIdentity, ProviderError, ProviderRefresh,
};

#[derive(Debug, Error)]
pub enum ClaudeError {
    #[error("Not logged in. Run `claude` to authenticate.")]
    NotLoggedIn,
    #[error(
        "Claude Desktop login found, but its macOS-only encrypted session cannot be reused safely. Run `claude` in a terminal and sign in once."
    )]
    DesktopAppOnly,
    #[error("Your Claude token expired. Run `claude` to sign in again.")]
    TokenExpired,
    #[error("Claude OAuth settings contain an invalid URL.")]
    InvalidOAuthUrl,
    #[error("Claude login changed during refresh. Refresh again.")]
    CredentialsChanged,
    #[error("The Claude account changed while OpenQuota was running. Restart OpenQuota to reconnect it safely.")]
    AccountChanged,
    #[error("Claude usage request failed (HTTP {0}).")]
    RequestFailed(u16),
    #[error("Claude returned an invalid usage response.")]
    InvalidResponse,
    #[error("Could not connect to Claude. Check your internet connection.")]
    ConnectionFailed,
    #[error("Local Claude usage logs could not be processed.")]
    LocalUsage,
    #[error("Claude account settings could not be loaded.")]
    AccountStore(#[from] crate::storage::StorageError),
    #[error("Claude refresh state is unavailable.")]
    RefreshStateUnavailable,
}

pub struct ClaudeProvider {
    definition: ProviderDefinition,
    credential_scope: ClaudeCredentialScope,
    account_identity: Option<String>,
    log_roots: Vec<PathBuf>,
    include_standard_logs: bool,
    include_pi: bool,
    storage: Arc<Storage>,
    pricing: Arc<PricingStore>,
    client: ClaudeClient,
    live_usage: Mutex<LiveUsageState>,
    session_key: Option<ApiKeyStore>,
    web_base: String,
    web_organization: Mutex<Option<String>>,
}

enum WebUsageOutcome {
    Snapshot(serde_json::Value),
    SessionKeyRejected,
    Unavailable,
}

#[derive(Default)]
struct LiveUsageState {
    credential_fingerprint: Option<[u8; 32]>,
    last_good: Option<ProviderSnapshot>,
    rate_limit: Option<ClaudeRateLimit>,
}

struct ClaudeRuntimeConfig {
    definition: ProviderDefinition,
    credential_scope: ClaudeCredentialScope,
    account_identity: Option<String>,
    log_roots: Vec<PathBuf>,
    include_standard_logs: bool,
    include_pi: bool,
}

pub(crate) fn runtimes(
    storage: Arc<Storage>,
    pricing: Arc<PricingStore>,
) -> Result<Vec<Arc<dyn crate::providers::UsageProvider>>, ClaudeError> {
    let discovery = accounts::discover(&storage)?;
    let client = ClaudeClient::new()?;
    Ok(runtime_configs(discovery)
        .into_iter()
        .map(|config| {
            Arc::new(ClaudeProvider::new_scoped(
                config,
                storage.clone(),
                pricing.clone(),
                client.clone(),
            )) as Arc<dyn crate::providers::UsageProvider>
        })
        .collect())
}

fn runtime_configs(discovery: accounts::ClaudeAccountDiscovery) -> Vec<ClaudeRuntimeConfig> {
    let mut configs = Vec::new();
    // A bare-ID account that moved to a config dir is still the `claude` card, so it replaces the
    // empty default-login placeholder instead of colliding with a second runtime of the same ID.
    let has_bare_scoped_account = discovery
        .accounts
        .iter()
        .any(|account| account.id == "claude");
    if let Some(account) = discovery.default_account {
        configs.push(ClaudeRuntimeConfig {
            definition: definition_for(&account.id, &account.display_name, true),
            credential_scope: ClaudeCredentialScope::Standard,
            account_identity: Some(account.identity),
            log_roots: account.log_roots,
            include_standard_logs: true,
            include_pi: true,
        });
    } else if !has_bare_scoped_account {
        configs.push(ClaudeRuntimeConfig {
            definition: definition(),
            credential_scope: ClaudeCredentialScope::Standard,
            account_identity: None,
            log_roots: Vec::new(),
            include_standard_logs: true,
            include_pi: true,
        });
    }
    for account in discovery.accounts {
        configs.push(ClaudeRuntimeConfig {
            definition: definition_for(&account.id, &account.display_name, false),
            credential_scope: account.credential_scope,
            account_identity: Some(account.identity),
            log_roots: account.log_roots,
            include_standard_logs: false,
            include_pi: false,
        });
    }
    configs
}

impl ClaudeProvider {
    fn new_scoped(
        config: ClaudeRuntimeConfig,
        storage: Arc<Storage>,
        pricing: Arc<PricingStore>,
        client: ClaudeClient,
    ) -> Self {
        let rate_limit = config.account_identity.as_deref().and_then(|identity| {
            storage
                .load_claude_rate_limit(identity)
                .unwrap_or_else(|_| {
                    crate::app_warn!("cache", "Claude rate limit could not be read");
                    None
                })
        });
        let environment_names: &[&str] = if config.definition.id == "claude" {
            SESSION_KEY_ENVIRONMENT_NAMES
        } else {
            &[]
        };
        // Tests opt in explicitly so they never read a real saved key.
        let session_key = (!cfg!(test))
            .then(|| ApiKeyStore::new_with_sources(&config.definition.id, environment_names, &[]));
        Self {
            definition: config.definition,
            credential_scope: config.credential_scope,
            account_identity: config.account_identity,
            log_roots: config.log_roots,
            include_standard_logs: config.include_standard_logs,
            include_pi: config.include_pi,
            storage,
            pricing,
            client,
            live_usage: Mutex::new(LiveUsageState {
                rate_limit,
                ..LiveUsageState::default()
            }),
            session_key,
            web_base: WEB_BASE.into(),
            web_organization: Mutex::new(None),
        }
    }

    #[cfg(test)]
    fn with_session_key(mut self, session_key: ApiKeyStore, web_base: String) -> Self {
        self.session_key = Some(session_key);
        self.web_base = web_base;
        self
    }

    fn provider_id(&self) -> &str {
        &self.definition.id
    }

    fn refresh_inner(&self) -> Result<ProviderRefresh, ClaudeError> {
        let (base, _) = api_base_and_keychain_suffix();
        let endpoint = UsageEndpoint::from_base(&base)?;
        self.refresh_inner_with_endpoint(&endpoint)
    }

    fn refresh_inner_with_endpoint(
        &self,
        endpoint: &UsageEndpoint,
    ) -> Result<ProviderRefresh, ClaudeError> {
        let mut credential_reloads_remaining = 1;
        loop {
            let result = self.refresh_inner_once(endpoint);
            self.ensure_account_identity_current()?;
            match result {
                Err(ClaudeError::CredentialsChanged) if credential_reloads_remaining > 0 => {
                    credential_reloads_remaining -= 1;
                    crate::app_info!(
                        "auth:claude",
                        "credential source changed during refresh; reloading current login"
                    );
                }
                result => return result,
            }
        }
    }

    fn refresh_inner_once(&self, endpoint: &UsageEndpoint) -> Result<ProviderRefresh, ClaudeError> {
        self.ensure_account_identity_current()?;
        let candidates = load_candidates(&self.credential_scope);
        if candidates.is_empty() {
            crate::app_info!("auth:claude", "no reusable CLI credentials found");
            return Err(
                if matches!(self.credential_scope, ClaudeCredentialScope::Standard)
                    && auth::has_desktop_app_data()
                {
                    ClaudeError::DesktopAppOnly
                } else {
                    ClaudeError::NotLoggedIn
                },
            );
        }
        crate::app_debug!(
            "auth:claude",
            "credential candidates loaded ({})",
            candidates.len()
        );
        let now = Utc::now();
        let pricing = self.pricing.current();
        let credential_generation = ClaudeCredentialGeneration::from_candidates(&candidates);
        let mut last_auth_error = None;
        for credential in candidates {
            match self.refresh_candidate(
                &credential,
                endpoint,
                now,
                &pricing,
                &credential_generation,
            ) {
                Ok(snapshot) => return Ok(snapshot),
                Err(error @ ClaudeError::TokenExpired) => {
                    last_auth_error = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        Err(last_auth_error.unwrap_or(ClaudeError::NotLoggedIn))
    }

    fn ensure_account_identity_current(&self) -> Result<(), ClaudeError> {
        let Some(expected) = self.account_identity.as_deref() else {
            return Ok(());
        };
        (accounts::identity_for_scope(&self.credential_scope).as_deref() == Some(expected))
            .then_some(())
            .ok_or(ClaudeError::AccountChanged)
    }

    fn refresh_candidate(
        &self,
        credential: &ClaudeCredential,
        endpoint: &UsageEndpoint,
        now: chrono::DateTime<Utc>,
        pricing: &ModelPricing,
        credential_generation: &ClaudeCredentialGeneration,
    ) -> Result<ProviderRefresh, ClaudeError> {
        let mut warnings = Vec::new();
        let usage = scan_or_cached_usage(
            &self.storage,
            self.provider_id(),
            crate::providers::UsageProvider::cache_identity(self),
            "Claude",
            || {
                scan_local_usage(
                    &self.storage,
                    now,
                    pricing,
                    self.provider_id(),
                    &self.log_roots,
                    self.include_standard_logs,
                    self.include_pi,
                )
            },
            &mut warnings,
        );

        let mut live_usage = self
            .live_usage
            .lock()
            .map_err(|_| ClaudeError::RefreshStateUnavailable)?;
        if self.account_identity.is_none() {
            // With no account identity, reuse in-memory values only for the same credential.
            let fingerprint = credential.fingerprint();
            if live_usage.credential_fingerprint != Some(fingerprint) {
                *live_usage = LiveUsageState {
                    credential_fingerprint: Some(fingerprint),
                    ..LiveUsageState::default()
                };
            }
        }

        let local = self.local_snapshot(credential, usage, warnings, now);
        let mut web_notice = None;
        if let Some(session_key) = self.load_session_key() {
            match self.fetch_web_usage(session_key.as_str()) {
                WebUsageOutcome::Snapshot(body) => {
                    match map_usage(StatusCode::OK, &body, &credential.oauth) {
                        Ok(mapped) => {
                            let snapshot = ProviderSnapshot {
                                plan: mapped.plan,
                                quotas: mapped.quotas,
                                value_metrics: mapped.value_metrics,
                                refreshed_at: Utc::now(),
                                ..local
                            };
                            live_usage.last_good = Some(snapshot.clone());
                            return Ok(self.provider_refresh(snapshot, SnapshotSource::Live));
                        }
                        Err(_) => crate::app_warn!(
                            "auth:claude",
                            "claude.ai usage response could not be mapped; using Claude Code limits"
                        ),
                    }
                }
                WebUsageOutcome::SessionKeyRejected => web_notice = Some(session_key_notice()),
                WebUsageOutcome::Unavailable => {}
            }
        }
        let mut refresh = self.refresh_oauth(
            credential,
            endpoint,
            credential_generation,
            &mut live_usage,
            local,
            now,
        )?;
        if let Some(notice) = web_notice {
            refresh.snapshot.notices.insert(0, notice);
        }
        Ok(refresh)
    }

    fn refresh_oauth(
        &self,
        credential: &ClaudeCredential,
        endpoint: &UsageEndpoint,
        credential_generation: &ClaudeCredentialGeneration,
        live_usage: &mut LiveUsageState,
        mut local: ProviderSnapshot,
        now: chrono::DateTime<Utc>,
    ) -> Result<ProviderRefresh, ClaudeError> {
        if let Some(limit) = live_usage.rate_limit.filter(|limit| now < limit.retry_at) {
            return Ok(self.paused_refresh(live_usage, local, now, limit.retry_at));
        }
        if !credential.has_profile_scope() {
            if !credential.inference_only {
                local.warnings.push(
                    "Re-login for live usage. Run `claude` and sign in again to restore subscription limits."
                        .into(),
                );
            }
            return Ok(self.provider_refresh(local, SnapshotSource::Live));
        }

        let token = credential.access_token().ok_or(ClaudeError::NotLoggedIn)?;
        let (status, body, retry_after) = self.client.fetch_usage(token, endpoint)?;
        if status == StatusCode::TOO_MANY_REQUESTS && self.account_identity.is_some() {
            self.ensure_account_identity_current()?;
        } else if auth::credential_generation(&self.credential_scope) != *credential_generation {
            return Err(ClaudeError::CredentialsChanged);
        }

        let now = Utc::now();
        if status == StatusCode::TOO_MANY_REQUESTS {
            let limit = next_rate_limit(now, retry_after, live_usage.rate_limit);
            live_usage.rate_limit = Some(limit);
            if let Some(identity) = self.account_identity.as_deref() {
                if self
                    .storage
                    .save_claude_rate_limit(identity, limit)
                    .is_err()
                {
                    crate::app_warn!("cache", "Claude rate limit could not be saved");
                }
            }
            return Ok(self.paused_refresh(live_usage, local, now, limit.retry_at));
        }

        let mapped = map_usage(status, &body, &credential.oauth)?;
        let snapshot = ProviderSnapshot {
            plan: mapped.plan,
            quotas: mapped.quotas,
            value_metrics: mapped.value_metrics,
            refreshed_at: now,
            ..local
        };
        live_usage.last_good = Some(snapshot.clone());
        if live_usage.rate_limit.take().is_some() {
            if let Some(identity) = self.account_identity.as_deref() {
                if self
                    .storage
                    .clear_expired_claude_rate_limit(identity, now)
                    .is_err()
                {
                    crate::app_warn!("cache", "Claude retry time could not be cleared");
                }
            }
        }
        Ok(self.provider_refresh(snapshot, SnapshotSource::Live))
    }

    fn load_session_key(&self) -> Option<crate::providers::api_key::SecretString> {
        match self.session_key.as_ref()?.load() {
            Ok(value) => value,
            Err(error) => {
                crate::app_warn!(
                    "auth:claude",
                    "claude.ai session key could not be read ({error})"
                );
                None
            }
        }
    }

    fn fetch_web_usage(&self, session_key: &str) -> WebUsageOutcome {
        let Some(organization) = self.web_organization(session_key) else {
            return WebUsageOutcome::Unavailable;
        };
        match self
            .client
            .fetch_web_usage(&self.web_base, session_key, &organization)
        {
            Ok((status, body, _)) if status.is_success() => {
                if ["five_hour", "seven_day"]
                    .iter()
                    .any(|window| body.get(window).is_some_and(|value| value.is_object()))
                {
                    WebUsageOutcome::Snapshot(body)
                } else {
                    crate::app_warn!(
                        "auth:claude",
                        "claude.ai usage response has no usage windows; using Claude Code limits"
                    );
                    WebUsageOutcome::Unavailable
                }
            }
            Ok((status, _, _))
                if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) =>
            {
                crate::app_warn!(
                    "auth:claude",
                    "claude.ai rejected the session key (HTTP {})",
                    status.as_u16()
                );
                if let Ok(mut cached) = self.web_organization.lock() {
                    *cached = None;
                }
                WebUsageOutcome::SessionKeyRejected
            }
            Ok((status, _, retry_after)) => {
                crate::app_warn!(
                    "auth:claude",
                    "claude.ai usage HTTP {} (retry-after {:?}); using Claude Code limits",
                    status.as_u16(),
                    retry_after
                );
                WebUsageOutcome::Unavailable
            }
            Err(_) => WebUsageOutcome::Unavailable,
        }
    }

    fn web_organization(&self, session_key: &str) -> Option<String> {
        if let Some(organization) = accounts::organization_for_scope(&self.credential_scope) {
            return Some(organization);
        }
        if let Some(cached) = self
            .web_organization
            .lock()
            .ok()
            .and_then(|value| value.clone())
        {
            return Some(cached);
        }
        let (status, body, _) = self
            .client
            .fetch_web_organizations(&self.web_base, session_key)
            .ok()?;
        if !status.is_success() {
            crate::app_warn!(
                "auth:claude",
                "claude.ai organizations HTTP {}",
                status.as_u16()
            );
            return None;
        }
        let organization = body
            .as_array()?
            .iter()
            .find_map(|organization| organization.get("uuid")?.as_str())?
            .to_ascii_lowercase();
        if let Ok(mut cached) = self.web_organization.lock() {
            *cached = Some(organization.clone());
        }
        Some(organization)
    }

    fn local_snapshot(
        &self,
        credential: &ClaudeCredential,
        usage: crate::models::UsageHistory,
        warnings: Vec<String>,
        now: chrono::DateTime<Utc>,
    ) -> ProviderSnapshot {
        ProviderSnapshot {
            provider_id: self.provider_id().into(),
            plan: plan_name(credential),
            quotas: Vec::new(),
            value_metrics: Vec::new(),
            status_metrics: Vec::new(),
            notices: Vec::new(),
            usage,
            warnings,
            refreshed_at: now,
        }
    }

    fn provider_refresh(
        &self,
        snapshot: ProviderSnapshot,
        source: SnapshotSource,
    ) -> ProviderRefresh {
        ProviderRefresh {
            snapshot,
            source,
            cache_identity: self.account_identity.clone(),
            account: None,
        }
    }

    fn paused_refresh(
        &self,
        live_usage: &mut LiveUsageState,
        local: ProviderSnapshot,
        now: chrono::DateTime<Utc>,
        retry_at: chrono::DateTime<Utc>,
    ) -> ProviderRefresh {
        if live_usage.last_good.is_none() {
            if let Some(identity) = self.account_identity.as_deref() {
                live_usage.last_good = self
                    .storage
                    .load_snapshot_for_identity(
                        self.provider_id(),
                        CacheIdentity::Resolved(identity),
                    )
                    .unwrap_or_else(|_| {
                        crate::app_warn!("cache", "Claude saved quotas could not be read");
                        None
                    })
                    .filter(|snapshot| {
                        !snapshot.quotas.is_empty() || !snapshot.value_metrics.is_empty()
                    });
            }
        }
        let mut snapshot = match live_usage.last_good.clone() {
            Some(mut saved) => {
                saved.usage = local.usage;
                saved.warnings = local.warnings;
                saved
            }
            None => local,
        };
        let showing_stale_limits =
            !snapshot.quotas.is_empty() || !snapshot.value_metrics.is_empty();
        let retry_seconds = retry_at
            .signed_duration_since(now)
            .num_milliseconds()
            .max(1) as u64;
        snapshot.notices = vec![rate_limit_notice(
            retry_seconds.div_ceil(1000),
            showing_stale_limits,
        )];
        self.provider_refresh(snapshot, SnapshotSource::Cache)
    }
}

fn next_rate_limit(
    now: chrono::DateTime<Utc>,
    retry_after: Option<u64>,
    previous: Option<ClaudeRateLimit>,
) -> ClaudeRateLimit {
    let index = previous
        .map_or(0, |limit| usize::from(limit.consecutive_limits))
        .min(RATE_LIMIT_BACKOFF_MINUTES.len() - 1);
    let minimum_retry_at = now + Duration::minutes(RATE_LIMIT_BACKOFF_MINUTES[index]);
    let retry_at = retry_after
        .and_then(|seconds| i64::try_from(seconds).ok())
        .and_then(Duration::try_seconds)
        .and_then(|wait| now.checked_add_signed(wait))
        .map_or(minimum_retry_at, |server| server.max(minimum_retry_at));
    ClaudeRateLimit {
        retry_at,
        consecutive_limits: (index + 1) as u8,
    }
}

fn session_key_notice() -> ProviderNotice {
    ProviderNotice {
        id: "sessionKeyRejected".into(),
        title: "claude.ai session key expired".into(),
        message: "Paste a new sessionKey in Customize · Using Claude Code limits meanwhile".into(),
        tone: ProviderNoticeTone::Warning,
    }
}

fn rate_limit_notice(retry_seconds: u64, showing_stale_limits: bool) -> ProviderNotice {
    let retry = format!("Retrying in about {}", retry_minutes(retry_seconds));
    ProviderNotice {
        id: "rateLimited".into(),
        title: "Live usage paused".into(),
        message: if showing_stale_limits {
            format!("Showing the last successful limits · {retry}")
        } else {
            retry
        },
        tone: ProviderNoticeTone::Warning,
    }
}

fn retry_minutes(retry_seconds: u64) -> String {
    let minutes = retry_seconds.div_ceil(60);
    format!(
        "{minutes} {}",
        if minutes == 1 { "minute" } else { "minutes" }
    )
}

fn plan_name(credential: &ClaudeCredential) -> Option<String> {
    credential.oauth.subscription_type.as_ref().map(|value| {
        let mut chars = value.chars();
        chars
            .next()
            .map(|first| first.to_uppercase().collect::<String>() + chars.as_str())
            .unwrap_or_default()
    })
}

impl crate::providers::UsageProvider for ClaudeProvider {
    fn definition(&self) -> ProviderDefinition {
        self.definition.clone()
    }

    fn has_local_credentials(&self) -> bool {
        auth::has_local_credentials(&self.credential_scope)
    }

    fn can_reuse_saved_snapshot(&self, snapshot: &ProviderSnapshot) -> bool {
        self.account_identity.is_some()
            && snapshot.notices.is_empty()
            && (!snapshot.quotas.is_empty() || !snapshot.value_metrics.is_empty())
            && self
                .live_usage
                .lock()
                .is_ok_and(|state| state.rate_limit.is_none())
    }

    fn joins_active_refresh(&self) -> bool {
        true
    }

    fn cache_identity(&self) -> CacheIdentity<'_> {
        self.account_identity
            .as_deref()
            .map(CacheIdentity::Resolved)
            .unwrap_or(CacheIdentity::Unavailable)
    }

    fn supports_account_names(&self) -> bool {
        true
    }

    fn account_identity(&self) -> Option<&str> {
        self.account_identity.as_deref()
    }

    fn supports_api_key_configuration(&self) -> bool {
        self.session_key.is_some()
    }

    fn api_key_status(&self) -> Option<Result<crate::models::ApiKeyStatus, ProviderError>> {
        Some(
            self.session_key
                .as_ref()?
                .status()
                .map_err(session_key_storage_error),
        )
    }

    fn save_api_key(&self, value: &str) -> Result<(), ProviderError> {
        self.session_key
            .as_ref()
            .ok_or_else(|| session_key_storage_error("unavailable"))?
            .save(value)
            .map_err(session_key_storage_error)
    }

    fn delete_api_key(&self) -> Result<(), ProviderError> {
        self.session_key
            .as_ref()
            .ok_or_else(|| session_key_storage_error("unavailable"))?
            .delete()
            .map_err(session_key_storage_error)
    }

    fn refresh(&self) -> Result<ProviderSnapshot, ProviderError> {
        self.refresh_for_service().map(|refresh| refresh.snapshot)
    }

    fn refresh_for_service(&self) -> Result<ProviderRefresh, ProviderError> {
        self.refresh_inner().map_err(provider_error)
    }
}

fn session_key_storage_error(error: impl std::fmt::Display) -> ProviderError {
    crate::app_warn!(
        "auth:claude",
        "claude.ai session key storage failed ({error})"
    );
    ProviderError::new(
        crate::models::ProviderErrorKind::CredentialStorage,
        "The claude.ai session key could not be accessed in secure storage.",
    )
}

fn provider_error(error: ClaudeError) -> ProviderError {
    use crate::models::ProviderErrorKind as Kind;

    let kind = match error {
        ClaudeError::NotLoggedIn
        | ClaudeError::DesktopAppOnly
        | ClaudeError::TokenExpired
        | ClaudeError::CredentialsChanged
        | ClaudeError::AccountChanged => Kind::Authentication,
        ClaudeError::InvalidOAuthUrl | ClaudeError::InvalidResponse => Kind::InvalidResponse,
        ClaudeError::RequestFailed(429) => Kind::RateLimited,
        ClaudeError::RequestFailed(_) | ClaudeError::ConnectionFailed => Kind::Network,
        ClaudeError::LocalUsage => Kind::LocalData,
        ClaudeError::AccountStore(_) | ClaudeError::RefreshStateUnavailable => Kind::Internal,
    };
    let account_changed = matches!(error, ClaudeError::AccountChanged);
    let error = ProviderError::from_display(kind, error);
    if account_changed {
        error.without_snapshot()
    } else {
        error
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{Read, Write},
        net::TcpListener,
        sync::{mpsc, Arc, Mutex},
        thread,
        time::Duration as StdDuration,
    };

    use chrono::{Duration, Utc};
    use tempfile::tempdir;

    use crate::{
        models::{ProviderNoticeTone, ProviderSnapshot, ProviderViewState, SnapshotSource},
        pricing::PricingStore,
        providers::{
            api_key::{ApiKeyStore, EnvironmentReader, SecretBackend, SecretBytes},
            test_http, CacheIdentity, ProviderError, ProviderRefresh, ProviderRegistry,
            UsageProvider,
        },
        service::ProviderService,
        storage::Storage,
    };

    use super::{
        accounts::{self, ClaudeAccount, ClaudeAccountDiscovery},
        auth::ClaudeCredentialScope,
        client::{ClaudeClient, UsageEndpoint},
        definition, definition_for, next_rate_limit, provider_error, rate_limit_notice,
        runtime_configs, ClaudeError, ClaudeProvider, ClaudeRuntimeConfig,
    };

    fn credential_json(access: &str, refresh: &str, plan: &str) -> String {
        format!(
            r#"{{"claudeAiOauth":{{"accessToken":"{access}","refreshToken":"{refresh}","expiresAt":1,"subscriptionType":"{plan}","scopes":["user:profile"],"otherField":"kept"}},"mcpOAuth":{{"other":"kept"}}}}"#
        )
    }

    fn write_http_response(stream: &mut impl Write, utilization: u8) {
        let body = format!(
            r#"{{"five_hour":{{"utilization":{utilization},"resets_at":"2099-01-01T00:00:00Z"}}}}"#
        );
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    }

    #[test]
    fn account_definition_has_isolated_provider_and_metric_ids() {
        let definition = definition_for("claude@1234abcd", "Claude — Work", false);

        assert_eq!(definition.id, "claude@1234abcd");
        assert_eq!(definition.display_name, "Claude — Work");
        assert!(!definition.fallback_enabled);
        assert!(definition
            .metrics
            .iter()
            .all(|metric| metric.id.starts_with("claude@1234abcd.")));
        assert!(definition
            .metrics
            .iter()
            .all(|metric| !metric.default_pinned));
    }

    #[test]
    fn bare_account_in_a_config_dir_replaces_the_empty_default_placeholder() {
        let configs = runtime_configs(ClaudeAccountDiscovery {
            default_account: None,
            accounts: vec![ClaudeAccount {
                id: "claude".into(),
                display_name: "Claude".into(),
                label: Some("Personal".into()),
                identity: "identity-a".into(),
                credential_scope: ClaudeCredentialScope::ConfigDir {
                    path: "account-a".into(),
                    keychain_literal: "account-a".into(),
                },
                log_roots: vec!["account-a".into()],
            }],
        });

        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].definition.id, "claude");
        assert!(matches!(
            &configs[0].credential_scope,
            ClaudeCredentialScope::ConfigDir { .. }
        ));
        assert!(!configs[0].include_standard_logs);
        assert!(!configs[0].include_pi);
    }

    #[test]
    fn swapped_accounts_keep_their_ids_while_sources_change() {
        let configs = runtime_configs(ClaudeAccountDiscovery {
            default_account: Some(ClaudeAccount {
                id: "claude@1234abcd".into(),
                display_name: "Claude — Work".into(),
                label: Some("Work".into()),
                identity: "identity-b".into(),
                credential_scope: ClaudeCredentialScope::Standard,
                log_roots: Vec::new(),
            }),
            accounts: vec![ClaudeAccount {
                id: "claude".into(),
                display_name: "Claude".into(),
                label: Some("Personal".into()),
                identity: "identity-a".into(),
                credential_scope: ClaudeCredentialScope::ConfigDir {
                    path: "account-a".into(),
                    keychain_literal: "account-a".into(),
                },
                log_roots: vec!["account-a".into()],
            }],
        });

        assert_eq!(
            configs
                .iter()
                .map(|config| config.definition.id.as_str())
                .collect::<Vec<_>>(),
            ["claude@1234abcd", "claude"]
        );
        assert!(matches!(
            &configs[0].credential_scope,
            ClaudeCredentialScope::Standard
        ));
        assert!(matches!(
            &configs[1].credential_scope,
            ClaudeCredentialScope::ConfigDir { .. }
        ));
    }

    #[test]
    fn rate_limit_notice_distinguishes_empty_and_stale_live_usage() {
        let empty = rate_limit_notice(301, false);
        assert_eq!(empty.title, "Live usage paused");
        assert_eq!(empty.message, "Retrying in about 6 minutes");
        assert_eq!(empty.tone, ProviderNoticeTone::Warning);

        let stale = rate_limit_notice(60, true);
        assert_eq!(
            stale.message,
            "Showing the last successful limits · Retrying in about 1 minute"
        );
    }

    struct ClaudeAtEndpoint {
        runtime: ClaudeProvider,
        endpoint: UsageEndpoint,
    }

    impl UsageProvider for ClaudeAtEndpoint {
        fn definition(&self) -> crate::models::ProviderDefinition {
            self.runtime.definition()
        }

        fn has_local_credentials(&self) -> bool {
            self.runtime.has_local_credentials()
        }

        fn cache_identity(&self) -> CacheIdentity<'_> {
            self.runtime.cache_identity()
        }

        fn can_reuse_saved_snapshot(&self, snapshot: &ProviderSnapshot) -> bool {
            self.runtime.can_reuse_saved_snapshot(snapshot)
        }

        fn refresh(&self) -> Result<ProviderSnapshot, ProviderError> {
            self.refresh_for_service().map(|refresh| refresh.snapshot)
        }

        fn refresh_for_service(&self) -> Result<ProviderRefresh, ProviderError> {
            self.runtime
                .refresh_inner_with_endpoint(&self.endpoint)
                .map_err(provider_error)
        }
    }

    fn test_service(
        scope: &ClaudeCredentialScope,
        storage: &Arc<Storage>,
        pricing: &Arc<PricingStore>,
        base: &str,
    ) -> Arc<ProviderService> {
        let runtime = ClaudeProvider::new_scoped(
            ClaudeRuntimeConfig {
                definition: definition(),
                credential_scope: scope.clone(),
                account_identity: accounts::identity_for_scope(scope),
                log_roots: Vec::new(),
                include_standard_logs: false,
                include_pi: false,
            },
            storage.clone(),
            pricing.clone(),
            ClaudeClient::new().unwrap(),
        );
        let provider = Arc::new(ClaudeAtEndpoint {
            runtime,
            endpoint: UsageEndpoint::from_base(base).unwrap(),
        });
        Arc::new(ProviderService::new(
            Arc::new(ProviderRegistry::new(vec![provider]).unwrap()),
            storage.clone(),
        ))
    }

    fn refresh(service: &Arc<ProviderService>, force: bool) -> ProviderViewState {
        tauri::async_runtime::block_on(service.refresh("claude", force))
    }

    #[test]
    fn claude_rate_limit_preserves_saved_quota_and_waits_across_launches() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let credential_path = root.join(".credentials.json");
        let identity_path = root.join(".claude.json");
        fs::write(
            &credential_path,
            credential_json("access-a", "refresh-a", "max"),
        )
        .unwrap();
        fs::write(
            &identity_path,
            r#"{"oauthAccount":{"accountUuid":"a","organizationUuid":"org"}}"#,
        )
        .unwrap();
        let scope = ClaudeCredentialScope::ConfigDir {
            path: root.to_path_buf(),
            keychain_literal: root.to_string_lossy().into_owned(),
        };
        let identity = accounts::identity_for_scope(&scope).unwrap();
        let database = root.join("openquota.db");
        let storage = Arc::new(Storage::open(&database).unwrap());
        let pricing = Arc::new(PricingStore::new(root.join("pricing")).unwrap());

        let first = test_http::serve_once(
            200,
            &[],
            r#"{"seven_day":{"utilization":25,"resets_at":"2099-01-01T00:00:00Z"}}"#,
        );
        let good = refresh(&test_service(&scope, &storage, &pricing, &first), true)
            .snapshot
            .unwrap();
        assert_eq!(good.quotas[0].used_percent, 25.0);

        let limited = test_http::serve_once(429, &[("Retry-After", "2820")], "Too Many Requests");
        let service = test_service(&scope, &storage, &pricing, &limited);
        let cached = refresh(&service, false);
        assert_eq!(cached.source, SnapshotSource::Cache);
        assert!(!cached.stale);
        assert_eq!(cached.snapshot.as_ref(), Some(&good));
        let paused = refresh(&service, true);
        assert_eq!(paused.source, SnapshotSource::Cache);
        assert!(service.state().providers["claude"].stale);
        let retained = paused.snapshot.unwrap();
        assert_eq!(retained.quotas, good.quotas);
        assert_eq!(retained.refreshed_at, good.refreshed_at);
        assert!(retained.notices[0].message.contains("47 minutes"));
        let rate_limit = storage.load_claude_rate_limit(&identity).unwrap().unwrap();
        assert_eq!(rate_limit.consecutive_limits, 1);
        let persisted = storage
            .load_snapshot_for_identity("claude", CacheIdentity::Resolved(&identity))
            .unwrap()
            .unwrap();
        assert_eq!(persisted, good);

        fs::write(
            &credential_path,
            credential_json("access-a-new", "refresh-a-new", "max"),
        )
        .unwrap();
        let rotated = refresh(&service, true);
        assert!(rotated.error.is_none());
        assert_eq!(rotated.snapshot.unwrap().quotas, good.quotas);
        drop(service);
        drop(storage);

        let storage = Arc::new(Storage::open(&database).unwrap());
        let listening = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listening.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listening.local_addr().unwrap());
        let restarted = test_service(&scope, &storage, &pricing, &base);
        for force in [false, true] {
            let paused = refresh(&restarted, force);
            assert_eq!(paused.source, SnapshotSource::Cache);
            assert_eq!(paused.snapshot.unwrap().quotas, good.quotas);
        }
        assert_eq!(
            listening.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        assert_eq!(
            storage.load_claude_rate_limit(&identity).unwrap(),
            Some(rate_limit)
        );

        fs::write(
            &identity_path,
            r#"{"oauthAccount":{"accountUuid":"b","organizationUuid":"org"}}"#,
        )
        .unwrap();
        fs::write(
            &credential_path,
            credential_json("access-b", "refresh-b", "max"),
        )
        .unwrap();
        let switched = refresh(&restarted, true);
        assert!(switched.snapshot.is_none());
        assert_eq!(switched.source, SnapshotSource::None);
        let identity_b = accounts::identity_for_scope(&scope).unwrap();
        assert_eq!(storage.load_claude_rate_limit(&identity_b).unwrap(), None);
        let second_limit = test_http::serve_once(429, &[("Retry-After", "60")], "{}");
        let second_account = test_service(&scope, &storage, &pricing, &second_limit);
        assert!(second_account.state().providers["claude"]
            .snapshot
            .is_none());
        let first_read_b = refresh(&second_account, false);
        assert!(first_read_b.error.is_none());
        assert!(!first_read_b.stale);
        assert!(first_read_b.snapshot.unwrap().quotas.is_empty());
        let rate_limit_b = storage
            .load_claude_rate_limit(&identity_b)
            .unwrap()
            .unwrap();
        assert!(rate_limit_b.retry_at < rate_limit.retry_at);
        assert_eq!(
            storage.load_claude_rate_limit(&identity).unwrap(),
            Some(rate_limit)
        );

        // Expire the persisted deadline for account A without making the test sleep.
        drop(second_account);
        drop(restarted);
        let connection = rusqlite::Connection::open(&database).unwrap();
        let expire_wait = || {
            connection
                .execute(
                    "UPDATE claude_rate_limits SET retry_at_ms = ?1 WHERE identity_key = ?2",
                    rusqlite::params![
                        (Utc::now() - Duration::seconds(1)).timestamp_millis(),
                        identity
                    ],
                )
                .unwrap();
        };
        expire_wait();
        fs::write(
            &identity_path,
            r#"{"oauthAccount":{"accountUuid":"a","organizationUuid":"org"}}"#,
        )
        .unwrap();
        fs::write(
            &credential_path,
            credential_json("access-a-new", "refresh-a-new", "max"),
        )
        .unwrap();
        let still_limited = test_http::serve_once(429, &[], "{}");
        let service = test_service(&scope, &storage, &pricing, &still_limited);
        let paused_again = refresh(&service, false).snapshot.unwrap();
        assert_eq!(paused_again.quotas, good.quotas);
        assert!(paused_again.notices[0].message.contains("10 minutes"));
        let rate_limit = storage.load_claude_rate_limit(&identity).unwrap().unwrap();
        assert_eq!(rate_limit.consecutive_limits, 2);

        expire_wait();
        let recovered = test_http::serve_once(
            200,
            &[],
            r#"{"seven_day":{"utilization":32,"resets_at":"2099-01-01T00:00:00Z"}}"#,
        );
        let service = test_service(&scope, &storage, &pricing, &recovered);
        let live = refresh(&service, false);
        assert_eq!(live.source, SnapshotSource::Live);
        assert!(!live.stale);
        let snapshot = live.snapshot.unwrap();
        assert_eq!(snapshot.quotas[0].used_percent, 32.0);
        assert!(snapshot.notices.is_empty());
        assert!(snapshot.refreshed_at > good.refreshed_at);
        assert!(storage.load_claude_rate_limit(&identity).unwrap().is_none());
    }

    #[test]
    fn rate_limit_backoff_grows_and_respects_longer_server_waits() {
        let now = Utc::now();
        let mut previous = None;
        for minutes in [5, 10, 20, 40, 60, 60] {
            let limit = next_rate_limit(now, Some(60), previous);
            assert_eq!(limit.retry_at, now + Duration::minutes(minutes));
            previous = Some(limit);
        }
        assert_eq!(
            next_rate_limit(now, Some(5400), previous).retry_at,
            now + Duration::minutes(90)
        );
        for header in [Some(0), Some(u64::MAX)] {
            assert_eq!(
                next_rate_limit(now, header, None).retry_at,
                now + Duration::minutes(5)
            );
        }
    }

    #[test]
    fn login_changed_during_usage_request_is_not_published_under_the_old_card() {
        let directory = tempdir().unwrap();
        let account_root = directory.path().join("account");
        fs::create_dir_all(&account_root).unwrap();
        let credential_path = account_root.join(".credentials.json");
        let identity_path = account_root.join(".claude.json");
        fs::write(
            &credential_path,
            credential_json("account-a", "refresh-a", "pro"),
        )
        .unwrap();
        fs::write(
            &identity_path,
            r#"{"oauthAccount":{"accountUuid":"account-a"}}"#,
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (first_request_tx, first_request_rx) = mpsc::sync_channel(0);
        let (first_response_tx, first_response_rx) = mpsc::sync_channel(0);
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut bytes = [0_u8; 4096];
            let length = stream.read(&mut bytes).unwrap();
            let request = String::from_utf8_lossy(&bytes[..length]);
            let authorization = request
                .lines()
                .find(|line| line.to_ascii_lowercase().starts_with("authorization:"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, value)| value.trim().to_owned())
                .unwrap();
            first_request_tx.send(()).unwrap();
            first_response_rx.recv().unwrap();
            write_http_response(&mut stream, 25);
            authorization
        });

        let storage = Arc::new(Storage::open(&directory.path().join("openquota.db")).unwrap());
        let pricing = Arc::new(PricingStore::new(directory.path().join("pricing")).unwrap());
        let credential_scope = ClaudeCredentialScope::ConfigDir {
            path: account_root.clone(),
            keychain_literal: account_root.to_string_lossy().into_owned(),
        };
        let provider = Arc::new(ClaudeProvider::new_scoped(
            ClaudeRuntimeConfig {
                definition: definition(),
                account_identity: accounts::identity_for_scope(&credential_scope),
                credential_scope,
                log_roots: vec![account_root],
                include_standard_logs: false,
                include_pi: false,
            },
            storage,
            pricing,
            ClaudeClient::new().unwrap(),
        ));
        let endpoint = UsageEndpoint::from_base(&base).unwrap();
        let refresh = thread::spawn(move || provider.refresh_inner_with_endpoint(&endpoint));

        first_request_rx
            .recv_timeout(StdDuration::from_secs(2))
            .unwrap();
        fs::write(
            &credential_path,
            credential_json("account-b", "refresh-b", "max"),
        )
        .unwrap();
        fs::write(
            &identity_path,
            r#"{"oauthAccount":{"accountUuid":"account-b"}}"#,
        )
        .unwrap();
        first_response_tx.send(()).unwrap();

        let result = refresh.join().unwrap();
        let authorization = server.join().unwrap();
        assert!(matches!(result, Err(ClaudeError::AccountChanged)));
        assert_eq!(authorization, "Bearer account-a");
        assert_eq!(
            fs::read_to_string(credential_path).unwrap(),
            credential_json("account-b", "refresh-b", "max")
        );
    }

    struct MemorySecret(Mutex<Option<Vec<u8>>>);

    impl SecretBackend for MemorySecret {
        fn read(&self, _account: &str) -> Result<Option<SecretBytes>, String> {
            Ok(self.0.lock().unwrap().clone().map(SecretBytes::new))
        }

        fn write(&self, _account: &str, value: &[u8]) -> Result<(), String> {
            *self.0.lock().unwrap() = Some(value.to_vec());
            Ok(())
        }

        fn delete(&self, _account: &str) -> Result<(), String> {
            *self.0.lock().unwrap() = None;
            Ok(())
        }
    }

    struct NoEnvironment;

    impl EnvironmentReader for NoEnvironment {
        fn value(&self, _name: &str) -> Option<String> {
            None
        }
    }

    fn serve_paths(
        routes: Vec<(&'static str, u16, &'static str)>,
    ) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let mut requests = Vec::new();
            for _ in 0..routes.len() {
                let (mut stream, _) = listener.accept().unwrap();
                let mut bytes = [0_u8; 4096];
                let length = stream.read(&mut bytes).unwrap();
                let request = String::from_utf8_lossy(&bytes[..length]).into_owned();
                let path = request.split_whitespace().nth(1).unwrap_or_default();
                let (_, status, body) = routes
                    .iter()
                    .find(|(route, _, _)| path == *route)
                    .copied()
                    .unwrap_or(("", 404, "{}"));
                write!(
                    stream,
                    "HTTP/1.1 {status} Test\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                requests.push(request);
            }
            requests
        });
        (base, server)
    }

    fn session_key_provider(directory: &std::path::Path, web_base: String) -> ClaudeProvider {
        let account_root = directory.join("account");
        fs::create_dir_all(&account_root).unwrap();
        fs::write(
            account_root.join(".credentials.json"),
            credential_json("oauth-token", "refresh-token", "max"),
        )
        .unwrap();
        fs::write(
            account_root.join(".claude.json"),
            r#"{"oauthAccount":{"accountUuid":"account-a","organizationUuid":"ORG-A"}}"#,
        )
        .unwrap();
        let storage = Arc::new(Storage::open(&directory.join("openquota.db")).unwrap());
        let pricing = Arc::new(PricingStore::new(directory.join("pricing")).unwrap());
        let credential_scope = ClaudeCredentialScope::ConfigDir {
            path: account_root.clone(),
            keychain_literal: account_root.to_string_lossy().into_owned(),
        };
        ClaudeProvider::new_scoped(
            ClaudeRuntimeConfig {
                definition: definition(),
                account_identity: accounts::identity_for_scope(&credential_scope),
                credential_scope,
                log_roots: vec![account_root],
                include_standard_logs: false,
                include_pi: false,
            },
            storage,
            pricing,
            ClaudeClient::new().unwrap(),
        )
        .with_session_key(
            ApiKeyStore::with_backends(
                "claude",
                "CLAUDE_SESSION_KEY",
                Arc::new(MemorySecret(Mutex::new(Some(
                    b"sessionKey=sk-ant-sid-test".to_vec(),
                )))),
                Arc::new(NoEnvironment),
            ),
            web_base,
        )
    }

    #[test]
    fn session_key_reads_usage_from_claude_ai_before_the_oauth_endpoint() {
        let directory = tempdir().unwrap();
        let (base, server) = serve_paths(vec![(
            "/api/organizations/org-a/usage",
            200,
            r#"{"five_hour":{"utilization":40,"resets_at":"2099-01-01T00:00:00Z"}}"#,
        )]);
        let provider = session_key_provider(directory.path(), base.clone());
        let endpoint = UsageEndpoint::from_base(&base).unwrap();

        let snapshot = provider
            .refresh_inner_with_endpoint(&endpoint)
            .unwrap()
            .snapshot;
        let requests = server.join().unwrap();

        assert_eq!(snapshot.quotas[0].used_percent, 40.0);
        assert!(snapshot.notices.is_empty());
        assert_eq!(requests.len(), 1);
        assert!(requests[0]
            .lines()
            .any(|line| line == "cookie: sessionKey=sk-ant-sid-test"));
    }

    #[test]
    fn rejected_session_key_falls_back_to_the_oauth_endpoint_with_a_notice() {
        let directory = tempdir().unwrap();
        let (base, server) = serve_paths(vec![
            ("/api/organizations/org-a/usage", 403, "<html></html>"),
            (
                "/api/oauth/usage",
                200,
                r#"{"five_hour":{"utilization":25,"resets_at":"2099-01-01T00:00:00Z"}}"#,
            ),
        ]);
        let provider = session_key_provider(directory.path(), base.clone());
        let endpoint = UsageEndpoint::from_base(&base).unwrap();

        let snapshot = provider
            .refresh_inner_with_endpoint(&endpoint)
            .unwrap()
            .snapshot;
        server.join().unwrap();

        assert_eq!(snapshot.quotas[0].used_percent, 25.0);
        assert_eq!(snapshot.notices[0].id, "sessionKeyRejected");
    }
}
