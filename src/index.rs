//! Code Intelligence Engine - main indexing and query implementation
//!
//! This is the core engine that powers all MCP tool operations.

use anyhow::{anyhow, Context, Result};
use dashmap::DashMap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::SystemTime;
use tracing::{debug, info, warn};

use crate::cache::query_cache::{QueryCache, QueryCacheKey, QueryCacheStats, SearchOptions};
use crate::cache::{AnalysisCache, AnalysisCacheKey, CacheStats};
use crate::callgraph::{
    bare_name_of, classify_edge, endpoint_id, BoundaryVerdict, CallEdge, CallGraph, CallType,
    DropCounts, RepoRole, ResolutionKind, ResolvedTarget, SymbolLocation, SyscallBoundary,
    SyscallEdge, WorkspaceCallGraph,
};
use crate::cfg;
use crate::dfg;
use crate::embeddings::EmbeddingEngine;
use crate::git::GitRepo;
use crate::gtags::{gtags_file_path, GtagsManager};
use crate::lsp::{LspConfig, LspManager};
use crate::metrics::{spawn_flush_task, MemoryReport, Metrics, DEFAULT_FLUSH_INTERVAL};
use crate::parser::LanguageParser;
use crate::persist::{IndexStore, PersistedIndex};
use crate::response_budget::{self, ListWindow};
use crate::search::{build_file_doc, ConcurrentSearchIndex, SearchDocument};
use crate::streaming::StreamingConfig;
use crate::symbols::{SourceLine, SourceSet, Symbol, SymbolKind};
use crate::syscall::{syscall_body_of, syscall_define_name};

/// Metadata about an indexed repository
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMetadata {
    pub name: String,
    pub path: PathBuf,
    pub file_count: usize,
    pub total_lines: usize,
    pub languages: HashMap<String, LanguageStats>,
    pub last_indexed: SystemTime,
    /// git HEAD and compile_commands.json fingerprint this index was built
    /// against; a mismatch on startup means the cached symbols are stale.
    pub head_hash: Option<String>,
    pub cdb_hash: Option<String>,
    /// git HEAD the compile_commands.json filter was applied at. A checkout
    /// does not regenerate the manifest, so sources changed since this commit
    /// are unlisted through no fault of their own and survive the filter.
    pub cdb_head_hash: Option<String>,
    /// [`CodeIntelEngine::index_options_hash`] this index was built under.
    pub options_hash: Option<String>,
    /// Indexer extraction-logic version (`crate::persist::INDEX_LOGIC_VERSION`)
    /// this index was built under; a mismatch forces a rebuild even when the
    /// fingerprint is unchanged.
    pub logic_version: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LanguageStats {
    pub file_count: usize,
    pub line_count: usize,
    pub byte_count: usize,
}

/// A code excerpt with context
#[derive(Debug, Clone, Serialize)]
pub struct CodeExcerpt {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub language: String,
    pub relevance_score: f32,
}

/// Per-backend enable intent recorded at startup. `Auto` defers the decision to
/// each repository — LSP on a `compile_commands.json`, gtags on a GTAGS db — so
/// a multi-repo session can enable a backend for the repos that warrant it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendIntent {
    /// Forced on (`--lsp` / `--gtags`): augment every C/C++ repo.
    On,
    /// Forced off (`--no-lsp` / `--no-gtags`).
    Off,
    /// Decide per repo from what it ships.
    #[default]
    Auto,
}

/// Upper bound on file count for `--gtags-generate`: building a GTAGS database
/// on a very large tree (e.g. the kernel) is slow and writes into the repo, so
/// auto-generation is skipped above this size.
const GTAGS_GENERATE_MAX_FILES: usize = 50_000;

/// Files parsed per definition-map batch. Bounds the build's memory, and gives
/// an abort a point between batches at which it can take effect.
const DEFINITION_BUILD_CHUNK_FILES: usize = 512;

/// Files between definition-map progress lines. The build has no size cap, so
/// it has to stay visible in the log — otherwise a stall looks like silence.
const DEFINITION_BUILD_PROGRESS_FILES: usize = 10_000;

/// Floor for get_commit_diff's `max_bytes`. The header and the footer that
/// names the files left out already take about 2 KB, so a smaller cap would
/// return no diff at all.
const MIN_COMMIT_DIFF_BYTES: usize = 4 * 1024;

/// get_file without a line range answers a file longer than this with its
/// symbol outline instead of the content, so a caller picks the range it needs.
const GET_FILE_OUTLINE_MIN_LINES: usize = 400;

/// Options for configuring the CodeIntelEngine
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// Enable git integration (blame, history, etc.)
    pub git_enabled: bool,
    /// Enable call graph analysis
    pub call_graph_enabled: bool,
    /// Enable index persistence to disk
    pub persist_enabled: bool,
    /// Enable file watching for incremental updates
    pub watch_enabled: bool,
    /// Streaming configuration
    pub streaming_config: StreamingConfig,
    /// LSP configuration
    pub lsp_config: LspConfig,
    /// Enable analysis caching for expensive operations
    pub cache_enabled: bool,
    /// Cache TTL in seconds (default: 1800 = 30 minutes)
    pub cache_ttl_seconds: u64,
    /// Days an adopted repository may go unqueried before the idle sweep drops
    /// it (default: 7). Repos the server was started with are never swept.
    pub adopted_repo_ttl_days: u64,
    /// TF-IDF embedding vocabulary size / vector dimension (default: 1000)
    pub embedding_dim: usize,
    /// When true, restrict C/C++ source indexing to files in compile_commands.json
    pub use_compile_commands: bool,
    /// Path to compile_commands.json, relative to the repo root (default: "compile_commands.json")
    pub compile_commands_path: Option<PathBuf>,
    /// Glob patterns (relative to repo root) for files to always index
    pub include: Vec<String>,
    /// Paths/globs (relative to repo root) that additionally get the clangd/ccls
    /// pass. Empty means the whole repo. tree-sitter and gtags are unaffected;
    /// this only bounds the secondary LSP augmentation.
    pub lsp_scope: Vec<String>,
    /// Paths/globs that restrict the base (tree-sitter) index: when set, a repo
    /// with any matching file indexes only matching files (plus --include).
    /// A repo with no match is indexed in full. Empty means the whole repo.
    pub index_filter: Vec<String>,
    /// Per-repo overrides (from a `--profile` config). A repo listed here uses
    /// its own index_filter/lsp_scope/background_index; `lsp_scope`/`index_filter`
    /// above remain the defaults for any repo without an entry.
    pub repo_settings: Vec<crate::config::schema::RepoEntrySettings>,
    /// Settings for a repo without an entry in `repo_settings`, such as one
    /// adopted after startup: the profile's group defaults, `path` unused.
    pub unlisted_repo_settings: crate::config::schema::RepoEntrySettings,
    /// Enable GNU Global (gtags) as an additional C/C++ reference backend
    pub gtags_enabled: bool,
    /// Per-repo intent for LSP index-time augmentation (On/Off/Auto).
    pub lsp_intent: BackendIntent,
    /// Per-repo intent for gtags index-time augmentation (On/Off/Auto).
    pub gtags_intent: BackendIntent,
    /// Build a GTAGS database (via the `gtags` binary) for C/C++ repos that lack
    /// one. Writes into the repo, so opt-in; size-gated by GTAGS_GENERATE_MAX_FILES.
    pub gtags_generate: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            git_enabled: false,
            call_graph_enabled: false,
            persist_enabled: false,
            watch_enabled: false,
            streaming_config: StreamingConfig::default(),
            lsp_config: LspConfig::default(),
            cache_enabled: true,
            cache_ttl_seconds: 1800,
            adopted_repo_ttl_days: DEFAULT_ADOPTED_REPO_TTL_DAYS,
            embedding_dim: 1000,
            use_compile_commands: false,
            compile_commands_path: None,
            include: Vec::new(),
            lsp_scope: Vec::new(),
            index_filter: Vec::new(),
            repo_settings: Vec::new(),
            unlisted_repo_settings: Default::default(),
            gtags_enabled: false,
            lsp_intent: BackendIntent::default(),
            gtags_intent: BackendIntent::default(),
            gtags_generate: false,
        }
    }
}

/// One compiled scope entry (`--lsp-scope` / `--index-filter`). A plain path is a
/// recursive directory prefix; an entry with glob metacharacters is matched with
/// `glob`. Matched against both the repo-relative and the absolute path.
#[derive(Clone)]
enum ScopeRule {
    Prefix(String),
    Glob(glob::Pattern),
}

impl ScopeRule {
    /// The entry as configured, after trimming.
    fn text(&self) -> &str {
        match self {
            ScopeRule::Prefix(prefix) => prefix,
            ScopeRule::Glob(pattern) => pattern.as_str(),
        }
    }
}

/// Per-repo compiled scope rules and gtags overrides. Built once per repo in
/// `with_options` from the profile entry (falling back to the global
/// `--index-filter`/`--lsp-scope`/`--gtags*` defaults when the entry omits them).
#[derive(Clone)]
struct CompiledRepoSettings {
    /// Effective `--index-filter` rules for this repo (empty = whole repo).
    index_filter: Vec<ScopeRule>,
    /// Effective `--lsp-scope` rules for this repo (empty = whole repo).
    lsp_scope: Vec<ScopeRule>,
    /// Canonical keys of the repos this repo's calls may link into.
    links_to: Vec<String>,
    /// Per-repo gtags enable override (`gtags: { enabled }`). None = global intent.
    gtags_enabled: Option<bool>,
    /// Per-repo gtags auto-generate override (`gtags: { generate }`). None = global flag.
    gtags_generate: Option<bool>,
    /// Per-repo compile_commands coverage threshold (percent). None = global default.
    compile_commands_min_coverage_pct: Option<usize>,
}

/// clangd/ccls tuning from a repo entry's backend blocks; an unset field keeps
/// the `RepoLspTuning` default (backend on, no dial). None when the entry has
/// neither block.
fn lsp_tuning_from(
    entry: &crate::config::schema::RepoEntrySettings,
) -> Option<crate::lsp::RepoLspTuning> {
    if entry.clangd.is_none() && entry.ccls.is_none() {
        return None;
    }
    let clangd = entry.clangd.as_ref();
    let ccls = entry.ccls.as_ref();
    Some(crate::lsp::RepoLspTuning {
        clangd_enabled: clangd.and_then(|c| c.enabled).unwrap_or(true),
        clangd_jobs: clangd.and_then(|c| c.jobs),
        clangd_background_index: clangd.and_then(|c| c.background_index).unwrap_or(true),
        ccls_enabled: ccls.and_then(|c| c.enabled).unwrap_or(true),
        ccls_threads: ccls.and_then(|c| c.threads),
        ccls_retain_in_memory: ccls.and_then(|c| c.retain_in_memory),
        ccls_background_index: ccls.and_then(|c| c.background_index).unwrap_or(true),
    })
}

/// Compile raw scope entries (paths or globs) into matchers. Invalid globs are
/// downgraded to a literal prefix with a warning.
fn compile_scope(entries: &[String]) -> Vec<ScopeRule> {
    entries
        .iter()
        .filter_map(|entry| {
            let trimmed = entry.trim().trim_end_matches('/');
            if trimmed.is_empty() {
                return None;
            }
            if trimmed.contains(['*', '?', '[']) {
                match glob::Pattern::new(trimmed) {
                    Ok(pattern) => Some(ScopeRule::Glob(pattern)),
                    Err(e) => {
                        warn!("scope: ignoring invalid glob {:?}: {}", trimmed, e);
                        Some(ScopeRule::Prefix(trimmed.to_string()))
                    }
                }
            } else {
                Some(ScopeRule::Prefix(trimmed.to_string()))
            }
        })
        .collect()
}

/// Whether a file (`rel` repo-relative, `abs` absolute) is under any of `rules`.
/// Empty `rules` never matches — callers treat empty as "no scoping".
fn scope_matches(rules: &[ScopeRule], rel: &str, abs: &str) -> bool {
    let under =
        |path: &str, prefix: &str| path == prefix || path.starts_with(&format!("{prefix}/"));
    rules.iter().any(|rule| match rule {
        ScopeRule::Prefix(prefix) => under(rel, prefix) || under(abs, prefix),
        ScopeRule::Glob(pattern) => pattern.matches(rel) || pattern.matches(abs),
    })
}

/// True for git merge-conflict leftovers (`foo_BACKUP_1234.c`, `foo.orig`,
/// `foo.rej`, ...) that a merge tool or `git apply --reject` writes next to
/// the real source file. They are untracked and never gitignored, so the
/// index walk below would otherwise index them alongside the tracked file
/// they were generated from.
fn is_merge_conflict_artifact(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.ends_with(".orig") || name.ends_with(".rej") {
        return true;
    }
    ["_BACKUP_", "_BASE_", "_LOCAL_", "_REMOTE_"]
        .iter()
        .any(|marker| name.contains(marker))
}

/// How long a query waits for an in-flight index update before it is refused.
/// Covers a kernel-tree watch batch or index pass, which take several seconds,
/// and stays well below the stdio proxy's UPSTREAM_TIMEOUT (60 s).
const INDEX_LEASE_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// How a repository came to be registered. Only an adopted repo is ever swept:
/// the repos a server was started with are its declared set, however long they
/// sit idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoOrigin {
    /// Named by `--repos`, `--discover`, or a config profile.
    Configured,
    /// Registered at run time by `reindex` on a path the server never saw.
    Adopted,
}

/// A repository the engine answers for, with what an idle sweep needs to
/// decide whether to drop it.
struct RegisteredRepo {
    path: PathBuf,
    origin: RepoOrigin,
    /// Unix seconds when a caller last named this repo. Atomic so the stamp
    /// costs a read lock and not a write lock on every query.
    last_used: AtomicU64,
}

impl RegisteredRepo {
    /// Registered now, so a freshly adopted repo gets a whole TTL before the
    /// first sweep can consider it.
    fn new(path: PathBuf, origin: RepoOrigin) -> Self {
        Self {
            path,
            origin,
            last_used: AtomicU64::new(unix_secs()),
        }
    }
}

/// Seconds since the unix epoch, 0 if the clock reads before it.
fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Days an adopted repository may go unqueried before the idle sweep drops it.
/// Long enough to survive a holiday, short enough that a project touched once
/// does not sit in a server's memory for a month.
pub const DEFAULT_ADOPTED_REPO_TTL_DAYS: u64 = 7;

/// How often the idle sweep looks for adopted repos to drop. Well below any
/// sensible TTL, so a repo is forgotten within the hour of crossing it.
const IDLE_SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

/// Run the idle sweep for as long as the returned `Sender` is held.
///
/// **The caller must hold the `Sender`**; dropping it makes the sweep exit on
/// its next poll, the same trap `spawn_watch_mode` documents.
#[must_use = "the returned Sender must be held until the sweep should stop; \
              dropping it immediately exits the sweep"]
pub fn spawn_idle_repo_sweep(engine: Arc<CodeIntelEngine>) -> tokio::sync::broadcast::Sender<()> {
    let ttl = std::time::Duration::from_secs(engine.options.adopted_repo_ttl_days * 24 * 60 * 60);
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::broadcast::channel(1);
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(IDLE_SWEEP_INTERVAL);
        // interval fires its first tick immediately; the engine has nothing to
        // sweep at startup.
        ticks.tick().await;
        loop {
            tokio::select! {
                _ = ticks.tick() => engine.sweep_idle_repos(ttl).await,
                _ = shutdown_rx.recv() => {
                    info!("Idle repo sweep shutting down");
                    break;
                }
            }
        }
    });
    shutdown_tx
}

/// Per-repo index lease. A query holds the read side for the duration of its
/// tool call, an index update the write side. tokio's RwLock is
/// write-preferring, so a waiting update also keeps new queries out — the
/// update is one busy window, not a race renewed per file batch.
type IndexLease = Arc<tokio::sync::RwLock<()>>;

/// The read side of `lease`, or None after INDEX_LEASE_GRACE.
async fn read_lease_within_grace(
    lease: IndexLease,
) -> Option<tokio::sync::OwnedRwLockReadGuard<()>> {
    tokio::time::timeout(INDEX_LEASE_GRACE, lease.read_owned())
        .await
        .ok()
}

/// Refusal handed to a query whose repo is mid-update. Retryable: the same
/// request succeeds once the update finishes.
#[derive(Debug)]
pub struct IndexBusy {
    /// Canonical repo path whose index is being updated.
    pub repo: String,
    /// Repos indexed so far, out of the total configured — the same counters
    /// get_index_status reports, so a caller can tell a slow first-time index
    /// from one that looks stuck without a separate call.
    pub indexed_repos: usize,
    pub total_repos: usize,
    /// The repo has no finished index pass yet (queued at startup, or adopted
    /// and mid-pass), rather than an update of an existing index.
    pub first_pass: bool,
}

impl std::fmt::Display for IndexBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.first_pass {
            return write!(
                f,
                "EAGAIN: {} is being indexed — retry later ({}/{} repos indexed)",
                self.repo, self.indexed_repos, self.total_repos,
            );
        }
        write!(
            f,
            "EAGAIN: index update in progress for {} — waited {}s, retry the request \
             ({}/{} repos indexed)",
            self.repo,
            INDEX_LEASE_GRACE.as_secs_f32(),
            self.indexed_repos,
            self.total_repos,
        )
    }
}

impl std::error::Error for IndexBusy {}

/// JSON-RPC error code for [`IndexBusy`], in the implementation-defined range.
/// Distinct from the generic -32000 so a client can tell retry from failure.
pub const JSONRPC_INDEX_BUSY: i32 = -32001;

/// Write leases held for one index update, plus the gate admitting a single
/// updater at a time. Dropping it reopens the affected repos to queries.
///
/// Owned (no borrowed guards) so a caller can grow it with `add()` across
/// `.await` points and hand the whole thing to another task — the watcher
/// takes this at the first file-change event for a debounce batch, not only
/// once the batch is dequeued, so a query can never land in the gap between
/// a file landing on disk and the batch that re-indexes it.
pub struct IndexUpdateLeases {
    /// Held for the whole update: writers never interleave, so the order in
    /// which they take per-repo leases cannot deadlock them against each other.
    _gate: tokio::sync::OwnedMutexGuard<()>,
    /// Held write leases, keyed by canonical repo path.
    leases: HashMap<String, tokio::sync::OwnedRwLockWriteGuard<()>>,
    /// Held write sides of the symbol leases, keyed by canonical repo path.
    symbol_leases: HashMap<String, tokio::sync::OwnedRwLockWriteGuard<()>>,
}

impl IndexUpdateLeases {
    /// Whether this update window already covers `repo_key`.
    pub fn covers(&self, repo_key: &str) -> bool {
        self.leases.contains_key(repo_key)
    }

    /// Add `repo_key` to this window if not already covered. The caller
    /// already holds `_gate`, so acquisition order across repos added one at
    /// a time this way still cannot deadlock against another updater.
    pub async fn add(&mut self, engine: &CodeIntelEngine, repo_key: &str) {
        self.add_keeping_symbols(engine, repo_key).await;
        if !self.symbol_leases.contains_key(repo_key) {
            self.symbol_leases.insert(
                repo_key.to_string(),
                engine.symbol_lease(repo_key).write_owned().await,
            );
        }
    }

    /// Like `add()`, but symbol-only queries on `repo_key` keep answering, for
    /// an update that leaves the repo's symbols as they are.
    pub async fn add_keeping_symbols(&mut self, engine: &CodeIntelEngine, repo_key: &str) {
        if !self.leases.contains_key(repo_key) {
            self.leases.insert(
                repo_key.to_string(),
                engine.index_lease(repo_key).write_owned().await,
            );
        }
    }
}

/// Workspace federation settings from `.narsil/workspace.json` (optional).
/// A missing or unparseable file means no manifest: every field defaults.
#[derive(Deserialize)]
pub struct WorkspaceManifest {
    /// Repo key -> role; a repo absent from the map is userspace.
    #[serde(default)]
    pub roles: HashMap<String, RepoRole>,
    /// UAPI header -> kernel handlers for IORING_OP_URING_CMD submissions.
    #[serde(default)]
    pub uring_cmd_handlers: HashMap<String, Vec<String>>,
}

/// The default carries the built-in handler table: a missing manifest must
/// still link URING_CMD submissions, so load_workspace_manifest's early
/// returns need no special case.
impl Default for WorkspaceManifest {
    fn default() -> Self {
        Self {
            roles: HashMap::new(),
            uring_cmd_handlers: CallGraph::URING_CMD_HANDLERS
                .iter()
                .map(|(header, handlers)| {
                    (
                        header.to_string(),
                        handlers.iter().map(|handler| handler.to_string()).collect(),
                    )
                })
                .collect(),
        }
    }
}

/// On-disk manifest shape with role values left untyped, so one value outside
/// "kernel"/"userspace" is logged and skipped per entry instead of failing
/// the whole file.
#[derive(Deserialize, Default)]
struct RawWorkspaceManifest {
    #[serde(default)]
    roles: HashMap<String, serde_json::Value>,
    #[serde(default)]
    uring_cmd_handlers: HashMap<String, Vec<String>>,
}

/// One `SYSCALL_DEFINEn`/`COMPAT_SYSCALL_DEFINEn` definition site found by
/// walking a repo's C sources. `index_syscall_definitions` binds each site to
/// the CallGraph node ordinary indexing synthesised for it, and role inference
/// reads a nonempty site list as a kernel signal.
#[derive(Debug, Clone, PartialEq)]
pub struct SyscallDefineSite {
    /// Syscall name, the macro's first argument (`io_uring_enter`).
    pub name: String,
    /// Repo-relative file holding the macro call (`io_uring/io_uring.c`).
    pub file: String,
    /// Macro call line, 1-based.
    pub line: usize,
}

/// The fingerprint a repo's cached SYSCALL_DEFINE sites are validated against:
/// the tuple `fingerprint_matches` compares — git HEAD hash, compile_commands
/// hash, index-options hash, index logic version.
type SyscallSitesFingerprint = (Option<String>, Option<String>, String, u32);

/// Userspace directories inside a kernel repo: their nodes federate as
/// userspace (effective_role below), so the walk never enters them from kernel
/// code.
const KERNEL_USERSPACE_DIRS: [&str; 2] = ["tools/", "samples/"];

/// Whether `loc` sits under a KERNEL_USERSPACE_DIRS prefix (repo-relative).
fn in_kernel_userspace_dir(loc: &SymbolLocation) -> bool {
    KERNEL_USERSPACE_DIRS
        .iter()
        .any(|dir| loc.file_path.starts_with(dir))
}

/// Effective role of a caller node, not just of its repo: code under
/// KERNEL_USERSPACE_DIRS inside a kernel repo is userspace and federates as a
/// userspace source. Without this, selftest calls under tools/ into a
/// userspace library would count as forbidden kernel-to-userspace and never
/// link.
fn effective_role(repo_role: RepoRole, loc: &SymbolLocation) -> RepoRole {
    if repo_role == RepoRole::Kernel && in_kernel_userspace_dir(loc) {
        RepoRole::Userspace
    } else {
        repo_role
    }
}

/// The direction a workspace walk steps from the current node: toward its
/// callees or toward its callers. Both steps classify the boundary verdict on
/// the call direction, so the callers step argues the verdict with the
/// successor as the caller.
#[derive(Clone, Copy)]
enum WalkStep {
    Callees,
    Callers,
}

/// The kind of edge a workspace walk step traversed. A hit's tag cannot be
/// recovered from its location alone — a kernel repo holds userspace code
/// under tools/ and samples/, so repo names would mislabel those rows — so
/// the private walk carries the kind and the public structured methods map
/// the hits back to their location-only tuples.
#[derive(Clone, Copy)]
enum WalkEdgeKind {
    Intra,
    KernelIntra,
    CrossRepo(ResolutionKind),
    SyscallGateway,
}

type WorkspaceHit = (SymbolLocation, usize, WalkEdgeKind);
type WorkspacePathHop = (SymbolLocation, Option<WalkEdgeKind>);

struct WorkspaceListArgs<'a> {
    repo: &'a str,
    function: &'a str,
    transitive: bool,
    max_depth: usize,
    exclude_tests: Option<bool>,
    window: ListWindow,
    step: WalkStep,
    analysis_type: &'static str,
    noun: &'static str,
    tool: &'static str,
    title: String,
}

impl WorkspaceListArgs<'_> {
    fn effective_depth(&self) -> usize {
        if self.transitive {
            self.max_depth
        } else {
            1
        }
    }

    fn exclude_tests(&self) -> bool {
        self.exclude_tests.unwrap_or(false)
    }
}

/// The intra-repo edge kind for a call whose calling side has `caller_role`:
/// an edge out of real kernel code renders [kernel intra], any other intra
/// edge [intra].
fn intra_edge_kind(caller_role: RepoRole) -> WalkEdgeKind {
    if caller_role == RepoRole::Kernel {
        WalkEdgeKind::KernelIntra
    } else {
        WalkEdgeKind::Intra
    }
}

/// The main code intelligence engine
pub struct CodeIntelEngine {
    /// Base path for index storage (stored for potential future use)
    _index_path: PathBuf,
    /// Registered repository paths. Behind a lock because `reindex` takes
    /// `&self` yet may register a repo the server was never started with.
    repo_paths: parking_lot::RwLock<Vec<RegisteredRepo>>,
    async_file_watcher:
        parking_lot::Mutex<std::sync::Weak<parking_lot::Mutex<crate::persist::AsyncFileWatcher>>>,
    /// Cached repo metadata
    repos: DashMap<String, RepoMetadata>,
    /// Symbol index: repo -> symbols
    symbols: DashMap<String, Vec<Symbol>>,
    /// File content cache (path -> content)
    file_cache: DashMap<PathBuf, Arc<String>>,
    /// Language parser
    parser: Arc<LanguageParser>,
    /// Git repository handles (when git is enabled)
    git_repos: DashMap<String, GitRepo>,
    /// Call graphs per repository (when call_graph is enabled)
    call_graphs: DashMap<String, CallGraph>,
    /// Federated cross-repo call graph derived from the per-repo graphs,
    /// rebuilt after initial indexing and after any repo rebuild. Queries load
    /// it wait-free while a rebuild stores a fresh snapshot.
    workspace_graph: arc_swap::ArcSwap<WorkspaceCallGraph>,
    /// The userspace<->kernel syscall boundary derived from the per-repo
    /// graphs, stored by the same rebuild as the workspace graph.
    syscall_boundary: arc_swap::ArcSwap<SyscallBoundary>,
    /// Repos already warned that inline-asm syscall traps are not detectable,
    /// so that warning fires once per repo, not once per rebuild.
    inline_asm_trap_warned: dashmap::DashSet<String>,
    /// URING_CMD handler names already warned as unresolvable, so that warning
    /// fires once per name, not once per rebuild.
    uring_cmd_handler_warned: dashmap::DashSet<String>,
    /// Cached `find_syscall_define_sites` results per repo, validated against
    /// the repo fingerprint so a workspace rebuild re-walks only a changed
    /// repo.
    syscall_define_sites_cache: DashMap<String, (SyscallSitesFingerprint, Vec<SyscallDefineSite>)>,
    /// Semantic search index
    search_index: Arc<ConcurrentSearchIndex>,
    /// Embedding engine for semantic similarity (TF-IDF)
    embedding_engine: Arc<EmbeddingEngine>,
    /// Engine options (feature flags)
    options: EngineOptions,
    /// Index store for persistence (when persist is enabled)
    /// Performance metrics
    pub metrics: Arc<Metrics>,
    /// Shared, because the background definition-map build writes through the
    /// same handle: redb locks a database file exclusively, so a second
    /// `IndexStore` over the same repo could not open it.
    index_store: Option<Arc<IndexStore>>,
    /// LSP manager for enhanced code analysis (when lsp is enabled)
    lsp_manager: Option<Arc<LspManager>>,
    /// GNU Global manager for C/C++ reference queries (when gtags is enabled)
    gtags_manager: Option<Arc<GtagsManager>>,
    /// Analysis cache for expensive operations (call graphs, etc.)
    analysis_cache: Arc<AnalysisCache<AnalysisCacheKey, String>>,
    /// Query result cache for symbol lookups and search operations
    query_cache: Arc<QueryCache>,
    /// Tracks whether background initialization has completed
    initialization_complete: AtomicBool,
    /// Repos whose pass in complete_initialization() has finished, so their call graph is built
    startup_pass_done: dashmap::DashSet<String>,
    /// Number of repositories that have been fully indexed
    indexed_repos_count: AtomicUsize,
    /// RSS after the last full index pass, reindex or forget_repo; 0 before the
    /// first. Not after watch-mode updates: a leak there would raise it too.
    memory_baseline: AtomicUsize,
    /// Total number of repositories to index
    total_repos_count: AtomicUsize,
    /// Background task that periodically flushes lifetime metrics to disk.
    /// Aborted on shutdown after a final synchronous flush.
    metrics_flush_task: parking_lot::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// In-flight definition-map builds, keyed by repo. Held so a reindex or a
    /// shutdown can abort a build that is still walking the tree. The handle
    /// yields whether the map changed, which decides if a catch-up pass is
    /// worth running.
    definition_builds: DashMap<String, tokio::task::JoinHandle<bool>>,
    /// Per-repo cached `.gitignore` matcher, so the watch path rejects the same
    /// paths the index-time WalkBuilder would (built lazily on first use).
    gitignore_matchers: DashMap<PathBuf, Arc<ignore::gitignore::Gitignore>>,
    /// C/C++ sources the compile_commands.json coverage filter dropped for the
    /// most recent index of each repo (absolute paths), so a symbol query that
    /// comes up empty for one of them can say why instead of "not found".
    compile_commands_filtered_files: DashMap<String, Vec<PathBuf>>,
    /// Last time a `global -u` ran per repo, to debounce gtags refreshes under
    /// a burst of file events.
    gtags_last_refresh: DashMap<PathBuf, std::time::Instant>,
    /// Global `--lsp-scope` rules, used as the default for any repo without a
    /// per-repo override; empty means the clangd/ccls pass runs repo-wide.
    default_lsp_scope: Vec<ScopeRule>,
    /// Global `--index-filter` rules, used as the default for any repo without a
    /// per-repo override; empty means the whole repo is indexed.
    default_index_filter: Vec<ScopeRule>,
    /// Per-repo compiled scope rules and flags, keyed by canonical repo path.
    /// A repo absent here uses `unlisted_repo_settings`.
    repo_settings: std::collections::HashMap<String, CompiledRepoSettings>,
    /// Compiled `EngineOptions::unlisted_repo_settings`.
    unlisted_repo_settings: CompiledRepoSettings,
    /// Per-repo memo: true when the repo had >=1 file under `--index-filter`, so
    /// the watch path can drop changes to out-of-scope files. Absent = not
    /// scoped (full index), which keeps unrelated repos untouched.
    index_filtered_repos: DashMap<String, bool>,
    /// Per-repo index leases keyed by canonical repo path, created on first use.
    index_leases: DashMap<String, IndexLease>,
    /// Per-repo leases of the tools that read only symbols and files, so an
    /// update that keeps the symbols can leave those tools answering.
    symbol_leases: DashMap<String, IndexLease>,
    /// Admits one index update at a time. Updates take several per-repo leases
    /// at once (reindex_all, a watch batch spanning repos); serializing them
    /// makes their acquisition order irrelevant. `Arc`-wrapped so the owned
    /// guard can be held by `IndexUpdateLeases` across `.await` points and
    /// moved into the watcher's debounce task.
    update_gate: Arc<tokio::sync::Mutex<()>>,
    /// The engine's own `Arc`, for a task `reindex` leaves running past its
    /// return. Empty unless the engine was built through `into_shared`.
    shared_self: std::sync::Weak<CodeIntelEngine>,
    /// Repos with a deferred first pass queued by `reindex`. Canonical keys.
    deferred_first_passes: parking_lot::Mutex<HashSet<String>>,
}

impl CodeIntelEngine {
    /// Create a new engine with default options (no git, no call graphs, no persistence)
    ///
    /// # Arguments
    /// * `index_path` - Directory path for storing index data
    /// * `repo_paths` - List of repository paths to index
    pub async fn new(index_path: PathBuf, repo_paths: Vec<PathBuf>) -> Result<Self> {
        Self::with_options(index_path, repo_paths, EngineOptions::default()).await
    }

    /// Create a new engine with the specified options
    pub async fn with_options(
        index_path: PathBuf,
        repo_paths: Vec<PathBuf>,
        mut options: EngineOptions,
    ) -> Result<Self> {
        let expanded_index = expand_path(&index_path)?;
        std::fs::create_dir_all(&expanded_index)?;

        let expanded_repos: Vec<PathBuf> = repo_paths
            .iter()
            .map(|p| expand_path(p).unwrap_or_else(|_| p.clone()))
            .collect();

        // Initialize index store for persistence if enabled
        let index_store = if options.persist_enabled {
            match IndexStore::new(expanded_index.clone()) {
                Ok(store) => {
                    info!("Index persistence enabled, storing in {:?}", expanded_index);
                    Some(Arc::new(store))
                }
                Err(e) => {
                    warn!("Failed to initialize index store: {}", e);
                    None
                }
            }
        } else {
            None
        };

        // Initialize LSP manager if enabled
        let lsp_manager = if options.lsp_config.enabled {
            info!("LSP integration enabled");
            // Per-repo clangd/ccls tuning, keyed by canonical repo root so it
            // matches the repo encoded in server keys. A field left unset on the
            // config block keeps the RepoLspTuning default (backend on, no dial).
            let mut tuning_map = std::collections::HashMap::new();
            for entry in &options.repo_settings {
                let Some(tuning) = lsp_tuning_from(entry) else {
                    continue;
                };
                let key = match expand_path(&entry.path).and_then(|p| canonical_repo_key(&p)) {
                    Ok(key) => PathBuf::from(key),
                    Err(e) => {
                        warn!("per-repo LSP tuning ignored for {:?}: {}", entry.path, e);
                        continue;
                    }
                };
                tuning_map.insert(key, tuning);
            }
            if !tuning_map.is_empty() {
                info!(
                    "per-repo clangd/ccls tuning for {} repo(s)",
                    tuning_map.len()
                );
            }
            options.lsp_config.lsp_tuning = tuning_map;
            options.lsp_config.default_tuning = lsp_tuning_from(&options.unlisted_repo_settings);
            Some(Arc::new(LspManager::new(
                options.lsp_config.clone(),
                expanded_repos.clone(),
            )))
        } else {
            None
        };

        // Initialize GNU Global manager if enabled
        let gtags_manager = if options.gtags_enabled {
            info!("GNU Global (gtags) integration enabled");
            Some(Arc::new(GtagsManager::new(expanded_repos.clone())))
        } else {
            None
        };

        // Initialize analysis cache for expensive operations
        let analysis_cache = if options.cache_enabled {
            let ttl = std::time::Duration::from_secs(options.cache_ttl_seconds);
            info!(
                "Analysis cache enabled (TTL: {}s, capacity: 1000)",
                options.cache_ttl_seconds
            );
            Arc::new(AnalysisCache::new(1000, ttl))
        } else {
            // Create a minimal cache even when disabled (0 TTL means immediate expiry)
            Arc::new(AnalysisCache::new(1, std::time::Duration::from_secs(0)))
        };

        // Initialize query cache for symbol lookups and search operations
        let query_cache = if options.cache_enabled {
            let ttl = std::time::Duration::from_secs(options.cache_ttl_seconds);
            info!(
                "Query cache enabled (TTL: {}s, capacity: 2000)",
                options.cache_ttl_seconds
            );
            Arc::new(QueryCache::new(2000, ttl))
        } else {
            // Create a minimal cache even when disabled (0 TTL means immediate expiry)
            Arc::new(QueryCache::new(1, std::time::Duration::from_secs(0)))
        };

        let total_repos = expanded_repos.len();

        // Lifetime metrics are persisted globally under the user's cache
        // directory, keyed by the canonical index_path so multiple invocations
        // for the same index share a single stats file (ccache-style). This is
        // independent of `--persist`: the file is tiny and the user wants
        // accumulation regardless.
        let metrics = Arc::new(Metrics::with_persistence(expanded_index.clone()));
        let flush_task = spawn_flush_task(Arc::clone(&metrics), DEFAULT_FLUSH_INTERVAL);

        // Compile the global path-scope flags once; these are the defaults for
        // any repo without a per-repo override.
        let default_lsp_scope = compile_scope(&options.lsp_scope);
        let default_index_filter = compile_scope(&options.index_filter);

        // Compile per-repo overrides, keyed by canonical repo path so lookups
        // match canonical_repo_key(repo_path). A repo entry that omits a scope
        // list inherits the corresponding global default.
        let compile_entry =
            |entry: &crate::config::schema::RepoEntrySettings| CompiledRepoSettings {
                index_filter: if entry.index_filter.is_empty() {
                    default_index_filter.clone()
                } else {
                    compile_scope(&entry.index_filter)
                },
                lsp_scope: if entry.lsp_scope.is_empty() {
                    default_lsp_scope.clone()
                } else {
                    compile_scope(&entry.lsp_scope)
                },
                gtags_enabled: entry.gtags.as_ref().and_then(|g| g.enabled),
                gtags_generate: entry.gtags.as_ref().and_then(|g| g.generate),
                compile_commands_min_coverage_pct: entry.compile_commands_min_coverage_pct,
                links_to: entry
                    .links_to
                    .iter()
                    .filter_map(|path| {
                        match expand_path(Path::new(path)).and_then(|p| canonical_repo_key(&p)) {
                            Ok(key) => Some(key),
                            Err(e) => {
                                warn!("links_to path {:?} ignored: {}", path, e);
                                None
                            }
                        }
                    })
                    .collect(),
            };
        let mut repo_settings: std::collections::HashMap<String, CompiledRepoSettings> =
            std::collections::HashMap::new();
        for entry in &options.repo_settings {
            let key = match expand_path(&entry.path).and_then(|p| canonical_repo_key(&p)) {
                Ok(key) => key,
                Err(e) => {
                    warn!("per-repo config ignored for {:?}: {}", entry.path, e);
                    continue;
                }
            };
            repo_settings.insert(key, compile_entry(entry));
        }
        // A links_to key outside the indexed repos can never resolve; drop it
        // naming both repos so the typo does not pass silent.
        let configured_keys: std::collections::HashSet<String> = expanded_repos
            .iter()
            .filter_map(|path| canonical_repo_key(path).ok())
            .collect();
        for (key, compiled) in repo_settings.iter_mut() {
            compiled.links_to.retain(|link| {
                if configured_keys.contains(link) {
                    true
                } else {
                    warn!("repo {}: links_to repo {} is not a configured repo", key, link);
                    false
                }
            });
        }
        let unlisted_repo_settings = compile_entry(&options.unlisted_repo_settings);

        let engine = Self {
            _index_path: expanded_index,
            repo_paths: parking_lot::RwLock::new(
                expanded_repos
                    .iter()
                    .map(|path| RegisteredRepo::new(path.clone(), RepoOrigin::Configured))
                    .collect(),
            ),
            async_file_watcher: parking_lot::Mutex::new(std::sync::Weak::new()),
            repos: DashMap::new(),
            symbols: DashMap::new(),
            file_cache: DashMap::new(),
            parser: Arc::new(LanguageParser::new()?),
            git_repos: DashMap::new(),
            call_graphs: DashMap::new(),
            workspace_graph: arc_swap::ArcSwap::new(Arc::new(WorkspaceCallGraph::default())),
            syscall_boundary: arc_swap::ArcSwap::new(Arc::new(SyscallBoundary::default())),
            inline_asm_trap_warned: dashmap::DashSet::new(),
            uring_cmd_handler_warned: dashmap::DashSet::new(),
            syscall_define_sites_cache: DashMap::new(),
            search_index: Arc::new(ConcurrentSearchIndex::new()),
            embedding_engine: Arc::new(EmbeddingEngine::new(options.embedding_dim)),
            options: options.clone(),
            index_store,
            metrics,
            lsp_manager,
            gtags_manager,
            analysis_cache,
            query_cache,
            initialization_complete: AtomicBool::new(false),
            startup_pass_done: dashmap::DashSet::new(),
            indexed_repos_count: AtomicUsize::new(0),
            memory_baseline: AtomicUsize::new(0),
            total_repos_count: AtomicUsize::new(total_repos),
            metrics_flush_task: parking_lot::Mutex::new(Some(flush_task)),
            definition_builds: DashMap::new(),
            gitignore_matchers: DashMap::new(),
            compile_commands_filtered_files: DashMap::new(),
            gtags_last_refresh: DashMap::new(),
            default_lsp_scope,
            default_index_filter,
            repo_settings,
            unlisted_repo_settings,
            index_filtered_repos: DashMap::new(),
            index_leases: DashMap::new(),
            symbol_leases: DashMap::new(),
            update_gate: Arc::new(tokio::sync::Mutex::new(())),
            shared_self: std::sync::Weak::new(),
            deferred_first_passes: parking_lot::Mutex::new(HashSet::new()),
        };

        // Try to load persisted indexes first if persistence is enabled
        let mut loaded_repos: Vec<String> = Vec::new();
        if options.persist_enabled {
            if let Some(ref store) = engine.index_store {
                // The stores are independent files, and reading the largest
                // ones one after another delays the start of indexing.
                let cached: Vec<(String, RepoMetadata, Vec<Symbol>)> = expanded_repos
                    .par_iter()
                    .filter_map(|repo_path| {
                        let persisted = store.load_repo(repo_path).ok()?;
                        if persisted.files.is_empty() {
                            return None;
                        }
                        let repo_name = match canonical_repo_key(repo_path) {
                            Ok(k) => k,
                            Err(e) => {
                                warn!("Skipping cached repo {:?}: {}", repo_path, e);
                                return None;
                            }
                        };

                        // Load symbols from persisted index
                        let symbols: Vec<Symbol> = persisted
                            .files
                            .values()
                            .flat_map(|f| f.symbols.clone())
                            .collect();

                        info!(
                            "Loaded {} symbols from persisted index for {}",
                            symbols.len(),
                            repo_name
                        );

                        // Calculate metadata from persisted data
                        let mut languages: HashMap<String, LanguageStats> = HashMap::new();
                        let mut total_lines = 0;

                        for file_meta in persisted.files.values() {
                            let ext = file_meta
                                .path
                                .extension()
                                .and_then(|e| e.to_str())
                                .unwrap_or("unknown");
                            let lang = ext_to_language(ext);
                            let stats = languages.entry(lang).or_default();
                            stats.file_count += 1;
                            stats.byte_count += file_meta.size as usize;
                            // Estimate lines from symbols
                            let max_line = file_meta
                                .symbols
                                .iter()
                                .map(|s| s.end_line)
                                .max()
                                .unwrap_or(0);
                            stats.line_count += max_line;
                            total_lines += max_line;
                        }

                        let metadata = RepoMetadata {
                            name: repo_name.clone(),
                            path: repo_path.clone(),
                            file_count: persisted.files.len(),
                            total_lines,
                            languages,
                            last_indexed: SystemTime::UNIX_EPOCH
                                + std::time::Duration::from_secs(persisted.updated_at),
                            head_hash: persisted.head_hash.clone(),
                            cdb_hash: persisted.cdb_hash.clone(),
                            cdb_head_hash: persisted.cdb_head_hash.clone(),
                            options_hash: persisted.options_hash.clone(),
                            logic_version: persisted.logic_version,
                        };

                        Some((repo_name, metadata, symbols))
                    })
                    .collect();
                for (repo_name, metadata, symbols) in cached {
                    engine.repos.insert(repo_name.clone(), metadata);
                    engine.symbols.insert(repo_name.clone(), symbols);
                    loaded_repos.push(repo_name);
                }
            }
        }

        // Initialize call graphs BEFORE indexing (must exist for index_repo to populate them)
        if options.call_graph_enabled {
            for repo_path in &expanded_repos {
                if repo_path.exists() {
                    let repo_name = match canonical_repo_key(repo_path) {
                        Ok(k) => k,
                        Err(e) => {
                            warn!("Skipping call graph init for {:?}: {}", repo_path, e);
                            continue;
                        }
                    };
                    let call_graph = CallGraph::new();
                    info!("Call graph initialized for repository: {}", repo_name);
                    engine.call_graphs.insert(repo_name, call_graph);
                }
            }
        }

        // Initialize git repos BEFORE returning, same as call graphs above:
        // GitRepo::new is a single fast `git rev-parse` subprocess call, unlike
        // the deferred embedding/symbol indexing, so there's no reason to make
        // get_branch_info/get_modified_files callers race complete_initialization().
        if options.git_enabled {
            for repo_path in &expanded_repos {
                if repo_path.exists() {
                    let repo_name = match canonical_repo_key(repo_path) {
                        Ok(k) => k,
                        Err(e) => {
                            warn!("Skipping git init for {:?}: {}", repo_path, e);
                            continue;
                        }
                    };

                    match GitRepo::new(repo_path) {
                        Ok(git_repo) => {
                            info!("Git enabled for repository: {}", repo_name);
                            engine.git_repos.insert(repo_name, git_repo);
                        }
                        Err(e) => {
                            warn!("Failed to initialize git for {}: {}", repo_name, e);
                        }
                    }
                }
            }
        }

        // Initialize watch mode if enabled
        if options.watch_enabled {
            info!("Watch mode enabled - monitoring for file changes");
            // Note: Watch mode runs asynchronously. Use process_watch_events() to handle changes.
        }

        // NOTE: We now return the engine IMMEDIATELY without blocking on indexing.
        // This allows the MCP server to respond to initialize requests quickly.
        // Call complete_initialization() to finish indexing in the background.
        info!(
            "Engine created (initialization deferred for {} repos)",
            total_repos
        );

        Ok(engine)
    }

    /// Gracefully stop the metrics flush task and write a final snapshot.
    ///
    /// Should be called before the process exits so the last few minutes of
    /// metrics activity aren't lost. The background flush task is signalled,
    /// performs a final write, then exits; this function awaits it.
    pub async fn shutdown(&self) {
        // Wake the flush task so it writes immediately rather than waiting for
        // the next tick.
        self.metrics.notify_shutdown();
        let handle = self.metrics_flush_task.lock().take();
        if let Some(handle) = handle {
            if let Err(e) = handle.await {
                if !e.is_cancelled() {
                    warn!("Metrics flush task ended abnormally: {}", e);
                }
            }
        }
        // Belt-and-braces: also do an explicit flush in case the task already
        // exited or never started.
        if let Err(e) = self.metrics.flush() {
            warn!("Final metrics flush failed: {}", e);
        }
        // A definition-map build has nothing worth saving half-done — its map
        // only exists once it commits — so drop it rather than wait out a
        // whole-repo parse.
        self.definition_builds.retain(|_, handle| {
            handle.abort();
            false
        });
    }

    /// Complete the deferred initialization by indexing all repositories
    /// and initializing git. This should be called in the background after
    /// the engine is created to allow the MCP server to respond quickly.
    pub async fn complete_initialization(&self) -> Result<()> {
        if self.initialization_complete.load(Ordering::Acquire) {
            info!("Initialization already complete, skipping");
            return Ok(());
        }

        info!("Starting background initialization");

        // For repos loaded from persistence: index_repo still runs to rebuild the
        // BM25 search index and call graph (which are not persisted), but it
        // skips the expensive embedding indexing since symbols are already cached.
        // For repos not in the cache: do a full fresh index and save afterwards.
        let mut any_freshly_indexed = false;
        // A cache-loaded repo whose fingerprint went stale is rebuilt in memory
        // by index_repo but, unlike a fresh repo, would otherwise never be
        // written back — so the rebuilt symbols and the new fingerprint must be
        // persisted too, else the same rebuild repeats on every startup.
        let mut any_rebuilt = false;

        let repo_paths = self.registered_repo_paths();
        let total_repos = repo_paths.len();
        let mut done_repos = 0;
        for repo_path in &repo_paths {
            let repo_name = match canonical_repo_key(repo_path) {
                Ok(k) => k,
                Err(e) => {
                    warn!("Skipping indexing of {:?}: {}", repo_path, e);
                    continue;
                }
            };

            let from_cache = self.repos.contains_key(&repo_name);
            // Checked before index_repo, which updates the in-memory fingerprint.
            let fingerprint_stale = from_cache && !self.fingerprint_matches(&repo_name, repo_path);
            if from_cache {
                info!(
                    "Repository {} loaded from cache; rebuilding search index and call graph",
                    repo_name
                );
            } else {
                info!("Indexing repository: {:?}", repo_path);
            }

            if repo_path.exists() {
                // A query landing mid-build would be answered from a repo whose
                // symbols are still being filled in. Symbols loaded from the
                // cache with a matching fingerprint stay as they are.
                let mut leases = self.begin_update_window().await;
                if from_cache && !fingerprint_stale {
                    leases.add_keeping_symbols(self, &repo_name).await;
                } else {
                    leases.add(self, &repo_name).await;
                }
                let indexed = self.index_repo(repo_path).await;
                // index_repo() adds the symbols of newly pulled-in files. A
                // find_symbols answer cached before that would leave them out.
                leases.add(self, &repo_name).await;
                self.query_cache.invalidate_for_repo(&repo_name);
                if let Err(e) = indexed {
                    warn!("Failed to index {:?}: {}", repo_path, e);
                } else {
                    self.indexed_repos_count.fetch_add(1, Ordering::Release);
                    if !from_cache {
                        any_freshly_indexed = true;
                    } else if fingerprint_stale {
                        any_rebuilt = true;
                    }
                }
            } else {
                warn!("Repository path does not exist: {:?}", repo_path);
            }
            self.startup_pass_done.insert(repo_name.clone());
            done_repos += 1;
            info!(
                "Indexed {}/{} repositories: {}",
                done_repos, total_repos, repo_name
            );

            // Dropping the leases put the first query waiting on this repo in
            // this worker's LIFO slot, which no other worker steals. The next
            // index_repo() blocks this worker for seconds without awaiting.
            tokio::task::yield_now().await;
        }

        // Persist the freshly-built index so subsequent startups skip embedding
        // re-indexing (the expensive serial part).
        if self.options.persist_enabled && (any_freshly_indexed || any_rebuilt) {
            if let Err(e) = self.save_index().await {
                warn!("Failed to save index to disk: {}", e);
            }
        }

        // Warm clangd now so the cross-validation path is ready before the
        // first C/C++ query, rather than racing a cold preamble/index build.
        if let Some(lsp) = &self.lsp_manager {
            // Servers are per repo, so warm each repo's C/C++ backends rooted at
            // that repo rather than starting a single shared server.
            for repo in self.repos.iter() {
                // gtags-only repos never start a language server.
                if self.lsp_augment_disabled(repo.key()) {
                    continue;
                }
                let mut has_c = false;
                let mut has_cpp = false;
                for lang in repo.value().languages.keys() {
                    match lang.as_str() {
                        "c" | "C" => has_c = true,
                        "cpp" | "C++" => has_cpp = true,
                        _ => {}
                    }
                }
                if !has_c && !has_cpp {
                    continue;
                }
                let repo_path = PathBuf::from(repo.key());
                if has_c {
                    lsp.warm_up(&repo_path, "c").await;
                }
                if has_cpp {
                    lsp.warm_up(&repo_path, "cpp").await;
                }
            }
        }

        // All repos are indexed; build the derived cross-repo federation
        // before the engine reports itself ready for queries.
        self.rebuild_workspace_call_graph();
        self.initialization_complete.store(true, Ordering::Release);
        info!("Background initialization complete");
        // The initial build's transient buffers (parse trees, cleared content
        // strings) are the bulk of glibc's retained high-water mark — trim
        // before measuring so the startup RSS reflects the live working set.
        Self::return_freed_heap_to_os();
        let memory = self.memory_report();
        info!("{}", memory.summary_line());
        // Persist the snapshot so the offline `narsil-xref stats` command can
        // report it; written by the next periodic/shutdown/Drop flush.
        self.metrics.set_memory_report(memory);

        Ok(())
    }

    /// Load `.narsil/workspace.json` from the process working directory, the
    /// same convention as the `.narsil.yaml` project config. A missing file
    /// means no manifest; read and parse failures are logged and yield an
    /// empty manifest. Role values outside "kernel"/"userspace" are logged
    /// and skipped per entry, never silent.
    pub fn load_workspace_manifest(&self) -> WorkspaceManifest {
        let path = PathBuf::from(".narsil/workspace.json");
        if !path.exists() {
            return WorkspaceManifest::default();
        }
        let contents = match std::fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(e) => {
                warn!(
                    "Failed to read workspace manifest {}: {}",
                    path.display(),
                    e
                );
                return WorkspaceManifest::default();
            }
        };
        let raw: RawWorkspaceManifest = match serde_json::from_str(&contents) {
            Ok(raw) => raw,
            Err(e) => {
                warn!(
                    "Failed to parse workspace manifest {}: {}",
                    path.display(),
                    e
                );
                return WorkspaceManifest::default();
            }
        };
        let mut manifest = WorkspaceManifest::default();
        // A user row replaces the whole built-in list on the same header key.
        for (header, handlers) in raw.uring_cmd_handlers {
            manifest.uring_cmd_handlers.insert(header, handlers);
        }
        for (repo, value) in raw.roles {
            match serde_json::from_value::<RepoRole>(value) {
                Ok(role) => {
                    manifest.roles.insert(repo, role);
                }
                Err(e) => warn!(
                    "workspace manifest {}: ignoring role for repo {}: {}",
                    path.display(),
                    repo,
                    e
                ),
            }
        }
        manifest
    }

    /// Every `SYSCALL_DEFINEn`/`COMPAT_SYSCALL_DEFINEn` definition site in
    /// `repo` — the canonical repo path, the same key `call_graphs` uses —
    /// sorted by (file, line). Recognition is the `syscall_define_name` +
    /// `syscall_body_of` pair `try_extract_function` and
    /// `collect_syscall_symbols` use, so a bare macro use with no body is not
    /// a site. Results are cached under the repo fingerprint (the tuple
    /// `fingerprint_matches` compares), so a repeat call re-walks only a
    /// changed repo; with neither a git HEAD nor a compile_commands.json the
    /// cache is invalid and the repo is always walked.
    pub fn find_syscall_define_sites(&self, repo: &str) -> Vec<SyscallDefineSite> {
        let repo_path = Path::new(repo);
        let head_hash = self.git_head_hash(repo_path);
        let cdb_hash = self.compile_commands_hash(repo_path);
        // With neither a git HEAD nor a compile_commands.json there is no
        // fingerprint to prove freshness, so the cache is invalid and the repo
        // is always walked — the same rule fingerprint_matches applies.
        let cache_valid = head_hash.is_some() || cdb_hash.is_some();
        let fingerprint = (
            head_hash,
            cdb_hash,
            self.index_options_hash(repo, repo_path),
            crate::persist::INDEX_LOGIC_VERSION,
        );
        if cache_valid {
            if let Some(cached) = self.syscall_define_sites_cache.get(repo) {
                let (cached_fingerprint, cached_sites) = cached.value();
                if *cached_fingerprint == fingerprint {
                    return cached_sites.clone();
                }
            }
        }
        let walker = ignore::WalkBuilder::new(repo_path)
            .hidden(true)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .require_git(false)
            .build();

        let mut sites = Vec::new();
        for entry in walker.filter_map(|e| e.ok()) {
            if !entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                continue;
            }
            let path = entry.path();
            if is_merge_conflict_artifact(path) {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            // is_c_source_ext also accepts "S"/"s" for the compile_commands
            // filter, but parse_to_tree has no assembly grammar: without this
            // exclusion every assembly file would fail to parse and warn.
            if !is_c_source_ext(ext) || matches!(ext, "S" | "s") {
                continue;
            }
            let content = match std::fs::read_to_string(path) {
                Ok(content) => content,
                Err(e) => {
                    warn!(
                        "Failed to read {} scanning for SYSCALL_DEFINE sites: {}",
                        path.display(),
                        e
                    );
                    continue;
                }
            };

            // A file without SYSCALL_DEFINE in its text cannot contain a
            // SYSCALL_DEFINE call expression, so the skipped parse loses no site.
            if !content.contains("SYSCALL_DEFINE") {
                continue;
            }
            let tree = match self.parser.parse_to_tree(path, &content) {
                Ok(tree) => tree,
                Err(e) => {
                    warn!(
                        "Failed to parse {} scanning for SYSCALL_DEFINE sites: {}",
                        path.display(),
                        e
                    );
                    continue;
                }
            };
            let file = path
                .strip_prefix(repo_path)
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned();
            let source = content.as_bytes();
            let mut stack = vec![tree.root_node()];
            while let Some(node) = stack.pop() {
                if node.kind() == "call_expression" {
                    if let (Some(name), Some(_body)) =
                        (syscall_define_name(node, source), syscall_body_of(node))
                    {
                        sites.push(SyscallDefineSite {
                            name,
                            file: file.clone(),
                            line: node.start_position().row + 1,
                        });
                    }
                }
                let mut cursor = node.walk();
                for child in node.children(&mut cursor) {
                    stack.push(child);
                }
            }
        }
        sites.sort_by(|a, b| (&a.file, a.line).cmp(&(&b.file, b.line)));
        self.syscall_define_sites_cache
            .insert(repo.to_string(), (fingerprint, sites.clone()));
        sites
    }

    /// Whether every named file exists at the root of `repo`, the canonical
    /// repo path. Role inference reads Kbuild, Kconfig and MAINTAINERS all
    /// present as a kernel signal.
    pub fn has_root_files(&self, repo: &str, names: &[&str]) -> bool {
        names
            .iter()
            .all(|name| Path::new(repo).join(name).is_file())
    }

    /// Role of `repo` when the workspace manifest omits it. Two signals,
    /// either one sufficient for Kernel: any SYSCALL_DEFINE site in the
    /// repo's C sources, or Kbuild, Kconfig and MAINTAINERS all present at
    /// the repo root. Otherwise Userspace.
    pub fn infer_repo_role(&self, repo: &str) -> RepoRole {
        if !self.find_syscall_define_sites(repo).is_empty() {
            return RepoRole::Kernel;
        }
        if self.has_root_files(repo, &["Kbuild", "Kconfig", "MAINTAINERS"]) {
            return RepoRole::Kernel;
        }
        RepoRole::Userspace
    }

    /// Role of every repo with a built call graph: the manifest `roles` entry
    /// when present, else inference. Manifest keys outside the indexed repos
    /// are logged and ignored; a known repo without a built graph is logged
    /// and skipped until it has one. Inference walks the repo's files, so only
    /// repos with a built graph are visited.
    pub fn resolve_roles(&self) -> HashMap<String, RepoRole> {
        let manifest = self.load_workspace_manifest();
        for repo in manifest.roles.keys() {
            if !self.repos.contains_key(repo) {
                warn!(
                    "workspace manifest: ignoring role for unknown repo {}",
                    repo
                );
            } else if !self.call_graphs.contains_key(repo) {
                warn!(
                    "workspace manifest: repo {} has a role but no built call graph yet, skipped",
                    repo
                );
            }
        }
        let repos: Vec<String> = self
            .call_graphs
            .iter()
            .map(|entry| entry.key().clone())
            .collect();
        let mut roles = HashMap::new();
        for repo in repos {
            let role = match manifest.roles.get(&repo).copied() {
                Some(role) => role,
                None => self.infer_repo_role(&repo),
            };
            roles.insert(repo, role);
        }
        roles
    }

    /// Split `roles` into (kernel repos, userspace repos), both sorted. A repo
    /// without a built call graph is logged and skipped. Only a built graph
    /// supplies definitions, edges or syscall sites to federate.
    pub fn partition_by_role(
        &self,
        roles: &HashMap<String, RepoRole>,
    ) -> (Vec<String>, Vec<String>) {
        let mut kernel_repos = Vec::new();
        let mut userspace_repos = Vec::new();
        for (repo, role) in roles {
            if !self.call_graphs.contains_key(repo) {
                warn!(
                    "workspace roles: repo {} has no built call graph, skipped",
                    repo
                );
                continue;
            }
            match role {
                RepoRole::Kernel => kernel_repos.push(repo.clone()),
                RepoRole::Userspace => userspace_repos.push(repo.clone()),
            }
        }
        kernel_repos.sort();
        userspace_repos.sort();
        (kernel_repos, userspace_repos)
    }

    /// Rebuild the workspace federation from the current per-repo call_graphs.
    /// Called after initial indexing and after any single repo rebuilds. First
    /// cut: rebuild the whole federation on any repo change; a per-repo
    /// targeted refresh comes later. Implements passes 1-3 and the syscall
    /// boundary: the definition index, the cross-repo links, the kernel entry
    /// table and the userspace trap sites (read from the raw sites each
    /// repo's call-graph walk collected), and the drop counts for the edges
    /// that must not link. Sync and walks files through
    /// resolve_roles/inference, so it blocks the calling executor thread; the
    /// find_syscall_define_sites fingerprint cache limits that walk to
    /// changed repos.
    fn rebuild_workspace_call_graph(&self) {
        // Read the compiled map directly: repo_settings_entry() falls back to
        // the main repo for worktrees, which would give a worktree its main
        // repo's links.
        let dep_order: HashMap<String, Vec<String>> = self
            .repo_settings
            .iter()
            .map(|(key, compiled)| (key.clone(), compiled.links_to.clone()))
            .collect();
        let mut ws = WorkspaceCallGraph {
            roles: self.resolve_roles(),
            dep_order,
            ..Default::default()
        };
        let (kernel_repos, userspace_repos) = self.partition_by_role(&ws.roles);

        // Pass 1: global definition index, USERSPACE ONLY. A kernel repo
        // contributes no targets, not even its tools/ nodes — selftest names
        // (reader, writer, main) would only add ambiguity.
        for repo in &userspace_repos {
            let Some(g) = self.call_graphs.get(repo) else {
                continue;
            };
            for (bare, loc) in g.iter_definitions(repo) {
                ws.defs.entry(bare).or_default().push(loc);
            }
        }

        // Pass 2: promote external leaves to CrossRepoEdge. Sources: every
        // userspace repo plus the KERNEL_USERSPACE_DIRS nodes of a kernel repo
        // (effective_role); real kernel nodes are never sources.
        for repo in userspace_repos.iter().chain(kernel_repos.iter()) {
            let Some(g) = self.call_graphs.get(repo) else {
                continue;
            };
            for (_, caller_loc) in g.iter_definitions(repo) {
                let from_role = effective_role(ws.role_of(repo), &caller_loc);
                if from_role == RepoRole::Kernel {
                    continue;
                }
                for edge in g.get_callees(&caller_loc.key) {
                    if g.contains_node(&edge.target) {
                        continue; // intra-repo, already resolved
                    }
                    let Some(to) = ws.resolve_external(repo, bare_name_of(&edge.target)) else {
                        continue;
                    };
                    match classify_edge(from_role, ws.role_of(&to.loc.repo)) {
                        BoundaryVerdict::Allow => {
                            ws.record_cross_repo(&caller_loc, &to, &edge)
                        }
                        _ => unreachable!(
                            "resolve_external only returns userspace-repo targets and sources are effective-userspace"
                        ),
                    }
                }
            }
        }

        // Syscall boundary: the kernel entry table, per kernel repo so a
        // worktree cannot shadow the main repo, then the userspace trap
        // sites read from the raw sites each repo's call-graph walk collected.
        let mut boundary = SyscallBoundary::default();
        for kernel_repo in &kernel_repos {
            boundary.entries.insert(
                kernel_repo.clone(),
                self.index_syscall_definitions(kernel_repo),
            );
        }
        for repo in userspace_repos.iter().chain(kernel_repos.iter()) {
            let (sites, not_literal) = self.detect_syscall_sites(repo);
            ws.dropped.trap_number_not_literal += not_literal;
            for mut syscall_edge in sites {
                if effective_role(ws.role_of(repo), &syscall_edge.from) == RepoRole::Kernel {
                    continue;
                }
                // A kernel repo's own tools/ selftests trap into their own
                // kernel; any other repo reaches only a kernel repo its
                // links_to lists, first match wins.
                syscall_edge.to = if let Some(own_entries) = boundary.entries.get(repo) {
                    own_entries.get(&syscall_edge.syscall).cloned()
                } else {
                    ws.dep_order.get(repo).and_then(|links| {
                        links.iter().find_map(|link| {
                            boundary
                                .entries
                                .get(link)
                                .and_then(|entries| entries.get(&syscall_edge.syscall).cloned())
                        })
                    })
                };
                boundary
                    .sites
                    .entry(endpoint_id(&syscall_edge.from.repo, &syscall_edge.from.key))
                    .or_default()
                    .push(syscall_edge.clone());
                if let Some(to) = &syscall_edge.to {
                    // Reverse index: kernel entry -> its userspace callers.
                    boundary
                        .callers
                        .entry(endpoint_id(&to.repo, &to.key))
                        .or_default()
                        .push(syscall_edge);
                }
            }
        }

        // URING_CMD submissions: liburing hides the trap behind plain
        // functions, so the syscall walk never sees them. Join each recorded
        // site to the kernel handlers its file's includes name; with no
        // kernel-role repo indexed there is nothing to join, silently.
        if !kernel_repos.is_empty() {
            let handler_table = self.load_workspace_manifest().uring_cmd_handlers;
            for repo in userspace_repos.iter().chain(kernel_repos.iter()) {
                let Some(g) = self.call_graphs.get(repo) else {
                    continue;
                };
                for (call_file, raw) in g.raw_uring_cmd_files() {
                    // The first mapped include names the handler list; a file
                    // with no mapped include yields no edge and no count.
                    let Some(handlers) = raw
                        .includes
                        .iter()
                        .find_map(|include| handler_table.get(include))
                    else {
                        continue;
                    };
                    for handler in handlers {
                        // The first linked kernel repo defining the handler
                        // wins; an unlisted kernel repo never receives the edge.
                        let mut targets = Vec::new();
                        if let Some(links) = ws.dep_order.get(repo) {
                            for link in links {
                                if ws.role_of(link) != RepoRole::Kernel {
                                    continue;
                                }
                                let Some(kernel_graph) = self.call_graphs.get(link) else {
                                    continue;
                                };
                                for key in kernel_graph.lookup_by_name(handler) {
                                    targets.push(kernel_graph.location_of(link, &key));
                                }
                                if !targets.is_empty() {
                                    break;
                                }
                            }
                        }
                        for site in &raw.sites {
                            // The walk recorded the site only under an existing
                            // caller node; skip defensively when the graph changed.
                            if !g.contains_node(&site.caller_key) {
                                continue;
                            }
                            let from = g.location_of(repo, &site.caller_key);
                            if effective_role(ws.role_of(repo), &from) == RepoRole::Kernel {
                                continue;
                            }
                            match targets.len() {
                                1 => ws.record_cross_repo(
                                    &from,
                                    &ResolvedTarget {
                                        loc: targets[0].clone(),
                                        kind: ResolutionKind::UringCmd,
                                    },
                                    &CallEdge {
                                        target: handler.clone(),
                                        file_path: call_file.clone(),
                                        line: site.call_line,
                                        column: 0,
                                        call_type: CallType::Direct,
                                        scope_hint: None,
                                        confirmed_by: SourceSet::TREE_SITTER,
                                        line_conflicts: Vec::new(),
                                    },
                                ),
                                0 => {
                                    if self.uring_cmd_handler_warned.insert(handler.clone()) {
                                        warn!(
                                            "workspace: URING_CMD handler {} named in {} has no definition in a linked kernel repo",
                                            handler, call_file
                                        );
                                    }
                                    ws.dropped.uring_cmd_handler_unresolved += 1;
                                }
                                _ => {
                                    if self.uring_cmd_handler_warned.insert(handler.clone()) {
                                        warn!(
                                            "workspace: URING_CMD handler {} named in {} is ambiguous: {} kernel definitions",
                                            handler, call_file, targets.len()
                                        );
                                    }
                                    ws.dropped.uring_cmd_handler_unresolved += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass 3: count the boundary attempts that must not link. Runs after
        // the boundary exists, so syscall_only counts against the boundary
        // names, never against the kernel's whole symbol table. Sources are
        // the same nodes as pass 2 (effective_role).
        for repo in userspace_repos.iter().chain(kernel_repos.iter()) {
            let Some(g) = self.call_graphs.get(repo) else {
                continue;
            };
            for (_, caller_loc) in g.iter_definitions(repo) {
                if effective_role(ws.role_of(repo), &caller_loc) == RepoRole::Kernel {
                    continue;
                }
                for edge in g.get_callees(&caller_loc.key) {
                    if g.contains_node(&edge.target) {
                        continue;
                    }
                    let bare = bare_name_of(&edge.target);
                    if ws.resolve_external(repo, bare).is_some() {
                        continue; // linked in pass 2
                    }
                    if ws.defs.contains_key(bare) {
                        ws.dropped.not_listed += 1;
                        continue;
                    }
                    if boundary.entries.values().any(|entries| entries.contains_key(bare)) {
                        // userspace named a syscall without the gateway
                        ws.dropped.syscall_only += 1;
                    }
                }
            }
        }
        // Real kernel nodes only: a kernel node naming a symbol some
        // userspace repo defines is a forbidden kernel->userspace edge.
        for repo in &kernel_repos {
            let Some(g) = self.call_graphs.get(repo) else {
                continue;
            };
            for (_, caller_loc) in g.iter_definitions(repo) {
                if in_kernel_userspace_dir(&caller_loc) {
                    continue; // userspace code, counted above
                }
                for edge in g.get_callees(&caller_loc.key) {
                    if g.contains_node(&edge.target) {
                        continue;
                    }
                    if ws.defs.contains_key(bare_name_of(&edge.target)) {
                        ws.dropped.kernel_to_user += 1;
                    }
                }
            }
        }

        self.workspace_graph.store(Arc::new(ws));
        self.syscall_boundary.store(Arc::new(boundary));
    }

    /// Bind each SYSCALL_DEFINE site of a kernel repo to the call-graph node
    /// ordinary indexing synthesised for it, keyed by syscall name. A site
    /// whose node is absent is skipped and counted in a warning, never silent.
    fn index_syscall_definitions(&self, kernel_repo: &str) -> HashMap<String, SymbolLocation> {
        let sites = self.find_syscall_define_sites(kernel_repo);
        let mut entries = HashMap::new();
        let Some(g) = self.call_graphs.get(kernel_repo) else {
            return entries;
        };
        let mut skipped = 0usize;
        for site in sites {
            let key = CallGraph::qualified_key(&site.file, &site.name);
            if g.contains_node(&key) {
                entries.insert(site.name, g.location_of(kernel_repo, &key));
            } else {
                skipped += 1;
            }
        }
        if skipped > 0 {
            warn!(
                "repo {}: {} SYSCALL_DEFINE sites matched no call-graph node, left out of the syscall boundary",
                kernel_repo, skipped
            );
        }
        entries
    }

    /// The syscall sites of one repo, wrapped from the raw sites its
    /// call-graph walk collected, plus the count of trap-wrapper calls whose
    /// number was not a __NR_*/SYS_* literal. A repo without a built call
    /// graph yields no sites. Inline-asm traps are not call expressions, so
    /// they are absent from the list; that gap is warned once per repo.
    fn detect_syscall_sites(&self, repo: &str) -> (Vec<SyscallEdge>, usize) {
        let Some(g) = self.call_graphs.get(repo) else {
            return (Vec::new(), 0);
        };
        if self.inline_asm_trap_warned.insert(repo.to_string()) {
            warn!(
                "repo {}: inline-asm syscall traps are not detectable from call expressions, so the syscall site list may be incomplete",
                repo
            );
        }
        let mut edges = Vec::new();
        let mut not_literal = 0usize;
        for (call_file, sites) in g.raw_syscall_sites() {
            for site in sites {
                let (syscall, number_symbol) = match (&site.syscall, &site.number_symbol) {
                    (Some(syscall), Some(number_symbol)) => (syscall, number_symbol),
                    _ => {
                        not_literal += 1;
                        continue;
                    }
                };
                // The walk recorded the site only under an existing caller
                // node; skip defensively when the graph changed since.
                if !g.contains_node(&site.caller_key) {
                    continue;
                }
                edges.push(SyscallEdge {
                    from: g.location_of(repo, &site.caller_key),
                    syscall: syscall.clone(),
                    number_symbol: number_symbol.clone(),
                    to: None,
                    call_file: call_file.clone(),
                    call_line: site.call_line,
                });
            }
        }
        (edges, not_literal)
    }

    /// Every definition of `function` in `repo`'s graph, as locations. A bare
    /// name seeds a walk from all its definitions, the same answer the
    /// per-repo queries give; no match, or no graph for the repo, is an error
    /// naming both.
    fn resolve_start(&self, repo: &str, function: &str) -> Result<Vec<SymbolLocation>> {
        let graph = self.call_graphs.get(repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;
        let keys = graph.keys_for_query(function);
        if keys.is_empty() {
            return Err(anyhow!(
                "function '{}' has no definition in repo '{}'",
                function,
                repo
            ));
        }
        Ok(keys
            .iter()
            .map(|key| graph.location_of(repo, key))
            .collect())
    }

    /// Successors of `loc` for one walk step, each with the kind of edge that
    /// reaches it, with the boundary policy applied and every refused edge
    /// counted into `walk_stats`. Callees reads the per-repo calls, the
    /// outbound cross-repo edges and the syscall sites; callers reads the
    /// called_by mirror, the inbound edges and the reverse syscall index,
    /// whose gateway reversal enqueues the trap site's caller.
    fn workspace_successors(
        &self,
        ws: &WorkspaceCallGraph,
        boundary: &SyscallBoundary,
        loc: &SymbolLocation,
        step: WalkStep,
        walk_stats: &mut DropCounts,
    ) -> Vec<(SymbolLocation, WalkEdgeKind)> {
        let loc_role = effective_role(ws.role_of(&loc.repo), loc);
        let endpoint = endpoint_id(&loc.repo, &loc.key);
        let mut successors = Vec::new();
        if let Some(graph) = self.call_graphs.get(&loc.repo) {
            let edges = match step {
                WalkStep::Callees => graph.get_callees(&loc.key),
                WalkStep::Callers => graph.get_callers(&loc.key),
            };
            for edge in edges {
                // An unresolved external call is a bare-name target, not a node.
                if !graph.contains_node(&edge.target) {
                    continue;
                }
                let candidate = graph.location_of(&loc.repo, &edge.target);
                match step {
                    WalkStep::Callees => {
                        if loc_role == RepoRole::Kernel && in_kernel_userspace_dir(&candidate) {
                            walk_stats.kernel_to_user += 1;
                            continue;
                        }
                        successors.push((candidate, intra_edge_kind(loc_role)));
                    }
                    WalkStep::Callers => {
                        // The call runs candidate -> loc, so the verdict argues
                        // the candidate as the caller, not the traversal order.
                        let caller_role = effective_role(ws.role_of(&candidate.repo), &candidate);
                        match classify_edge(caller_role, loc_role) {
                            BoundaryVerdict::Allow => {
                                successors.push((candidate, intra_edge_kind(caller_role)))
                            }
                            BoundaryVerdict::Forbidden => walk_stats.kernel_to_user += 1,
                            BoundaryVerdict::SyscallOnly => walk_stats.syscall_only += 1,
                        }
                    }
                }
            }
        }
        match step {
            WalkStep::Callees => {
                if let Some(edges) = ws.outbound.get(&endpoint) {
                    for edge in edges.value() {
                        match classify_edge(loc_role, ws.role_of(&edge.to.repo)) {
                            BoundaryVerdict::Allow => successors
                                .push((edge.to.clone(), WalkEdgeKind::CrossRepo(edge.resolved_by))),
                            // A URING_CMD handler edge is the permitted
                            // userspace->kernel crossing for opcode
                            // submissions, like the syscall gateway.
                            BoundaryVerdict::SyscallOnly
                                if edge.resolved_by == ResolutionKind::UringCmd =>
                            {
                                successors.push((
                                    edge.to.clone(),
                                    WalkEdgeKind::CrossRepo(edge.resolved_by),
                                ))
                            }
                            BoundaryVerdict::Forbidden => walk_stats.kernel_to_user += 1,
                            BoundaryVerdict::SyscallOnly => walk_stats.syscall_only += 1,
                        }
                    }
                }
                if let Some(sites) = boundary.sites.get(&endpoint) {
                    for site in sites.value() {
                        if let Some(to) = &site.to {
                            successors.push((to.clone(), WalkEdgeKind::SyscallGateway));
                        }
                    }
                }
            }
            WalkStep::Callers => {
                if let Some(edges) = ws.inbound.get(&endpoint) {
                    for edge in edges.value() {
                        let caller_role = effective_role(ws.role_of(&edge.from.repo), &edge.from);
                        match classify_edge(caller_role, loc_role) {
                            BoundaryVerdict::Allow => successors.push((
                                edge.from.clone(),
                                WalkEdgeKind::CrossRepo(edge.resolved_by),
                            )),
                            // The reversal of the permitted URING_CMD crossing.
                            BoundaryVerdict::SyscallOnly
                                if edge.resolved_by == ResolutionKind::UringCmd =>
                            {
                                successors.push((
                                    edge.from.clone(),
                                    WalkEdgeKind::CrossRepo(edge.resolved_by),
                                ))
                            }
                            BoundaryVerdict::Forbidden => walk_stats.kernel_to_user += 1,
                            BoundaryVerdict::SyscallOnly => walk_stats.syscall_only += 1,
                        }
                    }
                }
                // The gateway reversal: the userspace sites trapping into this
                // kernel entry. Their call runs userspace->kernel and is
                // permitted because these edges are SyscallEdges.
                if let Some(sites) = boundary.callers.get(&endpoint) {
                    for site in sites.value() {
                        successors.push((site.from.clone(), WalkEdgeKind::SyscallGateway));
                    }
                }
            }
        }
        successors
    }

    /// Breadth-first walk from every definition of `function` in `repo`,
    /// stepping in `step`'s direction over the caller's federation snapshot,
    /// so the build-time drop counts the caller reads come from the same build
    /// the walk traversed. The start nodes are excluded from the result and
    /// the walk stops expanding at `max_depth`; the drop counts are per query,
    /// kept separate from the build-time counts. Each hit carries the kind of
    /// edge that reached it, recorded when the hit is enqueued so no start
    /// node needs a placeholder kind; the public structured methods map the
    /// hits back to their location-only tuples.
    fn walk_workspace(
        &self,
        ws: &WorkspaceCallGraph,
        boundary: &SyscallBoundary,
        repo: &str,
        function: &str,
        max_depth: usize,
        step: WalkStep,
    ) -> Result<(Vec<WorkspaceHit>, DropCounts)> {
        let starts = self.resolve_start(repo, function)?;
        let mut out = Vec::new();
        let mut walk_stats = DropCounts::default();
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        for start in starts {
            if seen.insert(endpoint_id(&start.repo, &start.key)) {
                queue.push_back((start, 0usize));
            }
        }
        while let Some((loc, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            for (next, kind) in self.workspace_successors(ws, boundary, &loc, step, &mut walk_stats)
            {
                if seen.insert(endpoint_id(&next.repo, &next.key)) {
                    out.push((next.clone(), depth + 1, kind));
                    queue.push_back((next, depth + 1));
                }
            }
        }
        Ok((out, walk_stats))
    }

    /// Transitive callees of `function` across the workspace: per-repo edges,
    /// cross-repo links and the syscall gateway.
    pub async fn get_callees_workspace(
        &self,
        repo: &str,
        function: &str,
        max_depth: usize,
    ) -> Result<(Vec<(SymbolLocation, usize)>, DropCounts)> {
        let repo = self.resolve_repo(repo)?;
        let ws = self.workspace_graph.load_full();
        let boundary = self.syscall_boundary.load_full();
        let (hits, walk_stats) = self.walk_workspace(
            &ws,
            &boundary,
            &repo,
            function,
            max_depth,
            WalkStep::Callees,
        )?;
        Ok((
            hits.into_iter()
                .map(|(loc, depth, _)| (loc, depth))
                .collect(),
            walk_stats,
        ))
    }

    /// Mirror of get_callees_workspace over callers: per-repo called_by edges,
    /// inbound cross-repo edges and the reverse syscall index. The verdict
    /// classifies the call direction, so a kernel entry lists its userspace
    /// trap callers while a kernel caller of a tools/ node is refused.
    pub async fn get_callers_workspace(
        &self,
        repo: &str,
        function: &str,
        max_depth: usize,
    ) -> Result<(Vec<(SymbolLocation, usize)>, DropCounts)> {
        let repo = self.resolve_repo(repo)?;
        let ws = self.workspace_graph.load_full();
        let boundary = self.syscall_boundary.load_full();
        let (hits, walk_stats) = self.walk_workspace(
            &ws,
            &boundary,
            &repo,
            function,
            max_depth,
            WalkStep::Callers,
        )?;
        Ok((
            hits.into_iter()
                .map(|(loc, depth, _)| (loc, depth))
                .collect(),
            walk_stats,
        ))
    }

    /// Shortest workspace call path from `from` in `from_repo` to `to` in
    /// `to_repo`, walked like get_callees_workspace with predecessor tracking
    /// over the caller's federation snapshot. None when no target definition
    /// is reachable; a found path lists every node from the start to the
    /// target, each paired with the kind of edge that reached it — None for
    /// the start node, which no edge reaches.
    fn find_call_path_workspace_kinded(
        &self,
        ws: &WorkspaceCallGraph,
        boundary: &SyscallBoundary,
        from_repo: &str,
        from: &str,
        to_repo: &str,
        to: &str,
    ) -> Result<(Option<Vec<WorkspacePathHop>>, DropCounts)> {
        let starts = self.resolve_start(from_repo, from)?;
        let targets: HashSet<String> = match self.call_graphs.get(to_repo) {
            Some(graph) => graph
                .keys_for_query(to)
                .iter()
                .map(|key| endpoint_id(to_repo, key))
                .collect(),
            None => HashSet::new(),
        };
        let mut walk_stats = DropCounts::default();
        if targets.is_empty() {
            return Ok((None, walk_stats));
        }
        let mut seen = HashSet::new();
        let mut parent: HashMap<String, (String, SymbolLocation, WalkEdgeKind)> = HashMap::new();
        let mut queue = VecDeque::new();
        for start in starts {
            if seen.insert(endpoint_id(&start.repo, &start.key)) {
                queue.push_back(start);
            }
        }
        let mut reached = None;
        while let Some(loc) = queue.pop_front() {
            let id = endpoint_id(&loc.repo, &loc.key);
            if targets.contains(&id) {
                reached = Some((id, loc));
                break;
            }
            for (next, kind) in
                self.workspace_successors(ws, boundary, &loc, WalkStep::Callees, &mut walk_stats)
            {
                let next_id = endpoint_id(&next.repo, &next.key);
                if seen.insert(next_id.clone()) {
                    parent.insert(next_id, (id.clone(), loc.clone(), kind));
                    queue.push_back(next);
                }
            }
        }
        let path = reached.map(|(target_id, target_loc)| {
            let mut hops = Vec::new();
            let mut current = target_id;
            let mut current_loc = target_loc;
            loop {
                match parent.get(&current) {
                    Some((parent_id, parent_loc, kind)) => {
                        hops.push((current_loc, Some(*kind)));
                        current = parent_id.clone();
                        current_loc = parent_loc.clone();
                    }
                    None => {
                        hops.push((current_loc, None));
                        break;
                    }
                }
            }
            hops.reverse();
            hops
        });
        Ok((path, walk_stats))
    }

    /// Shortest workspace call path from `from` in `from_repo` to `to` in
    /// `to_repo`, walked like get_callees_workspace with predecessor tracking.
    /// None when no target definition is reachable; a found path lists every
    /// node from the start to the target.
    pub async fn find_call_path_workspace(
        &self,
        from_repo: &str,
        from: &str,
        to_repo: &str,
        to: &str,
    ) -> Result<(Option<Vec<SymbolLocation>>, DropCounts)> {
        let from_repo = self.resolve_repo(from_repo)?;
        let to_repo = self.resolve_repo(to_repo)?;
        let ws = self.workspace_graph.load_full();
        let boundary = self.syscall_boundary.load_full();
        let (path, walk_stats) =
            self.find_call_path_workspace_kinded(&ws, &boundary, &from_repo, from, &to_repo, to)?;
        Ok((
            path.map(|hops| hops.into_iter().map(|(loc, _)| loc).collect()),
            walk_stats,
        ))
    }

    /// The configured repos split into (ready, not ready), both sorted. A
    /// workspace answer depends on which repos participated, so the readiness
    /// list joins the workspace cache key and the not-ready repos are named
    /// in the output: a partial answer must not read as complete.
    fn workspace_readiness(&self) -> (Vec<String>, Vec<String>) {
        let mut ready = Vec::new();
        let mut not_ready = Vec::new();
        for key in self.all_repo_keys() {
            if self.call_graph_ready(&key) {
                ready.push(key);
            } else {
                not_ready.push(key);
            }
        }
        ready.sort();
        not_ready.sort();
        (ready, not_ready)
    }

    /// Content fingerprint over every ready repo. A workspace page cached
    /// under the asked repo's hash alone would be served stale after any
    /// other repo the walk read changed.
    fn workspace_fingerprint(&self, ready: &[String]) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for repo in ready {
            hasher.update(repo.as_bytes());
            hasher.update(self.compute_repo_hash(repo).as_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    /// One workspace walk for a list-shaped tool, formatted in the engine as
    /// tagged rows: repo, file:line, depth and the incoming edge kind per row,
    /// then the cap footer, the not-ready repos and the drop
    /// counts. `step` picks the walk direction; `analysis_type`, `noun` and
    /// `tool` name the per-repo counterpart whose cache entry and footer this
    /// answer must not collide with. `transitive` keeps its per-repo meaning:
    /// false walks depth 1, true walks to `max_depth`. The cache discriminator
    /// carries cross_repo, transitive, the effective depth and the sorted
    /// readiness list, and the entry is validated against the workspace
    /// fingerprint, so a per-repo page is never served for a workspace query,
    /// a page walked at another depth is never served for this query, and a
    /// partial answer is never served once more repos are ready.
    async fn walk_cross_repo_list(&self, args: WorkspaceListArgs<'_>) -> Result<String> {
        use crate::extract::is_test_file;

        let repo = self.resolve_repo(args.repo)?;
        let exclude_tests = args.exclude_tests();

        if args.function.trim().is_empty() {
            return Err(anyhow!(
                "{} requires a non-empty 'function' argument (the function/symbol name)",
                args.tool
            ));
        }

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let (ready, not_ready) = self.workspace_readiness();
        let depth = args.effective_depth();
        let cache_key = AnalysisCacheKey::with_discriminator(
            &repo,
            args.analysis_type,
            format!(
                "cross_repo|{}|{}|{}|{}|{}|{}|{}|{}",
                args.function,
                args.window.offset,
                args.window.limit,
                exclude_tests,
                args.transitive,
                depth,
                ready.join(","),
                not_ready.join(",")
            ),
        );
        let fingerprint = self.workspace_fingerprint(&ready);
        if self.options.cache_enabled {
            if let Some(cached) = self
                .analysis_cache
                .get_if_hash_matches(&cache_key, &fingerprint)
            {
                return Ok(cached);
            }
        }

        let ws = self.workspace_graph.load_full();
        let boundary = self.syscall_boundary.load_full();
        let (mut hits, walk_stats) =
            self.walk_workspace(&ws, &boundary, &repo, args.function, depth, args.step)?;
        if exclude_tests {
            hits.retain(|(loc, _, _)| !is_test_file(&loc.file_path));
        }

        let output = format_workspace_walk(&args, &hits, &not_ready, &walk_stats, &ws.dropped);

        if self.options.cache_enabled {
            self.analysis_cache
                .insert_with_hash(cache_key, output.clone(), Some(fingerprint));
        }

        Ok(output)
    }

    /// Callees of `function` across the workspace, formatted by
    /// walk_cross_repo_list over the callees walk.
    pub(crate) async fn get_callees_cross_repo(
        &self,
        repo: &str,
        function: &str,
        transitive: bool,
        max_depth: usize,
        exclude_tests: Option<bool>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        let args = WorkspaceListArgs {
            repo,
            function,
            transitive,
            max_depth,
            exclude_tests,
            window,
            step: WalkStep::Callees,
            analysis_type: "callees_hybrid",
            noun: "callees",
            tool: "get_callees",
            title: format!("Callees of `{}`", function),
        };
        self.walk_cross_repo_list(args).await
    }

    /// Callers of `function` across the workspace, formatted by
    /// walk_cross_repo_list over the callers walk.
    pub(crate) async fn get_callers_cross_repo(
        &self,
        repo: &str,
        function: &str,
        transitive: bool,
        max_depth: usize,
        exclude_tests: Option<bool>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        let args = WorkspaceListArgs {
            repo,
            function,
            transitive,
            max_depth,
            exclude_tests,
            window,
            step: WalkStep::Callers,
            analysis_type: "callers_hybrid",
            noun: "callers",
            tool: "get_callers",
            title: format!("Callers of `{}`", function),
        };
        self.walk_cross_repo_list(args).await
    }

    /// Workspace call path from `from` in `from_repo` to `to` in `to_repo`,
    /// formatted with the repo, file:line and incoming edge tag of every hop.
    /// Not cached: the per-repo find_call_path does not cache either.
    pub(crate) async fn find_call_path_cross_repo(
        &self,
        from_repo: &str,
        from: &str,
        to_repo: &str,
        to: &str,
    ) -> Result<String> {
        let from_repo = self.resolve_repo(from_repo)?;
        let to_repo = self.resolve_repo(to_repo)?;

        if !self.call_graph_ready(&from_repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let (_, not_ready) = self.workspace_readiness();
        let ws = self.workspace_graph.load_full();
        let boundary = self.syscall_boundary.load_full();
        let (path, walk_stats) =
            self.find_call_path_workspace_kinded(&ws, &boundary, &from_repo, from, &to_repo, to)?;

        let mut output = String::new();
        output.push_str(&format!(
            "# Call Path: `{}` → `{}` (workspace)\n\n",
            from, to
        ));
        output.push_str(&not_ready_note(&not_ready));
        match path {
            Some(hops) => {
                output.push_str(&format!("Found path with {} steps:\n\n", hops.len() - 1));
                for (i, (loc, via)) in hops.iter().enumerate() {
                    if i > 0 {
                        output.push_str("  ↓\n");
                    }
                    let tag = match via {
                        Some(kind) => walk_edge_tag(*kind),
                        None => "(start)",
                    };
                    output.push_str(&format!(
                        "{}. `{}` at `{}:{}` in `{}` {}\n",
                        i + 1,
                        bare_name_of(&loc.key),
                        loc.file_path,
                        loc.line,
                        loc.repo,
                        tag
                    ));
                }
            }
            None => {
                output.push_str("*No path found between these functions.*\n");
            }
        }
        output.push('\n');
        output.push_str(&workspace_counts_footer(&walk_stats, &ws.dropped));
        Ok(output)
    }

    /// Check if background initialization has completed
    pub fn is_fully_initialized(&self) -> bool {
        self.initialization_complete.load(Ordering::Acquire)
    }

    /// Whether call-graph queries on `repo_key` can answer from a built graph.
    fn call_graph_ready(&self, repo_key: &str) -> bool {
        self.is_fully_initialized() || self.startup_pass_done.contains(repo_key)
    }

    /// Get detailed initialization status
    /// (repos indexed so far, total repos configured) -- the same counters
    /// get_initialization_status reports, exposed directly for IndexBusy's
    /// EAGAIN message.
    pub fn indexing_progress(&self) -> (usize, usize) {
        (
            self.indexed_repos_count.load(Ordering::Acquire),
            self.total_repos_count.load(Ordering::Acquire),
        )
    }

    pub fn get_initialization_status(&self) -> HashMap<String, serde_json::Value> {
        let mut status = HashMap::new();
        status.insert(
            "is_initialized".to_string(),
            serde_json::Value::Bool(self.is_fully_initialized()),
        );
        status.insert(
            "indexed_repos".to_string(),
            serde_json::Value::Number(self.indexed_repos_count.load(Ordering::Acquire).into()),
        );
        status.insert(
            "total_repos".to_string(),
            serde_json::Value::Number(self.total_repos_count.load(Ordering::Acquire).into()),
        );
        status.insert(
            "progress_percentage".to_string(),
            serde_json::Value::Number(
                if self.total_repos_count.load(Ordering::Acquire) > 0 {
                    ((self.indexed_repos_count.load(Ordering::Acquire) as f64
                        / self.total_repos_count.load(Ordering::Acquire) as f64)
                        * 100.0) as i64
                } else {
                    100
                }
                .into(),
            ),
        );
        status
    }

    /// Index one symbol's signature into the embedding engine. Skips symbols
    /// without a signature (nothing to embed). `symbol.file_path` must already
    /// be the repo-relative path.
    fn index_symbol_embeddings(&self, repo: &str, symbol: &Symbol) {
        let sig = match symbol.signature {
            Some(ref sig) => sig,
            None => return,
        };
        // file_path is repo-relative, so two repos can share the same one --
        // prefix with repo to keep the embedding store's document id unique.
        let symbol_id = format!("{}::{}::{}", repo, symbol.file_path, symbol.name);
        self.embedding_engine.index_snippet(
            symbol_id,
            repo.to_string(),
            symbol.file_path.clone(),
            sig.clone(),
            symbol.start_line,
            symbol.end_line,
        );
    }

    /// Does `repo_path` ship a compile_commands.json clangd can read? Honors an
    /// explicit `--compile-commands-path`, else the conventional locations.
    fn compile_commands_present(&self, repo_path: &Path) -> bool {
        if let Some(rel) = &self.options.compile_commands_path {
            return repo_path.join(rel).exists();
        }
        repo_path.join("compile_commands.json").exists()
            || repo_path.join("build/compile_commands.json").exists()
    }

    /// Candidate compile_commands.json paths for `repo_path`, mirroring the
    /// resolution in `load_compile_commands_filter`.
    fn compile_commands_candidate_paths(&self, repo_path: &Path) -> Vec<PathBuf> {
        match &self.options.compile_commands_path {
            Some(explicit) if explicit.is_absolute() => vec![explicit.clone()],
            Some(explicit) => vec![repo_path.join(explicit)],
            None => vec![
                repo_path.join("compile_commands.json"),
                repo_path.join("build/compile_commands.json"),
            ],
        }
    }

    /// sha256 over the resolved compile_commands.json content, or None when CDB
    /// filtering is off or no CDB is present. Folds candidate files in a fixed
    /// order for determinism; part of the index freshness fingerprint.
    fn compile_commands_hash(&self, repo_path: &Path) -> Option<String> {
        if !self.options.use_compile_commands {
            return None;
        }
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        let mut any = false;
        for cdb in self.compile_commands_candidate_paths(repo_path) {
            if let Ok(bytes) = std::fs::read(&cdb) {
                hasher.update(&bytes);
                any = true;
            }
        }
        any.then(|| format!("{:x}", hasher.finalize()))
    }

    /// The commit the current compile_commands.json describes. A manifest
    /// byte-identical to the one the last index used still describes the commit
    /// recorded then; a regenerated one describes the tree it was built from,
    /// i.e. this HEAD. None when there is no manifest to filter with.
    fn compile_commands_diff_base(&self, repo_name: &str, repo_path: &Path) -> Option<String> {
        let current_cdb = self.compile_commands_hash(repo_path)?;
        // An explicit reindex drops the in-memory metadata before rebuilding, so
        // fall back to the persisted header: the base outlives both.
        let prior = self
            .repos
            .get(repo_name)
            .map(|meta| (meta.cdb_hash.clone(), meta.cdb_head_hash.clone()))
            .or_else(|| {
                let header = self
                    .index_store
                    .as_ref()?
                    .load_repo_header(repo_path)
                    .ok()?;
                Some((header.cdb_hash, header.cdb_head_hash))
            });
        let carried = prior.and_then(|(prior_cdb, base)| {
            (prior_cdb.as_deref() == Some(current_cdb.as_str()))
                .then_some(base)
                .flatten()
        });
        carried.or_else(|| self.git_head_hash(repo_path))
    }

    /// Repo-relative C/C++ sources the manifest cannot describe because they
    /// changed after `base`. Empty when the repo is not a git checkout or when
    /// `base` is a commit it no longer has.
    fn sources_unlisted_since_cdb(
        &self,
        repo_path: &Path,
        base: &str,
    ) -> std::collections::HashSet<String> {
        let repo = match GitRepo::new(repo_path) {
            Ok(r) => r,
            Err(_) => return std::collections::HashSet::new(),
        };
        repo.changed_files_since(base)
            .unwrap_or_default()
            .into_iter()
            .filter(|rel| {
                let ext = Path::new(rel)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("");
                is_c_source_ext(ext)
            })
            .collect()
    }

    /// git HEAD commit hash for `repo_path`, or None when it is not a git
    /// checkout; part of the index freshness fingerprint.
    fn git_head_hash(&self, repo_path: &Path) -> Option<String> {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(repo_path)
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let hash = String::from_utf8(output.stdout).ok()?.trim().to_string();
        (!hash.is_empty()).then_some(hash)
    }

    /// sha256 over the options that choose which files and backends feed a
    /// repo's symbols: `include`, the repo's `index_filter`, whether a GTAGS
    /// database is used, and the LSP backends; part of the index freshness
    /// fingerprint.
    fn index_options_hash(&self, repo_name: &str, repo_path: &Path) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for entry in &self.options.include {
            hasher.update(entry.as_bytes());
            hasher.update([0]);
        }
        // Ends the include list, so an entry cannot move into index_filter
        // and hash the same.
        hasher.update([1]);
        for rule in self.repo_index_filter_rules(repo_name) {
            hasher.update(rule.text().as_bytes());
            hasher.update([0]);
        }
        hasher.update([1]);
        hasher.update([u8::from(self.gtags_repo_enabled(repo_path))]);
        let lsp_backends = match &self.lsp_manager {
            Some(lsp) if self.lsp_repo_enabled(repo_path) => {
                lsp.active_cxx_backends_for(Path::new(repo_name))
            }
            _ => Vec::new(),
        };
        hasher.update(format!("{:?}", lsp_backends).as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// True when the in-memory repo metadata's recorded fingerprint still matches
    /// the repo's current git HEAD, compile_commands.json and indexing options.
    /// A false result means the cached symbols are stale and must be rebuilt.
    fn fingerprint_matches(&self, repo_name: &str, repo_path: &Path) -> bool {
        let (prior_head, prior_cdb, prior_options, prior_logic) = match self.repos.get(repo_name) {
            Some(meta) => (
                meta.head_hash.clone(),
                meta.cdb_hash.clone(),
                meta.options_hash.clone(),
                meta.logic_version,
            ),
            None => return false,
        };
        // An index built by an older indexer would produce different symbols/edges
        // for the same source, so a logic-version bump invalidates it regardless of
        // git HEAD / compile_commands.json.
        if prior_logic != crate::persist::INDEX_LOGIC_VERSION {
            return false;
        }
        let head = self.git_head_hash(repo_path);
        let cdb = self.compile_commands_hash(repo_path);
        // With neither a git HEAD nor a compile_commands.json there is no fingerprint
        // to prove freshness, so an in-place edit between restarts would go undetected
        // and stale symbols would be served. Treat the cache as invalid and rebuild.
        if head.is_none() && cdb.is_none() {
            return false;
        }
        prior_head == head
            && prior_cdb == cdb
            && prior_options.as_deref()
                == Some(self.index_options_hash(repo_name, repo_path).as_str())
    }

    /// Persisted per-file `(content_hash, symbols)` for a repo, keyed by the
    /// repo-relative path, so a fingerprint-triggered rebuild can reuse unchanged
    /// files' symbols instead of re-augmenting them. None when persistence is off,
    /// no prior index exists, or another [`crate::persist::INDEX_LOGIC_VERSION`]
    /// built it. Files are persisted only when they have at least
    /// one symbol, whose `file_path` is the repo-relative path.
    fn load_prior_file_symbols(
        &self,
        repo_path: &Path,
    ) -> Option<HashMap<String, (String, Vec<Symbol>)>> {
        let store = self.index_store.as_ref()?;
        let persisted = store.load_repo(repo_path).ok()?;
        // An older indexer would extract or merge the same content differently.
        if persisted.logic_version != crate::persist::INDEX_LOGIC_VERSION {
            return None;
        }
        let mut by_rel: HashMap<String, (String, Vec<Symbol>)> = HashMap::new();
        for file_meta in persisted.files.into_values() {
            if let Some(rel) = file_meta.symbols.first().map(|s| s.file_path.clone()) {
                by_rel.insert(rel, (file_meta.content_hash, file_meta.symbols));
            }
        }
        Some(by_rel)
    }

    /// Persisted call-graph augmentation edges for a repo as `(caller_key, edge)`,
    /// flattened across all files. Replayed onto the freshly-built baseline when
    /// the fingerprint matches, sparing the clangd/ccls/gtags round-trips. None
    /// when persistence is off or no prior index exists.
    fn load_prior_call_edges(&self, repo_path: &Path) -> Option<Vec<(String, CallEdge)>> {
        let store = self.index_store.as_ref()?;
        let persisted = store.load_repo(repo_path).ok()?;
        let edges = persisted
            .files
            .into_values()
            .flat_map(|file_meta| file_meta.call_edges)
            .map(|persisted_edge| (persisted_edge.caller_key, persisted_edge.edge))
            .collect();
        Some(edges)
    }

    /// Whether LSP augmentation applies to `repo_path` given the recorded intent
    /// and what the repo ships. Does not test for C/C++ presence — callers gate
    /// that per file/symbol.
    fn lsp_repo_enabled(&self, repo_path: &Path) -> bool {
        self.lsp_manager.as_ref().is_some_and(|l| l.is_enabled())
            && match self.options.lsp_intent {
                BackendIntent::On => true,
                BackendIntent::Off => false,
                BackendIntent::Auto => self.compile_commands_present(repo_path),
            }
    }

    /// Per-repo compiled settings for `repo_path`, looked up by canonical key
    /// (matching how `repo_settings` was built); `unlisted_repo_settings` for a
    /// repo with no profile entry.
    fn repo_settings_for_path(&self, repo_path: &Path) -> &CompiledRepoSettings {
        canonical_repo_key(repo_path)
            .ok()
            .and_then(|key| self.repo_settings_entry(&key))
            .unwrap_or(&self.unlisted_repo_settings)
    }

    /// Profile entry for `repo_key`; a linked worktree without one of its
    /// own gets its main repo's, also when registered after startup.
    fn repo_settings_entry(&self, repo_key: &str) -> Option<&CompiledRepoSettings> {
        self.repo_settings.get(repo_key).or_else(|| {
            let main_repo = crate::repo::worktree_main_repo_cached(Path::new(repo_key))?;
            self.repo_settings.get(main_repo.to_str()?)
        })
    }

    /// Effective compile_commands coverage threshold (percent) for `repo_path`:
    /// the per-repo `compile_commands_min_coverage_pct` override wins over the
    /// global default.
    fn compile_commands_min_coverage_pct(&self, repo_path: &Path) -> usize {
        self.repo_settings_for_path(repo_path)
            .compile_commands_min_coverage_pct
            .unwrap_or(COMPILE_COMMANDS_DEFAULT_MIN_COVERAGE_PCT)
    }

    /// Note appended to a zero-symbol find_symbols answer when `file_glob`
    /// matches a file the compile_commands.json coverage filter dropped from
    /// this repo's index, so the miss reads as "not indexed", not "no
    /// symbols" or "parser failure".
    fn compile_commands_filter_note(&self, repo: &str, file_glob: Option<&FilePattern>) -> String {
        let Some(glob) = file_glob else {
            return String::new();
        };
        let Some(filtered) = self.compile_commands_filtered_files.get(repo) else {
            return String::new();
        };
        let repo_path = Path::new(repo);
        let matches: Vec<String> = filtered
            .iter()
            .filter_map(|abs| {
                let rel = abs.strip_prefix(repo_path).unwrap_or(abs).to_string_lossy();
                glob.matches(&rel).then(|| rel.into_owned())
            })
            .collect();
        if matches.is_empty() {
            return String::new();
        }
        format!(
            "> Note: {} matched by `file_pattern` and not listed in this repo's \
             compile_commands.json, so the index excluded {} from the base build \
             (not a parser failure). Regenerate the manifest to include {}, then reindex.\n\n",
            matches
                .iter()
                .map(|f| format!("`{}`", f))
                .collect::<Vec<_>>()
                .join(", "),
            if matches.len() == 1 { "it" } else { "them" },
            if matches.len() == 1 { "it" } else { "them" },
        )
    }

    /// Note appended to a zero-symbol find_symbols answer in a repo whose
    /// index_filter restricted the index, so the miss names the filter and
    /// the key that widens it. `lookup` is the file_pattern, else the name.
    fn index_filter_note(&self, repo: &str, lookup: Option<&str>) -> String {
        if !self.repo_index_filtered(repo) {
            return String::new();
        }
        let rules: Vec<String> = self
            .repo_index_filter_rules(repo)
            .iter()
            .map(|rule| format!("`{}`", rule.text()))
            .collect();
        format!(
            "> Note: {} indexes only {} (`index_filter` in config.yaml, or \
             `--index-filter`), plus files that code there calls or includes. \
             Nothing indexed matches `{}`; if it lies outside those paths, add \
             its directory to `index_filter`, then reindex.\n\n",
            repo,
            rules.join(", "),
            lookup.unwrap_or("*")
        )
    }

    /// Whether gtags is intended for `repo_path`, ignoring whether a GTAGS db
    /// exists yet (used by the auto-generate gate, which runs before the db is
    /// built). The per-repo `gtags: { enabled }` override wins over the global
    /// `--gtags`/`--no-gtags` intent.
    fn gtags_repo_intended(&self, repo_path: &Path) -> bool {
        match self.repo_settings_for_path(repo_path).gtags_enabled {
            Some(enabled) => enabled,
            None => self.options.gtags_intent != BackendIntent::Off,
        }
    }

    /// Whether GTAGS should be auto-generated/refreshed for `repo_path`: the
    /// per-repo `gtags: { generate }` override wins over the global
    /// `--gtags-generate` flag.
    fn gtags_generate_for_repo(&self, repo_path: &Path) -> bool {
        self.repo_settings_for_path(repo_path)
            .gtags_generate
            .unwrap_or(self.options.gtags_generate)
    }

    /// Whether gtags augmentation applies to `repo_path`. A GTAGS database is
    /// required even when intent is `On` (global cannot query without one);
    /// `On` only forces the manager to exist at startup. The per-repo enable
    /// override is folded in via `gtags_repo_intended`.
    fn gtags_repo_enabled(&self, repo_path: &Path) -> bool {
        self.gtags_manager.is_some()
            && self.gtags_repo_intended(repo_path)
            && gtags_file_path(repo_path).exists()
    }

    /// Effective `--index-filter` rules for a repo: its per-repo override if it
    /// has one, else the global default.
    fn repo_index_filter_rules(&self, repo_name: &str) -> &[ScopeRule] {
        self.repo_settings_entry(repo_name)
            .map(|s| s.index_filter.as_slice())
            .unwrap_or(&self.default_index_filter)
    }

    /// Effective `--lsp-scope` rules for a repo: its per-repo override if it has
    /// one, else the global default.
    fn repo_lsp_scope_rules(&self, repo_name: &str) -> &[ScopeRule] {
        self.repo_settings_entry(repo_name)
            .map(|s| s.lsp_scope.as_slice())
            .unwrap_or(&self.default_lsp_scope)
    }

    /// Whether `--lsp-scope` applies to this repo (empty = LSP pass runs
    /// repo-wide).
    fn lsp_scope_active(&self, repo_name: &str) -> bool {
        !self.repo_lsp_scope_rules(repo_name).is_empty()
    }

    /// Whether a file is under any `--lsp-scope` entry for this repo. Each entry
    /// is matched against both the repo-relative path and the absolute path, so
    /// a relative entry (e.g. `fs/fuse`) matches that path in any repo, while an
    /// absolute entry (e.g. `/home/u/src/linux.git/fs`) scopes one repo
    /// precisely and never matches another.
    fn lsp_scope_matches(&self, repo_name: &str, rel: &str, abs: &str) -> bool {
        scope_matches(self.repo_lsp_scope_rules(repo_name), rel, abs)
    }

    /// Whether the clangd/ccls augment passes are off for this repo: true when
    /// it enables no C/C++ backend (clangd and ccls both disabled), so it is
    /// indexed with tree-sitter + gtags only.
    fn lsp_augment_disabled(&self, repo_name: &str) -> bool {
        self.lsp_manager
            .as_ref()
            .map(|lsp| lsp.active_cxx_backends_for(Path::new(repo_name)).is_empty())
            .unwrap_or(true)
    }

    /// Whether `--index-filter` restricted this repo's base index (memoized at
    /// index time). Absent = not restricted, so unrelated repos stay full.
    fn repo_index_filtered(&self, repo_name: &str) -> bool {
        self.index_filtered_repos
            .get(repo_name)
            .map(|v| *v)
            .unwrap_or(false)
    }

    /// Whether the additional clangd/ccls pass should run for `rel`. tree-sitter
    /// and gtags always run; this only bounds the LSP layer. `repo_scoped` is true
    /// when the repo has at least one file under `--lsp-scope` (so an unrelated
    /// repo is never silently dropped). In a scoped repo the pass is limited to
    /// matching files that are real C/C++ source TUs — honoring compile_commands
    /// (headers / non-built files are excluded; the `.c` files reaching
    /// augmentation are already compile_commands-filtered, so an extension check
    /// suffices).
    fn lsp_augment_allows(&self, repo_name: &str, repo_scoped: bool, rel: &str, abs: &str) -> bool {
        if self.lsp_augment_disabled(repo_name) {
            return false;
        }
        if !repo_scoped {
            return true;
        }
        let ext = Path::new(rel)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        self.lsp_scope_matches(repo_name, rel, abs) && is_c_source_ext(ext)
    }

    /// Per-repo `.gitignore` matcher (repo `.gitignore` + `.git/info/exclude`),
    /// built once and cached. Mirrors the `git_ignore`/`git_exclude` flags the
    /// index-time `ignore::WalkBuilder` uses so the watch path can reject the
    /// same paths the indexer would.
    fn gitignore_for(&self, repo_path: &Path) -> Arc<ignore::gitignore::Gitignore> {
        if let Some(matcher) = self.gitignore_matchers.get(repo_path) {
            return matcher.clone();
        }
        let mut builder = ignore::gitignore::GitignoreBuilder::new(repo_path);
        builder.add(repo_path.join(".gitignore"));
        builder.add(repo_path.join(".git/info/exclude"));
        let matcher = Arc::new(
            builder
                .build()
                .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty()),
        );
        self.gitignore_matchers
            .insert(repo_path.to_path_buf(), matcher.clone());
        matcher
    }

    /// True when the indexer would never have indexed `abs_path` under
    /// `repo_path` — a dotfile/dir, a `.gitignore`d path, or a merge-conflict
    /// artifact — mirroring the index-time `WalkBuilder` (`hidden(true)` +
    /// git ignores + `is_merge_conflict_artifact`). The watch path consults
    /// this so build output written into a watched tree never triggers a
    /// re-index or a gtags refresh (an in-tree kernel build emits `*.o`,
    /// `*.o.d`, `include/generated/*.h`, `*.mod.c`, …).
    fn is_ignored_for_index(&self, repo_path: &Path, abs_path: &Path) -> bool {
        let rel = abs_path.strip_prefix(repo_path).unwrap_or(abs_path);
        // hidden(true): the indexer skips any entry whose name starts with '.'.
        // Covers .git, .ccls-cache, .cache/clangd and hidden Kbuild deps such as
        // arch/x86/boot/.early_serial_console.o.d.
        if rel
            .components()
            .any(|c| c.as_os_str().to_str().is_some_and(|s| s.starts_with('.')))
        {
            return true;
        }
        if is_merge_conflict_artifact(abs_path) {
            return true;
        }
        self.gitignore_for(repo_path)
            .matched_path_or_any_parents(rel, false)
            .is_ignore()
    }

    /// Whether `--index-filter` keeps `path` out of the index of `repo_name`.
    fn outside_index_filter(&self, repo_name: &str, repo_path: &Path, path: &Path) -> bool {
        if !self.repo_index_filtered(repo_name) {
            return false;
        }
        let rel = path
            .strip_prefix(repo_path)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        // A file pulled in for being referenced by in-scope code sits
        // outside the rules yet is already indexed; its presence in the
        // file cache is what says so.
        !scope_matches(
            self.repo_index_filter_rules(repo_name),
            &rel,
            &path.to_string_lossy(),
        ) && !self.file_cache.contains_key(path)
    }

    /// Whether applying `change` can alter what a query reads, so the watcher
    /// holds the repo's update lease while the change is applied.
    ///
    /// False for a path outside every repo, a path the indexer ignores, and a
    /// file outside `--index-filter` that is not indexed. For those,
    /// process_file_changes() updates at most the definition map, which only
    /// an index pass reads.
    pub fn change_visible_to_queries(&self, change: &crate::persist::FileChange) -> bool {
        if change
            .path
            .file_name()
            .is_some_and(|n| n == "compile_commands.json")
        {
            return true;
        }
        let Some(repo_path) = self
            .registered_repo_paths()
            .into_iter()
            .find(|p| path_is_within_repo(&change.path, p))
        else {
            return false;
        };
        if self.is_ignored_for_index(&repo_path, &change.path) {
            return false;
        }
        match canonical_repo_key(&repo_path) {
            Ok(repo_name) => !self.outside_index_filter(&repo_name, &repo_path, &change.path),
            Err(_) => false,
        }
    }

    /// Refresh the GTAGS database for `repo_path` when gtags is the active C/C++
    /// backend, mirroring index_repo's refresh gating. The watch path calls this
    /// wherever it brings clangd back in sync (compile_commands change, source edit)
    /// so the gtags peer backend does not silently drift its line numbers.
    async fn refresh_gtags_if_active(&self, repo_path: &Path) {
        // gtags_repo_enabled == gtags is genuinely active here (manager present,
        // intent not Off, a GTAGS db exists) — i.e. "if gtags is used".
        if !self.gtags_repo_enabled(repo_path) {
            return;
        }
        // Debounce: a burst of edits (e.g. a branch switch touching many files)
        // must not spawn back-to-back full-tree `global -u` passes, each of which
        // re-stats the whole repo. Skip when one ran for this repo recently.
        const GTAGS_REFRESH_DEBOUNCE: std::time::Duration = std::time::Duration::from_secs(5);
        if let Some(last) = self.gtags_last_refresh.get(repo_path) {
            if last.elapsed() < GTAGS_REFRESH_DEBOUNCE {
                debug!(
                    "gtags: refresh for {:?} debounced ({:?} since last)",
                    repo_path,
                    last.elapsed()
                );
                return;
            }
        }
        if self.gtags_generate_for_repo(repo_path) && crate::gtags::gtags_binary_present() {
            if let Some(gtags) = &self.gtags_manager {
                self.gtags_last_refresh
                    .insert(repo_path.to_path_buf(), std::time::Instant::now());
                gtags.update_database(repo_path).await; // global -u, incremental
            }
        } else {
            warn!(
                "gtags: {:?} changed under watch but GTAGS was not refreshed (pass \
                 --gtags-generate to refresh automatically); cross-validation degraded.",
                repo_path
            );
        }
    }

    /// Backends enabled for cross-validation on `repo_path`. tree-sitter is
    /// always present; the C/C++ LSP backends and gtags count only for C/C++
    /// data (`is_cxx`) and only when this repo actually enabled them. Gates
    /// provenance annotations — a divergence is only meaningful when at least
    /// two backends were enabled.
    fn enabled_backends_for_repo(&self, repo_path: &Path, is_cxx: bool) -> SourceSet {
        let mut set = SourceSet::TREE_SITTER;
        if is_cxx {
            if self.lsp_repo_enabled(repo_path) {
                if let Some(lsp) = &self.lsp_manager {
                    for backend in lsp.active_cxx_backends_for(repo_path) {
                        set.insert(backend);
                    }
                }
            }
            if self.gtags_repo_enabled(repo_path) {
                set.insert(SourceSet::GTAGS);
            }
        }
        set
    }

    async fn index_repos(&self) -> Result<()> {
        for repo_path in &self.registered_repo_paths() {
            if repo_path.exists() {
                info!("Indexing repository: {:?}", repo_path);
                if let Err(e) = self.index_repo(repo_path).await {
                    warn!("Failed to index {:?}: {}", repo_path, e);
                }
            } else {
                warn!("Repository path does not exist: {:?}", repo_path);
            }
        }
        Ok(())
    }

    /// Make the git tools answer for `repo_name`, unless --git is off or its
    /// work tree is already registered. A path git does not own is skipped
    /// silently: the git tools then report it as they do for any non-checkout.
    fn register_git_repo(&self, repo_name: &str, path: &Path) {
        if !self.options.git_enabled || self.git_repos.contains_key(repo_name) {
            return;
        }
        match GitRepo::new(path) {
            Ok(git_repo) => {
                info!("Git enabled for repository: {}", repo_name);
                self.git_repos.insert(repo_name.to_string(), git_repo);
            }
            Err(e) => debug!("Failed to initialize git for {}: {}", repo_name, e),
        }
    }

    /// Build (or rebuild) the index for `path`. The caller holds the repo's
    /// update lease — `reindex` needs it across the clears preceding this call.
    async fn index_repo(&self, path: &Path) -> Result<()> {
        let start_time = std::time::Instant::now();
        let repo_name = canonical_repo_key(path)?;

        self.register_git_repo(&repo_name, path);
        // A repo adopted after startup (e.g. via `reindex`) is otherwise absent
        // from the LSP manager's workspace roots, so `repo_for_path` silently
        // misattributes its files to the first-configured root instead.
        if let Some(lsp) = &self.lsp_manager {
            lsp.register_workspace_root(path.to_path_buf());
        }

        // If symbols are already loaded from the persistence cache, skip the
        // expensive per-symbol embedding indexing — BM25 and call graph still
        // get rebuilt from the parsed files below.
        // A cached repo whose fingerprint still matches needs no symbol work. A
        // mismatch (git HEAD moved or compile_commands.json changed since the
        // index was built) forces a rebuild that reuses unchanged files' persisted
        // symbols. A never-indexed repo is a full build.
        let was_cached = self.symbols.contains_key(&repo_name);
        let symbols_cached = was_cached && self.fingerprint_matches(&repo_name, path);
        let prior_symbols = if was_cached && !symbols_cached {
            info!(
                "index fingerprint changed (HEAD, compile_commands.json or indexing options) — rebuilding symbols for {}",
                repo_name
            );
            self.load_prior_file_symbols(path)
        } else {
            None
        };

        // C/C++ symbol augmentation (Phases 2/3): clangd/ccls documentSymbol and
        // gtags definitions are folded into the tree-sitter baseline. Whether a
        // backend actually runs is decided per repo *after* parsing (it needs the
        // repo's language set and its compile_commands.json / GTAGS db); here we
        // only decide whether to defer C/C++ symbols for that later pass. Cached
        // repos skip it with the rest of the re-index work.
        let lsp_candidate = self.lsp_manager.as_ref().is_some_and(|l| l.is_enabled())
            && self.options.lsp_intent != BackendIntent::Off;
        let gtags_candidate =
            self.gtags_manager.is_some() && self.options.gtags_intent != BackendIntent::Off;
        let cxx_augment = !symbols_cached && (lsp_candidate || gtags_candidate);
        let mut cxx_groups: Vec<CxxFileSymbols> = Vec::new();

        let mut languages: HashMap<String, LanguageStats> = HashMap::new();
        let mut symbols_vec: Vec<Symbol> = Vec::new();
        let mut file_count = 0;
        let mut total_lines = 0;

        // Use ignore crate to respect .gitignore
        let walker = ignore::WalkBuilder::new(path)
            .hidden(true)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .require_git(false)
            .build();

        let mut files: Vec<PathBuf> = walker
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|ft| ft.is_file()).unwrap_or(false))
            .filter(|e| !is_merge_conflict_artifact(e.path()))
            .map(|e| e.path().to_path_buf())
            .collect();

        // --index-filter: restrict the base index to matching files, but only for
        // a repo that actually contains a match — a repo with none is indexed in
        // full, so unrelated repos are never touched. Files named by --include are
        // force-kept. The decision is memoized for the watch path.
        let index_filter_rules = self.repo_index_filter_rules(&repo_name);
        let repo_index_filtered = !index_filter_rules.is_empty()
            && files.iter().any(|f| {
                let rel = f
                    .strip_prefix(path)
                    .unwrap_or(f)
                    .to_string_lossy()
                    .into_owned();
                scope_matches(index_filter_rules, &rel, &f.to_string_lossy())
            });
        // The full walk result, kept only where the filter is active: a pull-in
        // may only resolve a reference to a file the walker itself listed, never
        // to an arbitrary path.
        let all_files: std::collections::HashSet<PathBuf> = if repo_index_filtered {
            files.iter().cloned().collect()
        } else {
            std::collections::HashSet::new()
        };
        if repo_index_filtered {
            let before = files.len();
            let include = compile_scope(&self.options.include);
            files.retain(|f| {
                let rel = f
                    .strip_prefix(path)
                    .unwrap_or(f)
                    .to_string_lossy()
                    .into_owned();
                let abs = f.to_string_lossy();
                scope_matches(index_filter_rules, &rel, &abs) || scope_matches(&include, &rel, &abs)
            });
            info!(
                "--index-filter: {} → {} files ({} filtered out) in {}",
                before,
                files.len(),
                before - files.len(),
                repo_name
            );
        }
        self.index_filtered_repos
            .insert(repo_name.clone(), repo_index_filtered);

        // A handful of C/C++ files usually means a plain-Makefile project that
        // ships no compile_commands.json; applying the filter there would drop
        // those sources from indexing and warn pointlessly. Engage it only for
        // repos with a real C/C++ build.
        let cxx_source_count = files
            .iter()
            .filter(|f| {
                let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("");
                is_c_source_ext(ext)
            })
            .count();
        let cdb_diff_base = self.compile_commands_diff_base(&repo_name, path);
        // Reset before deciding: a repo that no longer engages the filter (or
        // whose manifest is now stale) must not keep reporting last run's
        // exclusions as the reason a file has no symbols.
        self.compile_commands_filtered_files.remove(&repo_name);
        if self.options.use_compile_commands && cxx_source_count >= COMPILE_COMMANDS_MIN_CXX_SOURCES
        {
            let explicit: Option<&Path> = self.options.compile_commands_path.as_deref();
            let compiled = if let Some(p) = explicit {
                load_compile_commands_filter(path, &[p])
            } else {
                load_compile_commands_filter(
                    path,
                    &[
                        Path::new("compile_commands.json"),
                        Path::new("build/compile_commands.json"),
                    ],
                )
            };
            let patterns = compile_include_patterns(&self.options.include);

            // A manifest covering only a sliver of the repo's C sources is
            // stale/partial (e.g. an incremental `bear -- make` that recompiled
            // one TU); honouring it would silently drop nearly every source, so
            // fall back to indexing all sources. clangd still gets the manifest.
            let min_coverage_pct = self.compile_commands_min_coverage_pct(path);
            let covered = files
                .iter()
                .filter(|abs_path| {
                    let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    is_c_source_ext(ext) && compiled.contains(abs_path.as_path())
                })
                .count();

            if covered * 100 < cxx_source_count * min_coverage_pct {
                warn!(
                    "compile_commands.json covers only {}/{} C sources (<{}%) for {} — \
                     treating as stale; indexing all sources",
                    covered, cxx_source_count, min_coverage_pct, repo_name
                );
            } else {
                // The build wrote the manifest at one commit; a checkout since
                // then added sources it cannot list. Carry those, or they vanish
                // from the index with nothing saying why.
                let mut unlisted = cdb_diff_base
                    .as_deref()
                    .map(|base| self.sources_unlisted_since_cdb(path, base))
                    .unwrap_or_default();

                // A superproject's manifest lists only its own translation
                // units. Carry the sources of a submodule it lists none of.
                for submodule in submodule_paths(path) {
                    let submodule_root = path.join(&submodule);
                    let sources: Vec<&PathBuf> = files
                        .iter()
                        .filter(|abs_path| {
                            let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
                            is_c_source_ext(ext) && abs_path.starts_with(&submodule_root)
                        })
                        .collect();
                    if sources
                        .iter()
                        .any(|abs_path| compiled.contains(abs_path.as_path()))
                    {
                        continue;
                    }
                    for abs_path in sources {
                        let rel = abs_path.strip_prefix(path).unwrap_or(abs_path);
                        unlisted.insert(rel.to_string_lossy().into_owned());
                    }
                }
                let before = files.len();
                let mut carried = 0usize;
                let mut filtered_out: Vec<PathBuf> = Vec::new();
                files.retain(|abs_path| {
                    let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if is_c_header_ext(ext) {
                        return true;
                    }
                    if !is_c_source_ext(ext) {
                        return true;
                    }
                    if compiled.contains(abs_path.as_path()) {
                        return true;
                    }
                    let rel = abs_path.strip_prefix(path).unwrap_or(abs_path);
                    if unlisted.contains(rel.to_string_lossy().as_ref()) {
                        carried += 1;
                        return true;
                    }
                    let keep = patterns.iter().any(|p| p.matches_path(rel));
                    if !keep {
                        filtered_out.push(abs_path.clone());
                    }
                    keep
                });
                self.compile_commands_filtered_files
                    .insert(repo_name.clone(), filtered_out);
                let behind = cdb_diff_base
                    .as_deref()
                    .and_then(|base| GitRepo::new(path).ok().and_then(|r| r.commits_since(base)))
                    .unwrap_or(0);
                info!(
                    "compile_commands filter: {} → {} files ({} filtered out, \
                     {} carried past a manifest {} commit(s) behind HEAD \
                     or in a submodule it does not list)",
                    before,
                    files.len(),
                    before - files.len(),
                    carried,
                    behind
                );
            }
        }

        // Whether the repo holds C/C++ at all, decided per repo before parsing:
        // the gtags database has to exist before the --index-filter pull-in
        // below can ask it where an out-of-scope callee is defined, and the
        // backends that run (Auto needs compile_commands.json / a GTAGS db)
        // follow from the same answer. gtags builds its database on demand
        // first, size-gated, since it writes into the repo tree.
        let cxx_present = files.iter().any(|file| {
            file.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| is_c_source_ext(ext) || is_c_header_ext(ext))
        });
        if cxx_present
            && self.gtags_generate_for_repo(path)
            && self.gtags_repo_intended(path)
            && !gtags_file_path(path).exists()
        {
            if files.len() > GTAGS_GENERATE_MAX_FILES {
                info!(
                    "gtags: skip auto-generate for {} ({} files > {} limit)",
                    repo_name,
                    files.len(),
                    GTAGS_GENERATE_MAX_FILES
                );
            } else if crate::gtags::gtags_binary_present() {
                if let Some(gtags) = &self.gtags_manager {
                    let gtags_start = std::time::Instant::now();
                    gtags.ensure_database(path).await;
                    info!(
                        "timing: gtags ensure_database in {:?} for {}",
                        gtags_start.elapsed(),
                        repo_name
                    );
                }
            }
        }
        // An existing GTAGS predating the current sources drifts its line numbers,
        // which the line-window symbol merge cannot pair — silently degrading gtags
        // cross-validation. Refresh it (writes into the repo, so opt-in via
        // --gtags-generate) before the augment runs, else warn.
        if cxx_present
            && self.gtags_repo_intended(path)
            && gtags_file_path(path).exists()
            && gtags_database_stale(path, &files)
        {
            if self.gtags_generate_for_repo(path) && crate::gtags::gtags_binary_present() {
                if let Some(gtags) = &self.gtags_manager {
                    let gtags_start = std::time::Instant::now();
                    gtags.update_database(path).await;
                    info!(
                        "timing: gtags update_database in {:?} for {}",
                        gtags_start.elapsed(),
                        repo_name
                    );
                }
            } else {
                warn!(
                    "gtags: GTAGS in {:?} is older than indexed sources; symbol \
                     cross-validation will be degraded. Run `global -u` (or pass \
                     --gtags-generate to refresh automatically).",
                    path
                );
            }
        }

        // Parse files in parallel
        let parse_phase_start = std::time::Instant::now();
        let metrics = Arc::clone(&self.metrics);
        let parse_files =
            |to_parse: &[PathBuf]| -> Vec<(PathBuf, String, crate::parser::ParsedFile)> {
                to_parse
                    .par_iter()
                    .filter_map(|file_path| {
                        let parse_start = std::time::Instant::now();
                        let content = std::fs::read_to_string(file_path).ok()?;
                        let parsed = self.parser.parse_file(file_path, &content).ok()?;
                        metrics.record_file_parse(parse_start.elapsed());
                        Some((file_path.clone(), content, parsed))
                    })
                    .collect()
            };
        let base_parse_start = std::time::Instant::now();
        let mut parsed_results = parse_files(&files);
        info!(
            "timing: base parse_files of {} files in {:?} for {}",
            files.len(),
            base_parse_start.elapsed(),
            repo_name
        );

        // --index-filter keeps only the files its rules name, so a definition or
        // header that in-scope code calls or includes directly is left out and
        // reads as "not indexed". Index those specific files too.
        if repo_index_filtered {
            let pull_in_start = std::time::Instant::now();
            let pulled_in = self
                .pull_in_referenced_files(path, &all_files, &parsed_results)
                .await;
            info!(
                "timing: pull_in_referenced_files in {:?} for {}",
                pull_in_start.elapsed(),
                repo_name
            );
            if !pulled_in.files.is_empty() {
                let extra_parse_start = std::time::Instant::now();
                let extra = parse_files(&pulled_in.files);
                info!(
                    "timing: parse_files of {} pulled-in files in {:?} for {}",
                    pulled_in.files.len(),
                    extra_parse_start.elapsed(),
                    repo_name
                );
                info!(
                    "--index-filter: pulled in {} file(s) referenced by in-scope code in {} \
                     ({} via #include, {} via gtags, {} via definition map)",
                    pulled_in.files.len(),
                    repo_name,
                    pulled_in.from_includes,
                    pulled_in.from_gtags,
                    pulled_in.from_store
                );
                files.extend(pulled_in.files);
                parsed_results.extend(extra);
            }
        }

        // Tokenize all files in parallel and build SearchDocuments.
        // tokenize_code is the dominant cost of the old serial index_file loop;
        // doing it here with par_iter avoids one write-lock acquisition per file.
        let search_docs: Vec<SearchDocument> = parsed_results
            .par_iter()
            .map(|(file_path, content, _)| {
                let relative_path = file_path
                    .strip_prefix(path)
                    .unwrap_or(file_path)
                    .to_string_lossy()
                    .to_string();
                build_file_doc(&repo_name, &relative_path, content)
            })
            .collect();

        // Collect parsed trees for call graph construction
        let mut trees_for_callgraph: Vec<(String, String, tree_sitter::Tree)> = Vec::new();

        // A cached repo's symbols only cover the files that produced them, and
        // the pull-in can name more than it did last time — a definition map
        // that landed after the previous index widens it without moving git
        // HEAD or compile_commands.json, so the fingerprint still matches.
        // Those files would otherwise be parsed into the search index and the
        // call graph while staying invisible to find_symbols.
        let cached_symbol_files: std::collections::HashSet<String> = if symbols_cached {
            self.symbols
                .get(&repo_name)
                .map(|symbols| symbols.iter().map(|s| s.file_path.clone()).collect())
                .unwrap_or_default()
        } else {
            std::collections::HashSet::new()
        };
        let mut late_symbols: Vec<Symbol> = Vec::new();

        for (file_path, content, parsed) in parsed_results {
            file_count += 1;
            let lines = content.lines().count();
            total_lines += lines;

            // Update language stats
            let lang_stats = languages.entry(parsed.language.clone()).or_default();
            lang_stats.file_count += 1;
            lang_stats.line_count += lines;
            lang_stats.byte_count += content.len();

            // Collect symbols with file path and index for embeddings
            let relative_path = file_path
                .strip_prefix(path)
                .unwrap_or(&file_path)
                .to_string_lossy()
                .to_string();

            if !symbols_cached {
                let is_cxx = is_cxx_language(parsed.language.as_str());
                // On a fingerprint rebuild, an unchanged C/C++ file reuses its
                // persisted (already-augmented) symbols, skipping the costly
                // clangd/gtags round-trip below.
                let reused = if cxx_augment && is_cxx {
                    prior_symbols
                        .as_ref()
                        .and_then(|prior| prior.get(&relative_path))
                        .filter(|(hash, _)| *hash == content_sha256(content.as_bytes()))
                        .map(|(_, symbols)| symbols.clone())
                } else {
                    None
                };

                if let Some(symbols) = reused {
                    for symbol in &symbols {
                        self.index_symbol_embeddings(&repo_name, symbol);
                    }
                    symbols_vec.extend(symbols);
                } else if cxx_augment && is_cxx {
                    // Queue the tree-sitter baseline for the async LSP/gtags pass
                    // below; embeddings happen there once the symbols are merged.
                    let mut symbols = parsed.symbols;
                    for symbol in &mut symbols {
                        symbol.file_path = relative_path.clone();
                    }
                    cxx_groups.push(CxxFileSymbols {
                        abs_path: file_path.clone(),
                        relative_path: relative_path.clone(),
                        symbols,
                    });
                } else {
                    for mut symbol in parsed.symbols {
                        symbol.file_path = relative_path.clone();
                        self.index_symbol_embeddings(&repo_name, &symbol);
                        symbols_vec.push(symbol);
                    }
                }
            } else if !cached_symbol_files.contains(&relative_path) {
                // Pulled in since the cached symbols were written. Tree-sitter
                // only, and no embeddings: a cached repo did not build its
                // vocabulary this run, so feeding a handful of files into it
                // would skew the IDF values the rest of the index was built on.
                for mut symbol in parsed.symbols {
                    symbol.file_path = relative_path.clone();
                    late_symbols.push(symbol);
                }
            }

            // Cache file content
            self.file_cache
                .insert(file_path.clone(), Arc::new(content.clone()));

            // Collect tree for call graph if enabled and tree exists
            if self.options.call_graph_enabled {
                if let Some(tree) = parsed.tree {
                    trees_for_callgraph.push((relative_path, content, tree));
                }
            }
        }

        info!(
            "timing: parsed {} files in {:?} for {}",
            file_count,
            parse_phase_start.elapsed(),
            repo_name
        );

        let lsp_for_repo = (cxx_present && self.lsp_repo_enabled(path))
            .then(|| self.lsp_manager.clone())
            .flatten();
        let gtags_for_repo = (cxx_present && self.gtags_repo_enabled(path))
            .then(|| self.gtags_manager.clone())
            .flatten();

        // Phases 2/3: augment the queued C/C++ files with clangd/ccls
        // documentSymbol and gtags definitions. The LSP/gtags calls are async and
        // cannot run inside the rayon parse closure, so they run here, after it.
        // A small semaphore bounds in-flight files to overlap the servers and
        // subprocesses without flooding a single LSP process. Runs before
        // embedding finalisation so the merged symbols are embedded.
        if !cxx_groups.is_empty() && lsp_for_repo.is_none() && gtags_for_repo.is_none() {
            // C/C++ files were deferred but this repo enabled no backend (no
            // compile_commands.json / GTAGS db, or intent Off): embed and store
            // the tree-sitter baseline unchanged.
            for group in cxx_groups {
                for symbol in &group.symbols {
                    self.index_symbol_embeddings(&repo_name, symbol);
                }
                symbols_vec.extend(group.symbols);
            }
        } else if !cxx_groups.is_empty() {
            let doc_sym_start = std::time::Instant::now();
            let doc_sym_files = cxx_groups.len();
            let semaphore = Arc::new(tokio::sync::Semaphore::new(CXX_AUGMENT_CONCURRENCY));
            // When --lsp-scope is given, gate the LSP pass to files under it (only
            // for repos that actually contain a matching file). gtags is unaffected.
            let repo_scoped = self.lsp_scope_active(&repo_name)
                && cxx_groups.iter().any(|g| {
                    self.lsp_scope_matches(
                        &repo_name,
                        &g.relative_path,
                        &g.abs_path.to_string_lossy(),
                    )
                });
            // The repo's enabled C/C++ backends, resolved once; each
            // documentSymbol task filters its calls to these.
            let active_backends = lsp_for_repo
                .as_ref()
                .map(|lsp| lsp.active_cxx_backends_for(Path::new(&repo_name)))
                .unwrap_or_default();
            let mut tasks = tokio::task::JoinSet::new();
            for group in cxx_groups {
                let permit = semaphore.clone().acquire_owned().await?;
                let lsp = if self.lsp_augment_allows(
                    &repo_name,
                    repo_scoped,
                    &group.relative_path,
                    &group.abs_path.to_string_lossy(),
                ) {
                    lsp_for_repo.clone()
                } else {
                    None
                };
                let gtags = gtags_for_repo.clone();
                let repo_path = path.to_path_buf();
                let active_backends = active_backends.clone();
                tasks.spawn(async move {
                    let _permit = permit;
                    let CxxFileSymbols {
                        abs_path,
                        relative_path,
                        mut symbols,
                    } = group;
                    let lang = get_language_from_path(&abs_path.to_string_lossy());

                    if let Some(lsp) = &lsp {
                        for &backend in &active_backends {
                            match lsp.get_document_symbols(backend, &abs_path, &lang).await {
                                Ok(mut lsp_symbols) => {
                                    for symbol in &mut lsp_symbols {
                                        symbol.file_path = relative_path.clone();
                                    }
                                    merge_symbols(&mut symbols, lsp_symbols, backend);
                                }
                                Err(e) => {
                                    debug!("LSP documentSymbol failed for {:?}: {}", abs_path, e)
                                }
                            }
                        }
                    }

                    if let Some(gtags) = &gtags {
                        let gtags_symbols: Vec<Symbol> = gtags
                            .list_file_symbols(&abs_path, &repo_path)
                            .await
                            .into_iter()
                            .map(|(name, line)| Symbol {
                                name,
                                kind: SymbolKind::Unknown,
                                file_path: relative_path.clone(),
                                start_line: line,
                                end_line: line,
                                signature: None,
                                qualified_name: None,
                                doc_comment: None,
                                confirmed_by: SourceSet::GTAGS,
                                line_conflicts: Vec::new(),
                            })
                            .collect();
                        merge_symbols(&mut symbols, gtags_symbols, SourceSet::GTAGS);
                    }

                    symbols
                });
            }

            while let Some(joined) = tasks.join_next().await {
                match joined {
                    Ok(file_symbols) => {
                        for symbol in &file_symbols {
                            self.index_symbol_embeddings(&repo_name, symbol);
                        }
                        symbols_vec.extend(file_symbols);
                    }
                    Err(e) => warn!("C/C++ symbol augmentation task failed: {}", e),
                }
            }
            info!(
                "timing: cxx documentSymbol+gtags: {} files in {:?} for {}",
                doc_sym_files,
                doc_sym_start.elapsed(),
                repo_name
            );
        }

        // Batch-insert all pre-tokenized search documents under a single write lock.
        let search_add_start = std::time::Instant::now();
        self.search_index.batch_add_documents(search_docs);

        // TF-IDF vocabulary finalisation — skip when symbols came from the
        // persistence cache (embedding_engine was not populated this run).
        if !symbols_cached {
            // Build vocabulary and re-embed all snippets with final IDF values.
            // Must happen after the per-file loop so all document frequencies are
            // accumulated before the single O(V log V) sort.
            self.embedding_engine.finalize();
        }
        info!(
            "timing: search batch_add_documents + embedding finalize in {:?} for {}",
            search_add_start.elapsed(),
            repo_name
        );

        // Fold in the newly pulled-in files' symbols before the count is
        // reported, so the log describes what the index actually holds.
        if !late_symbols.is_empty() {
            let added = late_symbols.len();
            let mut late_files: Vec<&str> = late_symbols
                .iter()
                .map(|symbol| symbol.file_path.as_str())
                .collect();
            late_files.sort_unstable();
            late_files.dedup();
            let late_file_count = late_files.len();
            if let Some(mut symbols) = self.symbols.get_mut(&repo_name) {
                symbols.extend(late_symbols);
            }
            info!(
                "--index-filter: {} symbol(s) from {} newly pulled-in file(s) added to the \
                 cached index for {}",
                added, late_file_count, repo_name
            );
        }

        let symbol_count = if symbols_cached {
            self.symbols.get(&repo_name).map(|s| s.len()).unwrap_or(0)
        } else {
            symbols_vec.len()
        };

        let metadata = RepoMetadata {
            name: repo_name.clone(),
            path: path.to_path_buf(),
            file_count,
            total_lines,
            languages,
            last_indexed: SystemTime::now(),
            head_hash: self.git_head_hash(path),
            cdb_hash: self.compile_commands_hash(path),
            cdb_head_hash: cdb_diff_base,
            options_hash: Some(self.index_options_hash(&repo_name, path)),
            logic_version: crate::persist::INDEX_LOGIC_VERSION,
        };

        info!(
            "Indexed {} files, {} symbols in {}",
            file_count, symbol_count, repo_name
        );

        // Record indexing metrics
        let elapsed = start_time.elapsed();
        self.metrics
            .record_repo_index(repo_name.clone(), elapsed, file_count, symbol_count);

        if !symbols_cached {
            self.repos.insert(repo_name.clone(), metadata);
            self.symbols.insert(repo_name.clone(), symbols_vec);
        }

        // Build call graph if enabled
        if self.options.call_graph_enabled && !trees_for_callgraph.is_empty() {
            // A repo registered after startup has no call_graphs entry yet;
            // create it here so the graph is built on first index, not only
            // after a manual reindex.
            let call_graph = self
                .call_graphs
                .entry(repo_name.clone())
                .or_insert_with(CallGraph::new);
            let call_graph_start = std::time::Instant::now();
            if let Err(e) = call_graph.build_from_files(&trees_for_callgraph) {
                warn!("Failed to build call graph for {}: {}", repo_name, e);
            } else {
                info!(
                    "Built call graph for {} with {} files in {:?}",
                    repo_name,
                    trees_for_callgraph.len(),
                    call_graph_start.elapsed()
                );
            }
        }

        // Freeing the parse trees of a large repo takes seconds, and the
        // caller holds the index update lease until index_repo() returns.
        tokio::task::spawn_blocking(move || drop(trees_for_callgraph));

        // Phases 5/6: augment the C/C++ call graph from LSP callHierarchy and
        // gtags references. The baseline graph built above provides the nodes
        // merge_edges folds edges onto. A fingerprint-matching repo replays the
        // edges persisted last run instead of re-querying the backends — the
        // dominant cost of startup, and redundant when no source changed.
        if self.options.call_graph_enabled && self.call_graphs.contains_key(&repo_name) {
            if symbols_cached {
                let restored = self.load_prior_call_edges(path).unwrap_or_default();
                if !restored.is_empty() {
                    if let Some(call_graph) = self.call_graphs.get(&repo_name) {
                        let restore_start = std::time::Instant::now();
                        let edge_count = restored.len();
                        call_graph.restore_augmentation_edges(restored);
                        info!(
                            "restored {} call-graph augmentation edge(s) in {:?} for {}",
                            edge_count,
                            restore_start.elapsed(),
                            repo_name
                        );
                    }
                }
            } else if lsp_for_repo.is_some() || gtags_for_repo.is_some() {
                let call_hierarchy_start = std::time::Instant::now();
                self.augment_call_graph_cxx(&repo_name, path, &lsp_for_repo, &gtags_for_repo)
                    .await;
                info!(
                    "timing: cxx callHierarchy augmentation in {:?} for {}",
                    call_hierarchy_start.elapsed(),
                    repo_name
                );
            }
        }

        // What lets a filtered index name the file defining a symbol the filter
        // dropped. Started here, after the index is published, so the repo is
        // already answering queries while the map fills.
        if repo_index_filtered {
            let mut repo_files: Vec<PathBuf> = all_files.into_iter().collect();
            repo_files.sort();
            let definition_build_start = std::time::Instant::now();
            self.spawn_definition_build(path, &repo_name, repo_files)
                .await;
            info!(
                "timing: spawn_definition_build in {:?} for {}",
                definition_build_start.elapsed(),
                repo_name
            );
        }

        Ok(())
    }

    /// Start (or restart) the background build of a repo's definition map.
    ///
    /// Runs behind the index: the repo already answers queries, and the map
    /// stays invisible until the build commits it. A build already running for
    /// this repo is aborted and awaited first, so its writes cannot land on top
    /// of the new one.
    async fn spawn_definition_build(&self, repo_path: &Path, repo_name: &str, files: Vec<PathBuf>) {
        let Some(store) = self.index_store.clone() else {
            // The map lives in the persisted store, so without --persist the
            // callee pull-in has only gtags to go on. Say so rather than
            // silently doing nothing.
            info!(
                "--index-filter: {} has no persisted store, so callee definitions \
                 can only come from gtags (enable --persist for the definition map)",
                repo_name
            );
            return;
        };
        if let Some((_, previous)) = self.definition_builds.remove(repo_name) {
            previous.abort();
            let _ = previous.await;
        }

        let handle = tokio::spawn(build_definition_map(
            store,
            Arc::clone(&self.parser),
            repo_path.to_path_buf(),
            repo_name.to_string(),
            files,
        ));
        self.definition_builds.insert(repo_name.to_string(), handle);
    }

    /// Wait for the background definition-map builds, then index each repo
    /// whose map has just landed one more time.
    ///
    /// A map commits after the pull-in that wants it has already run, so
    /// without this pass a repo indexed for the first time pulls in nothing
    /// until something else triggers a reindex — precisely while someone is
    /// first exploring it. The second pass costs one more index of an
    /// already-warm repo, and the build it would start is skipped because the
    /// map it just wrote is current.
    pub async fn catch_up_on_definition_maps(&self) {
        let pending: Vec<String> = self
            .definition_builds
            .iter()
            .map(|entry| entry.key().clone())
            .collect();

        for repo_name in pending {
            let Some((_, handle)) = self.definition_builds.remove(&repo_name) else {
                continue;
            };
            // A build that was aborted, panicked, or found nothing to change
            // leaves the pull-in exactly as it already ran it.
            if !matches!(handle.await, Ok(true)) {
                continue;
            }

            let repo_path = self
                .registered_repo_paths()
                .into_iter()
                .find(|path| canonical_repo_key(path).is_ok_and(|key| key == repo_name));
            let Some(repo_path) = repo_path else {
                continue;
            };

            info!(
                "--index-filter: definition map ready for {}; re-running the pull-in",
                repo_name
            );
            // Every other index_repo call holds these: a query landing mid-pass
            // would be answered from a repo whose symbols are half rebuilt.
            let _leases = self
                .index_update_leases(std::slice::from_ref(&repo_name))
                .await;
            if let Err(e) = self.index_repo(&repo_path).await {
                warn!(
                    "definition map: catch-up index of {} failed: {}",
                    repo_name, e
                );
            }
        }
        // The catch-up re-indexed repos above; refresh the derived federation
        // once per pass, not per repo.
        self.rebuild_workspace_call_graph();
    }

    /// Keep a repo's definition map in step with one changed file.
    ///
    /// A no-op for a repo with no map, so an unfiltered repo pays nothing, and
    /// so does a repo whose build has not committed yet. That leaves a window
    /// where an edit to a file the build already passed is not reflected until
    /// the next index; both ways that can go wrong — a row naming a file that
    /// no longer defines the symbol, or a missing row — cost at most one
    /// wrongly-indexed or one un-indexed file, never a wrong answer.
    fn update_definition_map(
        &self,
        repo_path: &Path,
        file: &Path,
        change: &crate::persist::ChangeType,
    ) {
        let Some(store) = &self.index_store else {
            return;
        };
        let rel = file
            .strip_prefix(repo_path)
            .unwrap_or(file)
            .to_string_lossy()
            .to_string();

        let updated = match change {
            crate::persist::ChangeType::Deleted => store.remove_file_definitions(repo_path, &rel),
            _ => match std::fs::read_to_string(file)
                .ok()
                .and_then(|content| self.parser.definition_names(file, &content).ok())
            {
                Some(definitions) => store.update_file_definitions(repo_path, &rel, &definitions),
                None => Ok(()),
            },
        };
        if let Err(e) = updated {
            warn!("definition map: update failed for {:?}: {}", file, e);
        }
    }

    /// Files outside `--index-filter` that the in-scope files reference
    /// directly: the definition site of a callee no in-scope file defines, and
    /// the target of an `#include` no in-scope file provides.
    ///
    /// One hop only — a pulled-in file's own references are not chased, or a
    /// single call chain would drag in the fraction of the repo the filter
    /// exists to keep out. Candidates are accepted only if they are in
    /// `repo_files`, the walker's own pre-filter listing.
    async fn pull_in_referenced_files(
        &self,
        repo_path: &Path,
        repo_files: &std::collections::HashSet<PathBuf>,
        base: &[(PathBuf, String, crate::parser::ParsedFile)],
    ) -> PulledInFiles {
        use std::collections::{BTreeMap, BTreeSet, HashSet};

        let mut candidates: BTreeMap<PathBuf, PullInSource> = BTreeMap::new();

        // Headers. The same header is included by many files, so collect the
        // distinct (including directory, target) pairs and resolve each once.
        let include_start = std::time::Instant::now();
        let mut includes: BTreeSet<(&Path, String)> = BTreeSet::new();
        for (file, content, _) in base {
            let is_cxx = file
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| is_c_source_ext(ext) || is_c_header_ext(ext));
            let dir = match (is_cxx, file.parent()) {
                (true, Some(dir)) => dir,
                _ => continue,
            };
            for import in parse_imports_from_content(content, &file.to_string_lossy()) {
                if matches!(
                    import.import_type,
                    crate::incremental::ImportType::CppInclude
                ) {
                    includes.insert((dir, import.import_path));
                }
            }
        }
        if !includes.is_empty() {
            let include_dirs = compile_commands_include_dirs(
                repo_path,
                &self.compile_commands_candidate_paths(repo_path),
            );
            let mut by_name: HashMap<&std::ffi::OsStr, Vec<&PathBuf>> = HashMap::new();
            for file in repo_files {
                if let Some(name) = file.file_name() {
                    by_name.entry(name).or_default().push(file);
                }
            }
            for (dir, target) in includes {
                if let Some(resolved) = resolve_include_target(
                    &target,
                    dir,
                    repo_path,
                    &include_dirs,
                    repo_files,
                    &by_name,
                ) {
                    candidates.insert(resolved, PullInSource::Include);
                }
            }
        }
        info!(
            "timing: include resolution in {:?} for {:?}",
            include_start.elapsed(),
            repo_path
        );

        // Callees no in-scope file defines. gtags and the definition map answer
        // the same question about them, so resolve the names once.
        let unresolved_start = std::time::Instant::now();
        let unresolved = unresolved_callee_names(base);
        info!(
            "timing: unresolved_callee_names ({} names) in {:?} for {:?}",
            unresolved.len(),
            unresolved_start.elapsed(),
            repo_path
        );

        let has_definition_map = self
            .index_store
            .as_ref()
            .is_some_and(|store| store.definition_stats(repo_path).is_some());

        // gtags indexes the whole repo regardless of --index-filter, so it can
        // name the file holding a definition the filter dropped. With a
        // definition map, `global` adds nothing and fails on long name batches.
        if !unresolved.is_empty() && !has_definition_map {
            if let Some(gtags) = &self.gtags_manager {
                if self.gtags_repo_enabled(repo_path) {
                    let gtags_start = std::time::Instant::now();
                    for rel in gtags.find_definition_files(&unresolved, repo_path).await {
                        candidates
                            .entry(repo_path.join(rel))
                            .or_insert(PullInSource::Gtags);
                    }
                    info!(
                        "timing: gtags find_definition_files in {:?} for {:?}",
                        gtags_start.elapsed(),
                        repo_path
                    );
                }
            }
        }

        // The definition map answers for every language narsil parses and needs
        // no external tool, so for a repo gtags does not index it is the only
        // source.
        if !unresolved.is_empty() {
            if let Some(store) = &self.index_store {
                if store.definition_stats(repo_path).is_some() {
                    let lookup_start = std::time::Instant::now();
                    let looked_up = store.definitions_of(repo_path, &unresolved);
                    info!(
                        "timing: definition map definitions_of in {:?} for {:?}",
                        lookup_start.elapsed(),
                        repo_path
                    );
                    match looked_up {
                        Ok(hits) => {
                            for hit in hits {
                                candidates
                                    .entry(repo_path.join(hit.file))
                                    .or_insert(PullInSource::Store);
                            }
                        }
                        Err(e) => warn!("definition map: lookup failed for {:?}: {}", repo_path, e),
                    }
                }
            }
        }

        let in_base: HashSet<&Path> = base.iter().map(|(file, _, _)| file.as_path()).collect();
        let mut pulled = PulledInFiles::default();
        for (candidate, source) in candidates {
            if in_base.contains(candidate.as_path()) || !repo_files.contains(&candidate) {
                continue;
            }
            match source {
                PullInSource::Include => pulled.from_includes += 1,
                PullInSource::Gtags => pulled.from_gtags += 1,
                PullInSource::Store => pulled.from_store += 1,
            }
            pulled.files.push(candidate);
        }
        pulled
    }

    /// Phases 5/6 (C/C++ call-graph augmentation): after the tree-sitter
    /// baseline graph is built, fold in clangd/ccls `callHierarchy` outgoing
    /// calls and gtags reverse references. The LSP/gtags queries are async and
    /// the dominant indexing cost, so they fan out with bounded concurrency;
    /// `merge_edges` is applied serially afterwards (the call graph is not
    /// shared across tasks). Only existing tree-sitter caller/callee nodes are
    /// touched — edges to functions the baseline never saw are dropped.
    async fn augment_call_graph_cxx(
        &self,
        repo_name: &str,
        repo_path: &Path,
        lsp: &Option<Arc<LspManager>>,
        gtags: &Option<Arc<GtagsManager>>,
    ) {
        // C/C++ function/method definitions from the merged symbols: (name,
        // relative file, 1-based definition line).
        let functions: Vec<(String, String, usize)> = match self.symbols.get(repo_name) {
            Some(symbols) => symbols
                .iter()
                .filter(|sym| {
                    matches!(sym.kind, SymbolKind::Function | SymbolKind::Method)
                        && matches!(get_language_from_path(&sym.file_path).as_str(), "c" | "cpp")
                })
                .map(|sym| (sym.name.clone(), sym.file_path.clone(), sym.start_line))
                .collect(),
            None => return,
        };
        if functions.is_empty() {
            return;
        }

        // Phase 5: one task per (function, backend) querying callHierarchy
        // outgoing calls. Each returns its backend bit and the resolved edges;
        // the graph mutation happens serially below.
        let lsp_phase_start = std::time::Instant::now();
        let mut lsp_edges: Vec<(SourceSet, Vec<(String, CallEdge)>)> = Vec::new();
        // gtags-only repos skip the callHierarchy pass entirely: with the
        // background index off it re-parses every TU cold to resolve callees,
        // which is ruinous on a huge tree. Phase 6 (gtags) below still runs.
        // The same cold-reparse bars clangd/ccls without a compile_commands.json:
        // every call then reparses its TU cold, so the pass costs ~one request
        // timeout per function (136s on a 22-file repo) yet every call times out
        // → zero edges. gtags + tree-sitter still build the graph.
        let lsp = lsp.as_ref().filter(|_| {
            !self.lsp_augment_disabled(repo_name) && self.compile_commands_present(repo_path)
        });
        if let Some(lsp) = lsp {
            let backends = lsp.active_cxx_backends_for(Path::new(repo_name));
            // Same --lsp-scope gate as the documentSymbol pass: skip callHierarchy
            // for functions outside the scoped paths in a scoped repo.
            let repo_scoped = self.lsp_scope_active(repo_name)
                && functions.iter().any(|(_, rel, _)| {
                    self.lsp_scope_matches(repo_name, rel, &repo_path.join(rel).to_string_lossy())
                });
            // Group functions by file so each translation unit is opened once and
            // all its functions are queried against that single open document,
            // rather than reopening (and rebuilding the preamble) per function.
            let mut by_file: std::collections::HashMap<String, Vec<(String, u32)>> =
                std::collections::HashMap::new();
            for (name, rel_path, line) in &functions {
                by_file
                    .entry(rel_path.clone())
                    .or_default()
                    .push((name.clone(), *line as u32));
            }
            if !backends.is_empty() {
                let semaphore = Arc::new(tokio::sync::Semaphore::new(CXX_AUGMENT_CONCURRENCY));
                let mut tasks = tokio::task::JoinSet::new();
                // Files skipped because the wall-clock budget elapsed before
                // they could be queried; reported so the truncation is visible.
                let mut budget_skipped: usize = 0;
                // One task per (file, backend); the semaphore runs files in
                // parallel up to CXX_AUGMENT_CONCURRENCY.
                for (rel_path, file_funcs) in by_file {
                    if !self.lsp_augment_allows(
                        repo_name,
                        repo_scoped,
                        &rel_path,
                        &repo_path.join(&rel_path).to_string_lossy(),
                    ) {
                        continue;
                    }
                    let abs_path = match validate_path(repo_path, &rel_path) {
                        Ok(p) => p,
                        Err(_) => continue,
                    };
                    // Stop launching new files once the phase budget is spent;
                    // in-flight tasks drain below. Granularity is one file, so a
                    // file with many functions may overhang the budget slightly.
                    if lsp_phase_start.elapsed() > CXX_CALLHIERARCHY_BUDGET {
                        budget_skipped += 1;
                        continue;
                    }
                    for backend in &backends {
                        let permit = match semaphore.clone().acquire_owned().await {
                            Ok(p) => p,
                            Err(_) => break,
                        };
                        let lsp = lsp.clone();
                        let backend = *backend;
                        let rel_path = rel_path.clone();
                        let abs_path = abs_path.clone();
                        let file_funcs = file_funcs.clone();
                        tasks.spawn(async move {
                            let _permit = permit;
                            let per_func = lsp
                                .call_hierarchy_outgoing_batch(backend, &abs_path, &file_funcs)
                                .await;
                            // per_func is aligned with file_funcs; map each
                            // function's outgoing calls onto its caller edges.
                            let mut edges: Vec<(String, CallEdge)> = Vec::new();
                            for ((name, _line), calls) in file_funcs.iter().zip(per_func) {
                                let caller_key = CallGraph::qualified_key(&rel_path, name);
                                for (callee_name, _callee_file, call_line) in calls {
                                    edges.push((
                                        caller_key.clone(),
                                        CallEdge {
                                            target: callee_name,
                                            file_path: rel_path.clone(),
                                            line: call_line as usize,
                                            column: 0,
                                            call_type: CallType::Unknown,
                                            scope_hint: None,
                                            confirmed_by: backend,
                                            line_conflicts: Vec::new(),
                                        },
                                    ));
                                }
                            }
                            (backend, edges)
                        });
                    }
                }
                while let Some(joined) = tasks.join_next().await {
                    match joined {
                        Ok((backend, edges)) if !edges.is_empty() => {
                            lsp_edges.push((backend, edges))
                        }
                        Ok(_) => {}
                        Err(e) => warn!("LSP callHierarchy task failed: {}", e),
                    }
                }
                if budget_skipped > 0 {
                    warn!(
                        "callHierarchy (LSP) budget {:?} exceeded for {}: {} file(s) \
                         skipped; tree-sitter/gtags edges retained",
                        CXX_CALLHIERARCHY_BUDGET, repo_name, budget_skipped
                    );
                }
            }
        }
        info!(
            "timing: callHierarchy (LSP) in {:?} for {}",
            lsp_phase_start.elapsed(),
            repo_name
        );

        // Phase 6: one task per function fetching gtags reverse references.
        // `global -rx` returns *uses* (which include address-of and
        // declarations, not only resolved calls), so these edges are weaker —
        // recorded via the GTAGS bit so the consumer can tell them apart.
        let gtags_phase_start = std::time::Instant::now();
        #[allow(clippy::type_complexity)]
        let mut gtags_refs: Vec<(String, Vec<(String, usize, String)>)> = Vec::new();
        if let Some(gtags) = gtags {
            let semaphore = Arc::new(tokio::sync::Semaphore::new(CXX_AUGMENT_CONCURRENCY));
            let mut tasks = tokio::task::JoinSet::new();
            // A prototype and its definition are two symbols with one name;
            // querying both merges every reference twice.
            let mut names: Vec<&String> = functions.iter().map(|(name, _, _)| name).collect();
            names.sort_unstable();
            names.dedup();
            for name in names {
                let permit = match semaphore.clone().acquire_owned().await {
                    Ok(p) => p,
                    Err(_) => break,
                };
                let gtags = gtags.clone();
                let name = name.clone();
                let repo_path = repo_path.to_path_buf();
                tasks.spawn(async move {
                    let _permit = permit;
                    let refs = gtags.find_references(&name, &repo_path).await;
                    (name, refs)
                });
            }
            while let Some(joined) = tasks.join_next().await {
                match joined {
                    Ok((name, refs)) if !refs.is_empty() => gtags_refs.push((name, refs)),
                    Ok(_) => {}
                    Err(e) => warn!("gtags reference task failed: {}", e),
                }
            }
        }
        info!(
            "timing: gtags references in {:?} for {}",
            gtags_phase_start.elapsed(),
            repo_name
        );

        if lsp_edges.is_empty() && gtags_refs.is_empty() {
            return;
        }

        // Serial merge — the call graph is not shared with the async tasks.
        let call_graph = match self.call_graphs.get(repo_name) {
            Some(cg) => cg,
            None => return,
        };

        for (backend, edges) in lsp_edges {
            call_graph.merge_edges(edges, backend);
        }

        // Map each gtags reference site back to its enclosing function (the
        // caller); the queried function is the callee.
        if !gtags_refs.is_empty() {
            if let Some(symbols) = self.symbols.get(repo_name) {
                // enclosing_function_at scans every symbol; calling it per gtags
                // reference is O(refs × symbols) and dominates indexing on large
                // trees. Group function/method symbols by file once so each
                // reference scans only its own file's functions.
                let mut funcs_by_file: std::collections::HashMap<&str, Vec<&Symbol>> =
                    std::collections::HashMap::new();
                for sym in symbols.value() {
                    if matches!(sym.kind, SymbolKind::Function | SymbolKind::Method) {
                        funcs_by_file
                            .entry(sym.file_path.as_str())
                            .or_default()
                            .push(sym);
                    }
                }
                for (callee_name, refs) in gtags_refs {
                    let edges: Vec<(String, CallEdge)> = refs
                        .into_iter()
                        .filter_map(|(rel_file, line, text)| {
                            // `global -rx` reports uses, not calls: a parameter
                            // of the same name, a declaration, a mention in a
                            // comment. Only a call belongs in the graph.
                            if !is_call_site(&text, &callee_name) {
                                return None;
                            }
                            let caller = funcs_by_file
                                .get(rel_file.as_str())?
                                .iter()
                                .find(|sym| sym.start_line <= line && line <= sym.end_line)?;
                            // A definition is not a call to itself; its
                            // signature line matches the call syntax above.
                            if caller.name == callee_name && caller.start_line == line {
                                return None;
                            }
                            Some((
                                CallGraph::qualified_key(&caller.file_path, &caller.name),
                                CallEdge {
                                    target: callee_name.clone(),
                                    file_path: rel_file,
                                    line,
                                    column: 0,
                                    call_type: CallType::Unknown,
                                    scope_hint: None,
                                    confirmed_by: SourceSet::GTAGS,
                                    line_conflicts: Vec::new(),
                                },
                            ))
                        })
                        .collect();
                    if !edges.is_empty() {
                        call_graph.merge_edges(edges, SourceSet::GTAGS);
                    }
                }
            }
        }
    }

    /// Wrap the engine in an `Arc` it can reach itself through, so `reindex`
    /// can leave a first pass running after it returns EAGAIN.
    pub fn into_shared(self) -> Arc<Self> {
        Arc::new_cyclic(|shared_self| Self {
            shared_self: shared_self.clone(),
            ..self
        })
    }

    /// The lease for `repo_key`, created on first use.
    fn index_lease(&self, repo_key: &str) -> IndexLease {
        self.index_leases
            .entry(repo_key.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::RwLock::new(())))
            .clone()
    }

    /// The symbol lease for `repo_key`, created on first use.
    fn symbol_lease(&self, repo_key: &str) -> IndexLease {
        self.symbol_leases
            .entry(repo_key.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::RwLock::new(())))
            .clone()
    }

    /// Read lease for a query against `repo_key`, or None when an index update
    /// holds — or is waiting for — the write side. None is the EAGAIN case: the
    /// caller must refuse rather than answer from an index being rebuilt.
    pub async fn try_query_lease(
        &self,
        repo_key: &str,
    ) -> Option<tokio::sync::OwnedRwLockReadGuard<()>> {
        read_lease_within_grace(self.index_lease(repo_key)).await
    }

    /// Like `try_query_lease`, for a tool that reads only symbols and files.
    pub async fn try_symbol_query_lease(
        &self,
        repo_key: &str,
    ) -> Option<tokio::sync::OwnedRwLockReadGuard<()>> {
        read_lease_within_grace(self.symbol_lease(repo_key)).await
    }

    /// Begin an update window covering no repos yet. Waits for in-flight
    /// queries to drain on each repo `add()`ed to it; queries arriving
    /// meanwhile are refused. Grow it with `add()` as repos are discovered —
    /// the watcher takes this at the first change of a debounce batch, before
    /// the batch's final repo set is known.
    pub async fn begin_update_window(&self) -> IndexUpdateLeases {
        let gate = Arc::clone(&self.update_gate).lock_owned().await;
        IndexUpdateLeases {
            _gate: gate,
            leases: HashMap::new(),
            symbol_leases: HashMap::new(),
        }
    }

    /// Write leases over `repo_keys` for one index update.
    pub async fn index_update_leases(&self, repo_keys: &[String]) -> IndexUpdateLeases {
        let mut leases = self.begin_update_window().await;
        for key in repo_keys {
            leases.add(self, key).await;
        }
        leases
    }

    /// Like `index_update_leases`, but gives up on each lock after `timeout`
    /// instead of queuing — `reindex` needs this so a call that collides
    /// with an update already running for the same repo returns EAGAIN
    /// instead of blocking for however long that other update takes.
    pub async fn try_index_update_leases(
        &self,
        repo_keys: &[String],
        timeout: std::time::Duration,
    ) -> Option<IndexUpdateLeases> {
        let gate = tokio::time::timeout(timeout, Arc::clone(&self.update_gate).lock_owned())
            .await
            .ok()?;
        let mut leases = IndexUpdateLeases {
            _gate: gate,
            leases: HashMap::new(),
            symbol_leases: HashMap::new(),
        };
        for key in repo_keys {
            tokio::time::timeout(timeout, leases.add(self, key))
                .await
                .ok()?;
        }
        Some(leases)
    }

    /// Snapshot of the registered repository paths. A snapshot rather than a
    /// borrow: callers iterate across `.await` points, and holding the lock
    /// there would block a concurrent registration for the whole pass.
    fn registered_repo_paths(&self) -> Vec<PathBuf> {
        self.repo_paths
            .read()
            .iter()
            .map(|repo| repo.path.clone())
            .collect()
    }

    /// Register `path` as a repository the engine answers for. Returns false if
    /// it was already registered.
    fn register_repo_path(&self, path: PathBuf, origin: RepoOrigin) -> bool {
        let mut repos = self.repo_paths.write();
        if repos.iter().any(|repo| repo.path == path) {
            return false;
        }
        repos.push(RegisteredRepo::new(path, origin));
        drop(repos);
        if let Some(watcher) = self.async_file_watcher.lock().upgrade() {
            self.watch_registered_paths(&mut watcher.lock());
        }
        true
    }

    /// Record that a caller just named `repo_key`, so an idle sweep can tell a
    /// repo still in use from one nobody has asked about in days.
    fn mark_repo_used(&self, repo_key: &str) {
        let now = unix_secs();
        let named = Path::new(repo_key);
        for repo in self.repo_paths.read().iter() {
            if repo.path == named {
                repo.last_used.store(now, Ordering::Relaxed);
                return;
            }
        }
    }

    /// Forget every adopted repository nobody has named for `ttl`.
    ///
    /// `resolve_repo` stamps a repo on every mention, so one still in use never
    /// reaches the deadline. Does nothing until the first index pass finishes:
    /// before that a configured repo carries no stamp either.
    pub async fn sweep_idle_repos(&self, ttl: std::time::Duration) {
        if !self.initialization_complete.load(Ordering::Acquire) {
            return;
        }
        let deadline = unix_secs().saturating_sub(ttl.as_secs());
        let idle: Vec<PathBuf> = self
            .repo_paths
            .read()
            .iter()
            .filter(|repo| {
                repo.origin == RepoOrigin::Adopted
                    && repo.last_used.load(Ordering::Relaxed) < deadline
            })
            .map(|repo| repo.path.clone())
            .collect();

        for path in idle {
            let repo = path.to_string_lossy().into_owned();
            info!("Idle sweep: dropping {} after {:?} unused", repo, ttl);
            if let Err(e) = self.forget_repo(&repo).await {
                warn!("Idle sweep: could not drop {}: {}", repo, e);
            }
        }
    }

    /// Canonical keys of every configured repo — what a query naming no repo
    /// reads, since those tools search all of them.
    pub fn all_repo_keys(&self) -> Vec<String> {
        self.registered_repo_paths()
            .iter()
            .filter_map(|path| canonical_repo_key(path).ok())
            .collect()
    }

    /// Canonical keys of the repos a watch batch touches, deduplicated.
    pub fn repos_for_changes(&self, changes: &[crate::persist::FileChange]) -> Vec<String> {
        let repo_paths = self.registered_repo_paths();
        let mut keys: Vec<String> = changes
            .iter()
            .filter_map(|change| {
                repo_paths
                    .iter()
                    .find(|repo| path_is_within_repo(&change.path, repo))
            })
            .filter_map(|repo| canonical_repo_key(repo).ok())
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    pub async fn reindex_all(&self) -> Result<()> {
        let _leases = self.index_update_leases(&self.all_repo_keys()).await;
        self.repos.clear();
        self.symbols.clear();
        self.file_cache.clear();
        self.search_index.clear();
        self.embedding_engine.clear();
        // Clear all caches on full reindex
        self.analysis_cache.clear();
        self.query_cache.clear();
        let result = self.index_repos().await;
        self.rebuild_workspace_call_graph();
        self.rebase_memory_baseline();
        result
    }

    pub async fn reindex(&self, repo: Option<&str>) -> Result<String> {
        match repo {
            Some(name) => {
                let (repo_key, newly_registered) = match self.resolve_repo(name) {
                    Ok(key) => (key, false),
                    // reindex is the documented first move for a repo a query
                    // found nothing in, so a valid repo the server was never
                    // started with has to register here rather than error.
                    Err(unknown) => match self.register_unknown_repo(name) {
                        Some(key) => (key, true),
                        None => return Err(unknown),
                    },
                };
                // Held across the clears below: without it a query lands
                // between "symbols removed" and "symbols rebuilt" and is
                // answered from an empty index. Bounded: a reindex that
                // collides with one already running for this repo must
                // return EAGAIN, not queue behind however long that one takes.
                let Some(_leases) = self
                    .try_index_update_leases(std::slice::from_ref(&repo_key), INDEX_LEASE_GRACE)
                    .await
                else {
                    let (indexed_repos, total_repos) = self.indexing_progress();
                    let first_pass = !self.repos.contains_key(&repo_key);
                    if first_pass {
                        self.defer_first_pass(&repo_key);
                    }
                    return Err(IndexBusy {
                        first_pass,
                        repo: repo_key,
                        indexed_repos,
                        total_repos,
                    }
                    .into());
                };
                // A cold first pass on a large repo exceeds the upstream
                // timeout inside the request, so defer it and answer
                // first-pass IndexBusy. Only a shared engine runs the
                // deferred pass; defer_first_pass no-ops elsewhere, which
                // would leave the repo unindexed while every retry is busy.
                if !self.repos.contains_key(&repo_key) && self.shared_self.upgrade().is_some() {
                    self.defer_first_pass(&repo_key);
                    let (indexed_repos, total_repos) = self.indexing_progress();
                    return Err(IndexBusy {
                        first_pass: true,
                        repo: repo_key,
                        indexed_repos,
                        total_repos,
                    }
                    .into());
                }
                self.rebuild_repo(&repo_key).await?;
                if newly_registered {
                    Ok(format!("Registered and indexed repository: {}", repo_key))
                } else {
                    Ok(format!("Re-indexed repository: {}", repo_key))
                }
            }
            None => {
                self.reindex_all().await?;
                Ok("Re-indexed all repositories".to_string())
            }
        }
    }

    /// Index a repo whose `reindex` gave up on the update gate, once the gate
    /// is free. Otherwise nothing indexes a repo `reindex` just registered,
    /// and every query on it answers EAGAIN.
    fn defer_first_pass(&self, repo_key: &str) {
        let Some(engine) = self.shared_self.upgrade() else {
            return;
        };
        if !self
            .deferred_first_passes
            .lock()
            .insert(repo_key.to_string())
        {
            return;
        }
        let repo_key = repo_key.to_string();
        tokio::spawn(async move {
            let _leases = engine
                .index_update_leases(std::slice::from_ref(&repo_key))
                .await;
            if !engine.repos.contains_key(&repo_key) {
                if let Err(e) = engine.rebuild_repo(&repo_key).await {
                    warn!("deferred first pass of {} failed: {}", repo_key, e);
                }
            }
            engine.deferred_first_passes.lock().remove(&repo_key);
        });
    }

    /// Rebuild the index of `repo_key` from scratch. The caller holds the
    /// update leases of `repo_key`.
    async fn rebuild_repo(&self, repo_key: &str) -> Result<()> {
        let path = PathBuf::from(repo_key);
        let was_indexed = self.repos.remove(repo_key).is_some();
        self.symbols.remove(repo_key);
        // Drop this repo's cached contents; index_repo only inserts, so a
        // file the new branch does not have would keep answering
        // find_references and every other file_cache reader. A nested
        // registered repo lives under the same root and keeps its own.
        let nested: Vec<PathBuf> = self
            .registered_repo_paths()
            .into_iter()
            .filter(|p| p != &path && p.starts_with(&path))
            .collect();
        self.file_cache.retain(|cached, _| {
            !cached.starts_with(&path) || nested.iter().any(|n| cached.starts_with(n))
        });
        // Reset call graph so stale nodes from a branch switch don't linger.
        // build_from_files only inserts/overwrites — it never removes — so
        // functions deleted on the new branch would otherwise persist.
        if self.options.call_graph_enabled {
            self.call_graphs
                .insert(repo_key.to_string(), CallGraph::new());
        }
        // Invalidate all caches for this repo so stale analysis results
        // (callers, callees, paths) are not served after the rebuild.
        self.query_cache.invalidate_for_repo(repo_key);
        self.analysis_cache.invalidate_where(|k| k.repo == repo_key);
        self.index_repo(&path).await?;
        // A configured repo is counted by the startup sweep instead,
        // which may not have reached it yet.
        let adopted = self
            .repo_paths
            .read()
            .iter()
            .any(|repo| repo.path == path && repo.origin == RepoOrigin::Adopted);
        if adopted && !was_indexed {
            self.indexed_repos_count.fetch_add(1, Ordering::Release);
        }
        self.rebase_memory_baseline();
        self.rebuild_workspace_call_graph();
        Ok(())
    }

    /// Drop every trace of a repository: its symbols, search documents, call
    /// graph, cached file contents, language servers and persisted store. The
    /// repo stops resolving afterwards, so a query names it in vain until
    /// something registers it again — `reindex` on the same path does.
    ///
    /// Holds the same update leases a rebuild does, so a query sees the repo
    /// whole or reports it unknown, never half-emptied.
    pub async fn forget_repo(&self, repo: &str) -> Result<String> {
        fn decrement(counter: &AtomicUsize) {
            let _ = counter.try_update(Ordering::Release, Ordering::Acquire, |count| {
                Some(count.saturating_sub(1))
            });
        }

        let repo_key = self.resolve_repo(repo)?;
        let path = PathBuf::from(&repo_key);
        let leases = self
            .index_update_leases(std::slice::from_ref(&repo_key))
            .await;

        // Stop what could still write to this repo before dropping its data,
        // so nothing refills a map behind the teardown.
        if let Some((_, build)) = self.definition_builds.remove(&repo_key) {
            build.abort();
        }
        if let Some(lsp) = &self.lsp_manager {
            lsp.forget_repo(&path).await;
        }

        self.search_index.drop_repo(&repo_key);
        self.embedding_engine.drop_repo(&repo_key);
        let was_indexed = self.repos.remove(&repo_key).is_some();
        self.symbols.remove(&repo_key);
        self.git_repos.remove(&repo_key);
        self.call_graphs.remove(&repo_key);
        self.index_filtered_repos.remove(&repo_key);
        self.compile_commands_filtered_files.remove(&repo_key);
        self.gitignore_matchers.remove(&path);
        self.gtags_last_refresh.remove(&path);

        // A repo registered underneath this one keeps its own cached contents.
        let nested: Vec<PathBuf> = self
            .registered_repo_paths()
            .into_iter()
            .filter(|other| other != &path && other.starts_with(&path))
            .collect();
        self.file_cache.retain(|cached, _| {
            !cached.starts_with(&path) || nested.iter().any(|n| cached.starts_with(n))
        });

        self.query_cache.invalidate_for_repo(&repo_key);
        self.analysis_cache.invalidate_where(|k| k.repo == repo_key);

        if let Some(store) = &self.index_store {
            if let Err(e) = store.forget(&path) {
                warn!("forget_repo: {}", e);
            }
        }

        // Last: until here a concurrent resolve_repo still finds the repo and
        // blocks on the write lease above; afterwards it reports it unknown.
        // The watcher keeps its descriptor, but process_file_changes drops a
        // change no registered repo encloses.
        self.repo_paths.write().retain(|other| other.path != path);
        decrement(&self.total_repos_count);
        if was_indexed {
            decrement(&self.indexed_repos_count);
        }
        self.rebase_memory_baseline();

        // After the guard, so a task already holding this lease keeps it alive;
        // one arriving later makes a fresh lease for a repo that no longer
        // resolves anyway.
        drop(leases);
        self.index_leases.remove(&repo_key);
        self.symbol_leases.remove(&repo_key);

        info!("Forgot repository {}", repo_key);
        Ok(format!("Forgot repository: {}", repo_key))
    }

    /// Register a repo `resolve_repo` did not know, when `name` names a
    /// readable directory that looks like a repository — the same check
    /// `validate_repo` reports on. Returns its canonical key, or None when the
    /// path is not one the engine should adopt, leaving the caller's original
    /// "not found" error intact.
    fn register_unknown_repo(&self, name: &str) -> Option<String> {
        let canonical = PathBuf::from(name).canonicalize().ok()?;
        crate::repo::validate_repo_path(&canonical).ok()?;
        if !crate::repo::is_repository(&canonical) {
            return None;
        }

        let repo_key = canonical_repo_key(&canonical).ok()?;
        if self.register_repo_path(canonical, RepoOrigin::Adopted) {
            info!("reindex: registered new repository {}", repo_key);
            // forget_repo takes it off again, for adopted and configured alike.
            self.total_repos_count.fetch_add(1, Ordering::Release);
        }
        Some(repo_key)
    }

    /// Returns true if any directory from `target` up to (but excluding)
    /// `root` has its own `.git` entry.
    ///
    /// A `.git` there means `target` sits inside a distinct git checkout —
    /// e.g. a linked worktree or a nested clone — rather than a plain
    /// subdirectory of `root`; resolving it to `root`'s index would silently
    /// answer from the wrong checkout's files.
    fn crosses_git_boundary(root: &Path, target: &Path) -> bool {
        // A submodule's sources are part of `root`'s index.
        let submodules = submodule_paths(root);
        let mut current = target;
        while current != root {
            let is_submodule = current
                .strip_prefix(root)
                .is_ok_and(|relative| submodules.iter().any(|sub| Path::new(sub) == relative));
            if current.join(".git").exists() && !is_submodule {
                return true;
            }
            match current.parent() {
                Some(parent) => current = parent,
                None => break,
            }
        }
        false
    }

    /// Whether `candidate` is `root` itself, or a subdirectory of it that
    /// doesn't cross a nested git checkout boundary (see
    /// [`crosses_git_boundary`](Self::crosses_git_boundary)). Both arguments
    /// must already be canonicalized.
    fn path_matches_repo_root(root: &Path, candidate: &Path) -> bool {
        candidate == root
            || (candidate.starts_with(root) && !Self::crosses_git_boundary(root, candidate))
    }

    /// Resolve a user-supplied repo argument to the canonical absolute path of
    /// an indexed repository.
    ///
    /// Accepts `"."`, a relative path, or an absolute path. The input is
    /// canonicalized (resolving `..`, symlinks, and the current directory) and
    /// then matched against indexed repositories: an exact match returns the
    /// repo root, and any subdirectory of an indexed repo also resolves to
    /// that repo's root (so `"."` from inside a repo subdirectory works).
    ///
    /// A bare short name (e.g. `"linux.git"`) matches an indexed repo's
    /// directory name, with or without the trailing `.git`; when several repos
    /// share that name the caller is asked for a path instead.
    ///
    /// `<repo>@<branch>` names `<repo>` in its linked git worktree that has
    /// `<branch>` checked out.
    ///
    /// The returned string is the canonical absolute path as stored in the
    /// engine's repository maps — use it directly as the lookup key.
    pub(crate) fn resolve_repo(&self, input: &str) -> Result<String> {
        let key = self.repo_key_for(input)?;
        // Stamped here rather than per tool: this is the one funnel a caller
        // passes through to name a repo, whatever it goes on to ask for.
        self.mark_repo_used(&key);
        Ok(key)
    }

    /// The canonical key `input` names, without recording the use.
    fn repo_key_for(&self, input: &str) -> Result<String> {
        if input.is_empty() {
            // With a single indexed repo there is nothing to disambiguate, so
            // naming it adds nothing the engine doesn't already know.
            if let [only] = self.indexed_repo_paths().as_slice() {
                return Ok(only.to_string_lossy().into_owned());
            }
            return Err(self.repo_not_found_error(input));
        }

        if let Some((repo, branch)) = input.rsplit_once('@') {
            if !Path::new(input).exists() {
                if let Ok(main_key) = self.repo_key_for(repo) {
                    return self.worktree_repo_key(&main_key, input, branch);
                }
            }
        }

        // A bare short name is not a path, so match it against the indexed
        // repos' directory names instead.
        let looks_like_path = input == "." || input.contains('/') || input.contains('\\');
        if !looks_like_path {
            return self.resolve_repo_by_name(input);
        }

        // Resolve the input to an absolute canonical path on disk.
        let as_path = if input == "." {
            std::env::current_dir().context("Failed to read current directory")?
        } else {
            PathBuf::from(input)
        };
        let canonical_input = as_path
            .canonicalize()
            .with_context(|| format!("Failed to canonicalize repo path '{}'", input))?;

        // Match against indexed repos: exact, or a subdirectory of one. The
        // deepest root wins, since a submodule registered on its own also matches its parent.
        let deepest_root = self
            .indexed_repo_paths()
            .into_iter()
            .filter(|root| Self::path_matches_repo_root(root, &canonical_input))
            .max_by_key(|root| root.components().count());
        match deepest_root {
            Some(root) => Ok(root.to_string_lossy().into_owned()),
            None => Err(self.repo_not_found_error(input)),
        }
    }

    /// The key of the indexed repository `alias` (`<repo>@<branch>`) names:
    /// `main_key` as it is in the linked worktree with `branch` checked out.
    fn worktree_repo_key(&self, main_key: &str, alias: &str, branch: &str) -> Result<String> {
        let worktree =
            crate::repo::worktree_for_branch(Path::new(main_key), branch)?.ok_or_else(|| {
                anyhow!(
                    "'{}': no git worktree of {} has branch '{}' checked out.",
                    alias,
                    main_key,
                    branch
                )
            })?;
        if self.indexed_repo_paths().contains(&worktree) {
            return Ok(worktree.to_string_lossy().into_owned());
        }
        Err(anyhow!(
            "'{}' is the git worktree {}, which is not indexed. \
             Index it with reindex(repo=\"{}\").",
            alias,
            worktree.display(),
            worktree.display()
        ))
    }

    /// Canonical paths of every repository the engine answers for: the indexed
    /// set plus the configured repos whose first index pass hasn't run yet.
    fn indexed_repo_paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .repos
            .iter()
            .map(|entry| entry.value().path.clone())
            .chain(self.registered_repo_paths())
            .filter_map(|path| path.canonicalize().ok())
            .collect();
        paths.sort();
        paths.dedup();
        paths
    }

    /// Resolve a bare name (`libfuse`, `linux.git`) against the indexed repos'
    /// directory names, matching with or without a trailing `.git`. Only an
    /// unambiguous match resolves — a shared basename is precisely what passing
    /// a path settles.
    fn resolve_repo_by_name(&self, name: &str) -> Result<String> {
        let matches: Vec<String> = self
            .indexed_repo_paths()
            .into_iter()
            .filter(|path| {
                path.file_name()
                    .and_then(|base| base.to_str())
                    .is_some_and(|base| base == name || base.trim_end_matches(".git") == name)
            })
            .map(|path| path.to_string_lossy().into_owned())
            .collect();

        match matches.as_slice() {
            [only] => Ok(only.clone()),
            [] => Err(self.repo_not_found_error(name)),
            several => Err(anyhow!(
                "Repository name '{}' matches {} indexed repositories: {}. \
                 Pass the path of the one you mean.",
                name,
                several.len(),
                several.join(", ")
            )),
        }
    }

    /// Get a reference to the engine options
    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    /// Get cache statistics for metrics reporting
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.analysis_cache.stats()
    }

    /// Get query cache statistics for metrics reporting
    #[must_use]
    pub fn query_cache_stats(&self) -> QueryCacheStats {
        self.query_cache.stats()
    }

    /// Check if analysis caching is enabled
    #[must_use]
    pub fn is_cache_enabled(&self) -> bool {
        self.options.cache_enabled
    }

    /// Compute a hash of the repository's file modification times for cache invalidation.
    /// This hash changes when any file in the repo is modified, added, or deleted.
    ///
    /// `repo_key` must be the canonical absolute path string returned by
    /// `resolve_repo`.
    fn compute_repo_hash(&self, repo_key: &str) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        let repo_path = PathBuf::from(repo_key);

        // Collect all file mtimes from this repo
        let mut file_info: Vec<(PathBuf, SystemTime)> = self
            .file_cache
            .iter()
            .filter(|entry| entry.key().starts_with(&repo_path))
            .filter_map(|entry| {
                let path = entry.key().clone();
                std::fs::metadata(&path)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .map(|mtime| (path, mtime))
            })
            .collect();

        // Sort for deterministic ordering
        file_info.sort_by(|a, b| a.0.cmp(&b.0));

        for (path, mtime) in file_info {
            hasher.update(path.to_string_lossy().as_bytes());
            if let Ok(duration) = mtime.duration_since(std::time::UNIX_EPOCH) {
                hasher.update(duration.as_secs().to_le_bytes());
            }
        }

        format!("{:x}", hasher.finalize())
    }

    /// Clear cache entries for a specific repository (e.g., after reindexing)
    pub fn invalidate_cache_for_repo(&self, repo_name: &str) {
        let repo_prefix = repo_name.to_string();
        self.analysis_cache
            .invalidate_where(|key| key.repo == repo_prefix);
    }

    /// Registered repos whose first index pass has not finished: queued at
    /// startup, or adopted and still indexing. Canonical keys.
    fn repos_being_indexed(&self) -> Vec<String> {
        self.registered_repo_paths()
            .iter()
            .filter_map(|path| canonical_repo_key(path).ok())
            .filter(|key| !self.repos.contains_key(key))
            .collect()
    }

    /// "Come back later" for a repo that is registered but not indexed yet, so
    /// a client retries instead of calling it unknown and reindexing it.
    pub(crate) fn first_pass_busy(&self, repo_key: &str) -> Option<IndexBusy> {
        if !self.repos_being_indexed().iter().any(|key| key == repo_key) {
            return None;
        }
        let (indexed_repos, total_repos) = self.indexing_progress();
        Some(IndexBusy {
            repo: repo_key.to_string(),
            indexed_repos,
            total_repos,
            first_pass: true,
        })
    }

    /// "Come back later" for a query that names no repo while any registered
    /// repo still lacks a finished first pass, naming one such repo. Without
    /// this the query answers from the finished repos only, silently partial.
    pub(crate) fn any_first_pass_busy(&self) -> Option<IndexBusy> {
        self.repos_being_indexed()
            .iter()
            .find_map(|key| self.first_pass_busy(key))
    }

    /// Helper to create a helpful error message for missing/invalid repo parameter
    fn repo_not_found_error(&self, repo: &str) -> anyhow::Error {
        if let Some(busy) = self.first_pass_busy(repo) {
            return busy.into();
        }
        if repo.is_empty() {
            if self.repos.is_empty() {
                anyhow!(
                    "Missing required 'repo' parameter. No repositories are indexed yet. \
                     Use --repos flag when starting the server."
                )
            } else {
                anyhow!(
                    "repo is required; pass repo=<path> (list_repos lists the indexed \
                     repositories)"
                )
            }
        } else {
            let repo_names: Vec<_> = self.repos.iter().map(|r| r.key().clone()).collect();
            if repo_names.is_empty() {
                anyhow!(
                    "Repository '{}' not found. No repositories are indexed yet. \
                     Use --repos flag when starting the server.",
                    repo
                )
            } else {
                anyhow!(
                    "Repository '{}' not found. Available repositories: {}. \
                     Use list_repos to see all indexed repositories.",
                    repo,
                    repo_names.join(", ")
                )
            }
        }
    }

    pub async fn list_repos(&self) -> Result<String> {
        // Back-compat: the bare form keeps the full per-language detail for all repos.
        self.list_repos_scoped(None, true).await
    }

    /// List indexed repositories, optionally scoped to one and/or with the
    /// per-language breakdown.
    ///
    /// @param[in] repo    Show only this repo (resolved like any `repo` arg); all if None.
    /// @param[in] detail  Emit the per-language file/line table; compact summary if false.
    pub async fn list_repos_scoped(&self, repo: Option<&str>, detail: bool) -> Result<String> {
        let only: Option<String> = match repo {
            Some(r) => Some(self.resolve_repo(r)?),
            None => None,
        };
        if let Some(busy) = only.as_deref().and_then(|key| self.first_pass_busy(key)) {
            return Err(busy.into());
        }

        let mut output = String::new();
        output.push_str("# Indexed Repositories\n\n");
        output.push_str(
            "Pass the **Repo** value below as the `repo` argument to any tool.\n\
             It is the canonical absolute path of the repository on disk; \
             relative paths and `.` (current directory) are also accepted.\n\n",
        );

        let mut shown = 0usize;
        for entry in self.repos.iter() {
            if only.as_deref().is_some_and(|key| entry.key() != key) {
                continue;
            }
            let repo = entry.value();
            // The map key is the canonical absolute path string; the basename
            // is shown as a friendly label only.
            output.push_str(&format!("## {}\n", repo.name));
            output.push_str(&format!("- **Repo**: `{}`\n", entry.key()));
            if let Some(parent) = crate::repo::worktree_main_repo(Path::new(entry.key())) {
                output.push_str(&format!("- **Worktree of**: `{}`\n", parent.display()));
            }

            if detail {
                output.push_str(&format!("- **Files**: {}\n", repo.file_count));
                output.push_str(&format!("- **Total Lines**: {}\n", repo.total_lines));
                output.push_str("- **Languages**:\n");

                let mut langs: Vec<_> = repo.languages.iter().collect();
                langs.sort_by_key(|(_, stats)| std::cmp::Reverse(stats.line_count));

                for (lang, stats) in langs {
                    output.push_str(&format!(
                        "  - {}: {} files, {} lines\n",
                        lang, stats.file_count, stats.line_count
                    ));
                }
            } else {
                // Compact default: one summary line, no per-language table.
                output.push_str(&format!(
                    "- **Files**: {}, **Lines**: {} (pass `detail=true` for languages)\n",
                    repo.file_count, repo.total_lines
                ));
            }
            output.push('\n');
            shown += 1;
        }

        if self.repos.is_empty() {
            output.push_str("*No repositories indexed yet.*\n");
        } else if shown == 0 {
            output.push_str("*No matching repository.*\n");
        }

        if only.is_none() {
            let being_indexed = self.repos_being_indexed();
            if !being_indexed.is_empty() {
                output.push_str("\n# Being Indexed — retry later\n\n");
                for key in being_indexed {
                    output.push_str(&format!("- `{}`\n", key));
                }
            }
        }

        Ok(output)
    }

    /// Per-repo `(repo_key, symbol_count, file_count)` for every indexed repo.
    /// Repos still indexing have no symbol entry yet and report zero.
    pub fn repo_status_snapshot(&self) -> Vec<(String, usize, usize)> {
        self.repos
            .iter()
            .map(|entry| {
                let key = entry.key().clone();
                let symbol_count = self.symbols.get(&key).map(|s| s.len()).unwrap_or(0);
                (key, symbol_count, entry.value().file_count)
            })
            .collect()
    }

    pub async fn get_project_structure(
        &self,
        repo: &str,
        max_depth: usize,
        max_entries_per_dir: usize,
        max_total_entries: usize,
        file_pattern: Option<&str>,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let path = PathBuf::from(&repo_key);
        if let Some(pattern) = file_pattern {
            return self.list_indexed_files(&path, pattern, max_total_entries);
        }
        let mut output = String::new();
        output.push_str(&format!("# Project Structure: {}\n\n```\n", repo_key));

        let mut budget = TreeBudget {
            max_depth,
            max_entries_per_dir,
            max_total: max_total_entries,
            emitted: 0,
        };
        self.build_tree(&path, 0, &mut budget, &mut output)?;

        output.push_str("```\n");
        if budget.exhausted() {
            output.push_str(&format!(
                "\n*Tree truncated at {} entries. Raise `max_total_entries` / \
                 `max_entries_per_dir`, or lower `max_depth` for a wider overview.*\n",
                max_total_entries
            ));
        }
        Ok(output)
    }

    /// The indexed files of the repo at `repo_path` whose repo-relative path
    /// matches the glob `pattern`, with their sizes, in path order. Lets a
    /// caller find a file by name without walking the directory tree.
    fn list_indexed_files(
        &self,
        repo_path: &Path,
        pattern: &str,
        max_entries: usize,
    ) -> Result<String> {
        let glob = compile_file_pattern(pattern)?;

        let mut matches: Vec<(String, usize)> = Vec::new();
        for entry in self.file_cache.iter() {
            let Ok(rel_path) = entry.key().strip_prefix(repo_path) else {
                continue;
            };
            let rel_path = rel_path.to_string_lossy();
            if glob.matches(&rel_path) {
                matches.push((rel_path.into_owned(), entry.value().len()));
            }
        }
        matches.sort();

        let shown = if max_entries == 0 {
            matches.len()
        } else {
            matches.len().min(max_entries)
        };
        let mut output = format!(
            "# Indexed files matching `{}` in {}\n\nFound {} files\n\n",
            pattern,
            repo_path.display(),
            matches.len()
        );
        for (rel_path, size) in &matches[..shown] {
            output.push_str(&format!("- `{}` ({} bytes)\n", rel_path, size));
        }
        if shown < matches.len() {
            output.push_str(&format!(
                "\n*Showing {} of {}. Raise `max_total_entries` (0 = all) or narrow \
                 `file_pattern`.*\n",
                shown,
                matches.len()
            ));
        }
        Ok(output)
    }

    fn build_tree(
        &self,
        current: &Path,
        depth: usize,
        budget: &mut TreeBudget,
        output: &mut String,
    ) -> Result<()> {
        if depth > budget.max_depth || budget.exhausted() {
            return Ok(());
        }

        let indent = "  ".repeat(depth);
        let name = current.file_name().and_then(|n| n.to_str()).unwrap_or(".");

        if current.is_dir() {
            // Skip hidden and common non-essential directories (but not at root level,
            // since the repo itself might be in a hidden directory like ~/.dotfiles)
            if depth > 0
                && (name.starts_with('.')
                    || name == "node_modules"
                    || name == "target"
                    || name == "__pycache__"
                    || name == "venv")
            {
                return Ok(());
            }

            output.push_str(&format!("{}{} {}/\n", indent, "\u{1f4c1}", name));
            budget.emitted += 1;

            let mut entries: Vec<_> = std::fs::read_dir(current)?.filter_map(|e| e.ok()).collect();
            entries.sort_by_key(|e| (!e.path().is_dir(), e.file_name()));

            let shown = if budget.max_entries_per_dir == 0 {
                entries.len()
            } else {
                entries.len().min(budget.max_entries_per_dir)
            };

            for entry in entries.iter().take(shown) {
                self.build_tree(&entry.path(), depth + 1, budget, output)?;
                if budget.exhausted() {
                    break;
                }
            }

            if shown < entries.len() {
                output.push_str(&format!(
                    "{}  … (+{} more entries)\n",
                    indent,
                    entries.len() - shown
                ));
            }
        } else {
            let size = std::fs::metadata(current).map(|m| m.len()).unwrap_or(0);
            let size_str = format_size(size);
            let icon = get_file_icon(name);
            output.push_str(&format!("{}{} {} ({})\n", indent, icon, name, size_str));
            budget.emitted += 1;
        }

        Ok(())
    }

    pub async fn find_symbols(
        &self,
        repo: &str,
        symbol_type: Option<&str>,
        pattern: Option<&str>,
        file_pattern: Option<&str>,
        exclude_tests: Option<bool>,
        limit: usize,
    ) -> Result<String> {
        use crate::extract::is_test_file;

        let repo = self.resolve_repo(repo)?;

        // A missing name filter must not silently dump every symbol in the repo: a
        // misnamed argument (e.g. `query=` before it was aliased, or a typo) lands here
        // with no filter and would return the first `limit` symbols of the whole repo.
        // Refuse with guidance; an explicit `pattern="*"` is the way to list everything.
        if pattern.is_none() && file_pattern.is_none() && symbol_type.is_none() {
            return Ok(format!(
                "# Symbols in {}\n\nNo `pattern` (or `query`) given — refusing to list \
                 every symbol.\nPass a name pattern, e.g. `pattern=\"next_mount_opt\"` or \
                 `pattern=\"fuse_*\"`; use `pattern=\"*\"` to list all.\n",
                repo
            ));
        }

        // Build cache key from query parameters
        let cache_key = {
            let options = SearchOptions {
                file_pattern: file_pattern.map(String::from),
                max_results: Some(limit),
                exclude_tests,
                mode: None,
            };
            let query = format!(
                "{}|{}",
                pattern.unwrap_or("*"),
                symbol_type.unwrap_or("all")
            );
            QueryCacheKey::code_search_with_options(Some(repo.as_str()), query, &options)
        };

        // Check cache first
        if self.options.cache_enabled {
            if let Some(cached) = self.query_cache.get(&cache_key) {
                return Ok(cached);
            }
        }

        let symbols = self
            .symbols
            .get(&repo)
            .ok_or_else(|| self.repo_not_found_error(&repo))?;

        let exclude_tests = exclude_tests.unwrap_or(false);

        let type_filter: Option<SymbolKind> = symbol_type.and_then(|t| match t {
            "struct" => Some(SymbolKind::Struct),
            "class" => Some(SymbolKind::Class),
            "enum" => Some(SymbolKind::Enum),
            "interface" => Some(SymbolKind::Interface),
            "function" => Some(SymbolKind::Function),
            "method" => Some(SymbolKind::Method),
            "trait" => Some(SymbolKind::Trait),
            "type" => Some(SymbolKind::TypeAlias),
            _ => None,
        });

        // Compile name pattern: glob when wildcards present, substring otherwise.
        let name_glob: Option<glob::Pattern> = pattern
            .filter(|p| p.contains('*') || p.contains('?'))
            .and_then(|p| glob::Pattern::new(p).ok());
        let glob_opts = glob::MatchOptions {
            case_sensitive: false,
            require_literal_separator: false,
            require_literal_leading_dot: false,
        };

        let file_glob = file_pattern.map(compile_file_pattern).transpose()?;

        let mut filtered: Vec<_> = symbols
            .iter()
            .filter(|s| {
                if exclude_tests && is_test_file(&s.file_path) {
                    return false;
                }
                if let Some(ref kind) = type_filter {
                    if &s.kind != kind {
                        return false;
                    }
                }
                // Glob match when wildcards present, substring match otherwise.
                if let Some(ref glob) = name_glob {
                    if !glob.matches_with(&s.name, glob_opts) {
                        return false;
                    }
                } else if let Some(pat) = pattern {
                    if !s.name.to_lowercase().contains(&pat.to_lowercase()) {
                        return false;
                    }
                }
                if let Some(ref glob) = file_glob {
                    if !glob.matches(&s.file_path) {
                        return false;
                    }
                }
                true
            })
            .collect();

        // Surface the most relevant matches within `limit`: exact name (case-insensitive)
        // first, then prefix, then substring/other. Stable sort keeps insertion order on
        // ties, so a specific pattern lands its intended symbol at the top of the window.
        if let Some(pat) = pattern {
            let pat_lc = pat.to_lowercase();
            filtered.sort_by_key(|s| {
                let name_lc = s.name.to_lowercase();
                if name_lc == pat_lc {
                    0u8
                } else if name_lc.starts_with(&pat_lc) {
                    1
                } else {
                    2
                }
            });
        }

        // Backends can leave separate index entries for one symbol
        // (merge_symbols folds only within a line window), so the list can
        // hold one row twice or an Unknown-kind sighting of a name it also
        // carries under a known kind. Collapse exact duplicate rows into
        // the first and drop the Unknown-kind sighting; the surviving row
        // keeps its own provenance note.
        let known_names: HashSet<&str> = filtered
            .iter()
            .filter(|s| s.kind != SymbolKind::Unknown)
            .map(|s| s.name.as_str())
            .collect();
        let mut seen_rows: HashSet<(&SymbolKind, &str, &str, usize, Option<&str>)> =
            HashSet::new();
        let filtered: Vec<&Symbol> = filtered
            .iter()
            .copied()
            .filter(|s| {
                if s.kind == SymbolKind::Unknown && known_names.contains(s.name.as_str()) {
                    return false;
                }
                seen_rows.insert((
                    &s.kind,
                    s.name.as_str(),
                    s.file_path.as_str(),
                    s.start_line,
                    s.signature.as_deref(),
                ))
            })
            .collect();

        let total = filtered.len();

        // A file_pattern that matched nothing is indistinguishable from "this
        // file has no symbols" unless the compile_commands filter or the
        // index_filter is the actual reason -- name it instead of a bare zero.
        let filter_note = if total == 0 {
            self.compile_commands_filter_note(&repo, file_glob.as_ref())
                + &self.index_filter_note(&repo, file_pattern.or(pattern))
        } else {
            String::new()
        };

        // Collect dependent files for smart invalidation (from displayed results only).
        let dependent_files: Vec<String> = filtered
            .iter()
            .take(limit)
            .map(|s| s.file_path.clone())
            .collect();

        let mut output = String::new();
        output.push_str(&format!("# Symbols in {}\n\n", repo));
        if total > limit {
            output.push_str(&format!(
                "Found {} symbols (showing first {}; increase `limit` to see more)\n\n",
                total, limit
            ));
        } else {
            output.push_str(&format!("Found {} symbols\n\n", total));
        }
        if !filter_note.is_empty() {
            output.push_str(&filter_note);
        }

        // Group displayed results by kind.
        let mut by_kind: HashMap<SymbolKind, Vec<&Symbol>> = HashMap::new();
        for symbol in filtered.iter().copied().take(limit) {
            by_kind.entry(symbol.kind.clone()).or_default().push(symbol);
        }

        let repo_path = PathBuf::from(&repo);
        for (kind, syms) in by_kind {
            output.push_str(&format!("## {}\n\n", kind.plural_name()));
            for sym in syms {
                let is_cxx = matches!(get_language_from_path(&sym.file_path).as_str(), "c" | "cpp");
                let provenance = render_provenance(
                    ProvenanceSubject::Symbol,
                    self.enabled_backends_for_repo(&repo_path, is_cxx),
                    sym.confirmed_by,
                    sym.start_line,
                    &sym.line_conflicts,
                )
                .map(|annotation| format!(" _({})_", annotation))
                .unwrap_or_default();
                output.push_str(&format!(
                    "- **{}** (`{}:{}`) {}{}\n",
                    sym.name,
                    sym.file_path,
                    sym.start_line,
                    sym.signature.as_deref().unwrap_or(""),
                    provenance
                ));
            }
            output.push('\n');
        }

        // Cache the result with file dependencies for smart invalidation.
        if self.options.cache_enabled {
            self.query_cache
                .insert_with_files(cache_key, output.clone(), dependent_files);
        }

        Ok(output)
    }

    /// Render a definition located via gtags when the AST symbol table missed it
    /// (e.g. a file-local static the C parser dropped). gtags yields only the start
    /// line, not an AST end line, so a bounded window after it is shown and the
    /// provenance is flagged as approximate.
    fn render_gtags_definition(
        &self,
        repo_path: &Path,
        symbol_name: &str,
        rel_file: &str,
        start_line: usize,
        context_lines: usize,
    ) -> Result<String> {
        // Number of body lines shown after the definition site, since gtags gives no
        // end line; enough to reveal a typical signature and the start of the body.
        const GTAGS_DEF_WINDOW: usize = 40;

        let file_path = validate_path(repo_path, rel_file)?;
        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;
        let lines: Vec<&str> = content.lines().collect();
        // end is bounded by the file; clamp start so a line number past EOF
        // yields an empty window instead of a slice-index panic.
        let end = (start_line + GTAGS_DEF_WINDOW).min(lines.len());
        let start = start_line.saturating_sub(context_lines + 1).min(end);

        let mut output = String::new();
        output.push_str(&format!("# {}\n\n", symbol_name));
        output.push_str(&format!("**File**: `{}`\n", rel_file));
        output.push_str(&format!("**Line**: {}\n", start_line));
        output.push_str(
            "**Provenance**: located via gtags (GNU Global); the AST symbol table \
             missed it, so the shown body window is approximate\n\n",
        );
        output.push_str("```");
        output.push_str(get_language_id(rel_file));
        output.push('\n');
        for (offset, line) in lines[start..end].iter().enumerate() {
            let line_num = start + offset + 1;
            let marker = if line_num == start_line { "→" } else { " " };
            output.push_str(&format!("{} {:4} │ {}\n", marker, line_num, line));
        }
        output.push_str("```\n");
        Ok(output)
    }

    /// Repo-relative files the persisted definition map names for `name`.
    /// Empty when the repo has no map (no --persist, or no --index-filter, so
    /// no build was started). The map is built from every file the walker
    /// listed, so it still names files the index filters dropped, which the
    /// symbol tables and the file cache never saw.
    fn definition_map_files(&self, repo_path: &Path, name: &str) -> Vec<String> {
        let Some(store) = self.index_store.as_ref() else {
            return Vec::new();
        };
        if store.definition_stats(repo_path).is_none() {
            return Vec::new();
        }
        store
            .definitions_of(repo_path, &[name.to_string()])
            .map(|hits| hits.into_iter().map(|hit| hit.file).collect())
            .unwrap_or_default()
    }

    /// Which index filter keeps `rel_file` out of `repo_name`'s index, for a
    /// file the definition map named. Names the compile_commands.json filter
    /// when that filter dropped the file, --index-filter when the file sits
    /// outside its scope, and a generic phrase when neither list records it.
    fn dropped_file_filter_name(&self, repo_name: &str, repo_path: &Path, rel_file: &str) -> &'static str {
        let abs = repo_path.join(rel_file);
        let abs_canon = abs.canonicalize().unwrap_or_else(|_| abs.clone());
        let cdb_dropped = self
            .compile_commands_filtered_files
            .get(repo_name)
            .is_some_and(|files| {
                files.iter().any(|f| {
                    f == &abs
                        || f.canonicalize()
                            .map(|c| c == abs_canon)
                            .unwrap_or(false)
                })
            });
        if cdb_dropped {
            return "the compile_commands.json filter";
        }
        if self.outside_index_filter(repo_name, repo_path, &abs) {
            return "--index-filter";
        }
        "an index filter"
    }

    /// Render a definition the definition map located in a file the index
    /// filters dropped. The map names only the file, so the file is re-parsed
    /// here for the definition's own line span. None when the file cannot be
    /// read or parsed, or no longer defines the name.
    fn render_definition_map_definition(
        &self,
        repo_path: &Path,
        symbol_name: &str,
        rel_file: &str,
        context_lines: usize,
    ) -> Option<String> {
        let file_path = validate_path(repo_path, rel_file).ok()?;
        let content = std::fs::read_to_string(&file_path).ok()?;
        let parsed = self.parser.parse_file(&file_path, &content).ok()?;
        let symbol = parsed
            .symbols
            .iter()
            .find(|s| s.name == symbol_name)?;
        let lines: Vec<&str> = content.lines().collect();
        let end = (symbol.end_line + context_lines).min(lines.len());
        let start = symbol
            .start_line
            .saturating_sub(context_lines + 1)
            .min(end);

        let mut output = String::new();
        output.push_str(&format!("# {}\n\n", symbol_name));
        output.push_str(&format!("**File**: `{}`\n", rel_file));
        output.push_str(&format!(
            "**Lines**: {}-{}\n",
            symbol.start_line, symbol.end_line
        ));
        output.push_str(
            "**Provenance**: located via the definition map; the file is not in the \
             index (dropped by --index-filter or the compile_commands.json filter), \
             so the symbol tables missed it\n\n",
        );
        output.push_str("```");
        output.push_str(get_language_id(rel_file));
        output.push('\n');
        for (offset, line) in lines[start..end].iter().enumerate() {
            let line_num = start + offset + 1;
            let marker = if line_num >= symbol.start_line && line_num <= symbol.end_line {
                "→"
            } else {
                " "
            };
            output.push_str(&format!("{} {:4} │ {}\n", marker, line_num, line));
        }
        output.push_str("```\n");
        Some(output)
    }

    /// Render a symbol located by a live workspace/symbol query. Mirrors
    /// `render_gtags_definition`: the LSP response gives only a point (the
    /// name token), not an AST end line, so a bounded window after it is
    /// shown and the provenance is flagged as approximate.
    fn render_lsp_definition(
        &self,
        repo_path: &Path,
        symbol: &Symbol,
        backend: SourceSet,
        context_lines: usize,
    ) -> Result<String> {
        const LSP_DEF_WINDOW: usize = 40;

        let file_path = validate_path(repo_path, &symbol.file_path)?;
        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;
        let lines: Vec<&str> = content.lines().collect();
        let end = (symbol.start_line + LSP_DEF_WINDOW).min(lines.len());
        let start = symbol.start_line.saturating_sub(context_lines + 1).min(end);

        let mut output = String::new();
        output.push_str(&format!("# {}\n\n", symbol.name));
        output.push_str(&format!("**File**: `{}`\n", symbol.file_path));
        output.push_str(&format!("**Line**: {}\n", symbol.start_line));
        output.push_str(&format!(
            "**Provenance**: located via a live {} workspace/symbol query; the AST \
             symbol table and gtags both missed it, so the shown body window is \
             approximate\n\n",
            backend.labels().join("/"),
        ));
        output.push_str("```");
        output.push_str(get_language_id(&symbol.file_path));
        output.push('\n');
        for (offset, line) in lines[start..end].iter().enumerate() {
            let line_num = start + offset + 1;
            let marker = if line_num == symbol.start_line {
                "→"
            } else {
                " "
            };
            output.push_str(&format!("{} {:4} │ {}\n", marker, line_num, line));
        }
        output.push_str("```\n");
        Ok(output)
    }

    pub async fn get_symbol_definition(
        &self,
        repo: &str,
        symbol_name: &str,
        context_lines: usize,
    ) -> Result<String> {
        let repo = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo);
        let symbols = self
            .symbols
            .get(&repo)
            .ok_or_else(|| self.repo_not_found_error(&repo))?;

        // Find matching symbol. Prefer a real definition over a forward-decl or
        // prototype (the C backend emits those as their own entries): a body
        // makes the definition span strictly more lines. An `impl` block is not
        // the definition of the type it names, so rank it below everything else
        // (it can span more lines than the struct it implements). reduce() keeps
        // the first match on ties and yields None when nothing matches,
        // preserving the gtags fallback below.
        let definition_rank = |s: &Symbol| {
            (
                !matches!(s.kind, SymbolKind::Implementation),
                s.line_count(),
            )
        };
        // qualified_name is rarely populated by the extractors, so a caller-supplied
        // "Type::method" or "Type.method" (the natural way to name an inherent-impl
        // or Python method) would otherwise never match anything but the bare
        // method name itself.
        let method_tail = match symbol_name.contains("::") {
            true => symbol_name.rsplit("::").next().unwrap_or(symbol_name),
            false => symbol_name.rsplit('.').next().unwrap_or(symbol_name),
        };
        let matches: Vec<&Symbol> = symbols
            .iter()
            .filter(|s| {
                s.name == symbol_name
                    || s.qualified_name.as_deref() == Some(symbol_name)
                    || (method_tail != symbol_name && s.name == method_tail)
            })
            .collect();
        let symbol = match matches.iter().copied().reduce(|best, s| {
            if definition_rank(s) > definition_rank(best) {
                s
            } else {
                best
            }
        }) {
            Some(s) => s,
            None => {
                // AST miss (e.g. a file-local static the C parser dropped): consult
                // gtags, which indexes definitions independently of the AST pass.
                if self.gtags_repo_enabled(&repo_path) {
                    if let Some(gtags) = &self.gtags_manager {
                        if let Some((file, line, _)) = gtags
                            .find_definitions(symbol_name, &repo_path)
                            .await
                            .into_iter()
                            .next()
                        {
                            return self.render_gtags_definition(
                                &repo_path,
                                symbol_name,
                                &file,
                                line,
                                context_lines,
                            );
                        }
                    }
                }
                // Still nothing: gtags is a text-based tag scan and misses some
                // declaration forms entirely (e.g. GNU Global's own parser never
                // tags a file-scope variable definition). clangd/ccls parse the
                // real AST, so a live workspace/symbol query against every active
                // backend can still resolve a name neither of the above did.
                if self.lsp_repo_enabled(&repo_path) && !self.lsp_augment_disabled(&repo) {
                    if let Some(lsp) = &self.lsp_manager {
                        for backend in lsp.active_cxx_backends_for(&repo_path) {
                            for language in ["c", "cpp"] {
                                match lsp
                                    .get_workspace_symbols(
                                        backend,
                                        &repo_path,
                                        language,
                                        symbol_name,
                                    )
                                    .await
                                {
                                    Ok(hits) => {
                                        if let Some(hit) = hits.into_iter().next() {
                                            return self.render_lsp_definition(
                                                &repo_path,
                                                &hit,
                                                backend,
                                                context_lines,
                                            );
                                        }
                                    }
                                    Err(e) => debug!(
                                        "workspace/symbol failed for {:?} ({language}): {}",
                                        repo_path, e
                                    ),
                                }
                            }
                        }
                    }
                }
                // The definition map is built from every file the walker
                // listed, so it still names a file the index filters dropped,
                // which the symbol tables above never saw. Re-parse the named
                // file for the definition's own line span.
                for rel_file in self.definition_map_files(&repo_path, symbol_name) {
                    if let Some(rendered) = self.render_definition_map_definition(
                        &repo_path,
                        symbol_name,
                        &rel_file,
                        context_lines,
                    ) {
                        return Ok(rendered);
                    }
                }
                // Still nothing: offer near-miss candidates rather than a bare error,
                // so the caller can re-query instead of falling back to grep.
                let mut hints: Vec<&str> = symbols
                    .iter()
                    .filter(|s| s.name.to_lowercase().contains(&symbol_name.to_lowercase()))
                    .map(|s| s.name.as_str())
                    .collect();
                hints.sort_unstable();
                hints.dedup();
                hints.truncate(10);
                return Err(anyhow!(
                    "Symbol '{}' not found in repository '{}'.{}",
                    symbol_name,
                    repo,
                    if hints.is_empty() {
                        String::new()
                    } else {
                        format!(" Did you mean: {}", hints.join(", "))
                    }
                ));
            }
        };

        let file_path = validate_path(&repo_path, &symbol.file_path)?;
        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;

        let lines: Vec<&str> = content.lines().collect();
        // end is bounded by the file; clamp start so a stale line number past
        // EOF yields an empty window instead of a slice-index panic.
        let end = (symbol.end_line + context_lines).min(lines.len());
        let start = symbol.start_line.saturating_sub(context_lines + 1).min(end);

        let mut output = String::new();
        output.push_str(&format!("# {}\n\n", symbol.name));
        output.push_str(&symbol_definition_ambiguity_note(&matches, symbol));
        output.push_str(&format!("**File**: `{}`\n", symbol.file_path));
        output.push_str(&format!(
            "**Lines**: {}-{}\n",
            symbol.start_line, symbol.end_line
        ));
        output.push_str(&format!("**Kind**: {:?}\n\n", symbol.kind));
        let is_cxx = matches!(
            get_language_from_path(&symbol.file_path).as_str(),
            "c" | "cpp"
        );
        if let Some(provenance) = render_provenance(
            ProvenanceSubject::Symbol,
            self.enabled_backends_for_repo(&repo_path, is_cxx),
            symbol.confirmed_by,
            symbol.start_line,
            &symbol.line_conflicts,
        ) {
            output.push_str(&format!("**Provenance**: {}\n\n", provenance));
        }

        output.push_str("```");
        output.push_str(get_language_id(&symbol.file_path));
        output.push('\n');

        // Try to get LSP hover info for enhanced information
        if let Some(ref lsp) = self.lsp_manager {
            let language = get_language_from_path(&symbol.file_path);
            if let Ok(Some(hover)) = lsp
                .get_hover(&language, &file_path, symbol.start_line as u32, 0)
                .await
            {
                let hover_text = crate::lsp::hover_to_markdown(&hover);
                if !hover_hides_type_body(&symbol.kind, &hover_text) {
                    output.push_str("\n## Type Information (LSP enhanced)\n\n");
                    output.push_str(&hover_text);
                    output.push('\n');
                }
            }
        }
        for (i, line) in lines[start..end].iter().enumerate() {
            let line_num = start + i + 1;
            let marker = if line_num >= symbol.start_line && line_num <= symbol.end_line {
                "→"
            } else {
                " "
            };
            output.push_str(&format!("{} {:4} │ {}\n", marker, line_num, line));
        }

        output.push_str("```\n");

        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn search_code(
        &self,
        repo: Option<&str>,
        query: &str,
        file_pattern: Option<&str>,
        max_results: usize,
        exclude_tests: Option<bool>,
        mode: Option<&str>,
        revision: Option<&str>,
    ) -> Result<String> {
        use crate::extract::is_test_file;

        // A pattern the regex crate rejects has to say so: silently matching
        // nothing reads as "the code is not there".
        // Text mode unescapes grep-style backslash escapes (\\( → (, \\[ → [,
        // etc.) so a caller can paste a grep pattern and get literal matches.
        let query_owned;
        let query = match mode {
            Some("regex") => query,
            Some("text") | None => {
                query_owned = unescape_grep_pattern(query);
                &query_owned
            }
            Some(_other) => query,
        };
        let pattern = match mode {
            Some("regex") => Some(regex::Regex::new(query).map_err(|e| {
                anyhow!(
                    "Invalid regex `{}` for search_code(mode=\"regex\"): {}",
                    query,
                    e
                )
            })?),
            Some("text") | None => None,
            Some(other) => {
                return Err(anyhow!(
                    "search_code does not know mode `{}`. Accepted modes: text (default), regex.",
                    other
                ))
            }
        };

        // Build cache key from query parameters
        let cache_key = {
            let options = SearchOptions {
                file_pattern: file_pattern.map(String::from),
                max_results: Some(max_results),
                exclude_tests,
                mode: mode.map(String::from),
            };
            QueryCacheKey::code_search_with_options(repo, query, &options)
        };

        // A search of a revision is neither read from nor written to the cache:
        // the cache is invalidated by changes to working-tree files, and a name
        // such as HEAD stands for a different tree after the next commit.
        let use_cache = self.options.cache_enabled && revision.is_none();

        // Check cache first
        if use_cache {
            if let Some(cached) = self.query_cache.get(&cache_key) {
                return Ok(cached);
            }
        }

        let query_lower = query.to_lowercase();
        // Whitespace-split tokens let a multi-word query match a line (or, as a
        // fallback, a file) that contains every term without the terms being
        // adjacent — otherwise `line.contains(query)` treats "struct foo" as an
        // exact phrase and misses the far more common non-adjacent case.
        let tokens: Vec<String> = query_lower.split_whitespace().map(String::from).collect();
        let multi_token = tokens.len() > 1;
        let exclude_tests = exclude_tests.unwrap_or(false); // Default false for search
                                                            // Each hit is paired with its owning repo root so cross-repo searches
                                                            // can name where the hit lives.
        let mut results: Vec<(String, CodeExcerpt)> = Vec::new();

        let repos_to_search: Vec<String> = match repo {
            Some(r) => vec![self.resolve_repo(r)?],
            None => self.repos.iter().map(|r| r.key().clone()).collect(),
        };
        // Only name the owning repo per hit when the search spanned more than
        // one repo; a single-repo search already knows where its hits live.
        let multi_repo = repos_to_search.len() > 1;

        let glob = file_pattern.map(compile_file_pattern).transpose()?;

        // Shared per-file gate: repo membership, test exclusion, file pattern.
        // Returns the repo-relative path when the file is in scope.
        let file_in_scope = |file_path: &Path, repo_path: &Path| -> Option<String> {
            if !file_path.starts_with(repo_path) {
                return None;
            }
            let rel_path = file_path
                .strip_prefix(repo_path)
                .unwrap_or(file_path)
                .to_string_lossy()
                .to_string();
            if exclude_tests && is_test_file(&rel_path) {
                return None;
            }
            if let Some(ref g) = glob {
                if !g.matches(&rel_path) {
                    return None;
                }
            }
            Some(rel_path)
        };

        // Build a context excerpt centred on the 0-based line index `center`.
        let make_excerpt =
            |lines: &[&str], center: usize, rel_path: &str, score: f32| -> CodeExcerpt {
                let start = center.saturating_sub(3);
                let end = (center + 4).min(lines.len());
                let excerpt_content: String = lines[start..end]
                    .iter()
                    .enumerate()
                    .map(|(i, l)| format!("{:4} | {}", start + i + 1, l))
                    .collect::<Vec<_>>()
                    .join("\n");
                CodeExcerpt {
                    file_path: rel_path.to_string(),
                    start_line: start + 1,
                    end_line: end,
                    content: excerpt_content,
                    language: get_language_id(rel_path).to_string(),
                    relevance_score: score,
                }
            };

        // With a revision, the files of that tree that hold the query, read
        // through git; the working-tree file cache is not consulted.
        let mut revision_files: Vec<(String, String, String)> = Vec::new();
        if let Some(rev) = revision {
            let terms: Vec<&str> = if pattern.is_some() {
                vec![query]
            } else if tokens.is_empty() {
                vec![query_lower.as_str()]
            } else {
                tokens.iter().map(String::as_str).collect()
            };
            for repo_name in &repos_to_search {
                let git_repo = self.git_repos.get(repo_name).ok_or_else(|| {
                    anyhow!(
                        "Git not available for {}. Enable with --git flag.",
                        repo_name
                    )
                })?;
                let repo_path = PathBuf::from(repo_name);
                for rel_path in
                    git_repo.files_matching_at_revision(rev, &terms, pattern.is_some())?
                {
                    if file_in_scope(&repo_path.join(&rel_path), &repo_path).is_none() {
                        continue;
                    }
                    let content = git_repo.blob_at_revision(rev, &rel_path)?;
                    revision_files.push((repo_name.clone(), rel_path, content));
                }
            }
        }

        // Calls `visit` with the repo-relative path and the content of every
        // file of `repo_name` that is in scope.
        let for_each_file = |repo_name: &str, visit: &mut dyn FnMut(&str, &str)| {
            if revision.is_some() {
                for (file_repo, rel_path, content) in &revision_files {
                    if file_repo == repo_name {
                        visit(rel_path, content);
                    }
                }
                return;
            }
            // After resolve_repo / iteration of self.repos, repo_name is the
            // canonical absolute path used as both the engine's map key and
            // the on-disk repository root.
            let repo_path = PathBuf::from(repo_name);
            for entry in self.file_cache.iter() {
                if let Some(rel_path) = file_in_scope(entry.key(), &repo_path) {
                    visit(&rel_path, entry.value());
                }
            }
        };

        // Pass 1: lines containing the whole phrase, or (for a multi-word
        // query) every token in any order.
        for repo_name in &repos_to_search {
            for_each_file(repo_name, &mut |rel_path, content| {
                let lines: Vec<&str> = content.lines().collect();

                for (line_num, line) in lines.iter().enumerate() {
                    let score = match &pattern {
                        Some(re) => re
                            .find(line)
                            .map(|hit| calculate_relevance(line, &hit.as_str().to_lowercase())),
                        None => {
                            let line_lower = line.to_lowercase();
                            let matched = line_lower.contains(&query_lower)
                                || (multi_token
                                    && tokens.iter().all(|t| line_lower.contains(t.as_str())));
                            matched.then(|| calculate_relevance(line, &query_lower))
                        }
                    };
                    if let Some(score) = score {
                        results.push((
                            repo_name.clone(),
                            make_excerpt(&lines, line_num, rel_path, score),
                        ));
                    }
                }
            });
        }

        // Pass 2 (fallback): if no single line matched a multi-word query, fall
        // back to files that contain every token somewhere, anchored at the
        // first token occurrence. Runs only when pass 1 found nothing, so it
        // never dilutes precise single-line hits.
        let used_fallback = results.is_empty() && multi_token && pattern.is_none();
        if used_fallback {
            for repo_name in &repos_to_search {
                for_each_file(repo_name, &mut |rel_path, content| {
                    let content_lower = content.to_lowercase();
                    if !tokens.iter().all(|t| content_lower.contains(t.as_str())) {
                        return;
                    }

                    let lines: Vec<&str> = content.lines().collect();
                    let (anchor, coverage) = best_anchor(&lines, &tokens);
                    let anchor_line = lines.get(anchor).copied().unwrap_or("");
                    // Coverage dominates: a file whose terms sit together in
                    // code must outrank one that mentions them scattered
                    // through a help-text block.
                    let score = coverage + calculate_relevance(anchor_line, &query_lower);
                    results.push((
                        repo_name.clone(),
                        make_excerpt(&lines, anchor, rel_path, score),
                    ));
                });
            }
        }

        // A term on consecutive lines yields one excerpt per line, each with the
        // same context lines around it — the same region of the file, several
        // times over. Keep the best-scoring excerpt of each region.
        results.sort_by(|a, b| {
            a.1.file_path
                .cmp(&b.1.file_path)
                .then(a.1.start_line.cmp(&b.1.start_line))
        });
        let mut regions: Vec<(String, CodeExcerpt)> = Vec::new();
        for (repo_name, excerpt) in results {
            match regions.last_mut() {
                Some((prev_repo, prev))
                    if *prev_repo == repo_name
                        && prev.file_path == excerpt.file_path
                        && excerpt.start_line <= prev.end_line =>
                {
                    if excerpt.relevance_score > prev.relevance_score {
                        *prev = excerpt;
                    }
                }
                _ => regions.push((repo_name, excerpt)),
            }
        }
        let mut results = regions;

        // Sort by relevance and take top results
        results.sort_by(|a, b| {
            b.1.relevance_score
                .partial_cmp(&a.1.relevance_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(max_results);

        // Collect dependent files for smart invalidation
        let dependent_files: Vec<String> =
            results.iter().map(|(_, r)| r.file_path.clone()).collect();

        let mut output = String::new();
        output.push_str(&format!("# Search Results for: `{}`\n\n", query));
        output.push_str(&format!("Found {} results\n\n", results.len()));
        // A zero-result answer names a filter that dropped the files which
        // would have matched, as find_symbols does, instead of reading as
        // "the code is not there". A revision search reads trees through
        // git, so no index filter applies to it.
        if results.is_empty() && revision.is_none() {
            for repo_name in &repos_to_search {
                output.push_str(&self.compile_commands_filter_note(repo_name, glob.as_ref()));
                output.push_str(&self.index_filter_note(repo_name, file_pattern.or(Some(query))));
            }
        }
        if used_fallback && !results.is_empty() {
            output.push_str(
                "*No single line contained all terms; showing files that contain every term \
                 across multiple lines.*\n\n",
            );
        }

        for (i, (repo_name, result)) in results.iter().enumerate() {
            output.push_str(&format!("## {}. `{}`\n", i + 1, result.file_path));
            if multi_repo {
                output.push_str(&format!("**Repo**: `{}`\n", repo_name));
            }
            output.push_str(&format!(
                "Lines {}-{} | Score: {:.2}\n\n",
                result.start_line, result.end_line, result.relevance_score
            ));
            output.push_str("```");
            output.push_str(&result.language);
            output.push('\n');
            output.push_str(&result.content);
            output.push_str("\n```\n\n");
        }

        // Cache the result with file dependencies for smart invalidation
        if use_cache {
            self.query_cache
                .insert_with_files(cache_key, output.clone(), dependent_files);
        }

        Ok(output)
    }

    pub async fn get_file(
        &self,
        repo: &str,
        path: &str,
        start_line: Option<usize>,
        end_line: Option<usize>,
        revision: Option<&str>,
        full: bool,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);

        let content = if let Some(rev) = revision {
            // The path only needs to exist at `rev`; git reports it when it does not.
            validate_pathspec(path)?;
            let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
                anyhow!(
                    "Git not available for {}. Enable with --git flag.",
                    repo_key
                )
            })?;
            git_repo.show_file_at_ref(rev, path)?
        } else {
            let file_path = validate_path(&repo_path, path)?;
            std::fs::read_to_string(&file_path).context("Failed to read file")?
        };

        let lines: Vec<&str> = content.lines().collect();
        let no_range = start_line.is_none() && end_line.is_none() && revision.is_none();
        if no_range && !full && lines.len() > GET_FILE_OUTLINE_MIN_LINES {
            if let Some(outline) = self.file_outline(&repo_key, path, lines.len()) {
                return Ok(outline);
            }
        }
        let start = start_line.unwrap_or(1).saturating_sub(1);
        let end = end_line.unwrap_or(lines.len()).min(lines.len());

        // Both bounds index into `lines` below, so a range the file cannot
        // satisfy has to be refused here; slicing it panics.
        if let (Some(first), Some(last)) = (start_line, end_line) {
            if first > last {
                return Err(anyhow!(
                    "start_line {first} is after end_line {last} in {path}"
                ));
            }
        }
        if start > 0 && start >= lines.len() {
            return Err(anyhow!(
                "start_line {} is past the end of {} ({} lines)",
                start + 1,
                path,
                lines.len()
            ));
        }

        // Format under the response budget first: the header has to name the
        // range that survives, not the one that was asked for. Leave room for
        // the header, the fences and the continuation note.
        let budget = response_budget::MAX_RESPONSE_BYTES.saturating_sub(1024);
        let mut body = String::new();
        let mut last_line = start;
        for (i, line) in lines[start..end].iter().enumerate() {
            let numbered = format!("{:4} │ {}\n", start + i + 1, line);
            if body.len() + numbered.len() > budget {
                break;
            }
            body.push_str(&numbered);
            last_line = start + i + 1;
        }
        // One line longer than the whole budget still gets returned: an empty
        // body under a "Lines 1-0" header would be the same lie in reverse.
        if body.is_empty() && start < end {
            body.push_str(&format!("{:4} │ {}\n", start + 1, lines[start]));
            last_line = start + 1;
        }

        let mut output = String::new();
        output.push_str(&format!("# {}\n\n", path));
        if let Some(rev) = revision {
            output.push_str(&format!("**Revision**: `{}`\n\n", rev));
        }
        output.push_str(&format!(
            "Lines {}-{} of {}\n\n",
            start + 1,
            last_line,
            lines.len()
        ));

        output.push_str("```");
        output.push_str(get_language_id(path));
        output.push('\n');
        output.push_str(&body);
        output.push_str("```\n");

        if last_line < end {
            output.push_str(&format!(
                "\n*Stopped at the {} KB response budget, {} lines short of the \
                 requested line {}. Continue with `start_line={}`.*\n",
                response_budget::MAX_RESPONSE_BYTES / 1024,
                end - last_line,
                end,
                last_line + 1
            ));
        }

        Ok(output)
    }

    /// Lets a caller of get_file pick the range it needs from a large file:
    /// the line count and the file's indexed symbols in file order. None when
    /// the index holds no symbol for the file.
    fn file_outline(&self, repo_key: &str, path: &str, line_count: usize) -> Option<String> {
        let symbols = self.symbols.get(repo_key)?;
        let mut file_symbols: Vec<_> = symbols.iter().filter(|s| s.file_path == path).collect();
        if file_symbols.is_empty() {
            return None;
        }
        file_symbols.sort_by_key(|symbol| symbol.start_line);

        let mut output = format!(
            "# {}\n\n{} lines; outline of its symbols:\n\n",
            path, line_count
        );
        for symbol in file_symbols {
            output.push_str(&format!(
                "{:?} {} {}-{}\n",
                symbol.kind, symbol.name, symbol.start_line, symbol.end_line
            ));
        }
        output
            .push_str("\nPass start_line/end_line for a range, or full=true for the whole file.\n");
        Some(output)
    }

    pub async fn find_references(
        &self,
        repo: &str,
        symbol: &str,
        _include_definition: bool,
        exclude_tests: Option<bool>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        use crate::extract::is_test_file;

        let repo = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo);
        let exclude_tests = exclude_tests.unwrap_or(false); // Default false for symbol search

        // Phase B3: Run text search and LSP search in parallel
        // Text search is fast (synchronous), LSP can be slow
        // Use tokio::select! to avoid blocking on LSP timeout

        // Check if LSP is enabled before spawning async work
        let lsp_enabled = self
            .lsp_manager
            .as_ref()
            .map(|lsp| lsp.is_enabled())
            .unwrap_or(false);

        // Helper to filter test files from references
        let filter_tests = |refs: Vec<(String, usize, String)>| -> Vec<(String, usize, String)> {
            if exclude_tests {
                refs.into_iter()
                    .filter(|(path, _, _)| !is_test_file(path))
                    .collect()
            } else {
                refs
            }
        };

        if !lsp_enabled {
            // Fast path: no LSP, just do text search
            let text_refs = filter_tests(self.text_search_references(&repo_path, symbol));
            return Ok(self.format_references(&text_refs, false, symbol, window));
        }

        // LSP is enabled - race text search against LSP with a grace period
        // 1. Do text search immediately (it's fast)
        let text_refs = filter_tests(self.text_search_references(&repo_path, symbol));

        // 2. Try LSP with a short additional timeout (500ms grace period)
        // This way we don't block the full LSP timeout (1.5s) if text search is ready
        let lsp_result = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            self.lsp_search_references(&repo, symbol, &repo_path),
        )
        .await;

        // 3. Merge LSP and text results instead of letting either win outright:
        //    LSP can miss cross-TU definitions/calls that a text scan catches,
        //    while text over-reports. The union (deduped by location) keeps both
        //    sources' hits — the same combined-view rule find_symbol_usages
        //    already follows. Returning LSP-only here silently dropped the
        //    definition and real call sites text search had found.
        let lsp_refs = match lsp_result {
            Ok(Some(refs)) => filter_tests(refs),
            _ => Vec::new(),
        };
        let lsp_used = !lsp_refs.is_empty();
        let merged = Self::merge_references(text_refs, lsp_refs);

        Ok(self.format_references(&merged, lsp_used, symbol, window))
    }

    /// Merge two reference lists, deduplicated by (path, line). `primary`'s
    /// content wins on a location collision; locations unique to either list
    /// survive. Ordered by (path, line) for deterministic output.
    fn merge_references(
        primary: Vec<(String, usize, String)>,
        secondary: Vec<(String, usize, String)>,
    ) -> Vec<(String, usize, String)> {
        use std::collections::BTreeMap;
        let mut merged: BTreeMap<(String, usize), String> = BTreeMap::new();
        for (path, line, content) in primary.into_iter().chain(secondary) {
            merged.entry((path, line)).or_insert(content);
        }
        merged
            .into_iter()
            .map(|((path, line), content)| (path, line, content))
            .collect()
    }

    /// Text-based reference search (fast, synchronous)
    fn text_search_references(
        &self,
        repo_path: &Path,
        symbol: &str,
    ) -> Vec<(String, usize, String)> {
        let mut references = Vec::new();

        for entry in self.file_cache.iter() {
            let file_path = entry.key();
            if !file_path.starts_with(repo_path) {
                continue;
            }

            let rel_path = file_path
                .strip_prefix(repo_path)
                .unwrap_or(file_path)
                .to_string_lossy()
                .to_string();

            let content = entry.value();
            for (line_num, line) in content.lines().enumerate() {
                if line.contains(symbol) {
                    references.push((rel_path.clone(), line_num + 1, line.trim().to_string()));
                }
            }
        }

        references
    }

    /// 0-based (line, UTF-16 column) of `name` as a whole-word token, scanning
    /// from the definition's start line.
    ///
    /// clangd resolves a symbol from the identifier under the cursor, so a
    /// reference query must anchor on the name token — column 0 sits on the
    /// return type or a leading keyword. The name is usually on the start line
    /// but a return type on its own line pushes it down, so a few lines are
    /// scanned, never past the definition body.
    fn locate_name_anchor(
        content: &str,
        name: &str,
        start_line: usize,
        end_line: usize,
    ) -> Option<(u32, u32)> {
        if name.is_empty() {
            return None;
        }
        let lines: Vec<&str> = content.lines().collect();
        let first = start_line.saturating_sub(1);
        let window_end = (first + 8).min(end_line).min(lines.len());

        // line_idx is returned as the matched line number, so indexing is the
        // loop's purpose, not an incidental cursor.
        #[allow(clippy::needless_range_loop)]
        for line_idx in first..window_end {
            let line = lines[line_idx];
            let mut search_from = 0;
            while let Some(rel) = line[search_from..].find(name) {
                let byte_idx = search_from + rel;
                let before_ok = line[..byte_idx]
                    .chars()
                    .next_back()
                    .map(|c| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(true);
                let after_idx = byte_idx + name.len();
                let after_ok = line[after_idx..]
                    .chars()
                    .next()
                    .map(|c| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(true);
                if before_ok && after_ok {
                    let col = line[..byte_idx].encode_utf16().count() as u32;
                    return Some((line_idx as u32, col));
                }
                search_from = after_idx;
            }
        }
        None
    }

    /// LSP-based reference search (can be slow, async)
    async fn lsp_search_references(
        &self,
        repo: &str,
        symbol: &str,
        repo_path: &Path,
    ) -> Option<Vec<(String, usize, String)>> {
        let lsp = self.lsp_manager.as_ref()?;
        let symbol_entry = self.symbols.get(repo)?;

        for sym in symbol_entry.iter() {
            if sym.name == symbol || sym.qualified_name.as_deref() == Some(symbol) {
                let file_path = match validate_path(repo_path, &sym.file_path) {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                let language = get_language_from_path(&sym.file_path);

                // Anchor on the name token (0-based); fall back to the start of
                // the definition line when it cannot be located.
                let (anchor_line, anchor_col) = std::fs::read_to_string(&file_path)
                    .ok()
                    .and_then(|content| {
                        Self::locate_name_anchor(&content, &sym.name, sym.start_line, sym.end_line)
                    })
                    .unwrap_or_else(|| (sym.start_line.saturating_sub(1) as u32, 0));

                let lsp_map = lsp
                    .find_references_parallel(&language, &file_path, anchor_line, anchor_col, true)
                    .await;
                if !lsp_map.is_empty() {
                    let mut seen = std::collections::HashSet::new();
                    let mut references = Vec::new();
                    for locations in lsp_map.into_values() {
                        for loc in locations {
                            if let Ok(path) = loc.uri.to_file_path() {
                                let line_idx = loc.range.start.line as usize;
                                if seen.insert((path.clone(), line_idx)) {
                                    if let Ok(content) = std::fs::read_to_string(&path) {
                                        let lines: Vec<&str> = content.lines().collect();
                                        if line_idx < lines.len() {
                                            let rel = path
                                                .strip_prefix(repo_path)
                                                .unwrap_or(&path)
                                                .to_string_lossy()
                                                .to_string();
                                            references.push((
                                                rel,
                                                line_idx + 1,
                                                lines[line_idx].trim().to_string(),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !references.is_empty() {
                        return Some(references);
                    }
                }
                break;
            }
        }

        None
    }

    /// Query all enabled reference backends for `symbol` and return per-backend
    /// hit sets. Returns `None` when no backend applies (none enabled, or the
    /// symbol's language has no LSP server and gtags does not apply).
    ///
    /// LSP backends apply to any configured language; gtags (GNU Global) is
    /// C/C++ only. Backend labels: the LSP backend or language id (`"clangd"`,
    /// `"ccls"`, `"rust"`, ...) and `"gtags"`.
    async fn refs_for_symbol(
        &self,
        repo: &str,
        symbol: &str,
        repo_path: &Path,
        symbols: &[Symbol],
    ) -> Option<HashMap<String, Vec<(String, usize, String)>>> {
        // gtags indexes C/C++ only; used to gate the gtags backend below.
        let is_cxx = symbols.iter().any(|s| {
            s.name == symbol && matches!(get_language_from_path(&s.file_path).as_str(), "c" | "cpp")
        });

        let lsp_enabled = self.lsp_manager.as_ref().is_some_and(|l| l.is_enabled());
        let gtags_enabled = self.gtags_manager.is_some();

        if !lsp_enabled && !gtags_enabled {
            return None;
        }

        let mut all: HashMap<String, Vec<(String, usize, String)>> = HashMap::new();

        // LSP backends: find the anchor position then query all backends in parallel
        if lsp_enabled {
            if let Some(lsp) = &self.lsp_manager {
                let symbol_entry = self.symbols.get(repo);
                if let Some(entry) = symbol_entry {
                    for sym in entry.iter() {
                        if sym.name != symbol && sym.qualified_name.as_deref() != Some(symbol) {
                            continue;
                        }
                        let language = get_language_from_path(&sym.file_path);
                        let file_path = match crate::index::validate_path(repo_path, &sym.file_path)
                        {
                            Ok(p) => p,
                            Err(_) => continue,
                        };
                        let (anchor_line, anchor_col) = std::fs::read_to_string(&file_path)
                            .ok()
                            .and_then(|content| {
                                Self::locate_name_anchor(
                                    &content,
                                    &sym.name,
                                    sym.start_line,
                                    sym.end_line,
                                )
                            })
                            .unwrap_or_else(|| (sym.start_line.saturating_sub(1) as u32, 0));

                        let lsp_map = lsp
                            .find_references_parallel(
                                &language,
                                &file_path,
                                anchor_line,
                                anchor_col,
                                true,
                            )
                            .await;

                        for (label, locations) in lsp_map {
                            self.metrics.record_backend_call(&label);
                            let mut refs: Vec<(String, usize, String)> = Vec::new();
                            for loc in locations {
                                if let Ok(path) = loc.uri.to_file_path() {
                                    if let Ok(content) = std::fs::read_to_string(&path) {
                                        let lines: Vec<&str> = content.lines().collect();
                                        let line_idx = loc.range.start.line as usize;
                                        if line_idx < lines.len() {
                                            let rel = path
                                                .strip_prefix(repo_path)
                                                .unwrap_or(&path)
                                                .to_string_lossy()
                                                .to_string();
                                            refs.push((
                                                rel,
                                                line_idx + 1,
                                                lines[line_idx].trim().to_string(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if !refs.is_empty() {
                                all.insert(label, refs);
                            }
                        }
                        break;
                    }
                }
            }
        }

        // gtags backend (C/C++ only)
        if is_cxx {
            if let Some(gtags) = &self.gtags_manager {
                let gtags_refs = gtags.find_references(symbol, repo_path).await;
                self.metrics.record_backend_call("gtags");
                if !gtags_refs.is_empty() {
                    all.insert("gtags".to_string(), gtags_refs);
                }
            }
        }

        if all.is_empty() {
            None
        } else {
            Some(all)
        }
    }

    /// Format references into output string
    fn format_references(
        &self,
        references: &[(String, usize, String)],
        lsp_enhanced: bool,
        symbol: &str,
        window: response_budget::ListWindow,
    ) -> String {
        let mut output = String::new();
        output.push_str(&format!(
            "# References to `{}`{}\n\n",
            symbol,
            if lsp_enhanced { " (LSP enhanced)" } else { "" }
        ));
        output.push_str(&format!("Found {} references\n\n", references.len()));

        let (page, capped) = response_budget::cap(references, window, "find_references");
        for (path, line, content) in page {
            output.push_str(&format!(
                "- `{}:{}` - `{}`\n",
                path,
                line,
                response_budget::truncate_on_char_boundary(content, 80)
            ));
        }

        if capped.truncated() {
            let dropped = &references[(capped.offset + capped.shown).min(references.len())..];
            output.push_str("\n## Remaining references by file\n\n");
            output.push_str(&response_budget::by_file_summary(
                dropped,
                |(path, _, _)| path.as_str(),
                20,
            ));
            output.push('\n');
            output.push_str(&capped.footer());
        }

        output
    }

    pub async fn get_dependencies(
        &self,
        repo: &str,
        path: &str,
        direction: &str,
    ) -> Result<String> {
        let repo_path = PathBuf::from(self.resolve_repo(repo)?);
        let file_path = validate_path(&repo_path, path)?;

        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;

        let mut output = String::new();
        output.push_str(&format!("# Dependencies for `{}`\n\n", path));

        // Extract imports based on language
        let imports = extract_imports(&content, path);

        if direction == "imports" || direction == "both" {
            output.push_str("## Imports\n\n");
            for import in &imports {
                output.push_str(&format!("- `{}`\n", import));
            }
            output.push('\n');
        }

        if direction == "imported_by" || direction == "both" {
            output.push_str("## Imported By\n\n");

            // Search for files that import this module
            let module_name = Path::new(path)
                .file_stem()
                .and_then(|n| n.to_str())
                .unwrap_or("");

            for entry in self.file_cache.iter() {
                let fp = entry.key();
                if !fp.starts_with(&repo_path) || fp == &file_path {
                    continue;
                }

                let content = entry.value();
                if content.contains(module_name) {
                    let rel_path = fp.strip_prefix(&repo_path).unwrap_or(fp).to_string_lossy();
                    output.push_str(&format!("- `{}`\n", rel_path));
                }
            }
        }

        Ok(output)
    }

    pub async fn read_resource(&self, uri: &str) -> Result<String> {
        // Parse URI like "file:///path/to/file"
        let path_str = uri.strip_prefix("file://").unwrap_or(uri);
        let requested_path = Path::new(path_str);

        // Security: Validate the path is within one of the indexed repositories
        // Try to canonicalize the requested path first
        let canonical_requested = requested_path
            .canonicalize()
            .context("Path does not exist or cannot be accessed")?;

        // Check if the path is within any indexed repository
        for repo_entry in self.repos.iter() {
            let repo_meta = repo_entry.value();
            if let Ok(canonical_root) = repo_meta.path.canonicalize() {
                if canonical_requested.starts_with(&canonical_root) {
                    // Path is within this repository, safe to read
                    return std::fs::read_to_string(&canonical_requested)
                        .context("Failed to read resource");
                }
            }
        }

        // Path is not within any indexed repository - reject the request
        Err(anyhow!(
            "Access denied: path '{}' is outside all indexed repositories",
            path_str
        ))
    }

    // === Persistence Methods ===

    /// Save the current index to disk
    pub async fn save_index(&self) -> Result<String> {
        if !self.options.persist_enabled {
            return Ok(
                "Persistence is not enabled. Start with --persist flag to enable.".to_string(),
            );
        }

        let store = match &self.index_store {
            Some(s) => s,
            None => return Err(anyhow!("Index store not initialized")),
        };

        let mut saved_count = 0;
        for repo_path in &self.registered_repo_paths() {
            let repo_name = match canonical_repo_key(repo_path) {
                Ok(k) => k,
                Err(e) => {
                    warn!("Skipping save_index for {:?}: {}", repo_path, e);
                    continue;
                }
            };

            // Create a persisted index from current state. The repo_root field
            // is stored as the canonical absolute path so future loads route
            // through the canonical-keyed index file.
            let mut persisted = PersistedIndex::new(PathBuf::from(&repo_name));
            persisted.head_hash = self.git_head_hash(repo_path);
            persisted.cdb_hash = self.compile_commands_hash(repo_path);
            // Re-derived, not copied from memory: a build that regenerated the
            // manifest since the last full index moved the base to HEAD, and
            // writing the old base next to the new hash would strand it.
            persisted.cdb_head_hash = self.compile_commands_diff_base(&repo_name, repo_path);
            // Copied from memory: a GTAGS database built since the index does
            // not make the indexed symbols carry gtags definitions.
            persisted.options_hash = self
                .repos
                .get(&repo_name)
                .and_then(|meta| meta.options_hash.clone());

            // Group augmentation edges by the caller's file so each rides its
            // file's record (and the incremental watch path's keying).
            let mut edges_by_file: HashMap<String, Vec<crate::persist::PersistedCallEdge>> =
                HashMap::new();
            if let Some(call_graph) = self.call_graphs.get(&repo_name) {
                for (caller_key, edge) in call_graph.export_augmentation_edges() {
                    edges_by_file
                        .entry(edge.file_path.clone())
                        .or_default()
                        .push(crate::persist::PersistedCallEdge { caller_key, edge });
                }
            }

            // Populate with current symbols
            if let Some(symbols) = self.symbols.get(&repo_name) {
                // Group symbols by file path
                let mut by_file: HashMap<String, Vec<Symbol>> = HashMap::new();
                for sym in symbols.iter() {
                    by_file
                        .entry(sym.file_path.clone())
                        .or_default()
                        .push(sym.clone());
                }

                // Create file metadata for each file
                for (file_path, file_symbols) in by_file {
                    let call_edges = edges_by_file.remove(&file_path).unwrap_or_default();
                    let full_path = repo_path.join(&file_path);
                    if let Ok(metadata) = std::fs::metadata(&full_path) {
                        let modified = metadata
                            .modified()
                            .ok()
                            .and_then(|m| m.duration_since(SystemTime::UNIX_EPOCH).ok())
                            .map(|d| d.as_secs())
                            .unwrap_or(0);

                        let content_hash = if let Ok(content) = std::fs::read(&full_path) {
                            use sha2::{Digest, Sha256};
                            let mut hasher = Sha256::new();
                            hasher.update(&content);
                            format!("{:x}", hasher.finalize())
                        } else {
                            String::new()
                        };

                        persisted.files.insert(
                            full_path.clone(),
                            crate::persist::FileMetadata {
                                path: full_path,
                                content_hash,
                                modified_time: modified,
                                size: metadata.len(),
                                symbols: file_symbols,
                                call_edges,
                            },
                        );
                    }
                }
            }

            // Save the index (full rewrite — one-time after a fresh index and
            // for the explicit save_index tool; the watch path is incremental).
            // A per-repo failure (e.g. redb lock held by another process) must
            // not abort saving the remaining repos.
            match store.save_full(&persisted) {
                Ok(()) => saved_count += 1,
                Err(e) => warn!("Failed to save index for {}: {:#}", repo_name, e),
            }
        }

        Ok(format!(
            "Saved {} repository index(es) to disk successfully.",
            saved_count
        ))
    }

    /// Resolved compile_commands.json paths that watch mode must cover, mirroring
    /// the resolution in `index_repo` so the watch set and the load set agree.
    /// Empty when compile_commands filtering is disabled.
    #[cfg(feature = "native")]
    fn compile_commands_watch_paths(&self) -> Vec<PathBuf> {
        if !self.options.use_compile_commands {
            return Vec::new();
        }
        let mut paths = Vec::new();
        match &self.options.compile_commands_path {
            Some(explicit) if explicit.is_absolute() => paths.push(explicit.clone()),
            Some(explicit) => {
                for repo in &self.registered_repo_paths() {
                    paths.push(repo.join(explicit));
                }
            }
            None => {
                for repo in &self.registered_repo_paths() {
                    paths.push(repo.join("compile_commands.json"));
                    paths.push(repo.join("build/compile_commands.json"));
                }
            }
        }
        paths
    }

    /// Parent directories of out-of-tree compile_commands paths that the watcher
    /// must cover. Watch the directory, not the file: an atomic write-and-rename
    /// replaces the inode and would break a file-level watch. Sibling files that
    /// leak through are dropped later by the repo lookup in `process_file_changes`.
    #[cfg(feature = "native")]
    fn compile_commands_watch_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        let repo_paths = self.registered_repo_paths();
        for cc_path in self.compile_commands_watch_paths() {
            if let Some(dir) = cc_path.parent() {
                let already_watched = repo_paths.iter().any(|r| dir.starts_with(r));
                if dir.exists() && !already_watched && !dirs.contains(&dir.to_path_buf()) {
                    dirs.push(dir.to_path_buf());
                }
            }
        }
        dirs
    }

    /// Create a file watcher for the indexed repositories.
    /// The caller is responsible for managing the watcher lifecycle.
    /// Returns None if watch mode is not enabled.
    #[cfg(feature = "native")]
    pub fn create_file_watcher(&self) -> Option<crate::persist::FileWatcher> {
        if !self.options.watch_enabled {
            return None;
        }

        match crate::persist::FileWatcher::new() {
            Ok(mut watcher) => {
                for repo_path in &self.registered_repo_paths() {
                    if repo_path.exists() {
                        if let Err(e) = watcher.watch(repo_path) {
                            warn!("Failed to watch {:?}: {}", repo_path, e);
                        }
                    }
                }
                for dir in self.compile_commands_watch_dirs() {
                    if let Err(e) = watcher.watch(&dir) {
                        warn!("Failed to watch compile_commands dir {:?}: {}", dir, e);
                    }
                }
                Some(watcher)
            }
            Err(e) => {
                warn!("Failed to create file watcher: {}", e);
                None
            }
        }
    }

    /// Create an async file watcher for the indexed repositories.
    /// Returns the watcher and a receiver for batched file change events.
    /// Returns None if watch mode is not enabled.
    ///
    /// Takes `Arc<Self>` (not `&self`) because the watcher's debounce task
    /// holds it past this call, to take an update-window lease at the first
    /// change of a batch rather than only once the batch is dequeued.
    #[cfg(feature = "native")]
    pub fn create_async_file_watcher(
        self: Arc<Self>,
    ) -> Option<(
        Arc<parking_lot::Mutex<crate::persist::AsyncFileWatcher>>,
        tokio::sync::mpsc::Receiver<crate::persist::WatchBatch>,
    )> {
        if !self.options.watch_enabled {
            return None;
        }

        // Serialize the initial path snapshot with repository registration.
        let mut active = self.async_file_watcher.lock();
        match crate::persist::AsyncFileWatcher::new(Arc::clone(&self)) {
            Ok((mut watcher, rx)) => {
                self.watch_registered_paths(&mut watcher);
                let watcher = Arc::new(parking_lot::Mutex::new(watcher));
                *active = Arc::downgrade(&watcher);
                Some((watcher, rx))
            }
            Err(e) => {
                warn!("Failed to create async file watcher: {}", e);
                None
            }
        }
    }

    fn watch_registered_paths(&self, watcher: &mut crate::persist::AsyncFileWatcher) {
        let paths = self
            .registered_repo_paths()
            .into_iter()
            .chain(self.compile_commands_watch_dirs());
        for path in paths {
            if path.exists() && !watcher.watched_paths().contains(&path) {
                if let Err(error) = watcher.watch(&path) {
                    warn!("Failed to watch {:?}: {}", path, error);
                }
            }
        }
    }

    /// The indexed repo a changed compile_commands.json belongs to, matching the
    /// repo's resolved CDB candidate paths (covers out-of-tree build dirs) and
    /// falling back to tree containment.
    fn repo_for_compile_commands(&self, cdb_path: &Path) -> Option<PathBuf> {
        let canon = cdb_path.canonicalize().ok();
        for repo in &self.registered_repo_paths() {
            for candidate in self.compile_commands_candidate_paths(repo) {
                if candidate == cdb_path
                    || (canon.is_some() && candidate.canonicalize().ok() == canon)
                {
                    return Some(repo.clone());
                }
            }
            if path_is_within_repo(cdb_path, repo) {
                return Some(repo.clone());
            }
        }
        None
    }

    /// Augment a C/C++ file's tree-sitter `symbols` with clangd/ccls
    /// documentSymbol and gtags definitions, honoring this repo's enabled
    /// backends. The per-file analogue of the index-time augment pass, for the
    /// incremental watch path.
    async fn augment_cxx_symbols(
        &self,
        repo_name: &str,
        abs_path: &Path,
        relative_path: &str,
        repo_path: &Path,
        repo_scoped: bool,
        mut symbols: Vec<Symbol>,
    ) -> Vec<Symbol> {
        if self.lsp_augment_allows(
            repo_name,
            repo_scoped,
            relative_path,
            &abs_path.to_string_lossy(),
        ) && self.lsp_repo_enabled(repo_path)
        {
            if let Some(lsp) = &self.lsp_manager {
                let lang = get_language_from_path(&abs_path.to_string_lossy());
                for backend in lsp.active_cxx_backends_for(Path::new(repo_name)) {
                    match lsp.get_document_symbols(backend, abs_path, &lang).await {
                        Ok(mut lsp_symbols) => {
                            for symbol in &mut lsp_symbols {
                                symbol.file_path = relative_path.to_string();
                            }
                            merge_symbols(&mut symbols, lsp_symbols, backend);
                        }
                        Err(e) => debug!("LSP documentSymbol failed for {:?}: {}", abs_path, e),
                    }
                }
            }
        }
        if self.gtags_repo_enabled(repo_path) {
            if let Some(gtags) = &self.gtags_manager {
                let gtags_symbols: Vec<Symbol> = gtags
                    .list_file_symbols(abs_path, repo_path)
                    .await
                    .into_iter()
                    .map(|(name, line)| Symbol {
                        name,
                        kind: SymbolKind::Unknown,
                        file_path: relative_path.to_string(),
                        start_line: line,
                        end_line: line,
                        signature: None,
                        qualified_name: None,
                        doc_comment: None,
                        confirmed_by: SourceSet::GTAGS,
                        line_conflicts: Vec::new(),
                    })
                    .collect();
                merge_symbols(&mut symbols, gtags_symbols, SourceSet::GTAGS);
            }
        }
        symbols
    }

    /// Re-index the C/C++ sources a compile_commands.json change adds to or
    /// removes from `repo_path`'s included set: newly-included files are parsed
    /// and augmented (clangd/gtags), dropped files are removed. Headers and
    /// non-C/C++ files are unaffected (never filtered). Returns files changed.
    async fn reindex_compile_commands_delta(&self, repo_path: &Path) -> usize {
        use crate::persist::FileMetadata;
        let repo_name = match canonical_repo_key(repo_path) {
            Ok(k) => k,
            Err(e) => {
                warn!(
                    "compile_commands re-index skipped for {:?}: {}",
                    repo_path, e
                );
                return 0;
            }
        };
        let canon_repo = repo_path
            .canonicalize()
            .unwrap_or_else(|_| repo_path.to_path_buf());

        // Source files clangd now knows about (canonical absolute paths).
        let compiled = if let Some(p) = self.options.compile_commands_path.as_deref() {
            load_compile_commands_filter(repo_path, &[p])
        } else {
            load_compile_commands_filter(
                repo_path,
                &[
                    Path::new("compile_commands.json"),
                    Path::new("build/compile_commands.json"),
                ],
            )
        };

        // C/C++ source files already carrying symbols, by repo-relative path.
        let indexed: std::collections::HashSet<String> = self
            .symbols
            .get(&repo_name)
            .map(|syms| {
                syms.iter()
                    .map(|s| s.file_path.clone())
                    .filter(|p| {
                        Path::new(p)
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(is_c_source_ext)
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Same threshold as the first index pass, which indexes every source
        // when the manifest is missing or covers too few of them.
        let covered = indexed
            .iter()
            .filter(|rel| compiled.contains(&canon_repo.join(rel)))
            .count();
        if covered * 100 < indexed.len() * self.compile_commands_min_coverage_pct(repo_path) {
            warn!(
                "compile_commands.json covers only {}/{} indexed C sources of {}; \
                 keeping them indexed",
                covered,
                indexed.len(),
                repo_name
            );
            return 0;
        }

        let mut upserts: Vec<FileMetadata> = Vec::new();
        let mut deletes: Vec<PathBuf> = Vec::new();

        // --lsp-scope gate for this repo: scoped only when some compiled TU lies
        // under a scope entry (else this repo is unaffected).
        let repo_scoped = self.lsp_scope_active(&repo_name)
            && compiled.iter().any(|abs| {
                abs.strip_prefix(&canon_repo)
                    .ok()
                    .map(|rel| {
                        self.lsp_scope_matches(
                            &repo_name,
                            &rel.to_string_lossy(),
                            &abs.to_string_lossy(),
                        )
                    })
                    .unwrap_or(false)
            });

        // Newly-included sources: parse, augment, insert.
        for abs_path in &compiled {
            let relative_path = match abs_path.strip_prefix(&canon_repo) {
                Ok(rel) => rel.to_string_lossy().to_string(),
                Err(_) => continue,
            };
            if indexed.contains(&relative_path) {
                continue;
            }
            // Honor --index-filter on the compile_commands delta too.
            if self.repo_index_filtered(&repo_name)
                && !scope_matches(
                    self.repo_index_filter_rules(&repo_name),
                    &relative_path,
                    &abs_path.to_string_lossy(),
                )
            {
                continue;
            }
            let content = match std::fs::read_to_string(abs_path) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let parsed = match self.parser.parse_file(abs_path, &content) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let mut symbols = parsed.symbols;
            for symbol in &mut symbols {
                symbol.file_path = relative_path.clone();
            }
            let symbols = self
                .augment_cxx_symbols(
                    &repo_name,
                    abs_path,
                    &relative_path,
                    repo_path,
                    repo_scoped,
                    symbols,
                )
                .await;

            if let Some(mut entry) = self.symbols.get_mut(&repo_name) {
                entry.retain(|s| s.file_path != relative_path);
                entry.extend(symbols.iter().cloned());
            }
            self.file_cache
                .insert(abs_path.clone(), Arc::new(content.clone()));
            self.search_index
                .index_file(&repo_name, &relative_path, &content);
            self.query_cache.invalidate_for_file(&relative_path);

            let content_hash = content_sha256(content.as_bytes());
            let (modified_time, size) = std::fs::metadata(abs_path)
                .ok()
                .map(|meta| {
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    (mtime, meta.len())
                })
                .unwrap_or((0, 0));
            upserts.push(FileMetadata {
                path: abs_path.clone(),
                content_hash,
                modified_time,
                size,
                symbols,
                // Watch upserts drop augmentation edges; a later reindex or a
                // fingerprint mismatch rebuilds them.
                call_edges: Vec::new(),
            });
        }

        // Sources dropped from the CDB: remove their symbols.
        for relative_path in &indexed {
            let abs = canon_repo.join(relative_path);
            let still_included = abs
                .canonicalize()
                .ok()
                .map(|c| compiled.contains(&c))
                .unwrap_or(false);
            if still_included {
                continue;
            }
            if let Some(mut entry) = self.symbols.get_mut(&repo_name) {
                entry.retain(|s| s.file_path != *relative_path);
            }
            self.file_cache.remove(&abs);
            self.query_cache.invalidate_for_file(relative_path);
            deletes.push(abs);
        }

        let changed = upserts.len() + deletes.len();
        if changed > 0 && self.options.persist_enabled {
            if let Some(store) = &self.index_store {
                if let Err(e) =
                    store.apply_file_changes(&PathBuf::from(&repo_name), &upserts, &deletes)
                {
                    warn!(
                        "Failed to persist compile_commands delta for {}: {:#}",
                        repo_name, e
                    );
                }
            }
        }
        if changed > 0 {
            info!(
                "compile_commands change: re-indexed {} source file(s) in {}",
                changed, repo_name
            );
        }
        changed
    }

    /// Process file changes detected by the watcher.
    /// Returns the number of files re-indexed.
    ///
    /// The caller holds the update leases for the batch's repos (see
    /// `run_watch_mode`) — the window spans several batches on a branch
    /// switch, so it cannot be taken here.
    pub async fn process_file_changes(
        &self,
        changes: &[crate::persist::FileChange],
    ) -> Result<usize> {
        use crate::persist::{ChangeType, FileMetadata};
        let batch_start = std::time::Instant::now();

        // Per-repo batches so each repo's redb store is updated in one write
        // transaction, touching only changed records — never the whole repo.
        #[derive(Default)]
        struct RepoPending {
            upserts: Vec<FileMetadata>,
            deletes: Vec<PathBuf>,
        }
        let mut pending: HashMap<String, RepoPending> = HashMap::new();

        let mut count = 0;
        // Repos whose C/C++ sources changed this batch, mapped to the changed
        // source paths: their GTAGS db drifts on every edit, so refresh it once
        // per repo after the loop (not per file), and only when actually stale.
        let mut gtags_dirty: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
        let registered_repos = self.registered_repo_paths();

        for change in changes {
            // compile_commands.json regenerated → clangd holds stale flags. Restart
            // the C/C++ servers and skip normal re-indexing (it is not a source
            // file). Checked before the repo lookup so an out-of-tree build dir is
            // also handled. Deliberately does not bump `count` or add to
            // `pending`, so it does not trigger a persist on its own.
            if change
                .path
                .file_name()
                .is_some_and(|n| n == "compile_commands.json")
            {
                let cc_repo = self.repo_for_compile_commands(&change.path);
                if let Some(lsp) = &self.lsp_manager {
                    match &cc_repo {
                        Some(repo_path) => {
                            for lang in ["c", "cpp"] {
                                lsp.restart_server(repo_path, lang).await;
                            }
                        }
                        // Out-of-tree build dir we could not map to a repo:
                        // restart every repo's C/C++ servers so none keeps stale
                        // flags. A repo with no running server is a no-op.
                        None => {
                            for repo in &self.registered_repo_paths() {
                                for lang in ["c", "cpp"] {
                                    lsp.restart_server(repo, lang).await;
                                }
                            }
                        }
                    }
                }
                // The included C/C++ source set changed: bring symbols in line by
                // indexing newly-added sources (augmented) and dropping removed
                // ones. LSP is restarted first so the augment sees fresh flags.
                if let Some(repo_path) = cc_repo {
                    count += self.reindex_compile_commands_delta(&repo_path).await;
                    // gtags is the peer C/C++ backend: keep its database in sync with
                    // the changed source set, just as clangd was restarted above.
                    self.refresh_gtags_if_active(&repo_path).await;
                }
                continue;
            }

            // Find which repo this file belongs to. Notify may emit canonical
            // paths even when the user supplied a symlinked path (for example
            // `/private/var/...` vs `/var/...` on macOS), so compare both raw
            // and canonical forms.
            let repo_path = registered_repos
                .iter()
                .find(|p| path_is_within_repo(&change.path, p));

            let repo_path = match repo_path {
                Some(p) => p,
                None => continue,
            };

            // Build artifacts written into a watched tree (e.g. an in-tree kernel
            // build) must never trigger a re-index or a gtags refresh. Mirror the
            // index-time WalkBuilder(hidden + git_ignore) filter so the watch path
            // tracks exactly the files the indexer would.
            if self.is_ignored_for_index(repo_path, &change.path) {
                continue;
            }

            let repo_name = match canonical_repo_key(repo_path) {
                Ok(k) => k,
                Err(e) => {
                    warn!("Skipping re-index of {:?}: {}", change.path, e);
                    continue;
                }
            };

            // The definition map covers the whole repo, so it is updated before
            // the --index-filter check below, which drops out-of-scope files.
            self.update_definition_map(repo_path, &change.path, &change.change_type);

            // --index-filter: in a repo whose base index is restricted, never
            // (re)index a file outside the scope. Repos not restricted are
            // untouched, so this changes nothing for them.
            if self.outside_index_filter(&repo_name, repo_path, &change.path) {
                continue;
            }

            // A C/C++ source changed (created/modified/deleted): flag the repo so its
            // GTAGS database is refreshed below, keeping the gtags backend in sync.
            if matches!(
                get_language_from_path(&change.path.to_string_lossy()).as_str(),
                "c" | "cpp"
            ) {
                gtags_dirty
                    .entry(repo_path.to_path_buf())
                    .or_default()
                    .push(change.path.clone());
            }

            match change.change_type {
                ChangeType::Created | ChangeType::Modified => {
                    // Re-index the changed file
                    if let Ok(content) = std::fs::read_to_string(&change.path) {
                        if let Ok(parsed) = self.parser.parse_file(&change.path, &content) {
                            let rel_path = change
                                .path
                                .strip_prefix(repo_path)
                                .unwrap_or(&change.path)
                                .to_string_lossy()
                                .to_string();

                            if self.options.call_graph_enabled {
                                if let (Some(call_graph), Some(tree)) =
                                    (self.call_graphs.get(&repo_name), parsed.tree.clone())
                                {
                                    call_graph.replace_file((
                                        rel_path.clone(),
                                        content.clone(),
                                        tree,
                                    ))?;
                                }
                            }

                            // Build this file's symbols once and reuse them for
                            // both the in-memory index and the persisted record.
                            let mut file_symbols: Vec<_> = parsed
                                .symbols
                                .into_iter()
                                .map(|mut symbol| {
                                    symbol.file_path = rel_path.clone();
                                    symbol
                                })
                                .collect();

                            // Augment with LSP for C/C++ files, mirroring index_repo
                            // phase 2. LSP servers are always current; gtags
                            // augmentation happens after GTAGS is refreshed below.
                            let lang = get_language_from_path(&change.path.to_string_lossy());
                            if matches!(lang.as_str(), "c" | "cpp") {
                                if let Some(lsp) = &self.lsp_manager {
                                    let abs_str = change.path.to_string_lossy();
                                    let repo_scoped = self.lsp_scope_active(&repo_name);
                                    if self.lsp_augment_allows(
                                        &repo_name,
                                        repo_scoped,
                                        &rel_path,
                                        &abs_str,
                                    ) {
                                        let active_backends =
                                            lsp.active_cxx_backends_for(repo_path);
                                        for &backend in &active_backends {
                                            match lsp
                                                .get_document_symbols(backend, &change.path, &lang)
                                                .await
                                            {
                                                Ok(mut lsp_syms) => {
                                                    for s in &mut lsp_syms {
                                                        s.file_path = rel_path.clone();
                                                    }
                                                    merge_symbols(
                                                        &mut file_symbols,
                                                        lsp_syms,
                                                        backend,
                                                    );
                                                }
                                                Err(e) => debug!(
                                                    "LSP documentSymbol failed for {:?}: {}",
                                                    change.path, e
                                                ),
                                            }
                                        }
                                    }
                                }
                            }

                            // Update symbols for this file
                            if let Some(mut symbols) = self.symbols.get_mut(&repo_name) {
                                symbols.retain(|s| s.file_path != rel_path);
                                symbols.extend(file_symbols.iter().cloned());
                            }

                            // Update file cache
                            self.file_cache
                                .insert(change.path.clone(), Arc::new(content.clone()));

                            // Update search index
                            self.search_index
                                .index_file(&repo_name, &rel_path, &content);

                            // Smart cache invalidation - only invalidate entries that depend on this file
                            self.query_cache.invalidate_for_file(&rel_path);

                            // Persisted per-file record: hash the content already
                            // read (no second disk read), stat for mtime/size.
                            let content_hash = {
                                use sha2::{Digest, Sha256};
                                let mut hasher = Sha256::new();
                                hasher.update(content.as_bytes());
                                format!("{:x}", hasher.finalize())
                            };
                            let (modified_time, size) = std::fs::metadata(&change.path)
                                .ok()
                                .map(|meta| {
                                    let mtime = meta
                                        .modified()
                                        .ok()
                                        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                                        .map(|d| d.as_secs())
                                        .unwrap_or(0);
                                    (mtime, meta.len())
                                })
                                .unwrap_or((0, 0));
                            pending.entry(repo_name.clone()).or_default().upserts.push(
                                FileMetadata {
                                    path: change.path.clone(),
                                    content_hash,
                                    modified_time,
                                    size,
                                    symbols: file_symbols,
                                    // Watch upserts drop augmentation edges; a
                                    // later reindex or fingerprint mismatch
                                    // rebuilds them.
                                    call_edges: Vec::new(),
                                },
                            );

                            debug!("Re-indexed file: {}", rel_path);
                            count += 1;
                        }
                    }
                }
                ChangeType::Deleted => {
                    let rel_path = change
                        .path
                        .strip_prefix(repo_path)
                        .unwrap_or(&change.path)
                        .to_string_lossy()
                        .to_string();

                    if self.options.call_graph_enabled {
                        if let Some(call_graph) = self.call_graphs.get(&repo_name) {
                            call_graph.remove_file(&rel_path);
                        }
                    }

                    // Remove symbols for this file
                    if let Some(mut symbols) = self.symbols.get_mut(&repo_name) {
                        symbols.retain(|s| s.file_path != rel_path);
                    }

                    // Remove from file cache
                    self.file_cache.remove(&change.path);

                    // Smart cache invalidation - only invalidate entries that depend on this file
                    self.query_cache.invalidate_for_file(&rel_path);

                    info!("Removed file from index: {}", rel_path);
                    pending
                        .entry(repo_name.clone())
                        .or_default()
                        .deletes
                        .push(change.path.clone());
                    count += 1;
                }
            }
        }

        let file_loop_time = batch_start.elapsed();

        // Persist only the repos that changed, each in a single redb write
        // transaction. Untouched repos (e.g. the kernel tree) are never opened.
        if self.options.persist_enabled {
            if let Some(store) = &self.index_store {
                for (repo_name, repo_pending) in &pending {
                    if let Err(e) = store.apply_file_changes(
                        &PathBuf::from(repo_name),
                        &repo_pending.upserts,
                        &repo_pending.deletes,
                    ) {
                        warn!("Failed to persist index changes for {}: {:#}", repo_name, e);
                    }
                }
            }
        }

        // Bring the gtags peer backend in sync for every repo whose C/C++ sources
        // changed — once per repo, since the watcher already debounces/batches.
        // Only pay for a full-tree `global -u` when the DB is actually behind the
        // changed sources (or one was deleted); the refresh itself is debounced.
        let gtags_update_start = std::time::Instant::now();
        for (repo_path, changed) in &gtags_dirty {
            let any_deleted = changed.iter().any(|p| !p.exists());
            if any_deleted || gtags_database_stale(repo_path, changed) {
                self.refresh_gtags_if_active(repo_path).await;
            } else {
                debug!(
                    "gtags: {:?} already current vs {} changed source(s); skip global -u",
                    repo_path,
                    changed.len()
                );
            }
        }

        let gtags_update_time = gtags_update_start.elapsed();

        // Augment changed C/C++ file symbols from gtags, now that global -u has
        // run and the GTAGS database reflects the current sources. Mirrors
        // index_repo phase 3 for the incremental path.
        let gtags_list_start = std::time::Instant::now();
        let mut gtags_listed_files = 0;
        if let Some(gtags) = &self.gtags_manager {
            for (repo_path, changed) in &gtags_dirty {
                if !self.gtags_repo_enabled(repo_path) {
                    continue;
                }
                let repo_name = match canonical_repo_key(repo_path) {
                    Ok(k) => k,
                    Err(_) => continue,
                };
                for abs_path in changed {
                    if !abs_path.exists() {
                        continue; // deleted — symbols already removed above
                    }
                    let rel_path = abs_path
                        .strip_prefix(repo_path)
                        .unwrap_or(abs_path)
                        .to_string_lossy()
                        .to_string();
                    gtags_listed_files += 1;
                    let gtags_syms: Vec<Symbol> = gtags
                        .list_file_symbols(abs_path, repo_path)
                        .await
                        .into_iter()
                        .map(|(name, line)| Symbol {
                            name,
                            kind: SymbolKind::Unknown,
                            file_path: rel_path.clone(),
                            start_line: line,
                            end_line: line,
                            signature: None,
                            qualified_name: None,
                            doc_comment: None,
                            confirmed_by: SourceSet::GTAGS,
                            line_conflicts: Vec::new(),
                        })
                        .collect();
                    if gtags_syms.is_empty() {
                        continue;
                    }
                    if let Some(mut symbols) = self.symbols.get_mut(&repo_name) {
                        // Extract the file's current symbols (tree-sitter + LSP),
                        // merge gtags in, then put the merged set back.
                        let mut file_syms: Vec<Symbol> = symbols
                            .iter()
                            .filter(|s| s.file_path == rel_path)
                            .cloned()
                            .collect();
                        merge_symbols(&mut file_syms, gtags_syms, SourceSet::GTAGS);
                        symbols.retain(|s| s.file_path != rel_path);
                        symbols.extend(file_syms);
                    }
                }
            }
        }

        let gtags_list_time = gtags_list_start.elapsed();

        // Re-measure only when something was actually re-indexed (a lone
        // compile_commands.json restart that touches no sources leaves count 0).
        if count > 0 {
            self.refresh_memory_snapshot();
            // One federation rebuild per completed watch batch, not per file
            // event; the call graphs were updated in the loop above.
            self.rebuild_workspace_call_graph();
        }

        info!(
            "watch batch: {} changes in {} applied in {:.1} s (file loop {:.1} s, \
             global -u {:.1} s, global -f {:.1} s over {} files)",
            changes.len(),
            self.repos_for_changes(changes).join(", "),
            batch_start.elapsed().as_secs_f64(),
            file_loop_time.as_secs_f64(),
            gtags_update_time.as_secs_f64(),
            gtags_list_time.as_secs_f64(),
            gtags_listed_files
        );

        Ok(count)
    }

    // === Git Integration Methods ===

    /// Get git blame for a file
    pub async fn get_blame(
        &self,
        repo: &str,
        path: &str,
        start_line: Option<usize>,
        end_line: Option<usize>,
        revision: Option<&str>,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        // Validate path to prevent traversal attacks. At a revision the file
        // may no longer exist in the working tree.
        match revision {
            Some(_) => validate_pathspec(path)?,
            None => {
                validate_path(&repo_path, path)?;
            }
        }

        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let blame = match (start_line, end_line) {
            (Some(start), Some(end)) => git_repo.blame_range(path, start, end, revision)?,
            _ => git_repo.blame(path, revision)?,
        };

        Ok(git_repo.blame_markdown(&blame))
    }

    /// Get git history for a file
    pub async fn get_file_history(
        &self,
        repo: &str,
        path: &str,
        max_commits: usize,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        // A deleted file is the usual reason to ask for its history: the path
        // is a pathspec that has to stay in the repo, not a file that exists.
        validate_pathspec(path)?;

        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let history = git_repo.file_history(path, max_commits)?;
        Ok(git_repo.history_markdown(&history))
    }

    /// Get commits that modified a specific symbol/function
    pub async fn get_symbol_history(
        &self,
        repo: &str,
        path: &str,
        symbol: &str,
        max_commits: usize,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        // `git log -S` needs a pathspec, and an empty one is an error rather
        // than "search everywhere". The index knows where the symbol lives, so
        // ask it instead of scanning the whole history of a large tree.
        let paths = if path.is_empty() {
            let files = self.symbol_files(&repo_key, symbol);
            if files.is_empty() {
                return Err(anyhow!(
                    "No indexed file defines '{}' in {}. Pass 'path' to search a \
                     specific file, or find the symbol first with find_symbols.",
                    symbol,
                    repo_key
                ));
            }
            files
        } else {
            // Validate path to prevent traversal attacks
            validate_path(&repo_path, path)?;
            vec![path.to_string()]
        };

        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let mut line_ranges = self.symbol_line_ranges(&repo_key, symbol);
        line_ranges.retain(|(file, _)| paths.contains(file));
        let (history, method) =
            git_repo.symbol_history(&paths, &line_ranges, symbol, max_commits)?;
        let mut output = git_repo.history_markdown(&history);
        output.push_str(&format!("\n**Method**: {}\n", method));
        if path.is_empty() {
            // The caller named no file, so say which ones the answer covers —
            // an empty history is otherwise indistinguishable from a miss.
            output.push_str(&format!("\n**Files searched**: {}\n", paths.join(", ")));
        }
        Ok(output)
    }

    /// Repo-relative files where `symbol` is indexed.
    fn symbol_files(&self, repo_key: &str, symbol: &str) -> Vec<String> {
        let mut files: Vec<String> = self
            .symbol_line_ranges(repo_key, symbol)
            .into_iter()
            .map(|(file, _)| file)
            .collect();
        files.sort();
        files.dedup();
        files
    }

    /// Repo-relative file and lines of every indexed definition of `symbol`.
    fn symbol_line_ranges(
        &self,
        repo_key: &str,
        symbol: &str,
    ) -> Vec<(String, std::ops::RangeInclusive<usize>)> {
        let Some(symbols) = self.symbols.get(repo_key) else {
            return Vec::new();
        };
        symbols
            .value()
            .iter()
            .filter(|indexed| indexed.name == symbol)
            .map(|indexed| {
                (
                    indexed.file_path.clone(),
                    indexed.start_line..=indexed.end_line,
                )
            })
            .collect()
    }

    /// Get the diff for a specific commit
    #[allow(clippy::too_many_arguments)]
    pub async fn get_commit_diff(
        &self,
        repo: &str,
        commit: &str,
        base: Option<&str>,
        path: Option<&str>,
        max_bytes: Option<usize>,
        context_lines: Option<usize>,
        function_context: bool,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        // A commit's path is a pathspec, not a file that has to exist now: the
        // commit may be the one that deletes it.
        if let Some(p) = path {
            validate_pathspec(p)?;
        }

        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let diff = git_repo.commit_diff(commit, base, path, context_lines, function_context)?;
        let files = split_diff_by_file(&diff);
        let preamble = diff_preamble(&diff);

        let mut output = String::new();
        match base {
            Some(base) => output.push_str(&format!("# Diff: `{}` to `{}`\n\n", base, commit)),
            None => output.push_str(&format!("# Commit Diff: `{}`\n\n", commit)),
        }
        if let Some(p) = path {
            output.push_str(&format!("**File**: `{}`\n\n", p));
        }
        // The commit header and message sit ahead of the first file header;
        // emit them here so a pathspec that matched no file still shows what
        // the commit was. A plain `git diff` (base=Some) has no preamble.
        if !preamble.is_empty() {
            output.push_str(preamble);
            if !preamble.ends_with('\n') {
                output.push('\n');
            }
            output.push('\n');
        }
        output.push_str(&format!("**Files changed**: {}\n\n", files.len()));
        for file in &files {
            output.push_str(&format!("- `{}` ({} bytes)\n", file.path, file.text.len()));
        }
        output.push('\n');

        // A caller putting two commits in one answer needs to ask for less than
        // the whole budget; under MIN_COMMIT_DIFF_BYTES a diff carries nothing.
        let cap = max_bytes
            .unwrap_or(response_budget::MAX_RESPONSE_BYTES)
            .clamp(MIN_COMMIT_DIFF_BYTES, response_budget::MAX_RESPONSE_BYTES);

        // Whole file sections only: a cut inside a hunk loses the files behind
        // it without trace. Leave room for the header above and the footer below.
        let budget = cap.saturating_sub(output.len() + 2048);
        let mut used = 0;
        let mut shown = 0;
        let mut cut_inside = None;
        output.push_str("```diff\n");
        for file in &files {
            let room = budget.saturating_sub(used);
            if file.text.len() > room {
                // One file bigger than the whole budget: show its head rather
                // than nothing, cut on a line boundary.
                if shown == 0 {
                    let head = response_budget::truncate_on_char_boundary(file.text, room);
                    output.push_str(&head[..head.rfind('\n').map_or(head.len(), |nl| nl + 1)]);
                    cut_inside = Some(file.path);
                    shown = 1;
                }
                break;
            }
            output.push_str(file.text);
            used += file.text.len();
            shown += 1;
        }
        if !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str("```\n");

        if let Some(cut) = cut_inside {
            output.push_str(&format!(
                "\n*`{}` alone exceeds the {} KB budget and is cut above.*\n",
                cut,
                cap / 1024
            ));
        }

        if shown < files.len() {
            output.push_str("\n## Files not shown\n\n");
            for file in &files[shown..] {
                output.push_str(&format!("- `{}` ({} bytes)\n", file.path, file.text.len()));
            }
            output.push_str(&format!(
                "\n*Showing {} of {} files. One file at a time: \
                 get_commit_diff(commit=\"{}\"{}, path=\"{}\").*\n",
                shown,
                files.len(),
                commit,
                base.map(|base| format!(", base=\"{}\"", base))
                    .unwrap_or_default(),
                files[shown].path
            ));
        }

        Ok(output)
    }

    /// Get current branch and repository status
    pub async fn get_branch_info(
        &self,
        repo: &str,
        window: response_budget::ListWindow,
        list_branches: bool,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let branch = git_repo.current_branch()?;
        let modified = git_repo.modified_files()?;
        // Best-effort: no upstream (detached HEAD / no tracking branch) is a
        // normal state, not an error, so a failure here must not sink the call.
        let upstream = git_repo.upstream_info().ok().flatten();

        let mut output = String::new();
        output.push_str(&format!("# Git Status: {}\n\n", repo_key));
        output.push_str(&format!("**Current Branch**: `{}`\n", branch));
        match &upstream {
            Some(up) => {
                output.push_str(&format!("**Upstream**: `{}`\n", up.upstream));
                output.push_str(&format!(
                    "**Ahead**: {} | **Behind**: {}\n",
                    up.ahead, up.behind
                ));
            }
            None => output.push_str("**Upstream**: *none (no tracking branch)*\n"),
        }
        output.push_str(&format!("**Modified Files**: {}\n\n", modified.len()));

        if !modified.is_empty() {
            output.push_str("## Working Tree Changes\n\n");
            let (page, capped) = response_budget::cap(&modified, window, "get_branch_info");
            for file in page {
                output.push_str(&format!("- `{}`\n", file));
            }
            if capped.truncated() {
                output.push('\n');
                output.push_str(&capped.footer());
            }
        } else {
            output.push_str("*No changes in working tree*\n");
        }

        if let Some(up) = &upstream {
            if !up.unpushed.is_empty() {
                output.push_str("\n## Unpushed Commits\n\n");
                let (page, capped) = response_budget::cap(&up.unpushed, window, "get_branch_info");
                for commit in page {
                    output.push_str(&format!("- {}\n", commit));
                }
                if capped.truncated() {
                    output.push('\n');
                    output.push_str(&capped.footer());
                }
            }
        }

        if list_branches {
            output.push_str("\n## Branches\n\n");
            let branches = git_repo.list_branches()?;
            let (page, capped) = response_budget::cap(&branches, window, "get_branch_info");
            for branch in page {
                output.push_str(&format!("- {}\n", branch));
            }
            if capped.truncated() {
                output.push('\n');
                output.push_str(&capped.footer());
            }
        }

        Ok(output)
    }

    /// Get list of modified files in working tree
    pub async fn get_modified_files(&self, repo: &str) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let modified = git_repo.modified_files()?;

        let mut output = String::new();
        output.push_str(&format!("# Modified Files in {}\n\n", repo_key));
        output.push_str(&format!("Found {} modified files\n\n", modified.len()));

        if !modified.is_empty() {
            for file in &modified {
                output.push_str(&format!("- `{}`\n", file));
            }
        } else {
            output.push_str("*No changes in working tree*\n");
        }

        Ok(output)
    }

    /// Get recent changes across the repository
    pub async fn get_recent_changes(
        &self,
        repo: &str,
        days: u32,
        since: Option<&str>,
        branch: Option<&str>,
        paths: &[String],
        window: response_budget::ListWindow,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        // A path the commits deleted is gone from the working tree, so check
        // containment only.
        for path in paths {
            validate_pathspec(path)?;
        }
        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let changes = git_repo.recent_changes(days, since, branch, paths)?;

        let mut output = String::new();
        match since {
            Some(since) => output.push_str(&format!("# Recent Changes (since {})\n\n", since)),
            None => output.push_str(&format!("# Recent Changes (last {} days)\n\n", days)),
        }
        // GitRepo::recent_changes stops reading at MAX_LOG_COMMITS, so a count
        // equal to it may be a lower bound.
        let at_least = if changes.len() >= crate::git::MAX_LOG_COMMITS {
            " or more"
        } else {
            ""
        };
        output.push_str(&format!("Found {}{} commits\n\n", changes.len(), at_least));

        let (page, capped) = response_budget::cap(&changes, window, "get_recent_changes");
        for commit in page {
            output.push_str(&format!(
                "- `{}` {} - {} (+{} -{})\n",
                commit.short_hash,
                commit.subject,
                commit.author,
                commit.insertions,
                commit.deletions
            ));
        }
        if capped.truncated() {
            output.push('\n');
            output.push_str(&capped.footer());
        }

        Ok(output)
    }

    pub async fn get_commit_range(
        &self,
        repo: &str,
        base: Option<&str>,
        branch: &str,
        filter: &crate::git::CommitFilter<'_>,
        include_body: bool,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        // A path the range deleted is gone from the working tree, so check
        // containment only.
        for path in filter.paths {
            validate_pathspec(path)?;
        }
        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;
        let range = git_repo.commit_range(base, branch, filter, include_body, window)?;
        let mut output = match (base, &range.merge_base) {
            (Some(base), Some(merge_base)) => {
                format!("# Commits in `{base}..{branch}`\n\nMerge base: `{merge_base}`\n\n")
            }
            _ => format!("# Commits in `{branch}`\n\n"),
        };
        match range.total {
            Some(total) => output.push_str(&format!("Found {total} commits (oldest first)\n\n")),
            None => output.push_str(&format!(
                "Showing {} matching commits from offset {} (newest first)\n\n",
                range.commits.len(),
                window.offset
            )),
        }
        for commit in &range.commits {
            let (date, _) = crate::metrics::utc_date_and_time(commit.timestamp as u64);
            output.push_str(&format!(
                "- `{}` {} ({}, {})\n",
                commit.hash, commit.subject, commit.author, date
            ));
            if include_body && !commit.body.is_empty() {
                for line in commit.body.lines() {
                    output.push_str(&format!("  {line}\n"));
                }
                output.push('\n');
            }
        }
        match range.total {
            Some(total) => {
                let page = response_budget::ListCap {
                    tool: "get_commit_range",
                    total,
                    shown: range.commits.len(),
                    offset: window.offset.min(total),
                };
                output.push_str(&page.footer());
            }
            None => {
                if window.limit != 0 && range.commits.len() == window.limit {
                    output.push_str(&format!(
                        "*{} shown, more may exist. Next page: get_commit_range(offset={}).*\n",
                        range.commits.len(),
                        window.offset + range.commits.len()
                    ));
                }
            }
        }
        Ok(output)
    }

    /// Get code hotspots (complex + frequently changed)
    pub async fn get_hotspots(
        &self,
        repo: &str,
        days: u32,
        min_complexity: Option<usize>,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let freq = git_repo.change_frequency(days)?;
        let complexity = self.max_complexity_by_file(&repo_key);

        let mut output = String::new();
        output.push_str(&format!("# Code Hotspots (last {} days)\n\n", days));

        let Some(complexity) = complexity else {
            output.push_str("Files with high change frequency (potential maintenance burden). ");
            output.push_str("Complexity needs the call graph (--call-graph)");
            if min_complexity.is_some() {
                output.push_str(", so `min_complexity` was not applied");
            }
            output.push_str(".\n\n");
            output.push_str("| File | Commits | Authors | Churn Score |\n");
            output.push_str("|------|---------|---------|-------------|\n");
            for item in freq.iter().take(20) {
                output.push_str(&format!(
                    "| `{}` | {} | {} | {:.2} |\n",
                    item.file_path, item.total_commits, item.unique_authors, item.churn_score
                ));
            }
            return Ok(output);
        };

        // git names files from the git top, the call graph from the repo root.
        let repo_prefix = Path::new(&repo_key)
            .strip_prefix(git_repo.root())
            .unwrap_or(Path::new(""))
            .to_path_buf();
        output.push_str(
            "Files with high change frequency, with the most complex function in each \
             (renames followed, deleted files left out):\n\n",
        );
        let mut rows = Vec::new();
        for item in &freq {
            let repo_rel = Path::new(&item.file_path)
                .strip_prefix(&repo_prefix)
                .unwrap_or(Path::new(&item.file_path));
            let file_complexity = complexity.get(repo_rel.to_string_lossy().as_ref());
            if let Some(min) = min_complexity {
                if !file_complexity.is_some_and(|(cc, _)| *cc >= min) {
                    continue;
                }
            }
            rows.push((item, file_complexity));
            if rows.len() == 20 {
                break;
            }
        }
        if rows.is_empty() {
            output.push_str("*No files match the criteria.*\n");
            return Ok(output);
        }
        output.push_str("| File | Commits | Authors | Churn Score | Max CC | Function |\n");
        output.push_str("|------|---------|---------|-------------|--------|----------|\n");
        for (item, file_complexity) in rows {
            let (cc, function) = match file_complexity {
                Some((cc, function)) => (cc.to_string(), format!("`{}`", function)),
                None => ("-".to_string(), "-".to_string()),
            };
            output.push_str(&format!(
                "| `{}` | {} | {} | {:.2} | {} | {} |\n",
                item.file_path,
                item.total_commits,
                item.unique_authors,
                item.churn_score,
                cc,
                function
            ));
        }

        Ok(output)
    }

    /// Highest cyclomatic complexity per repo-relative file and the function
    /// carrying it, from the call graph. `None` when there is no call graph.
    fn max_complexity_by_file(&self, repo_key: &str) -> Option<HashMap<String, (usize, String)>> {
        let call_graph = self.call_graphs.get(repo_key)?;
        let root = Path::new(repo_key);
        let mut by_file: HashMap<String, (usize, String)> = HashMap::new();
        for node in call_graph.iter_nodes() {
            let path = Path::new(&node.file_path);
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .to_string();
            let cc = node.metrics.cyclomatic;
            let entry = by_file.entry(rel).or_insert((0, String::new()));
            if cc > entry.0 {
                *entry = (cc, node.name.clone());
            }
        }
        Some(by_file)
    }

    /// Get contributors to a file or repository
    pub async fn get_contributors(
        &self,
        repo: &str,
        path: Option<&str>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        // Validate path to prevent traversal attacks
        if let Some(p) = path {
            validate_path(&repo_path, p)?;
        }

        let git_repo = self.git_repos.get(&repo_key).ok_or_else(|| {
            anyhow!(
                "Git not available for {}. Enable with --git flag.",
                repo_key
            )
        })?;

        let mut output = String::new();

        match path {
            Some(p) => {
                output.push_str(&format!("# Contributors to `{}`\n\n", p));
                let contributors = git_repo.file_contributors(p)?;

                if contributors.is_empty() {
                    output.push_str("*No contributors found for this file.*\n");
                } else {
                    render_contributors(&contributors, window, &mut output);
                }
            }
            None => {
                output.push_str(&format!("# Repository Contributors: {}\n\n", repo));
                let contributors = git_repo.repo_contributors()?;

                if contributors.is_empty() {
                    output.push_str("*No contributors found.*\n");
                } else {
                    output.push_str(&format!(
                        "**Total contributors**: {}\n\n",
                        contributors.len()
                    ));
                    render_contributors(&contributors, window, &mut output);
                }
            }
        }

        Ok(output)
    }

    // === Repository Discovery ===

    /// Discover repositories in a directory
    pub async fn discover_repos(&self, base_path: &str, max_depth: usize) -> Result<String> {
        let path = std::path::Path::new(base_path);
        let repos = crate::repo::discover_repos(path, max_depth)?;

        let mut output = String::new();
        output.push_str(&format!("# Discovered Repositories in `{}`\n\n", base_path));
        output.push_str(&format!(
            "Found {} repositories (max depth: {})\n\n",
            repos.len(),
            max_depth
        ));

        for repo_path in &repos {
            let name = crate::repo::repo_name_from_path(repo_path);
            output.push_str(&format!("- **{}** - `{}`\n", name, repo_path.display()));
        }

        if repos.is_empty() {
            output.push_str("*No repositories found.*\n");
        }

        Ok(output)
    }

    /// Validate a repository path
    pub async fn validate_repo(&self, path: &str) -> Result<String> {
        let repo_path = std::path::Path::new(path);

        match crate::repo::validate_repo_path(repo_path) {
            Ok(_) => {
                let is_repo = crate::repo::is_repository(repo_path);
                let name = crate::repo::repo_name_from_path(repo_path);

                let mut output = String::new();
                output.push_str(&format!("# Repository Validation: `{}`\n\n", path));
                output.push_str(&format!("**Name**: {}\n", name));
                output.push_str(&format!("**Path**: {}\n", repo_path.display()));
                output.push_str(&format!(
                    "**Is Repository**: {}\n",
                    if is_repo {
                        "Yes"
                    } else {
                        "No (no VCS or project markers detected)"
                    }
                ));
                output.push_str("**Readable**: Yes\n");

                if is_repo {
                    output.push_str("\nThis path can be indexed with `--repos` flag.\n");
                } else {
                    output.push_str("\nWarning: No VCS (.git) or project markers detected. It may still be indexable but might not be a proper repository.\n");
                }

                Ok(output)
            }
            Err(e) => {
                let mut output = String::new();
                output.push_str(&format!("# Repository Validation: `{}`\n\n", path));
                output.push_str("**Status**: Invalid\n\n");
                output.push_str(&format!("**Error**: {}\n", e));
                Ok(output)
            }
        }
    }

    /// Walk every in-memory subsystem and return a heap breakdown. Sizes the
    /// engine-owned collections (symbols, file_cache, repos, git_repos) here and
    /// delegates to each subsystem's `heap_bytes()` for the rest. Sizes are
    /// estimates from container capacities and owned allocations — see
    /// [`MemoryReport`].
    pub fn memory_report(&self) -> MemoryReport {
        use crate::metrics::hashmap_table_bytes;

        // symbols: DashMap<String, Vec<Symbol>>
        let symbols = hashmap_table_bytes::<String, Vec<Symbol>>(self.symbols.len())
            + self
                .symbols
                .iter()
                .map(|entry| {
                    entry.key().capacity()
                        + entry.value().capacity() * std::mem::size_of::<Symbol>()
                        + entry.value().iter().map(Symbol::heap_bytes).sum::<usize>()
                })
                .sum::<usize>();

        // file_cache: DashMap<PathBuf, Arc<String>> — content is shared via Arc
        // but each entry holds a distinct file, so count each once.
        let file_cache = hashmap_table_bytes::<PathBuf, Arc<String>>(self.file_cache.len())
            + self
                .file_cache
                .iter()
                .map(|entry| entry.key().capacity() + entry.value().capacity())
                .sum::<usize>();

        // repos: DashMap<String, RepoMetadata>
        let repos = hashmap_table_bytes::<String, RepoMetadata>(self.repos.len())
            + self
                .repos
                .iter()
                .map(|entry| {
                    let meta = entry.value();
                    entry.key().capacity()
                        + meta.name.capacity()
                        + meta.path.capacity()
                        + hashmap_table_bytes::<String, LanguageStats>(meta.languages.capacity())
                        + meta.languages.keys().map(String::capacity).sum::<usize>()
                        + meta.head_hash.as_ref().map_or(0, String::capacity)
                        + meta.cdb_hash.as_ref().map_or(0, String::capacity)
                        + meta.cdb_head_hash.as_ref().map_or(0, String::capacity)
                        + meta.options_hash.as_ref().map_or(0, String::capacity)
                })
                .sum::<usize>();

        // git_repos: DashMap<String, GitRepo> — only the keys are tracked;
        // libgit2 keeps its own buffers that are invisible here.
        let git_repos = hashmap_table_bytes::<String, GitRepo>(self.git_repos.len())
            + self
                .git_repos
                .iter()
                .map(|entry| entry.key().capacity())
                .sum::<usize>();

        // call_graphs: DashMap<String, CallGraph>
        let call_graphs = hashmap_table_bytes::<String, CallGraph>(self.call_graphs.len())
            + self
                .call_graphs
                .iter()
                .map(|entry| entry.key().capacity() + entry.value().heap_bytes())
                .sum::<usize>();

        MemoryReport {
            symbols,
            search_index: self.search_index.inner.read().heap_bytes(),
            embeddings: self.embedding_engine.heap_bytes(),
            file_cache,
            call_graphs,
            repos,
            git_repos,
            process_rss: Self::process_rss_bytes(),
        }
    }

    /// Resident set size in bytes from the `VmRSS:` line of /proc/self/status
    /// (already in kB, so no page-size lookup is needed). None when the file is
    /// unavailable (non-Linux).
    pub fn process_rss_bytes() -> Option<usize> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    /// Release freed heap back to the kernel. glibc keeps the indexing
    /// high-water mark in its arenas; malloc_trim(0) returns the unused top so
    /// RSS tracks the live working set. On musl the allocator is mimalloc, and
    /// mi_collect(true) returns its freed pages. A no-op on other targets.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    pub fn return_freed_heap_to_os() {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::os::raw::c_int;
        }
        // SAFETY: malloc_trim is safe to call at any point; it only walks the
        // allocator's free lists and may madvise unused pages away.
        unsafe {
            malloc_trim(0);
        }
    }

    #[cfg(target_env = "musl")]
    pub fn return_freed_heap_to_os() {
        extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: mi_collect is safe to call at any point; it only returns
        // pages that hold no live allocation.
        unsafe {
            mi_collect(true);
        }
    }

    #[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_env = "musl")))]
    pub fn return_freed_heap_to_os() {}

    /// Re-measure the live heap and hand it to metrics so the next flush
    /// persists an up-to-date snapshot. Called after a runtime re-index changes
    /// the in-memory subsystems. `memory_report()` walks every DashMap, so this
    /// is only invoked on actual re-index events, never on a timer. Trims first
    /// so the persisted RSS reflects the reclaimed working set.
    fn refresh_memory_snapshot(&self) {
        Self::return_freed_heap_to_os();
        self.metrics.set_memory_report(self.memory_report());
    }

    /// RSS after the last full index pass; 0 before the first.
    pub fn memory_baseline(&self) -> usize {
        self.memory_baseline.load(Ordering::Relaxed)
    }

    /// Trim the heap, refresh the metrics memory snapshot, take the RSS as baseline.
    pub fn rebase_memory_baseline(&self) {
        self.refresh_memory_snapshot();
        if let Some(rss) = Self::process_rss_bytes() {
            self.memory_baseline.store(rss, Ordering::Relaxed);
        }
    }

    /// Get status of the search index
    pub async fn get_index_status(&self, repo: Option<&str>) -> Result<String> {
        // An unknown repo is an error: answering with every other repo's
        // status read as if the requested one were indexed or absent.
        let repo_filter: Option<String> = match repo {
            Some(r) if !r.is_empty() => Some(self.resolve_repo(r)?),
            _ => None,
        };

        let mut output = String::new();
        output.push_str("# Index Status\n\n");

        // Initialization status (critical for editors like Zed)
        let init_status = self.get_initialization_status();
        let is_initialized = init_status
            .get("is_initialized")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let indexed_repos = init_status
            .get("indexed_repos")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let total_repos = init_status
            .get("total_repos")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let progress = init_status
            .get("progress_percentage")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);

        output.push_str("## Initialization Status\n\n");
        output.push_str(&format!(
            "- **Status**: {}\n",
            if is_initialized && indexed_repos >= total_repos {
                "✓ Complete"
            } else {
                "⏳ In Progress"
            }
        ));
        output.push_str(&format!(
            "- **Progress**: {}/{} repositories ({}%)\n\n",
            indexed_repos, total_repos, progress
        ));

        // Server-wide sections would bury the one repo section asked for.
        if repo_filter.is_none() {
            let stats = self.search_index.stats();
            output.push_str(&format!("**Total Documents**: {}\n", stats.total_documents));
            output.push_str(&format!("**Total Terms**: {}\n", stats.total_terms));
            output.push_str(&format!(
                "**Avg Document Length**: {:.1} tokens\n\n",
                stats.avg_doc_length
            ));

            // Feature flags section
            output.push_str("## Enabled Features\n\n");
            output.push_str(&format!(
                "- **Git integration**: {}\n",
                if self.options.git_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ));
            output.push_str(&format!(
                "- **Call graph analysis**: {}\n",
                if self.options.call_graph_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ));
            output.push_str(&format!(
                "- **Index persistence**: {}\n",
                if self.options.persist_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ));
            output.push_str(&format!(
                "- **Watch mode**: {}\n\n",
                if self.options.watch_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ));

            output.push_str("## Document Types\n\n");
            for (doc_type, count) in &stats.doc_types {
                output.push_str(&format!("- {:?}: {}\n", doc_type, count));
            }
        }

        output.push_str("\n## Repositories\n\n");
        for entry in self.repos.iter() {
            let meta = entry.value();
            let key = entry.key();
            if repo_filter.as_deref().is_none_or(|f| f == key) {
                output.push_str(&format!("### {}\n", meta.name));
                output.push_str(&format!("- Repo: `{}`\n", key));
                if let Some(parent) = crate::repo::worktree_main_repo(Path::new(key)) {
                    output.push_str(&format!("- Worktree of: `{}`\n", parent.display()));
                }
                output.push_str(&format!("- Files: {}\n", meta.file_count));
                output.push_str(&format!(
                    "- Symbols: {}\n",
                    self.symbols.get(key).map(|s| s.len()).unwrap_or(0)
                ));
                output.push_str(&format!(
                    "- Git: {}\n",
                    if self.git_repos.contains_key(key) {
                        "enabled"
                    } else {
                        "disabled"
                    }
                ));
                // A manifest older than HEAD still drives the index filter; say
                // so, since the widening cannot restore the missing compile flags.
                if let Some(base) = meta.cdb_head_hash.as_deref() {
                    if meta.head_hash.as_deref() != Some(base) {
                        let behind = GitRepo::new(&meta.path)
                            .ok()
                            .and_then(|r| r.commits_since(base))
                            .unwrap_or(0);
                        output.push_str(&format!(
                            "- compile_commands.json: generated at {}, HEAD is {} \
                             ({} commit(s) behind) — regenerate it for accurate C/C++ flags\n",
                            short_hash(base),
                            meta.head_hash.as_deref().map(short_hash).unwrap_or("?"),
                            behind
                        ));
                    }
                }
                if let Some((regions, files)) = self
                    .call_graphs
                    .get(key)
                    .and_then(|cg| cg.degraded_summary())
                {
                    output.push_str(&format!(
                        "- Call graph: {} unparsed region(s) across {} file(s) — \
                         see get_callers/get_callees for detail\n",
                        regions, files
                    ));
                }
                output.push('\n');
            }
        }

        match &repo_filter {
            // Registered, but its first index pass has not finished. Both
            // complete_initialization's startup sweep and reindex() hold this
            // repo's write lease for index_repo()'s whole run, so a failed
            // try_write() here means indexing is actively running right now;
            // succeeding means it is only queued behind another repo.
            Some(key) if !self.repos.contains_key(key) => {
                let status = if self.index_lease(key).try_write().is_err() {
                    "Indexing in progress"
                } else {
                    "Queued for indexing"
                };
                output.push_str(&format!("### {}\n- {}\n", key, status));
                if let Some(parent) = crate::repo::worktree_main_repo(Path::new(key.as_str())) {
                    output.push_str(&format!("- Worktree of: `{}`\n", parent.display()));
                }
                output.push('\n');
            }
            Some(_) => {}
            None => output.push_str(&self.memory_report().render_markdown()),
        }

        Ok(output)
    }

    // === Semantic Search ===

    /// Perform semantic code search using BM25 ranking
    pub async fn semantic_search(
        &self,
        repo: Option<&str>,
        query: &str,
        max_results: usize,
        _doc_type: Option<&str>,
        exclude_tests: Option<bool>,
    ) -> Result<String> {
        use crate::extract::is_test_file;

        // Build cache key from query parameters
        let cache_key = {
            let options = SearchOptions {
                file_pattern: None,
                max_results: Some(max_results),
                exclude_tests,
                mode: None,
            };
            QueryCacheKey::code_search_with_options(repo, format!("semantic:{}", query), &options)
        };

        // Check cache first
        if self.options.cache_enabled {
            if let Some(cached) = self.query_cache.get(&cache_key) {
                return Ok(cached);
            }
        }

        let exclude_tests = exclude_tests.unwrap_or(false); // Default false for search

        // Validate repo if specified
        let repo_key = if let Some(r) = repo {
            if !r.is_empty() {
                Some(self.resolve_repo(r)?)
            } else {
                None
            }
        } else {
            None
        };
        let repo_name = repo_key.as_deref();

        // A file that has been re-indexed is in the search index once per
        // generation, so the same location comes back several times. Drop the
        // repeats before the cap — results are score-ordered, so the first copy
        // of a location is its best-scoring one.
        let mut seen_locations = std::collections::HashSet::new();
        let results: Vec<_> = self
            .search_index
            .search(query, max_results * 8) // Enough to survive filtering and dedup
            .into_iter()
            .filter(|r| repo_name.is_none_or(|rn| r.document.repo == rn))
            .filter(|r| !exclude_tests || !is_test_file(&r.document.file_path))
            .filter(|r| {
                seen_locations.insert((
                    r.document.repo.clone(),
                    r.document.file_path.clone(),
                    r.document.start_line,
                    r.document.end_line,
                ))
            })
            .take(max_results)
            .collect();

        // Collect dependent files for smart invalidation
        let dependent_files: Vec<String> = results
            .iter()
            .map(|r| r.document.file_path.clone())
            .collect();

        let mut output = String::new();
        let repo_paths = self.registered_repo_paths();
        output.push_str(&format!("# Semantic Search: `{}`\n\n", query));
        if let Some(r) = repo_name {
            output.push_str(&format!("Repository: {}\n", r));
        }
        output.push_str(&format!("Found {} results\n\n", results.len()));

        for (i, result) in results.iter().enumerate() {
            output.push_str(&format!(
                "## {}. {} (score: {:.2})\n",
                i + 1,
                result.document.file_path,
                result.score
            ));
            // A whole-file document covers the file; the caller needs the lines
            // that matched, which is the window the snippet is taken from.
            // snippet is empty for the persistent index (content is None there);
            // regenerate from file_cache — O(num_repos) lookup per top-N result
            let regenerated = repo_paths.iter().find_map(|rp| {
                self.file_cache
                    .get(&rp.join(&result.document.file_path))
                    .map(|entry| {
                        crate::search::snippet_with_range(entry.value(), &result.matched_terms)
                    })
            });

            let whole_file = result.document.doc_type == crate::search::DocType::File;
            let (start_line, end_line) = match (&regenerated, whole_file) {
                (Some((start, end, _)), true) => (*start, *end),
                _ => (result.document.start_line, result.document.end_line),
            };
            output.push_str(&format!("Lines {}-{}\n\n", start_line, end_line));

            let snippet = if result.snippet.is_empty() {
                regenerated.map(|(_, _, text)| text).unwrap_or_default()
            } else {
                result.snippet.clone()
            };
            output.push_str("```\n");
            output.push_str(&snippet);
            output.push_str("\n```\n\n");
        }

        if results.is_empty() {
            output.push_str("*No results found.*\n");
        }

        // Cache the result with file dependencies for smart invalidation
        if self.options.cache_enabled {
            self.query_cache
                .insert_with_files(cache_key, output.clone(), dependent_files);
        }

        Ok(output)
    }

    // === Call Graph Methods ===

    /// Get the call graph for a function
    ///
    /// Results are cached for performance. Cache is invalidated when files change.
    pub async fn get_call_graph(
        &self,
        repo: &str,
        function: &str,
        _depth: usize,
        exclude_tests: Option<bool>,
    ) -> Result<String> {
        let exclude_tests = exclude_tests.unwrap_or(false);

        let repo = self.resolve_repo(repo)?;

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        // Build cache key with function as discriminator
        let cache_key = AnalysisCacheKey::with_discriminator(
            &repo,
            "call_graph",
            format!("{}|{}", function, exclude_tests),
        );

        // Compute repo hash for invalidation
        let repo_hash = self.compute_repo_hash(&repo);

        // Check cache first
        if self.options.cache_enabled {
            if let Some(cached) = self
                .analysis_cache
                .get_if_hash_matches(&cache_key, &repo_hash)
            {
                return Ok(cached);
            }
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        // Empty string means show summary (None), otherwise look up specific function
        let func_option = if function.is_empty() {
            None
        } else {
            Some(function)
        };
        let mut result = call_graph.to_markdown(func_option, exclude_tests);
        result.push_str(&degraded_note(&call_graph));

        // Cache the result
        if self.options.cache_enabled {
            self.analysis_cache
                .insert_with_hash(cache_key, result.clone(), Some(repo_hash));
        }

        Ok(result)
    }

    /// Find the symbol (function/method) in `repo` whose body contains `file:line`.
    /// Used to map an LSP reference location back to a caller name.
    fn enclosing_function_at<'a>(
        symbols: &'a [Symbol],
        file: &str,
        line: usize,
    ) -> Option<&'a Symbol> {
        // Tightest range wins. A prototype recorded with an overlong range
        // otherwise claims lines that belong to the function below it.
        symbols
            .iter()
            .filter(|sym| {
                matches!(sym.kind, SymbolKind::Function | SymbolKind::Method)
                    && sym.file_path == file
                    && sym.start_line <= line
                    && line <= sym.end_line
            })
            .min_by_key(|sym| sym.end_line.saturating_sub(sym.start_line))
    }

    /// Whether an LSP reference at `file:line` is a call rather than the
    /// definition or a declaration of `function`.
    ///
    /// `textDocument/references` reports both, and ccls additionally reports a
    /// reference under a header that includes the translation unit, keeping the
    /// line number of the file the reference really came from — so the named
    /// line does not contain the function at all.
    fn reference_is_a_call(
        symbols: &[Symbol],
        function: &str,
        file: &str,
        line: usize,
        source_line: &str,
    ) -> bool {
        if !source_line.contains(function) {
            return false;
        }

        !symbols
            .iter()
            .any(|sym| sym.name == function && sym.file_path == file && sym.start_line == line)
    }

    /// Get callers of a function.
    ///
    /// When LSP is enabled and the queried function lives in a C/C++ file, LSP
    /// `textDocument/references` results are merged with the AST-based call graph
    /// to produce the most complete caller list. Each edge is tagged with its
    /// source (`[LSP]`, `[ast]`, or confirmed by both).
    pub async fn get_callers(
        &self,
        repo: &str,
        function: &str,
        transitive: bool,
        max_depth: usize,
        exclude_tests: Option<bool>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        use crate::callgraph::file_of_key;
        use crate::extract::is_test_file;

        let repo = self.resolve_repo(repo)?;
        let exclude_tests = exclude_tests.unwrap_or(false);

        if function.trim().is_empty() {
            return Err(anyhow!(
                "get_callers requires a non-empty 'function' argument (the function/symbol name)"
            ));
        }

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        // The window is part of the key: the rendered page is what gets cached,
        // so a limit=0 caller must not be served a 50-item answer.
        let cache_key = AnalysisCacheKey::with_discriminator(
            &repo,
            "callers_hybrid",
            format!(
                "{}|{}|{}|{}",
                function, window.offset, window.limit, exclude_tests
            ),
        );
        let repo_hash = self.compute_repo_hash(&repo);
        if self.options.cache_enabled {
            if let Some(cached) = self
                .analysis_cache
                .get_if_hash_matches(&cache_key, &repo_hash)
            {
                return Ok(cached);
            }
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        // "Found 0 callers" for a name the index lacks reads as an uncalled function.
        let is_indexed_symbol = self.symbols.get(&repo).is_some_and(|symbols| {
            symbols
                .iter()
                .any(|s| s.name == function || s.qualified_name.as_deref() == Some(function))
        });
        if call_graph.keys_for_query(function).is_empty()
            && !is_indexed_symbol
            && call_graph.get_callers(function).is_empty()
        {
            // The definition map is built from every walked file, so it can
            // name a definition whose file an index filter dropped. Name that
            // file instead of reporting the symbol as absent: "not found"
            // reads as "does not exist", and the caller would grep for a
            // function that is defined right there.
            let repo_path = PathBuf::from(&repo);
            if let Some(rel_file) = self
                .definition_map_files(&repo_path, function)
                .into_iter()
                .next()
            {
                let reason = self.dropped_file_filter_name(&repo, &repo_path, &rel_file);
                return Err(anyhow!(
                    "Symbol '{}' is defined in `{}`, but that file is not indexed \
                     (dropped by {}), so its callers cannot be listed. Reindex with \
                     the file in scope to query its callers.",
                    function, rel_file, reason
                ));
            }
            return Err(anyhow!(
                "Symbol '{}' not found in repository '{}'.",
                function,
                repo
            ));
        }

        let mut output = String::new();
        output.push_str(&format!("# Callers of `{}`\n\n", function));
        output.push_str(&ambiguity_note(&call_graph, function));
        output.push_str(&degraded_note(&call_graph));

        if transitive {
            let mut callers = call_graph.get_transitive_callers(function, max_depth);
            if exclude_tests {
                callers.retain(|(key, _)| !is_test_file(file_of_key(key)));
            }
            output.push_str(&format!(
                "Found {} transitive callers (max depth: {})\n\n",
                callers.len(),
                max_depth
            ));
            let (page, capped) = response_budget::cap(&callers, window, "get_callers");
            for (name, depth) in page {
                output.push_str(&format!("- `{}` (depth: {})\n", name, depth));
            }
            if capped.truncated() {
                output.push('\n');
                output.push_str(&capped.footer());
            }
        } else {
            // Collect AST-derived callers.
            let mut callers: Vec<CallEdge> = call_graph.get_callers(function);

            // LSP augmentation for C/C++ when a language server is available.
            // `repo` here is already the canonical absolute path.
            let repo_path = PathBuf::from(&repo);
            if let (Some(lsp), false) = (&self.lsp_manager, transitive) {
                if lsp.is_enabled() {
                    if let Some(sym_list) = self.symbols.get(&repo) {
                        // Find the definition of the queried function to know its file/language.
                        let def_sym = sym_list.iter().find(|s| {
                            s.name == function || s.qualified_name.as_deref() == Some(function)
                        });
                        if let Some(def) = def_sym {
                            let lang = get_language_from_path(&def.file_path);
                            if lang == "c" || lang == "cpp" {
                                if let Some(lsp_refs) = self
                                    .lsp_search_references(&repo, function, &repo_path)
                                    .await
                                {
                                    let sym_slice: Vec<Symbol> = sym_list.iter().cloned().collect();
                                    let ast_keys: std::collections::HashSet<(String, usize)> =
                                        callers
                                            .iter()
                                            .map(|e| (e.file_path.clone(), e.line))
                                            .collect();

                                    // lsp_search_references merges all configured
                                    // C/C++ backends; tag agreement with the primary
                                    // backend's bit as a coarse "LSP-confirmed" marker.
                                    let lsp_bit = lsp
                                        .active_cxx_backends_for(&repo_path)
                                        .first()
                                        .copied()
                                        .unwrap_or(SourceSet::CLANGD);

                                    for (rel_path, ref_line, content) in &lsp_refs {
                                        let key = (rel_path.clone(), *ref_line);
                                        if !ast_keys.contains(&key)
                                            && !Self::reference_is_a_call(
                                                &sym_slice, function, rel_path, *ref_line, content,
                                            )
                                        {
                                            continue;
                                        }
                                        if ast_keys.contains(&key) {
                                            // Both sources agree — record the LSP confirmer.
                                            for edge in callers.iter_mut() {
                                                if edge.file_path == *rel_path
                                                    && edge.line == *ref_line
                                                {
                                                    edge.confirmed_by.insert(lsp_bit);
                                                }
                                            }
                                        } else {
                                            // LSP-only edge: resolve enclosing function.
                                            let caller_name = Self::enclosing_function_at(
                                                &sym_slice, rel_path, *ref_line,
                                            )
                                            .map(|s| s.name.clone())
                                            .unwrap_or_else(|| format!("<unknown>@{}", ref_line));

                                            callers.push(CallEdge {
                                                target: caller_name,
                                                file_path: rel_path.clone(),
                                                line: *ref_line,
                                                column: 0,
                                                call_type: CallType::Unknown,
                                                scope_hint: None,
                                                confirmed_by: lsp_bit,
                                                line_conflicts: Vec::new(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut callers = CallGraph::fold_duplicate_sites(callers);
            if exclude_tests {
                callers.retain(|edge| !is_test_file(&edge.file_path));
            }

            output.push_str(&format!("Found {} direct callers\n\n", callers.len()));
            let (page, capped) = response_budget::cap(&callers, window, "get_callers");
            for caller in page {
                let is_cxx = matches!(
                    get_language_from_path(&caller.file_path).as_str(),
                    "c" | "cpp"
                );
                let provenance = render_provenance(
                    ProvenanceSubject::CallEdge,
                    self.enabled_backends_for_repo(&repo_path, is_cxx),
                    caller.confirmed_by,
                    caller.line,
                    &caller.line_conflicts,
                )
                .map(|annotation| format!(" — {}", annotation))
                .unwrap_or_default();
                output.push_str(&format!(
                    "- `{}` at `{}:{}`{} ({:?})\n",
                    caller.target, caller.file_path, caller.line, provenance, caller.call_type
                ));
            }

            if capped.truncated() {
                let dropped = &callers[(capped.offset + capped.shown).min(callers.len())..];
                output.push_str("\n## Remaining callers by file\n\n");
                output.push_str(&response_budget::by_file_summary(
                    dropped,
                    |edge| edge.file_path.as_str(),
                    20,
                ));
                output.push('\n');
                output.push_str(&capped.footer());
            }
        }

        if output.ends_with("\n\n") {
            output.push_str("*No callers found.*\n");
        }

        if self.options.cache_enabled {
            self.analysis_cache
                .insert_with_hash(cache_key, output.clone(), Some(repo_hash));
        }

        Ok(output)
    }

    /// Get callees of a function.
    pub async fn get_callees(
        &self,
        repo: &str,
        function: &str,
        transitive: bool,
        max_depth: usize,
        exclude_tests: Option<bool>,
        window: response_budget::ListWindow,
    ) -> Result<String> {
        use crate::callgraph::file_of_key;
        use crate::extract::is_test_file;

        let repo = self.resolve_repo(repo)?;
        let exclude_tests = exclude_tests.unwrap_or(false);

        if function.trim().is_empty() {
            return Err(anyhow!(
                "get_callees requires a non-empty 'function' argument (the function/symbol name)"
            ));
        }

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let cache_key = AnalysisCacheKey::with_discriminator(
            &repo,
            "callees_hybrid",
            format!(
                "{}|{}|{}|{}",
                function, window.offset, window.limit, exclude_tests
            ),
        );
        let repo_hash = self.compute_repo_hash(&repo);
        if self.options.cache_enabled {
            if let Some(cached) = self
                .analysis_cache
                .get_if_hash_matches(&cache_key, &repo_hash)
            {
                return Ok(cached);
            }
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        let mut output = String::new();
        output.push_str(&format!("# Callees of `{}`\n\n", function));
        output.push_str(&ambiguity_note(&call_graph, function));
        output.push_str(&degraded_note(&call_graph));

        if transitive {
            let mut callees = call_graph.get_transitive_callees(function, max_depth);
            if exclude_tests {
                callees.retain(|(key, _)| !is_test_file(file_of_key(key)));
            }
            output.push_str(&format!(
                "Found {} transitive callees (max depth: {})\n\n",
                callees.len(),
                max_depth
            ));
            let (page, capped) = response_budget::cap(&callees, window, "get_callees");
            for (name, depth) in page {
                output.push_str(&format!("- `{}` (depth: {})\n", name, depth));
            }
            if capped.truncated() {
                output.push('\n');
                output.push_str(&capped.footer());
            }
        } else {
            let mut callees = CallGraph::fold_duplicate_sites(call_graph.get_callees(function));
            if exclude_tests {
                callees.retain(|edge| !is_test_file(file_of_key(&edge.target)));
            }
            output.push_str(&format!("Found {} direct callees\n\n", callees.len()));
            let (page, capped) = response_budget::cap(&callees, window, "get_callees");
            for callee in page {
                output.push_str(&format!(
                    "- `{}` at `{}:{}` ({:?})\n",
                    callee.target, callee.file_path, callee.line, callee.call_type
                ));
            }
            if capped.truncated() {
                let dropped = &callees[(capped.offset + capped.shown).min(callees.len())..];
                output.push_str("\n## Remaining callees by file\n\n");
                output.push_str(&response_budget::by_file_summary(
                    dropped,
                    |edge| edge.file_path.as_str(),
                    20,
                ));
                output.push('\n');
                output.push_str(&capped.footer());
            }
        }

        if output.ends_with("\n\n") {
            output.push_str("*No callees found.*\n");
        }

        if self.options.cache_enabled {
            self.analysis_cache
                .insert_with_hash(cache_key, output.clone(), Some(repo_hash));
        }

        Ok(output)
    }

    /// Find the call path between two functions
    pub async fn find_call_path(&self, repo: &str, from: &str, to: &str) -> Result<String> {
        let repo = self.resolve_repo(repo)?;

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        let mut output = String::new();
        output.push_str(&format!("# Call Path: `{}` → `{}`\n\n", from, to));

        match call_graph.find_call_path(from, to) {
            Some(path) => {
                output.push_str(&format!("Found path with {} steps:\n\n", path.len() - 1));
                for (i, func) in path.iter().enumerate() {
                    if i > 0 {
                        output.push_str("  ↓\n");
                    }
                    output.push_str(&format!("{}. `{}`\n", i + 1, func));
                }
            }
            None => {
                output.push_str("*No path found between these functions.*\n");
            }
        }

        Ok(output)
    }

    /// Get complexity metrics for a function
    pub async fn get_complexity(&self, repo: &str, function: &str) -> Result<String> {
        let repo = self.resolve_repo(repo)?;

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        let mut output = String::new();
        output.push_str(&format!("# Complexity Metrics: `{}`\n\n", function));

        match call_graph.get_metrics(function) {
            Some(metrics) => {
                output.push_str("| Metric | Value |\n");
                output.push_str("|--------|-------|\n");
                output.push_str(&format!("| Lines of Code | {} |\n", metrics.loc));
                output.push_str(&format!(
                    "| Cyclomatic Complexity | {} |\n",
                    metrics.cyclomatic
                ));
                output.push_str(&format!("| Max Nesting Depth | {} |\n", metrics.max_depth));
                output.push_str(&format!("| Parameters | {} |\n", metrics.params));
                output.push_str(&format!("| Return Points | {} |\n", metrics.returns));
                output.push_str(&format!(
                    "| Cognitive Complexity | {} |\n",
                    metrics.cognitive
                ));

                // Add health assessment
                output.push_str("\n## Health Assessment\n\n");
                if metrics.cyclomatic > 10 {
                    output.push_str("⚠️ **High cyclomatic complexity** - Consider refactoring into smaller functions.\n");
                } else if metrics.cyclomatic > 5 {
                    output.push_str("⚡ **Moderate complexity** - Function is manageable but could be simplified.\n");
                } else {
                    output.push_str("✅ **Low complexity** - Function is well-structured.\n");
                }

                if metrics.max_depth > 4 {
                    output.push_str("⚠️ **Deep nesting** - Consider early returns or extracting nested logic.\n");
                }
            }
            None => {
                output.push_str("*Function not found in call graph.*\n");
            }
        }

        Ok(output)
    }

    /// Get function hotspots (highly connected functions)
    pub async fn get_function_hotspots(
        &self,
        repo: &str,
        min_connections: usize,
        exclude_tests: Option<bool>,
    ) -> Result<String> {
        use crate::callgraph::file_of_key;
        use crate::extract::is_test_file;

        let exclude_tests = exclude_tests.unwrap_or(false);
        let repo = self.resolve_repo(repo)?;

        if !self.call_graph_ready(&repo) {
            return Err(anyhow!(
                "Call graph not yet available — initialization in progress. \
                 Please retry in a moment."
            ));
        }

        let call_graph = self.call_graphs.get(&repo).ok_or_else(|| {
            anyhow!(
                "Call graph not found for '{}'. Is --call-graph enabled?",
                repo
            )
        })?;

        let default_limit = 50;
        let mut all_hotspots = call_graph.get_hotspots(min_connections);
        if exclude_tests {
            all_hotspots.retain(|(key, _, _)| !is_test_file(file_of_key(key)));
        }
        let total_count = all_hotspots.len();
        let mut hotspots = all_hotspots;
        hotspots.truncate(default_limit);

        let mut output = String::new();
        output.push_str(&format!(
            "# Function Hotspots in {} (min {} connections)\n\n",
            repo, min_connections
        ));

        if hotspots.is_empty() {
            output.push_str("*No hotspots found matching the criteria.*\n");
        } else {
            if total_count > hotspots.len() {
                output.push_str(&format!(
                    "Showing top {} of {} highly connected functions (generic trait methods filtered):\n\n",
                    hotspots.len(),
                    total_count
                ));
            } else {
                output.push_str(&format!(
                    "Found {} highly connected functions (generic trait methods filtered):\n\n",
                    hotspots.len()
                ));
            }
            output.push_str("| Function | Incoming | Outgoing | Total |\n");
            output.push_str("|----------|----------|----------|-------|\n");

            for (name, incoming, outgoing) in &hotspots {
                output.push_str(&format!(
                    "| `{}` | {} | {} | {} |\n",
                    name,
                    incoming,
                    outgoing,
                    incoming + outgoing
                ));
            }

            output.push_str("\n## Analysis\n\n");
            output.push_str(
                "Functions with many connections are potential refactoring candidates:\n",
            );
            output.push_str("- **High incoming**: Widely used, changes have broad impact\n");
            output.push_str("- **High outgoing**: Complex, depends on many other functions\n");
            output
                .push_str("- **High both**: Central to the codebase, requires careful attention\n");
        }

        Ok(output)
    }

    // === Excerpt Extraction ===

    /// Get an intelligent code excerpt with context
    pub async fn get_excerpt(
        &self,
        repo: &str,
        path: &str,
        match_lines: &[usize],
        config: crate::extract::ExcerptConfig,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        let file_path = validate_path(&repo_path, path)?;
        if file_path.is_dir() {
            return Err(anyhow!("'{}' is a directory, not a file", path));
        }

        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;

        let symbols = self.symbols.get(&repo_key);
        let enclosing_scope = |line| {
            let symbol = Self::enclosing_function_at(symbols.as_deref()?, path, line)?;
            Some((symbol.start_line, symbol.end_line))
        };
        let excerpts =
            crate::extract::extract_excerpts(&content, match_lines, &config, enclosing_scope);
        let best = crate::extract::select_best_excerpt(&excerpts, 3);

        let mut output = String::new();
        output.push_str(&format!("# Code Excerpt: `{}`\n\n", path));
        output.push_str(&format!(
            "Extracted {} excerpt(s) from {} match line(s)\n\n",
            best.len(),
            match_lines.len()
        ));

        for (i, excerpt) in best.iter().enumerate() {
            output.push_str(&format!("## Excerpt {}\n", i + 1));
            output.push_str(&format!(
                "Lines {}-{} | Relevance: {:.2}\n\n",
                excerpt.start_line, excerpt.end_line, excerpt.relevance
            ));
            output.push_str("```");
            output.push_str(get_language_id(path));
            output.push('\n');
            output.push_str(&excerpt.content);
            output.push_str("\n```\n\n");
        }

        if best.is_empty() {
            output.push_str("*No excerpts could be extracted.*\n");
        }

        Ok(output)
    }

    // === Performance Metrics Methods ===

    /// Get performance metrics report including cache statistics
    pub async fn get_metrics(&self, format: &str) -> Result<String> {
        let cache_stats = self.cache_stats();

        if format == "json" {
            let mut json = self.metrics.report_json();
            // Add cache statistics to JSON
            json["cache"] = serde_json::json!({
                "enabled": self.options.cache_enabled,
                "ttl_seconds": self.options.cache_ttl_seconds,
                "hits": cache_stats.hits,
                "misses": cache_stats.misses,
                "hit_rate_percent": cache_stats.hit_rate(),
                "evictions": cache_stats.evictions,
                "expirations": cache_stats.expirations,
                "size": cache_stats.size,
                "capacity": cache_stats.capacity,
            });
            Ok(json.to_string())
        } else {
            let mut output = self.metrics.report();

            // Add cache statistics section
            output.push_str("\n## Analysis Cache\n\n");
            output.push_str(&format!(
                "**Status**: {}\n",
                if self.options.cache_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ));
            output.push_str(&format!(
                "**TTL**: {} seconds\n\n",
                self.options.cache_ttl_seconds
            ));

            output.push_str("| Metric | Value |\n");
            output.push_str("|--------|-------|\n");
            output.push_str(&format!("| Hits | {} |\n", cache_stats.hits));
            output.push_str(&format!("| Misses | {} |\n", cache_stats.misses));
            output.push_str(&format!("| Hit Rate | {:.2}% |\n", cache_stats.hit_rate()));
            output.push_str(&format!("| Evictions | {} |\n", cache_stats.evictions));
            output.push_str(&format!("| Expirations | {} |\n", cache_stats.expirations));
            output.push_str(&format!(
                "| Size | {} / {} |\n",
                cache_stats.size, cache_stats.capacity
            ));

            Ok(output)
        }
    }

    // === LSP Integration Methods ===

    /// Get hover information from LSP (type info, documentation, etc.)
    pub async fn get_hover_info(
        &self,
        repo: &str,
        path: &str,
        line: usize,
        character: usize,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        let file_path = validate_path(&repo_path, path)?;

        // Detect language from file extension
        let language = get_language_from_path(path);

        let mut output = String::new();
        output.push_str(&format!("# Hover Info: `{}`\n\n", path));
        output.push_str(&format!("**Position**: {}:{}\n\n", line, character));

        // Try LSP first if available
        if let Some(ref lsp) = self.lsp_manager {
            match lsp
                .get_hover(&language, &file_path, line as u32, character as u32)
                .await
            {
                Ok(Some(hover)) => {
                    output.push_str("## LSP Hover Information (LSP enhanced)\n\n");
                    output.push_str(&crate::lsp::hover_to_markdown(&hover));
                    output.push_str("\n\n");
                    return Ok(output);
                }
                Ok(None) => {
                    output.push_str("*No hover information available from LSP*\n\n");
                }
                Err(e) => {
                    output.push_str(&format!("*LSP error: {}*\n\n", e));
                }
            }
        }

        // Fallback to tree-sitter symbols
        output.push_str("## Symbol Information (tree-sitter)\n\n");
        let symbols = self
            .symbols
            .get(&repo_key)
            .ok_or_else(|| self.repo_not_found_error(&repo_key))?;

        // Find symbol at this location
        for symbol in symbols.iter() {
            if symbol.file_path == path && line >= symbol.start_line && line <= symbol.end_line {
                output.push_str(&format!("**Symbol**: {}\n", symbol.name));
                output.push_str(&format!("**Kind**: {:?}\n", symbol.kind));
                if let Some(sig) = &symbol.signature {
                    output.push_str(&format!("**Signature**: `{}`\n", sig));
                }
                if let Some(doc) = &symbol.doc_comment {
                    output.push_str(&format!("\n{}\n", doc));
                }
                break;
            }
        }

        Ok(output)
    }

    /// Get type information for a symbol (requires LSP)
    pub async fn get_type_info(
        &self,
        repo: &str,
        path: &str,
        line: usize,
        character: usize,
    ) -> Result<String> {
        let repo_path = PathBuf::from(self.resolve_repo(repo)?);
        let file_path = validate_path(&repo_path, path)?;
        let language = get_language_from_path(path);

        let mut output = String::new();
        output.push_str(&format!("# Type Information: `{}`\n\n", path));
        output.push_str(&format!("**Position**: {}:{}\n\n", line, character));

        if let Some(ref lsp) = self.lsp_manager {
            match lsp
                .get_hover(&language, &file_path, line as u32, character as u32)
                .await
            {
                Ok(Some(hover)) => {
                    output.push_str("## Type Information (LSP enhanced)\n\n");
                    output.push_str(&crate::lsp::hover_to_markdown(&hover));
                    return Ok(output);
                }
                Ok(None) => {
                    output.push_str("*No type information available from LSP*\n");
                }
                Err(e) => {
                    output.push_str(&format!("*LSP error: {}*\n", e));
                }
            }
        } else {
            output.push_str("*LSP not enabled. Use --lsp flag to enable type information.*\n");
        }

        Ok(output)
    }

    // === Go to Definition (LSP) ===

    /// Get definition location using LSP
    pub async fn go_to_definition(
        &self,
        repo: &str,
        path: &str,
        line: usize,
        character: usize,
    ) -> Result<String> {
        let repo_key = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo_key);
        let file_path = validate_path(&repo_path, path)?;
        let language = get_language_from_path(path);

        let mut output = String::new();
        output.push_str(&format!("# Go to Definition: `{}`\n\n", path));
        output.push_str(&format!("**Position**: {}:{}\n\n", line, character));

        if let Some(ref lsp) = self.lsp_manager {
            match lsp
                .get_definition(&language, &file_path, line as u32, character as u32)
                .await
            {
                Ok(Some(locations)) => {
                    if locations.is_empty() {
                        output.push_str("*No definition found*\n");
                    } else {
                        output.push_str(&format!("Found {} definition(s):\n\n", locations.len()));
                        for loc in locations {
                            if let Ok(def_path) = loc.uri.to_file_path() {
                                let rel_path = def_path
                                    .strip_prefix(&repo_path)
                                    .unwrap_or(&def_path)
                                    .to_string_lossy();
                                output.push_str(&format!(
                                    "- `{}:{}:{}`\n",
                                    rel_path,
                                    loc.range.start.line + 1,
                                    loc.range.start.character
                                ));
                            } else {
                                output.push_str(&format!(
                                    "- `{}:{}:{}`\n",
                                    loc.uri,
                                    loc.range.start.line + 1,
                                    loc.range.start.character
                                ));
                            }
                        }
                    }
                    return Ok(output);
                }
                Ok(None) => {
                    output.push_str("*No definition found from LSP*\n");
                }
                Err(e) => {
                    output.push_str(&format!("*LSP error: {}*\n", e));
                }
            }
        } else {
            output.push_str("*LSP not enabled. Use --lsp flag to enable go-to-definition.*\n");
        }

        // Fallback: try to find in our symbol index
        output.push_str("\n## Symbol Index Fallback\n\n");

        // Read the file to find what symbol is at this position
        let content = std::fs::read_to_string(&file_path)?;
        let lines: Vec<&str> = content.lines().collect();

        if line > 0 && line <= lines.len() {
            let source_line = lines[line - 1];
            // Try to find a symbol at or near the character position
            if let Some(symbols) = self.symbols.get(&repo_key) {
                for symbol in symbols.iter() {
                    if source_line.contains(&symbol.name) {
                        output.push_str(&format!(
                            "Possible match: **{}** at `{}:{}` ({:?})\n",
                            symbol.name, symbol.file_path, symbol.start_line, symbol.kind
                        ));
                    }
                }
            }
        }

        Ok(output)
    }

    /// Get control flow graph for a specific function
    pub async fn get_control_flow(&self, repo: &str, path: &str, function: &str) -> Result<String> {
        let repo_meta = self
            .repos
            .get(repo)
            .ok_or_else(|| anyhow!("Repository '{}' not found", repo))?;

        let full_path = validate_path(&repo_meta.path, path)?;
        let content = std::fs::read_to_string(&full_path).context("Failed to read file")?;

        // Parse the file
        let parsed = self.parser.parse_file(&full_path, &content)?;

        // Get the tree (required for CFG analysis)
        let tree = parsed
            .tree
            .as_ref()
            .ok_or_else(|| anyhow!("Failed to parse file"))?;

        // Build CFGs for all functions
        let cfgs = cfg::analyze_function(tree, &content, path)?;

        // Find the requested function
        let cfg = cfgs
            .iter()
            .find(|c| c.function_name == function)
            .ok_or_else(|| anyhow!("Function '{}' not found in {}", function, path))?;

        Ok(cfg.to_markdown())
    }

    // ==================== Data Flow Graph (DFG) Tools ====================

    /// Get data flow analysis for a specific function
    pub async fn get_data_flow(&self, repo: &str, path: &str, function: &str) -> Result<String> {
        let repo_meta = self
            .repos
            .get(repo)
            .ok_or_else(|| anyhow!("Repository '{}' not found", repo))?;

        let full_path = validate_path(&repo_meta.path, path)?;
        let content = std::fs::read_to_string(&full_path).context("Failed to read file")?;

        let parsed = self.parser.parse_file(&full_path, &content)?;
        let tree = parsed
            .tree
            .as_ref()
            .ok_or_else(|| anyhow!("Failed to parse file"))?;
        let analyses = dfg::analyze_file(tree, &content, path)?;

        // Find the requested function
        let analysis = analyses
            .iter()
            .find(|a| a.function_name == function)
            .ok_or_else(|| anyhow!("Function '{}' not found in {}", function, path))?;

        Ok(analysis.to_markdown())
    }

    /// Get reaching definitions analysis for a function
    pub async fn get_reaching_definitions(
        &self,
        repo: &str,
        path: &str,
        function: &str,
    ) -> Result<String> {
        let repo_meta = self
            .repos
            .get(repo)
            .ok_or_else(|| anyhow!("Repository '{}' not found", repo))?;

        let full_path = validate_path(&repo_meta.path, path)?;
        let content = std::fs::read_to_string(&full_path).context("Failed to read file")?;

        let parsed = self.parser.parse_file(&full_path, &content)?;
        let tree = parsed
            .tree
            .as_ref()
            .ok_or_else(|| anyhow!("Failed to parse file"))?;
        let cfgs = cfg::analyze_function(tree, &content, path)?;

        let cfg = cfgs
            .iter()
            .find(|c| c.function_name == function)
            .ok_or_else(|| anyhow!("Function '{}' not found in {}", function, path))?;

        let mut analyzer = dfg::DfgAnalyzer::new(cfg);
        let analysis = analyzer.analyze();

        let mut output = String::new();
        output.push_str(&format!("# Reaching Definitions: `{}`\n\n", function));
        output.push_str(&format!("**File**: `{}`\n\n", path));

        output.push_str("## Def-Use Chains\n\n");
        for chain in &analysis.def_use_chains {
            output.push_str(&format!(
                "### `{}` (line {})\n\n",
                chain.definition.variable, chain.definition.line
            ));

            if chain.uses.is_empty() {
                output.push_str("*No uses found (dead store)*\n\n");
            } else {
                output.push_str("**Reaches**:\n");
                for use_ in &chain.uses {
                    output.push_str(&format!("- Line {}: {:?}\n", use_.line, use_.kind));
                }
                output.push('\n');
            }
        }

        Ok(output)
    }

    // Phase 2: Enhanced Search & Embeddings

    /// Perform hybrid search combining BM25 and TF-IDF
    pub async fn hybrid_search(
        &self,
        query: &str,
        repo: Option<&str>,
        max_results: usize,
        mode: &str,
        exclude_tests: Option<bool>,
    ) -> Result<String> {
        use crate::extract::is_test_file;
        use crate::hybrid_search::create_hybrid_engine;

        let exclude_tests = exclude_tests.unwrap_or(false); // Default false for search

        // The engine's own indexes are built at index time and updated by the
        // watch path. Building a private pair here re-chunked and re-tokenized
        // the whole repository on every call, and left the TF-IDF vocabulary
        // holding only that call's most frequent terms.
        let repo_key = match repo {
            Some(r) if !r.is_empty() => Some(self.resolve_repo(r)?),
            _ => None,
        };
        let hybrid_engine =
            create_hybrid_engine(self.search_index.clone(), self.embedding_engine.clone())
                .scoped_to(repo_key.clone());

        // Perform search based on mode
        let mut results = match mode {
            "bm25" => hybrid_engine.search_bm25(query, max_results * 2),
            "tfidf" => hybrid_engine.search_tfidf(query, max_results * 2),
            _ => hybrid_engine.search(query, max_results * 2),
        };
        if exclude_tests {
            results.retain(|r| !is_test_file(&r.file_path));
        }

        // Format results
        let repo_paths = self.registered_repo_paths();

        // An identifier is indexed as its parts as well as whole, so a file
        // using the common parts matches a query for a name it never mentions.
        // A result has to carry a term as the caller typed it.
        let typed: Vec<String> = query
            .split_whitespace()
            .map(|term| term.to_lowercase())
            .filter(|term| term.len() >= 2)
            .collect();
        let carries_typed_term = |result: &crate::hybrid_search::HybridResult| -> bool {
            if result
                .matched_terms
                .iter()
                .any(|term| typed.iter().any(|t| term.eq_ignore_ascii_case(t)))
            {
                return true;
            }
            repo_paths
                .iter()
                .find_map(|rp| self.file_cache.get(&rp.join(&result.file_path)))
                .is_some_and(|entry| {
                    let content = entry.value().to_lowercase();
                    typed.iter().any(|term| content.contains(term.as_str()))
                })
        };

        let exact: Vec<_> = results
            .iter()
            .filter(|r| carries_typed_term(r))
            .cloned()
            .collect();
        // Nothing carried the terms as typed: the partial matches are all there
        // is, so return them rather than an empty answer, and say which it is.
        let partial_only = exact.is_empty() && !results.is_empty();
        if !exact.is_empty() {
            results = exact;
        }
        results.truncate(max_results);

        let mut output = String::new();
        output.push_str(&format!("# Hybrid Search Results for: `{}`\n\n", query));
        output.push_str(&format!("**Mode**: {}\n", mode));
        if let Some(ref r) = repo_key {
            output.push_str(&format!("**Repository**: {}\n", r));
        }
        output.push_str(&format!("**Results**: {}\n\n", results.len()));
        if partial_only {
            output.push_str(
                "*No result contains the query terms as written; these match parts of \
                 them only.*\n\n",
            );
        }

        for (i, result) in results.iter().enumerate() {
            // A file document covers the whole file and carries no content of
            // its own; both the lines to report and the snippet to show come
            // from the matching window in the cached source.
            let regenerated = repo_paths.iter().find_map(|rp| {
                self.file_cache
                    .get(&rp.join(&result.file_path))
                    .map(|entry| {
                        crate::search::snippet_with_range(entry.value(), &result.matched_terms)
                    })
            });
            let whole_file = result.result_type == "File";
            let (start_line, end_line, snippet) = match regenerated {
                Some((start, end, text)) if whole_file || result.content.is_empty() => {
                    (start, end, text)
                }
                _ => (result.start_line, result.end_line, result.content.clone()),
            };

            output.push_str(&format!("## {}. {}\n", i + 1, result.file_path));
            output.push_str(&format!("- **Score**: {:.4}\n", result.score));
            output.push_str(&format!("- **Lines**: {}-{}\n", start_line, end_line));

            if let Some(bm25) = result.bm25_rank {
                output.push_str(&format!("- **BM25 rank**: {}\n", bm25 + 1));
            }
            if let Some(tfidf) = result.tfidf_rank {
                output.push_str(&format!("- **TF-IDF rank**: {}\n", tfidf + 1));
            }

            if !result.matched_terms.is_empty() {
                output.push_str(&format!(
                    "- **Matched terms**: {}\n",
                    result.matched_terms.join(", ")
                ));
            }

            // Show snippet
            output.push_str("\n```\n");
            let snippet_lines: Vec<&str> = snippet.lines().take(10).collect();
            output.push_str(&snippet_lines.join("\n"));
            if snippet.lines().count() > 10 {
                output.push_str("\n... (truncated)");
            }
            output.push_str("\n```\n\n");
        }

        if results.is_empty() {
            output.push_str("No results found.\n");
        }

        Ok(output)
    }

    // =========================================================================
    // Phase 6: Advanced Features
    // =========================================================================

    /// Get incremental indexing status
    pub async fn get_incremental_status(&self, repo_name: &str) -> Result<String> {
        let repo_name = self.resolve_repo(repo_name)?;
        let repo_path = PathBuf::from(&repo_name);

        let mut output = String::new();
        output.push_str(&format!("# Incremental Index Status: {}\n\n", repo_name));

        // Count files and symbols
        let symbol_count = self.symbols.get(&repo_name).map(|s| s.len()).unwrap_or(0);

        let file_count = self.file_cache.len();

        output.push_str("## Index Statistics\n\n");
        output.push_str(&format!("- **Repository**: {}\n", repo_path.display()));
        output.push_str(&format!("- **Indexed Symbols**: {}\n", symbol_count));
        output.push_str(&format!("- **Cached Files**: {}\n", file_count));

        // Check for persisted index
        if let Some(ref store) = self.index_store {
            let index_file = store.store_path(&repo_path);
            if index_file.exists() {
                if let Ok(metadata) = std::fs::metadata(&index_file) {
                    output.push_str(&format!(
                        "- **Index File Size**: {}\n",
                        format_size(metadata.len())
                    ));
                    if let Ok(modified) = metadata.modified() {
                        if let Ok(duration) = modified.elapsed() {
                            let mins = duration.as_secs() / 60;
                            output.push_str(&format!("- **Last Updated**: {} minutes ago\n", mins));
                        }
                    }
                }
            } else {
                output.push_str("- **Index File**: Not persisted\n");
            }
        }

        // Symbol breakdown by kind
        if let Some(symbols) = self.symbols.get(&repo_name) {
            output.push_str("\n## Symbol Breakdown\n\n");
            let mut by_kind: std::collections::HashMap<crate::symbols::SymbolKind, usize> =
                std::collections::HashMap::new();
            for s in symbols.iter() {
                *by_kind.entry(s.kind.clone()).or_insert(0) += 1;
            }

            let mut counts: Vec<_> = by_kind.into_iter().collect();
            counts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));

            for (kind, count) in counts {
                output.push_str(&format!("- {:?}: {}\n", kind, count));
            }
        }

        Ok(output)
    }

    /// Find all usages of a symbol
    pub async fn find_symbol_usages(
        &self,
        repo_name: &str,
        symbol_name: &str,
        include_imports: bool,
        exclude_tests: Option<bool>,
    ) -> Result<String> {
        use crate::extract::is_test_file;

        let repo_name = self.resolve_repo(repo_name)?;
        let repo_path = PathBuf::from(&repo_name);
        let exclude_tests = exclude_tests.unwrap_or(false); // Default false for symbol search
        let symbols = self
            .symbols
            .get(&repo_name)
            .map(|s| s.clone())
            .unwrap_or_default();

        let mut usages: Vec<(String, usize, String)> = Vec::new();
        let mut definitions: Vec<(String, usize, String)> = Vec::new();

        // Find definitions
        for symbol in &symbols {
            if symbol.name == symbol_name {
                if exclude_tests && is_test_file(&symbol.file_path) {
                    continue;
                }
                definitions.push((
                    symbol.file_path.clone(),
                    symbol.start_line,
                    format!("{:?} definition", symbol.kind),
                ));
            }
        }

        // Search for usages in files
        for entry in self.file_cache.iter() {
            let path = entry.key();
            let content = entry.value();

            if !path.starts_with(&repo_path) {
                continue;
            }

            let rel_path = path
                .strip_prefix(&repo_path)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| path.to_string_lossy().to_string());

            // Skip test files if exclude_tests is enabled
            if exclude_tests && is_test_file(&rel_path) {
                continue;
            }

            for (line_num, line) in content.lines().enumerate() {
                let is_import = line.contains("import ")
                    || line.contains("use ")
                    || line.contains("from ")
                    || line.contains("require(");

                if !include_imports && is_import {
                    continue;
                }

                if line.contains(symbol_name) && crate::dfg::contains_word(line, symbol_name) {
                    let context = if is_import { "import" } else { "usage" };
                    usages.push((rel_path.clone(), line_num + 1, context.to_string()));
                }
            }
        }

        // Sources the compile_commands.json coverage filter dropped are absent
        // from the file cache, so the scan above never sees their lines; a
        // header-only answer would read as exhaustive. Grep the dropped files
        // too and label their hits as not indexed.
        let mut dropped_hits: std::collections::HashSet<(String, usize)> =
            std::collections::HashSet::new();
        if let Some(dropped) = self.compile_commands_filtered_files.get(&repo_name) {
            let mut files: Vec<PathBuf> = dropped.iter().cloned().collect();
            files.sort();
            for abs in files {
                let Ok(content) = std::fs::read_to_string(&abs) else {
                    continue;
                };
                let rel_path = abs
                    .strip_prefix(&repo_path)
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_else(|_| abs.to_string_lossy().to_string());
                if exclude_tests && is_test_file(&rel_path) {
                    continue;
                }
                for (line_num, line) in content.lines().enumerate() {
                    let is_import = line.contains("import ")
                        || line.contains("use ")
                        || line.contains("from ")
                        || line.contains("require(");
                    if !include_imports && is_import {
                        continue;
                    }
                    if line.contains(symbol_name)
                        && crate::dfg::contains_word(line, symbol_name)
                    {
                        usages.push((
                            rel_path.clone(),
                            line_num + 1,
                            "usage (file not indexed: dropped by the compile_commands.json filter)"
                                .to_string(),
                        ));
                        dropped_hits.insert((rel_path.clone(), line_num + 1));
                    }
                }
            }
        }

        // Query all enabled semantic backends to cross-validate textual hits.
        // Neither source alone is trusted (grep over-reports, a cold backend
        // under-reports), so results are labelled, not replaced.
        let backend_refs = self
            .refs_for_symbol(&repo_name, symbol_name, &repo_path, &symbols)
            .await;

        let mut output = String::new();
        output.push_str(&format!("# Symbol Usages: '{}'\n\n", symbol_name));

        // A file name is not a symbol; the substring match below still finds
        // #include / mention sites, so return them but say what happened rather
        // than let the caller read a filename query as a real symbol lookup.
        if is_filename_like(symbol_name) {
            output.push_str(
                "> Note: this looks like a file name, not a symbol. The results below are \
                 lines that mention it (e.g. `#include` sites). For a broader text search, \
                 use search_code.\n\n",
            );
        }

        if !definitions.is_empty() {
            output.push_str("## Definitions\n\n");
            for (file, line, kind) in &definitions {
                output.push_str(&format!("- `{}:{}` ({})\n", file, line, kind));
            }
            output.push('\n');
        }

        if let Some(backends) = &backend_refs {
            // Build a per-backend key set for fast membership tests
            let mut backend_keys: HashMap<String, std::collections::HashSet<(String, usize)>> =
                HashMap::new();
            for (label, refs) in backends {
                let keys = refs.iter().map(|(f, l, _)| (f.clone(), *l)).collect();
                backend_keys.insert(label.clone(), keys);
            }

            let grep_keys: std::collections::HashSet<(String, usize)> = usages
                .iter()
                .map(|(file, line, _)| (file.clone(), *line))
                .collect();

            // Union of all backend key sets — any semantic backend confirming a
            // textual hit marks it "confirmed"
            let all_semantic_keys: std::collections::HashSet<(String, usize)> = backend_keys
                .values()
                .flat_map(|s| s.iter().cloned())
                .collect();

            let mut rows: Vec<(String, usize, String)> = Vec::new();
            for (file, line, _) in &usages {
                let label = if dropped_hits.contains(&(file.clone(), *line)) {
                    "not indexed (dropped source)".to_string()
                } else if all_semantic_keys.contains(&(file.clone(), *line)) {
                    "confirmed".to_string()
                } else {
                    "syntactic-only".to_string()
                };
                rows.push((file.clone(), *line, label));
            }

            // Hits found by a backend but not by text search
            for (blabel, refs) in backends {
                for (file, line, _) in refs {
                    if !grep_keys.contains(&(file.clone(), *line)) {
                        rows.push((file.clone(), *line, format!("{}-only", blabel)));
                    }
                }
            }

            rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            rows.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

            if rows.is_empty() {
                output.push_str("## Usages\n\nNo usages found.\n");
            } else {
                let confirmed = rows.iter().filter(|r| r.2 == "confirmed").count();
                let syntactic = rows.iter().filter(|r| r.2 == "syntactic-only").count();
                let not_indexed = rows
                    .iter()
                    .filter(|r| r.2 == "not indexed (dropped source)")
                    .count();
                let backend_only = rows.len() - confirmed - syntactic - not_indexed;

                // Build a sorted, deduplicated list of active backend labels
                let mut active: Vec<&str> = backends.keys().map(String::as_str).collect();
                active.sort_unstable();
                let active_str = active.join(", ");

                output.push_str(&format!(
                    "## Usages ({} total — cross-validated by: {})\n\n",
                    rows.len(),
                    active_str
                ));
                output.push_str(&format!(
                    "*{} confirmed, {} syntactic-only (no backend confirmed — possible \
                     false match or unindexed TU), {} backend-only (backend found, \
                     text search missed), {} in sources the compile_commands.json \
                     filter dropped (not indexed)*\n\n",
                    confirmed, syntactic, backend_only, not_indexed
                ));
                output.push_str("| File | Line | Source |\n");
                output.push_str("|------|------|--------|\n");
                for (file, line, label) in rows.iter().take(50) {
                    output.push_str(&format!("| {} | {} | {} |\n", file, line, label));
                }
                if rows.len() > 50 {
                    output.push_str(&format!("\n*... and {} more*\n", rows.len() - 50));
                }
            }
        } else if usages.is_empty() {
            output.push_str("## Usages\n\nNo usages found.\n");
        } else {
            output.push_str(&format!("## Usages ({} found)\n\n", usages.len()));
            output.push_str("| File | Line | Context |\n");
            output.push_str("|------|------|--------|\n");

            for (file, line, context) in usages.iter().take(50) {
                output.push_str(&format!("| {} | {} | {} |\n", file, line, context));
            }

            if usages.len() > 50 {
                output.push_str(&format!("\n*... and {} more*\n", usages.len() - 50));
            }
        }

        Ok(output)
    }

    /// Get export map for a file
    pub async fn get_export_map(&self, repo_name: &str, path: &str) -> Result<String> {
        let repo_name = self.resolve_repo(repo_name)?;
        let repo_path = PathBuf::from(&repo_name);
        let file_path = validate_path(&repo_path, path)?;

        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;

        let symbols = self
            .symbols
            .get(&repo_name)
            .map(|s| s.clone())
            .unwrap_or_default();

        // Find symbols defined in this file
        let file_symbols: Vec<_> = symbols.iter().filter(|s| s.file_path == path).collect();

        let mut output = String::new();
        output.push_str(&format!("# Export Map: {}\n\n", path));

        if file_symbols.is_empty() {
            output.push_str("No exported symbols found.\n");
        } else {
            // Get all symbols - we can't determine visibility without AST info
            let mut public_symbols: Vec<_> = file_symbols.iter().collect();
            public_symbols.sort_by_key(|symbol| symbol.start_line);

            output.push_str("## Exported Symbols\n\n");
            output.push_str("| Name | Kind | Line | Signature |\n");
            output.push_str("|------|------|------|----------|\n");

            for symbol in public_symbols {
                let sig = symbol.signature.as_deref().unwrap_or("-");
                output.push_str(&format!(
                    "| `{}` | {:?} | {} | {} |\n",
                    symbol.name,
                    symbol.kind,
                    symbol.start_line,
                    response_budget::truncate_on_char_boundary(sig, 50)
                ));
            }

            // Detect export statements in the file
            let export_lines: Vec<_> = content
                .lines()
                .enumerate()
                .filter(|(_, line)| {
                    let trimmed = line.trim();
                    trimmed.starts_with("export ")
                        || trimmed.starts_with("pub ")
                        || trimmed.starts_with("module.exports")
                        || trimmed.starts_with("__all__")
                })
                .collect();

            if !export_lines.is_empty() {
                output.push_str("\n## Export Statements\n\n");
                for (line_num, line) in export_lines {
                    output.push_str(&format!(
                        "- Line {}: `{}`\n",
                        line_num + 1,
                        line.trim().chars().take(80).collect::<String>()
                    ));
                }
            }
        }

        Ok(output)
    }

    // ========================================================================
    // Graph Visualization Helper Methods
    // ========================================================================

    /// Get call graph data for visualization
    /// Returns a reference to the call graph for the given repository
    pub fn get_call_graph_for_viz(
        &self,
        repo: &str,
    ) -> Result<dashmap::mapref::one::Ref<'_, String, CallGraph>> {
        if !self.options.call_graph_enabled {
            return Err(anyhow!(
                "Call graph not enabled. Start with --call-graph flag."
            ));
        }

        // Find the repo
        let repo_name = if repo.is_empty() {
            // Use first available repo
            self.call_graphs
                .iter()
                .next()
                .map(|e| e.key().clone())
                .ok_or_else(|| anyhow!("No repositories indexed with call graphs"))?
        } else {
            repo.to_string()
        };

        self.call_graphs
            .get(&repo_name)
            .ok_or_else(|| anyhow!("Call graph not found for repository: {}", repo_name))
    }

    /// Get a code excerpt for visualization (simplified version for graph tooltips)
    pub async fn get_excerpt_for_viz(
        &self,
        repo: &str,
        path: &str,
        center_line: usize,
        context: usize,
    ) -> Result<String> {
        let repo_path = PathBuf::from(self.resolve_repo(repo)?);
        let file_path = validate_path(&repo_path, path)?;

        let content = std::fs::read_to_string(&file_path).context("Failed to read file")?;

        let lines: Vec<&str> = content.lines().collect();
        let start = center_line.saturating_sub(context + 1);
        let end = (center_line + context).min(lines.len());

        let excerpt: String = lines[start..end]
            .iter()
            .enumerate()
            .map(|(i, line)| format!("{:4} | {}", start + i + 1, line))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(excerpt)
    }

    /// Get import graph data for visualization
    ///
    /// Uses the cached symbol and file data instead of re-walking the filesystem.
    ///
    /// # Arguments
    /// * `repo` - Repository name
    /// * `max_nodes` - Maximum number of file nodes to include (early exit)
    ///
    /// # Errors
    /// Returns an error if the repository is not indexed
    pub async fn get_import_graph_for_viz(
        &self,
        repo: &str,
        max_nodes: usize,
    ) -> Result<crate::tool_handlers::graph::ImportGraphData> {
        use std::collections::HashMap;

        let repo = self.resolve_repo(repo)?;
        let repo_path = PathBuf::from(&repo);

        // Use cached symbols to get unique file paths (same approach as get_import_graph)
        let symbols = self
            .symbols
            .get(&repo)
            .map(|s| s.clone())
            .unwrap_or_default();

        let unique_files: std::collections::HashSet<_> =
            symbols.iter().map(|s| s.file_path.clone()).collect();

        let mut files: HashMap<String, Vec<String>> = HashMap::new();
        let mut node_count = 0;

        for rel_path in unique_files {
            if node_count >= max_nodes {
                break;
            }

            // Try the file_cache first, fall back to disk read
            let abs_path = repo_path.join(&rel_path);
            let content = if let Some(cached) = self.file_cache.get(&abs_path) {
                cached.clone()
            } else if let Ok(content) = std::fs::read_to_string(&abs_path) {
                std::sync::Arc::new(content)
            } else {
                continue;
            };

            let imports = parse_imports_from_content(&content, &rel_path);
            let import_paths: Vec<String> = imports.iter().map(|i| i.import_path.clone()).collect();

            if !import_paths.is_empty() {
                node_count += 1 + import_paths.len(); // source file + targets
                files.insert(rel_path, import_paths);
            }
        }

        let cycles: Vec<Vec<String>> = Vec::new();

        Ok(crate::tool_handlers::graph::ImportGraphData { files, cycles })
    }

    /// Get symbol graph data for visualization
    ///
    /// Iterates the file cache directly to find references instead of round-tripping
    /// through the markdown-formatted `find_references` output.
    ///
    /// # Arguments
    /// * `repo` - Repository name
    /// * `symbol_name` - Symbol to find references for
    /// * `max_nodes` - Maximum number of reference nodes to include
    ///
    /// # Errors
    /// Returns an error if the repository is not indexed or the symbol is not found
    pub async fn get_symbol_graph_for_viz(
        &self,
        repo: &str,
        symbol_name: &str,
        max_nodes: usize,
    ) -> Result<crate::tool_handlers::graph::SymbolGraphData> {
        let repo = self.resolve_repo(repo)?;
        // Find the symbol definition
        let symbols = self
            .symbols
            .get(&repo)
            .ok_or_else(|| anyhow!("Repository not indexed: {}", repo))?;

        let target_symbol = symbols
            .iter()
            .find(|s| s.name == symbol_name || s.name.ends_with(&format!("::{}", symbol_name)))
            .ok_or_else(|| anyhow!("Symbol not found: {}", symbol_name))?;

        let definition = crate::tool_handlers::graph::SymbolDefinition {
            id: target_symbol.name.clone(),
            kind: format!("{:?}", target_symbol.kind).to_lowercase(),
            file_path: target_symbol.file_path.clone(),
            line: target_symbol.start_line,
        };

        // Iterate file_cache directly to find references (same logic as text_search_references)
        let repo_path = PathBuf::from(&repo);
        let mut references = Vec::new();

        // Reserve one node for the definition itself
        let max_refs = max_nodes.saturating_sub(1);

        for entry in self.file_cache.iter() {
            if references.len() >= max_refs {
                break;
            }

            let file_path = entry.key();
            if !file_path.starts_with(&repo_path) {
                continue;
            }

            let rel_path = file_path
                .strip_prefix(&repo_path)
                .unwrap_or(file_path)
                .to_string_lossy()
                .to_string();

            let content = entry.value();
            for (line_num, line) in content.lines().enumerate() {
                if references.len() >= max_refs {
                    break;
                }
                if line.contains(symbol_name) {
                    references.push(crate::tool_handlers::graph::SymbolReference {
                        file_path: rel_path.clone(),
                        line: line_num + 1,
                    });
                }
            }
        }

        Ok(crate::tool_handlers::graph::SymbolGraphData {
            definition,
            references,
        })
    }

    /// Get control flow graph data for visualization
    ///
    /// Uses the real `cfg::analyze_function` builder to produce actual basic blocks
    /// and control flow edges instead of a single-block stub.
    ///
    /// # Arguments
    /// * `repo` - Repository name
    /// * `function` - Function name to analyze
    ///
    /// # Errors
    /// Returns an error if the repository, function, or file is not found, or if parsing fails
    pub async fn get_cfg_for_viz(
        &self,
        repo: &str,
        function: &str,
    ) -> Result<crate::tool_handlers::graph::CfgData> {
        let repo = self.resolve_repo(repo)?;
        let repo_meta = self
            .repos
            .get(&repo)
            .ok_or_else(|| anyhow!("Repository '{}' not found", repo))?;

        // Find the function in symbols
        let symbols = self
            .symbols
            .get(&repo)
            .ok_or_else(|| anyhow!("No symbols for repository: {}", repo))?;

        let func_symbol = symbols
            .iter()
            .find(|s| s.name == function || s.name.ends_with(&format!("::{}", function)))
            .ok_or_else(|| anyhow!("Function not found: {}", function))?;

        let full_path = validate_path(&repo_meta.path, &func_symbol.file_path)?;
        let content = std::fs::read_to_string(&full_path)?;

        // Parse the file with tree-sitter (same approach as get_control_flow)
        let parsed = self.parser.parse_file(&full_path, &content)?;
        let tree = parsed
            .tree
            .as_ref()
            .ok_or_else(|| anyhow!("Failed to parse file"))?;

        // Build CFGs for all functions in the file
        let cfgs = cfg::analyze_function(tree, &content, &func_symbol.file_path)?;

        // Find the requested function's CFG
        let cfg_result = cfgs
            .iter()
            .find(|c| c.function_name == function || c.function_name == func_symbol.name);

        let cfg_result = match cfg_result {
            Some(c) => c,
            None => {
                // Fallback: try partial match
                cfgs.iter()
                    .find(|c| {
                        c.function_name.ends_with(&format!("::{}", function))
                            || function.ends_with(&format!("::{}", c.function_name))
                            || c.function_name.contains(function)
                    })
                    .ok_or_else(|| {
                        let available: Vec<_> =
                            cfgs.iter().map(|c| c.function_name.as_str()).collect();
                        anyhow!(
                            "Function '{}' not found in CFG analysis. Available: {:?}",
                            function,
                            available
                        )
                    })?
            }
        };

        // Convert cfg::BasicBlock → graph::CfgBlock
        let source_lines: Vec<&str> = content.lines().collect();
        let mut blocks = Vec::new();
        for (id, block) in &cfg_result.blocks {
            let block_type = if block.is_entry {
                "entry"
            } else if block.is_exit {
                "exit"
            } else {
                match &block.terminator {
                    cfg::Terminator::Branch { .. } => "branch",
                    cfg::Terminator::Loop => "loop",
                    cfg::Terminator::Return => "return",
                    cfg::Terminator::Unreachable => "unreachable",
                    _ => "basic",
                }
            };

            // Extract code from source lines
            let start_idx = block.start_line.saturating_sub(1);
            let end_idx = block.end_line.min(source_lines.len());
            let code = if start_idx < end_idx {
                source_lines[start_idx..end_idx].join("\n")
            } else {
                block.label.clone()
            };

            blocks.push(crate::tool_handlers::graph::CfgBlock {
                id: format!("block_{}", id),
                label: block.label.clone(),
                block_type: block_type.to_string(),
                start_line: block.start_line,
                code,
            });
        }

        // Convert cfg::CfgEdge → graph::CfgEdge
        let mut edges = Vec::new();
        for edge in &cfg_result.edges {
            let (edge_type, condition, is_back_edge) = match &edge.kind {
                cfg::EdgeKind::TrueBranch => ("branch", Some("true".to_string()), None),
                cfg::EdgeKind::FalseBranch => ("branch", Some("false".to_string()), None),
                cfg::EdgeKind::LoopBack => ("loop_back", None, Some(true)),
                cfg::EdgeKind::LoopExit => ("loop_exit", None, None),
                cfg::EdgeKind::FallThrough => ("fallthrough", None, None),
                cfg::EdgeKind::Jump => ("jump", None, None),
                cfg::EdgeKind::Exception => ("exception", None, None),
            };

            edges.push(crate::tool_handlers::graph::CfgEdge {
                from: format!("block_{}", edge.from),
                to: format!("block_{}", edge.to),
                edge_type: edge_type.to_string(),
                condition,
                is_back_edge,
            });
        }

        Ok(crate::tool_handlers::graph::CfgData {
            file_path: func_symbol.file_path.clone(),
            blocks,
            edges,
        })
    }
}

/// Minimum C/C++ source files for a repo to be treated as a compile-commands
/// build. Below this, a missing compile_commands.json is assumed intentional
/// (e.g. a plain-Makefile project) rather than an error worth filtering or
/// warning for.
const COMPILE_COMMANDS_MIN_CXX_SOURCES: usize = 5;

/// Default minimum percent of a repo's C sources that compile_commands.json must
/// cover to be trusted as the index filter (per-repo overridable via
/// `compile_commands_min_coverage_pct`). Below this the manifest is treated as
/// stale/partial and ignored so a one-off `bear` capture of a single TU cannot
/// silently gut the index.
const COMPILE_COMMANDS_DEFAULT_MIN_COVERAGE_PCT: usize = 25;

fn is_c_source_ext(ext: &str) -> bool {
    matches!(ext, "c" | "cpp" | "cc" | "cxx" | "c++" | "C" | "S" | "s")
}

/// True when `repo_path`'s GTAGS database is older than the newest indexed
/// C/C++ source. A stale database reports drifted line numbers that the
/// line-window symbol merge cannot pair, silently dropping gtags confirmation.
fn gtags_database_stale(repo_path: &Path, files: &[PathBuf]) -> bool {
    let gtags_mtime = match std::fs::metadata(gtags_file_path(repo_path)).and_then(|m| m.modified())
    {
        Ok(mtime) => mtime,
        Err(_) => return false,
    };
    files.iter().any(|file| {
        let is_cxx = file
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| is_c_source_ext(e) || is_c_header_ext(e));
        is_cxx
            && std::fs::metadata(file)
                .and_then(|m| m.modified())
                .map(|mtime| mtime > gtags_mtime)
                .unwrap_or(false)
    })
}

/// sha256 hex of file content, matching the `content_hash` persisted in
/// `FileMetadata`, so a rebuild can tell whether a file changed since last index.
fn content_sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn is_c_header_ext(ext: &str) -> bool {
    matches!(ext, "h" | "hpp" | "hh" | "hxx" | "h++")
}

/// Abbreviate a commit hash for display. Hex is ASCII, so the byte cut is safe.
fn short_hash(hash: &str) -> &str {
    &hash[..hash.len().min(8)]
}

fn load_compile_commands_filter(
    repo_root: &Path,
    json_paths: &[&Path],
) -> std::collections::HashSet<PathBuf> {
    let mut result = std::collections::HashSet::new();
    let mut any_loaded = false;

    for json_path in json_paths {
        let full_path = if json_path.is_absolute() {
            json_path.to_path_buf()
        } else {
            repo_root.join(json_path)
        };

        let (arr, json_parent) = match read_compile_commands(&full_path) {
            Some(loaded) => loaded,
            None => continue,
        };

        let count_before = result.len();
        let mut unresolved = 0usize;
        for entry in arr.iter() {
            let file_str = match entry.get("file").and_then(|f| f.as_str()) {
                Some(s) => s,
                None => continue,
            };
            let directory: Option<&Path> = entry
                .get("directory")
                .and_then(|d| d.as_str())
                .map(Path::new);
            match resolve_compile_command_file(file_str, directory, json_parent.as_deref()) {
                Some(canonical) => {
                    result.insert(canonical);
                }
                None => {
                    unresolved += 1;
                }
            }
        }
        if unresolved > 0 {
            warn!(
                "compile_commands.json at {:?}: {} entries with unresolvable paths",
                full_path, unresolved
            );
        }
        info!(
            "Loaded {} compiled files from {:?}",
            result.len() - count_before,
            full_path
        );
        any_loaded = true;
    }

    if !any_loaded {
        warn!(
            "No compile_commands.json found in {:?} (tried: {:?})",
            repo_root, json_paths
        );
    }

    result
}

/// Read a compile_commands.json into its entries plus the JSON's containing
/// directory — the fallback base for the relative paths inside it. None when
/// the file is absent, unparsable, or not a JSON array.
fn read_compile_commands(full_path: &Path) -> Option<(Vec<serde_json::Value>, Option<PathBuf>)> {
    let content = std::fs::read_to_string(full_path).ok()?;

    let parsed: serde_json::Value = match serde_json::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            warn!(
                "Failed to parse compile_commands.json at {:?}: {}",
                full_path, e
            );
            return None;
        }
    };

    let arr = match parsed {
        serde_json::Value::Array(entries) => entries,
        _ => {
            warn!(
                "compile_commands.json at {:?} is not a JSON array",
                full_path
            );
            return None;
        }
    };

    // A present-but-empty compile_commands.json (e.g. `[]`) parses fine yet,
    // under --use-compile-commands, silently filters out every C/C++ source
    // file, leaving only headers indexed. Surface it loudly.
    if arr.is_empty() {
        warn!(
            "compile_commands.json at {:?} exists but has 0 entries ({} bytes); \
             with --use-compile-commands all C/C++ source files will be skipped \
             (headers still indexed). Regenerate it or drop --use-compile-commands.",
            full_path,
            content.len()
        );
    }

    Some((arr, full_path.parent().map(Path::to_path_buf)))
}

/// Include search directories named by a repo's compile_commands.json, in the
/// order the manifest lists them. Only directories inside the repo are kept —
/// nothing outside it can hold a file `--index-filter` dropped.
fn compile_commands_include_dirs(repo_root: &Path, json_paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();

    for json_path in json_paths {
        let (entries, json_parent) = match read_compile_commands(json_path) {
            Some(loaded) => loaded,
            None => continue,
        };
        for entry in &entries {
            let base = entry
                .get("directory")
                .and_then(|d| d.as_str())
                .map(PathBuf::from)
                .or_else(|| json_parent.clone())
                .unwrap_or_else(|| repo_root.to_path_buf());
            for dir in entry_include_dirs(entry) {
                let abs = normalize_lexically(&base.join(dir));
                if abs.starts_with(repo_root) && !dirs.contains(&abs) {
                    dirs.push(abs);
                }
            }
        }
    }

    dirs
}

/// The include-directory arguments of one compile_commands entry, in both the
/// separate (`-I dir`) and joined (`-Idir`) spellings.
fn entry_include_dirs(entry: &serde_json::Value) -> Vec<String> {
    const INCLUDE_FLAGS: [&str; 3] = ["-I", "-isystem", "-iquote"];

    let args: Vec<String> = match entry.get("arguments").and_then(|a| a.as_array()) {
        Some(list) => list
            .iter()
            .filter_map(|arg| arg.as_str())
            .map(str::to_owned)
            .collect(),
        None => entry
            .get("command")
            .and_then(|command| command.as_str())
            .map(|command| command.split_whitespace().map(str::to_owned).collect())
            .unwrap_or_default(),
    };

    let mut dirs = Vec::new();
    let mut flag_awaiting_dir = false;
    for arg in args {
        if flag_awaiting_dir {
            dirs.push(arg);
            flag_awaiting_dir = false;
            continue;
        }
        match INCLUDE_FLAGS.iter().find(|flag| arg.starts_with(**flag)) {
            Some(flag) if arg.len() == flag.len() => flag_awaiting_dir = true,
            Some(flag) => dirs.push(arg[flag.len()..].to_string()),
            None => {}
        }
    }

    dirs
}

/// Threads a background definition-map build may use: half the machine, so the
/// build finishes in reasonable time while the other half stays free for the
/// queries the repo is meanwhile serving.
fn definition_build_threads() -> usize {
    std::thread::available_parallelism()
        .map(|cores| (cores.get() / 2).max(1))
        .unwrap_or(1)
}

/// Parse every file of a repo and record what each one defines.
///
/// Runs as its own task so the repo stays serviceable throughout. Cancellation
/// takes effect between batches; because the map is published only by the final
/// commit, an aborted build leaves the repo with no map rather than half of one.
async fn build_definition_map(
    store: Arc<crate::persist::IndexStore>,
    parser: Arc<LanguageParser>,
    repo_path: PathBuf,
    repo_name: String,
    mut files: Vec<PathBuf>,
) -> bool {
    let started = std::time::Instant::now();

    // An existing map under the current rules is refreshed file by file; only
    // absent or rule-mismatched maps are rebuilt whole.
    let refreshing = store.definition_stats(&repo_path).is_some();
    let stamps = if refreshing {
        match store.definition_file_stamps(&repo_path) {
            Ok(stamps) => stamps,
            Err(e) => {
                warn!(
                    "definition map: cannot read stamps for {}: {}",
                    repo_name, e
                );
                return false;
            }
        }
    } else {
        HashMap::new()
    };

    // Stat every file the walker listed: unchanged ones need no read, no parse
    // and no write. Whatever the map still holds but the walk did not list has
    // gone from the tree and must come out.
    let mut removed: Vec<String> = Vec::new();
    if refreshing {
        let mut seen: std::collections::HashSet<String> =
            std::collections::HashSet::with_capacity(files.len());
        files.retain(|file| {
            let relative = file
                .strip_prefix(&repo_path)
                .unwrap_or(file)
                .to_string_lossy()
                .to_string();
            let current = crate::persist::file_stamp(file);
            let unchanged = matches!((current, stamps.get(&relative)), (Some(now), Some(before)) if now == *before);
            seen.insert(relative);
            !unchanged
        });
        removed.extend(
            stamps
                .keys()
                .filter(|relative| !seen.contains(*relative))
                .cloned(),
        );

        if files.is_empty() && removed.is_empty() {
            debug!("definition map for {} is up to date", repo_name);
            return false;
        }
        info!(
            "definition map: refreshing {} changed and {} removed file(s) for {}",
            files.len(),
            removed.len(),
            repo_name
        );
    }

    let mut writer = match if refreshing {
        store.open_definitions(&repo_path)
    } else {
        store.begin_definitions(&repo_path)
    } {
        Ok(writer) => writer,
        Err(e) => {
            warn!(
                "definition map: cannot start build for {}: {:#}",
                repo_name, e
            );
            return false;
        }
    };

    for relative in &removed {
        if let Err(e) = writer.remove_file(relative) {
            warn!("definition map: retract failed for {}: {}", repo_name, e);
            return false;
        }
    }
    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(definition_build_threads())
        .build()
    {
        Ok(pool) => Arc::new(pool),
        Err(e) => {
            warn!("definition map: no thread pool for {}: {}", repo_name, e);
            return false;
        }
    };

    // Sorted so progress reporting walks the tree in a predictable order.
    files.sort();
    let total = files.len();
    if !refreshing {
        info!(
            "definition map: building for {} from {} file(s)",
            repo_name, total
        );
    }

    let mut done = 0usize;
    let mut next_report = DEFINITION_BUILD_PROGRESS_FILES;
    for chunk in files.chunks(DEFINITION_BUILD_CHUNK_FILES) {
        let batch: Vec<PathBuf> = chunk.to_vec();
        let batch_len = batch.len();
        let parser = Arc::clone(&parser);
        let pool = Arc::clone(&pool);
        let root = repo_path.clone();

        // Parsing is CPU work: it belongs on the bounded pool via a blocking
        // thread, not on the runtime's workers. This await is also the point at
        // which an abort stops the build.
        let parsed = tokio::task::spawn_blocking(move || {
            pool.install(|| {
                batch
                    .par_iter()
                    .filter_map(|file| {
                        let stamp = crate::persist::file_stamp(file)?;
                        let content = std::fs::read_to_string(file).unwrap_or_default();
                        let definitions =
                            parser.definition_names(file, &content).unwrap_or_default();
                        let relative = file
                            .strip_prefix(&root)
                            .unwrap_or(file)
                            .to_string_lossy()
                            .to_string();
                        Some((relative, definitions, stamp))
                    })
                    .collect::<Vec<_>>()
            })
        })
        .await;

        let parsed = match parsed {
            Ok(parsed) => parsed,
            Err(e) => {
                warn!("definition map: build for {} stopped: {}", repo_name, e);
                return false;
            }
        };
        for (relative, definitions, stamp) in parsed {
            let written = if refreshing {
                writer.replace_file(&relative, &definitions, stamp)
            } else {
                writer.add_file(&relative, &definitions, stamp)
            };
            if let Err(e) = written {
                warn!("definition map: write failed for {}: {}", repo_name, e);
                return false;
            }
        }

        done += batch_len;
        if !refreshing && done >= next_report {
            info!(
                "definition map: {}/{} file(s) for {}",
                done, total, repo_name
            );
            next_report += DEFINITION_BUILD_PROGRESS_FILES;
        }
    }

    match writer.commit() {
        Ok(stats) => {
            info!(
                "definition map: {} definition(s) from {} file(s) in {:?} for {} \
                 ({} file(s) {})",
                stats.definitions,
                stats.files,
                started.elapsed(),
                repo_name,
                total,
                if refreshing { "refreshed" } else { "parsed" }
            );
            true
        }
        Err(e) => {
            warn!("definition map: commit failed for {}: {}", repo_name, e);
            false
        }
    }
}

/// Which rule first named a pulled-in file. A file both rules name is
/// attributed to the include resolver, which runs first, so the per-source
/// counts sum to the total rather than double-counting the overlap.
#[derive(Clone, Copy)]
enum PullInSource {
    Include,
    Gtags,
    Store,
}

/// Files `pull_in_referenced_files` accepted, with the per-source counts the
/// log needs. Counted after the `repo_files`/`in_base` filter, so a candidate
/// that is dropped there is not reported as pulled in.
#[derive(Default)]
struct PulledInFiles {
    files: Vec<PathBuf>,
    from_includes: usize,
    from_gtags: usize,
    from_store: usize,
}

/// Names the in-scope files reference but none of them defines — what both
/// gtags and the definition map are asked to locate.
fn unresolved_callee_names(base: &[(PathBuf, String, crate::parser::ParsedFile)]) -> Vec<String> {
    let defined: std::collections::HashSet<&str> = base
        .iter()
        .flat_map(|(_, _, parsed)| parsed.symbols.iter().map(|s| s.name.as_str()))
        .collect();
    let mut names: Vec<String> = base
        .par_iter()
        .filter_map(|(_, content, parsed)| {
            parsed
                .tree
                .as_ref()
                .map(|tree| CallGraph::referenced_callee_names(content, tree))
        })
        .flatten()
        .filter(|name| !defined.contains(name.as_str()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Resolve an `#include` target to a file the repo walker listed: relative to
/// the including file first (the quoted form's own rule), then to the repo
/// root, then through each compile_commands include directory.
///
/// A repo whose build ships no compile_commands.json has none of those spell
/// out `<linux/io_uring/cmd.h>`, so the last resort is the single repo file
/// whose path ends with the target. Several matches resolve to nothing rather
/// than to a guess.
fn resolve_include_target(
    target: &str,
    source_dir: &Path,
    repo_root: &Path,
    include_dirs: &[PathBuf],
    repo_files: &std::collections::HashSet<PathBuf>,
    by_name: &HashMap<&std::ffi::OsStr, Vec<&PathBuf>>,
) -> Option<PathBuf> {
    let target_path = Path::new(target);
    if target.is_empty() || target_path.is_absolute() {
        return None;
    }

    let bases = [source_dir, repo_root]
        .into_iter()
        .chain(include_dirs.iter().map(PathBuf::as_path));
    for base in bases {
        let candidate = normalize_lexically(&base.join(target_path));
        if repo_files.contains(&candidate) {
            return Some(candidate);
        }
    }

    let suffix = format!("{}{}", std::path::MAIN_SEPARATOR, target);
    let mut matches = by_name
        .get(target_path.file_name()?)?
        .iter()
        .filter(|file| file.to_string_lossy().ends_with(&suffix));
    match (matches.next(), matches.next()) {
        (Some(only), None) => Some((*only).clone()),
        _ => None,
    }
}

/// Resolve `.` and `..` textually, without touching the filesystem: the result
/// is compared against the walker's listing, which is not canonicalized either.
fn normalize_lexically(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Resolve a compile_commands.json `file` field to a canonical absolute path.
///
/// Per the clang spec, when `file` is relative it must be resolved against
/// the entry's `directory` field. We also fall back to resolving against
/// the JSON's containing directory, which lets us tolerate JSONs generated
/// on another machine where `directory` points at a path that doesn't exist
/// on this filesystem.
fn resolve_compile_command_file(
    file: &str,
    directory: Option<&Path>,
    json_parent: Option<&Path>,
) -> Option<PathBuf> {
    let file_path = Path::new(file);
    if file_path.is_absolute() {
        return file_path.canonicalize().ok();
    }
    if let Some(dir) = directory {
        if let Ok(canonical) = dir.join(file_path).canonicalize() {
            return Some(canonical);
        }
    }
    if let Some(parent) = json_parent {
        if let Ok(canonical) = parent.join(file_path).canonicalize() {
            return Some(canonical);
        }
    }
    None
}

/// A compiled `file_pattern`: one `glob::Pattern` per brace alternative,
/// matching when any alternative matches.
struct FilePattern {
    patterns: Vec<glob::Pattern>,
}

impl FilePattern {
    fn matches(&self, path: &str) -> bool {
        self.patterns.iter().any(|p| p.matches(path))
    }
}

/// Shell-style brace alternation: `a.{rs,toml}` gives `[a.rs, a.toml]`,
/// nested groups included. The glob crate reads `{` as a literal character.
fn expand_braces(pattern: &str) -> std::result::Result<Vec<String>, String> {
    let Some(open) = pattern.find('{') else {
        if pattern.contains('}') {
            return Err("unbalanced '}' in brace alternation".to_string());
        }
        return Ok(vec![pattern.to_string()]);
    };
    let bytes = pattern.as_bytes();
    let mut depth = 0usize;
    let mut close = None;
    let mut splits = Vec::new();
    for (byte_idx, &byte) in bytes.iter().enumerate().skip(open) {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(byte_idx);
                    break;
                }
            }
            b',' if depth == 1 => splits.push(byte_idx),
            _ => {}
        }
    }
    let Some(close) = close else {
        return Err("unbalanced '{' in brace alternation".to_string());
    };
    let prefix = &pattern[..open];
    let suffix = &pattern[close + 1..];
    let mut alternatives = Vec::new();
    let mut start = open + 1;
    for split in splits.into_iter().chain(std::iter::once(close)) {
        alternatives.push(&pattern[start..split]);
        start = split + 1;
    }
    let mut out = Vec::new();
    for alt in alternatives {
        out.extend(expand_braces(&format!("{}{}{}", prefix, alt, suffix))?);
    }
    Ok(out)
}

/// Unescape grep-style backslash escapes in a text-mode search query so a
/// caller can paste a grep pattern and get literal matches: `\\(` becomes
/// `(`, `\\)` becomes `)`, `\\[` becomes `[`, etc. A backslash before any
/// other character is left alone.
fn unescape_grep_pattern(query: &str) -> String {
    let mut result = String::with_capacity(query.len());
    let mut chars = query.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.peek() {
                Some(&next) if "()[]{}.*+?^$|\\".contains(next) => {
                    result.push(chars.next().unwrap());
                }
                _ => result.push(c),
            }
        } else {
            result.push(c);
        }
    }
    result
}

/// The `file_pattern` glob of a find_symbols or search_code call. A bare file
/// name, also one brace alternative, matches at any depth.
fn compile_file_pattern(pattern: &str) -> Result<FilePattern> {
    let invalid = |e: &dyn std::fmt::Display| {
        anyhow!(
            "Invalid file_pattern glob '{}': {} (examples: '**/README.md', 'src/**/*.{{rs,toml}}')",
            pattern,
            e
        )
    };
    let expanded = expand_braces(pattern).map_err(|e| invalid(&e))?;
    let mut patterns = Vec::new();
    for alt in &expanded {
        let bare_name = !alt.contains('/') && !alt.contains(['*', '?', '[']);
        let normalized = if bare_name {
            format!("**/{}", alt)
        } else {
            alt.to_string()
        };
        patterns.push(glob::Pattern::new(&normalized).map_err(|e| invalid(&e))?);
    }
    Ok(FilePattern { patterns })
}

fn compile_include_patterns(patterns: &[String]) -> Vec<glob::Pattern> {
    patterns
        .iter()
        .filter_map(|p| match glob::Pattern::new(p) {
            Ok(pattern) => Some(pattern),
            Err(e) => {
                warn!("Invalid include pattern '{}': {}", p, e);
                None
            }
        })
        .collect()
}

/// Parse imports from file content
fn parse_imports_from_content(content: &str, file_path: &str) -> Vec<crate::incremental::Import> {
    let mut imports = Vec::new();

    for (line_num, line) in content.lines().enumerate() {
        let trimmed = line.trim();

        // JavaScript/TypeScript ES imports
        if trimmed.starts_with("import ") {
            if let Some(from_idx) = trimmed.find(" from ") {
                let path_part = &trimmed[from_idx + 7..];
                let import_path = path_part
                    .trim_matches(|c| c == '\'' || c == '"' || c == ';')
                    .to_string();

                imports.push(crate::incremental::Import {
                    source_file: std::path::PathBuf::from(file_path),
                    import_path,
                    imported_symbols: parse_imported_symbols(&trimmed[7..from_idx]),
                    import_type: crate::incremental::ImportType::EsModule,
                    line: line_num + 1,
                });
            }
        }
        // CommonJS require
        else if trimmed.contains("require(") {
            if let Some(start) = trimmed.find("require(") {
                let after = &trimmed[start + 8..];
                if let Some(end) = after.find(')') {
                    let import_path = after[..end]
                        .trim_matches(|c| c == '\'' || c == '"')
                        .to_string();

                    imports.push(crate::incremental::Import {
                        source_file: std::path::PathBuf::from(file_path),
                        import_path,
                        imported_symbols: parse_commonjs_imported_symbols(&trimmed[..start]),
                        import_type: crate::incremental::ImportType::CommonJs,
                        line: line_num + 1,
                    });
                }
            }
        }
        // Python imports
        else if let Some(stripped) = trimmed.strip_prefix("from ") {
            let (import_path, imported_symbols) = stripped
                .split_once(" import ")
                .map(|(path, symbols)| (path.to_string(), parse_imported_symbols(symbols)))
                .unwrap_or_else(|| (stripped.to_string(), Vec::new()));
            if !import_path.is_empty() {
                imports.push(crate::incremental::Import {
                    source_file: std::path::PathBuf::from(file_path),
                    import_path,
                    imported_symbols,
                    import_type: crate::incremental::ImportType::Python,
                    line: line_num + 1,
                });
            }
        } else if let Some(stripped) = trimmed.strip_prefix("import ") {
            // Handle Go imports separately from Python
            if file_path.ends_with(".go") {
                let import_path = stripped
                    .trim_matches(|c| c == '"' || c == '(' || c == ')')
                    .to_string();

                if !import_path.is_empty() {
                    imports.push(crate::incremental::Import {
                        source_file: std::path::PathBuf::from(file_path),
                        import_path,
                        imported_symbols: vec![],
                        import_type: crate::incremental::ImportType::Go,
                        line: line_num + 1,
                    });
                }
            } else {
                // Python import
                let import_path = stripped.split_whitespace().next().unwrap_or("").to_string();
                if !import_path.is_empty() {
                    imports.push(crate::incremental::Import {
                        source_file: std::path::PathBuf::from(file_path),
                        imported_symbols: parse_imported_symbols(&import_path),
                        import_path,
                        import_type: crate::incremental::ImportType::Python,
                        line: line_num + 1,
                    });
                }
            }
        }
        // Rust use statements
        else if let Some(stripped) = trimmed.strip_prefix("use ") {
            // Extract the full module path, removing the item/group at the end
            // e.g., "use crate::api::client::Client;" → "crate::api::client"
            // e.g., "use crate::api::{foo, bar};" → "crate::api"
            let cleaned = stripped.trim_end_matches(';').trim();

            let import_path = if let Some(brace_idx) = cleaned.find('{') {
                // Group import: take everything before the brace
                cleaned[..brace_idx].trim_end_matches("::").to_string()
            } else {
                // Single import: take all segments (resolver will try
                // progressively shorter paths)
                cleaned.to_string()
            };

            if !import_path.is_empty() {
                let imported_symbols = if let Some(brace_idx) = cleaned.find('{') {
                    parse_imported_symbols(&cleaned[brace_idx..])
                } else {
                    parse_imported_symbols(cleaned.rsplit("::").next().unwrap_or(""))
                };
                imports.push(crate::incremental::Import {
                    source_file: std::path::PathBuf::from(file_path),
                    import_path,
                    imported_symbols,
                    import_type: crate::incremental::ImportType::Rust,
                    line: line_num + 1,
                });
            }
        }
        // C/C++ includes
        else if let Some(stripped) = trimmed.strip_prefix("#include") {
            let import_path = stripped
                .trim()
                .trim_matches(|c| c == '"' || c == '<' || c == '>')
                .to_string();

            imports.push(crate::incremental::Import {
                source_file: std::path::PathBuf::from(file_path),
                import_path,
                imported_symbols: vec![],
                import_type: crate::incremental::ImportType::CppInclude,
                line: line_num + 1,
            });
        }
    }

    imports
}

fn parse_imported_symbols(bindings: &str) -> Vec<crate::incremental::ImportedSymbol> {
    let bindings = bindings.trim().trim_matches(|ch| ch == '{' || ch == '}');
    bindings
        .split(',')
        .filter_map(|binding| {
            let binding = binding.trim();
            if binding.is_empty() || binding == "*" {
                return None;
            }
            let (name, alias) = binding
                .split_once(" as ")
                .map(|(name, alias)| (name.trim(), Some(alias.trim().to_string())))
                .unwrap_or((binding, None));
            Some(crate::incremental::ImportedSymbol {
                name: name.to_string(),
                alias,
                is_default: false,
            })
        })
        .collect()
}

fn parse_commonjs_imported_symbols(prefix: &str) -> Vec<crate::incremental::ImportedSymbol> {
    if let Some(start) = prefix.find('{') {
        if let Some(end) = prefix[start + 1..].find('}') {
            return parse_imported_symbols(&prefix[start + 1..start + 1 + end]);
        }
    }
    prefix
        .rsplit(|ch: char| ch.is_whitespace() || ch == '=')
        .find(|binding| !binding.is_empty())
        .map(parse_imported_symbols)
        .unwrap_or_default()
}

/// Format a vulnerability finding for output
/// Caps for one `get_project_structure` walk. Depth alone does not bound the
/// output: one wide directory is thousands of entries.
struct TreeBudget {
    /// Deepest directory level rendered.
    max_depth: usize,
    /// Entries listed per directory before the elision marker. 0 = unlimited.
    max_entries_per_dir: usize,
    /// Entries the whole walk may emit. 0 = unlimited.
    max_total: usize,
    /// Entries emitted so far.
    emitted: usize,
}

impl TreeBudget {
    fn exhausted(&self) -> bool {
        self.max_total != 0 && self.emitted >= self.max_total
    }
}

/// Render one page of a contributor ranking, with the paging footer when the
/// list was cut.
fn render_contributors(
    contributors: &[(String, usize)],
    window: response_budget::ListWindow,
    output: &mut String,
) {
    let (page, capped) = response_budget::cap(contributors, window, "get_contributors");
    for (name, count) in page {
        output.push_str(&format!("- {} ({} commits)\n", name, count));
    }
    if capped.truncated() {
        output.push('\n');
        output.push_str(&capped.footer());
    }
}

// Helper functions

/// Derive the canonical absolute path string used as the engine's repository
/// key. All repository-keyed maps (`repos`, `symbols`, `git_repos`,
/// `call_graphs`) share this single key derivation so that two repositories
/// with the same basename (e.g. two `linux.git` clones) do not collide.
fn canonical_repo_key(path: &Path) -> Result<String> {
    Ok(path
        .canonicalize()
        .with_context(|| format!("Failed to canonicalize repo path {:?}", path))?
        .to_string_lossy()
        .into_owned())
}

fn expand_path(path: &Path) -> Result<PathBuf> {
    let path_str = path.to_string_lossy();
    if let Some(stripped) = path_str.strip_prefix("~") {
        let home = dirs::home_dir().ok_or_else(|| anyhow!("Cannot find home directory"))?;
        Ok(home.join(path_str.strip_prefix("~/").unwrap_or(stripped)))
    } else {
        Ok(path.to_path_buf())
    }
}

fn path_is_within_repo(path: &Path, repo: &Path) -> bool {
    if path.starts_with(repo) {
        return true;
    }

    let Ok(repo_canonical) = repo.canonicalize() else {
        return false;
    };

    if let Ok(path_canonical) = path.canonicalize() {
        return path_canonical.starts_with(&repo_canonical);
    }

    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(parent_canonical) = parent.canonicalize() else {
        return false;
    };

    parent_canonical.starts_with(repo_canonical)
}

/// Header naming every definition of `function` when the graph holds more than
/// one, so edges gathered from several files cannot read as one definition's own.
/// Empty when the name is unambiguous.
fn ambiguity_note(call_graph: &CallGraph, function: &str) -> String {
    let matches = call_graph.find_all_functions(function);
    if matches.len() < 2 {
        return String::new();
    }
    let named: Vec<String> = matches.iter().map(|key| format!("`{}`", key)).collect();

    format!(
        "> `{}` has {} definitions; the edges of all of them are listed.\n\
         > Defined in: {}.\n\
         > Pass the file-qualified name (e.g. `{}`) for one alone.\n\n",
        function,
        matches.len(),
        named.join(", "),
        matches[0],
    )
}

/// Footnote naming a call graph's unparsed regions, or empty when there are
/// none. Attached to every call-graph-derived answer so a short list reads as
/// possibly incomplete rather than exhaustive.
fn degraded_note(call_graph: &CallGraph) -> String {
    match call_graph.degraded_summary() {
        Some((regions, files)) => format!(
            "> {} region(s) across {} file(s) could not be parsed by tree-sitter \
             (commonly an `if` split across `#if`/`#else`/`#endif`) and are missing \
             from this call graph; the list above may be incomplete.\n\n",
            regions, files
        ),
        None => String::new(),
    }
}

/// The output tag for the edge a workspace row was reached by.
fn walk_edge_tag(kind: WalkEdgeKind) -> &'static str {
    match kind {
        WalkEdgeKind::Intra => "[intra]",
        WalkEdgeKind::KernelIntra => "[kernel intra]",
        WalkEdgeKind::CrossRepo(ResolutionKind::Unique) => "[cross-repo, Unique]",
        WalkEdgeKind::CrossRepo(ResolutionKind::ManifestOrder) => "[cross-repo, ManifestOrder]",
        WalkEdgeKind::CrossRepo(ResolutionKind::UringCmd) => "[cross-repo, UringCmd]",
        WalkEdgeKind::SyscallGateway => "[syscall gateway]",
    }
}

/// Note naming the repos a workspace walk could not read yet, or empty when
/// every configured repo is ready. Without it a partial answer reads as
/// complete.
fn not_ready_note(not_ready: &[String]) -> String {
    if not_ready.is_empty() {
        return String::new();
    }
    format!(
        "*Workspace walk answers from ready repos only; not yet ready: {}*\n\n",
        not_ready.join(", ")
    )
}

/// The drop-count footer: this walk's refused edges next to the build-time
/// totals, under the plan's labels. Without it a dropped edge passes silent.
fn workspace_counts_footer(walk_stats: &DropCounts, build_dropped: &DropCounts) -> String {
    format!(
        "(this walk: {} kernel->user, {} syscall-only; build totals: {} kernel->user, \
         {} syscall-only-by-name, {} not-listed, {} trap-number-not-literal, \
         {} uring-cmd-handler-unresolved)\n",
        walk_stats.kernel_to_user,
        walk_stats.syscall_only,
        build_dropped.kernel_to_user,
        build_dropped.syscall_only,
        build_dropped.not_listed,
        build_dropped.trap_number_not_literal,
        build_dropped.uring_cmd_handler_unresolved
    )
}

/// Cap footer for a workspace walk: the follow-up call repeats cross_repo=true
/// and the applicable walk options so paging stays on this query. `max_depth`
/// is the effective depth, equal to the query's max_depth when transitive.
fn workspace_cap_footer(
    capped: &response_budget::ListCap,
    transitive: bool,
    max_depth: usize,
    exclude_tests: bool,
) -> String {
    if capped.shown >= capped.total.saturating_sub(capped.offset) {
        return String::new();
    }
    let mut query = String::from("cross_repo=true");
    if transitive {
        query.push_str(&format!(", transitive=true, max_depth={}", max_depth));
    }
    if exclude_tests {
        query.push_str(", exclude_tests=true");
    }
    format!(
        "*Showing {} of {}. Next page: {}({}, offset={}). All: {}({}, limit=0).*\n",
        capped.shown,
        capped.total,
        capped.tool,
        query,
        capped.offset + capped.shown,
        capped.tool,
        query
    )
}

/// Render a workspace walk as tagged rows — repo, file:line, depth and the
/// incoming edge tag per row — then the cap footer, the not-ready repos and
/// the drop counts. The footer's follow-up call keeps cross_repo=true and the
/// applicable walk options. Without the tags a cross-repo row is
/// indistinguishable from an intra-repo one.
fn format_workspace_walk(
    args: &WorkspaceListArgs<'_>,
    hits: &[WorkspaceHit],
    not_ready: &[String],
    walk_stats: &DropCounts,
    build_dropped: &DropCounts,
) -> String {
    let mut output = String::new();
    output.push_str(&format!("# {} (workspace)\n\n", args.title));
    output.push_str(&format!(
        "Found {} workspace {} (max depth: {})\n\n",
        hits.len(),
        args.noun,
        args.effective_depth()
    ));
    output.push_str(&not_ready_note(not_ready));
    let (page, capped) = response_budget::cap(hits, args.window, args.tool);
    for (loc, depth, kind) in page {
        output.push_str(&format!(
            "- `{}` at `{}:{}` in `{}` (depth: {}) {}\n",
            bare_name_of(&loc.key),
            loc.file_path,
            loc.line,
            loc.repo,
            depth,
            walk_edge_tag(*kind)
        ));
    }
    if hits.is_empty() {
        output.push_str(&format!("*No {} found.*\n", args.noun));
    }
    if capped.truncated() {
        output.push('\n');
        output.push_str(&workspace_cap_footer(
            &capped,
            args.transitive,
            args.effective_depth(),
            args.exclude_tests(),
        ));
    }
    output.push('\n');
    output.push_str(&workspace_counts_footer(walk_stats, build_dropped));
    output
}

/// True when the hover of a type shows an empty `{ }` body: a C language
/// server can print it for a struct that has fields.
fn hover_hides_type_body(kind: &SymbolKind, hover_text: &str) -> bool {
    kind.is_data_structure()
        && hover_text
            .split('{')
            .skip(1)
            .any(|after_brace| after_brace.trim_start().starts_with('}'))
}

/// Note naming every other real (body-having) definition of a symbol name,
/// so a caller who only sees get_symbol_definition's rank-picked winner
/// still learns a stub or an alternate implementation exists elsewhere
/// (e.g. lib/fuse_service.c vs lib/fuse_service_stub.c). Empty when at most
/// one distinct file defines the name — a header prototype alongside its
/// single .c definition is the common case, not an ambiguity.
fn symbol_definition_ambiguity_note(matches: &[&Symbol], chosen: &Symbol) -> String {
    let looks_like_definition = |s: &Symbol| {
        s.kind == chosen.kind && !matches!(s.kind, SymbolKind::Implementation) && s.line_count() > 1
    };

    let mut by_file: Vec<&str> = matches
        .iter()
        .filter(|s| looks_like_definition(s))
        .map(|s| s.file_path.as_str())
        .collect();
    by_file.sort_unstable();
    by_file.dedup();

    if by_file.len() < 2 {
        return String::new();
    }

    let others: Vec<&str> = by_file
        .iter()
        .filter(|f| **f != chosen.file_path)
        .copied()
        .collect();

    format!(
        "> `{}` has {} definitions. Showing `{}` ({}:{}).\n\
         > Also defined in: {}.\n\n",
        chosen.name,
        by_file.len(),
        chosen.name,
        chosen.file_path,
        chosen.start_line,
        others
            .iter()
            .map(|f| format!("`{}`", f))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// One file's section of a commit diff: its header through to the next one.
struct DiffFile<'a> {
    /// Path the header names; the post-commit name for a rename.
    path: &'a str,
    /// Section text, header included.
    text: &'a str,
}

/// Split a `git show` patch into per-file sections, in git's order. Every
/// section starts at its own header; the text before the first header is
/// [`diff_preamble`]'s.
fn split_diff_by_file(diff: &str) -> Vec<DiffFile<'_>> {
    let mut headers: Vec<usize> = Vec::new();
    let mut offset = 0;
    for line in diff.split_inclusive('\n') {
        if line.starts_with("diff --git ") || line.starts_with("diff --cc ") {
            headers.push(offset);
        }
        offset += line.len();
    }

    headers
        .iter()
        .enumerate()
        .map(|(idx, header_start)| {
            let end = headers.get(idx + 1).copied().unwrap_or(diff.len());
            let header_line = diff[*header_start..end].lines().next().unwrap_or("");
            DiffFile {
                path: diff_header_path(header_line),
                text: &diff[*header_start..end],
            }
        })
        .collect()
}

/// The text of a `git show` patch before the first per-file header: the
/// commit header and message that `--format=` prints. Empty when the patch
/// starts at its first header (a plain `git diff`); the whole text when no
/// header exists (a pathspec that matched no file prints only the header
/// and message).
fn diff_preamble(diff: &str) -> &str {
    let mut offset = 0;
    for line in diff.split_inclusive('\n') {
        if line.starts_with("diff --git ") || line.starts_with("diff --cc ") {
            return &diff[..offset];
        }
        offset += line.len();
    }
    diff
}

/// The path named by a `diff --git a/x b/x` or `diff --cc x` header line.
fn diff_header_path(header: &str) -> &str {
    if let Some(rest) = header.strip_prefix("diff --cc ") {
        return rest;
    }
    let rest = header.strip_prefix("diff --git ").unwrap_or(header);
    // The b-side is what the file is called after the commit.
    match rest.rfind(" b/") {
        Some(pos) => &rest[pos + 3..],
        None => rest,
    }
}

/// Validate a repo-relative pathspec handed to a git command: containment
/// only, no existence check. A commit's diff legitimately names files the
/// working tree no longer has. Shell metacharacters and a leading `-` are
/// rejected further down by GitRepo::validate_input.
fn validate_pathspec(requested: &str) -> Result<()> {
    if requested.starts_with('/') {
        return Err(anyhow!("Absolute paths not allowed"));
    }
    if Path::new(requested)
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(anyhow!(
            "Path traversal attempt blocked: '..' is not allowed in a pathspec"
        ));
    }
    Ok(())
}

/// Validate that a requested path is within the repository root to prevent path traversal attacks
fn validate_path(repo_root: &Path, requested: &str) -> Result<PathBuf> {
    // Don't allow paths starting with /
    if requested.starts_with('/') {
        return Err(anyhow!("Absolute paths not allowed"));
    }

    // Build and canonicalize the full path
    let full_path = repo_root.join(requested);

    // Canonicalize both paths for comparison (handles ../ etc)
    let canonical_root = repo_root
        .canonicalize()
        .context("Failed to canonicalize repo root")?;
    let canonical_path = full_path
        .canonicalize()
        .context("Path does not exist or cannot be accessed")?;

    // Verify the requested path is within the repo root
    if !canonical_path.starts_with(&canonical_root) {
        return Err(anyhow!(
            "Path traversal attempt blocked: path is outside repository"
        ));
    }

    Ok(canonical_path)
}

fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;

    if bytes >= MB {
        format!("{:.1}MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1}KB", bytes as f64 / KB as f64)
    } else {
        format!("{}B", bytes)
    }
}

fn get_file_icon(name: &str) -> &'static str {
    match name.rsplit('.').next() {
        // Rust Crab (\u{1f980})
        Some("rs") => "\u{1f980}",
        // Python Snake (\u{1f40d})
        Some("py") => "\u{1f40d}",
        // Lua Moon (\u{1f319})
        Some("lua") => "\u{1f319}",
        // Scroll (\u{1f4dc})
        Some("js" | "jsx") => "\u{1f4dc}",
        // Blue Book (\u{1f4d8})
        Some("ts" | "tsx") => "\u{1f4d8}",
        // Hamster Face (\u{1f439})
        Some("go") => "\u{1f439}",
        // Hot Beverage (\u{2615})
        Some("java") => "\u{2615}",
        // Gear (\u{2699}\u{fe0f})
        Some("c" | "h" | "cpp" | "hpp" | "cc") => "\u{2699}\u{fe0f}",
        // Memo (\u{1f4dd})
        Some("md") => "\u{1f4dd}",
        // Clipboard (\u{1f4cb})
        Some("json") => "\u{1f4cb}",
        // Gear (\u{2699}\u{fe0f})
        Some("toml" | "yaml" | "yml") => "\u{2699}\u{fe0f}",
        // Globe with Meridians (\u{1f310})
        Some("html") => "\u{1f310}",
        // Artist Palette (\u{1f3a8})
        Some("css" | "scss") => "\u{1f3a8}",
        // Page Facing Up (\u{1f4c4})
        _ => "\u{1f4c4}",
    }
}

/// True when a string looks like a source/header file name rather than a
/// symbol: it ends in a known source extension and contains none of the
/// characters that only appear in symbol expressions (`::`, spaces, `(`).
fn is_filename_like(name: &str) -> bool {
    const EXTS: &[&str] = &[
        ".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".rs", ".py", ".js", ".ts",
        ".go", ".java",
    ];
    let lower = name.to_lowercase();
    EXTS.iter().any(|ext| lower.ends_with(ext))
        && !name.contains("::")
        && !name.contains(' ')
        && !name.contains('(')
}

/// Submodule paths declared in `<repo_root>/.gitmodules`, parsed from the
/// `path = <p>` entries. Returns empty when there is no .gitmodules file.
fn submodule_paths(repo_root: &Path) -> Vec<String> {
    let Ok(content) = std::fs::read_to_string(repo_root.join(".gitmodules")) else {
        return Vec::new();
    };
    content
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("path")
                .and_then(|rest| rest.trim_start().strip_prefix('='))
                .map(|value| value.trim().to_string())
        })
        .filter(|path| !path.is_empty())
        .collect()
}

fn get_language_id(path: &str) -> &'static str {
    match path.rsplit('.').next() {
        Some("rs") => "rust",
        Some("py") => "python",
        Some("js") => "javascript",
        Some("jsx") => "jsx",
        Some("ts") => "typescript",
        Some("tsx") => "tsx",
        Some("go") => "go",
        Some("java") => "java",
        Some("c" | "h") => "c",
        Some("cpp" | "hpp" | "cc") => "cpp",
        Some("md") => "markdown",
        Some("json") => "json",
        Some("toml") => "toml",
        Some("yaml" | "yml") => "yaml",
        Some("html") => "html",
        Some("css") => "css",
        Some("scss") => "scss",
        Some("sh" | "bash") => "bash",
        _ => "",
    }
}

/// Whether `text`, the source line of a gtags reference, calls `name`: the
/// name as a whole word followed by `(`. A parameter of the same name, a
/// prototype's caller-less mention, an address-of use and a comment all name
/// the function without calling it, and gtags reports every one of them.
fn is_call_site(text: &str, name: &str) -> bool {
    if crate::extract::is_comment_only_line(text) {
        return false;
    }
    let mut from = 0;
    while let Some(found) = text[from..].find(name) {
        let start = from + found;
        let end = start + name.len();
        let part_of_a_longer_name = text[..start]
            .chars()
            .next_back()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == '_');
        if !part_of_a_longer_name && text[end..].trim_start().starts_with('(') {
            return true;
        }
        from = end;
    }
    false
}

/// Lines a fallback hit spans: enough to hold a call and its arguments, short
/// enough that a term at the top of a file and one at the bottom are never
/// counted as the same hit.
const FALLBACK_WINDOW: usize = 5;

/// What a token found only in a comment contributes to a window's coverage.
/// Not zero — a comment naming every term still beats no anchor at all — but
/// far below code, so a help-text block cannot outrank the code implementing
/// the same terms.
const COMMENT_TOKEN_WEIGHT: f32 = 0.25;

/// The line to anchor a multi-line fallback hit at, and how well that hit
/// covers the query: the window of [`FALLBACK_WINDOW`] lines holding the most
/// distinct tokens, counting code ahead of comments. Ties go to the earliest.
///
/// Tokens past the 64th do not count towards coverage; a query that long is
/// already answered by the tokens before it.
fn best_anchor(lines: &[&str], tokens: &[String]) -> (usize, f32) {
    // Per line: the tokens it holds, and whether it is code. Computed once, so
    // the window scan below stays off the O(lines × tokens) path.
    let per_line: Vec<(u64, bool)> = lines
        .iter()
        .map(|line| {
            let lower = line.to_lowercase();
            let mut held = 0u64;
            for (index, token) in tokens.iter().enumerate().take(64) {
                if lower.contains(token.as_str()) {
                    held |= 1 << index;
                }
            }
            (held, !crate::extract::is_comment_only_line(line))
        })
        .collect();

    let mut best = (0, 0.0);
    for start in 0..per_line.len() {
        let mut in_code = 0u64;
        let mut in_comment = 0u64;
        for (held, is_code) in per_line.iter().skip(start).take(FALLBACK_WINDOW) {
            if *is_code {
                in_code |= held;
            } else {
                in_comment |= held;
            }
        }
        let coverage = in_code.count_ones() as f32
            + COMMENT_TOKEN_WEIGHT * (in_comment & !in_code).count_ones() as f32;
        if coverage > best.1 {
            // Anchor at the first line of the window that holds anything, so
            // the excerpt is centred on the match rather than on the run-up.
            let offset = per_line
                .iter()
                .skip(start)
                .take(FALLBACK_WINDOW)
                .position(|(held, _)| *held != 0)
                .unwrap_or(0);
            best = (start + offset, coverage);
        }
    }
    best
}

fn calculate_relevance(line: &str, query: &str) -> f32 {
    let mut score = 1.0;

    // Exact match bonus
    if line.contains(query) {
        score += 2.0;
    }

    // Word boundary bonus
    let words: Vec<&str> = line.split_whitespace().collect();
    for word in &words {
        if word.to_lowercase() == query {
            score += 3.0;
        }
    }

    // Definition-like patterns get bonus
    if line.contains("fn ")
        || line.contains("def ")
        || line.contains("func ")
        || line.contains("class ")
        || line.contains("struct ")
    {
        score += 1.5;
    }

    // Shorter lines with match are more relevant
    score += (100.0 / line.len() as f32).min(1.0);

    score
}

/// True for the tree-sitter language names of C and C++ sources. Accepts both
/// the parser's lowercase config names ("c"/"cpp") and the capitalized display
/// names from `ext_to_language` ("C"/"C++"), since the fresh-index and
/// persisted-load paths key the languages map with different conventions.
fn is_cxx_language(name: &str) -> bool {
    matches!(name, "c" | "cpp" | "C" | "C++")
}

fn ext_to_language(ext: &str) -> String {
    match ext {
        "rs" => "Rust",
        "py" => "Python",
        "js" | "jsx" => "JavaScript",
        "ts" | "tsx" => "TypeScript",
        "go" => "Go",
        "java" => "Java",
        "c" | "h" => "C",
        "cpp" | "hpp" | "cc" | "cxx" => "C++",
        "cs" => "C#",
        _ => ext,
    }
    .to_string()
}

fn extract_imports(content: &str, _path: &str) -> Vec<String> {
    let mut imports = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();

        // Detect imports across languages:
        // - Rust: use
        // - Python: import, from
        // - JavaScript/TypeScript: import, require()
        // - Go: import
        // - C/C++: #include
        let is_import = trimmed.starts_with("use ")
            || trimmed.starts_with("import ")
            || trimmed.starts_with("from ")
            || trimmed.contains("require(")
            || trimmed.starts_with("#include");

        if is_import {
            imports.push(trimmed.to_string());
        }
    }

    imports
}

mod dirs {
    use std::path::PathBuf;

    pub fn home_dir() -> Option<PathBuf> {
        directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf())
    }
}

/// Maximum line distance at which same-name symbols from different backends are
/// treated as the same definition. Backends report different rows for one
/// definition (tree-sitter = definition node, LSP = name token, gtags = tag
/// line); a small window pairs them while leaving genuine overloads — which sit
/// further apart — as separate symbols. Too wide merges adjacent overloads, too
/// narrow duplicates one symbol.
const SYMBOL_MATCH_WINDOW: usize = 3;

/// Concurrent in-flight C/C++ files during the LSP/gtags augmentation pass.
/// Kept small to overlap subprocesses and server round-trips without flooding a
/// single clangd/ccls process.
const CXX_AUGMENT_CONCURRENCY: usize = 6;

/// Wall-clock cap on the per-repo callHierarchy (LSP) augment phase. clangd/ccls
/// answer cold first-opens slowly; on a large tree the per-function round-trips
/// can otherwise run for minutes. Once exceeded, remaining files are skipped and
/// the graph keeps its tree-sitter/gtags edges plus whatever callHierarchy
/// already completed.
const CXX_CALLHIERARCHY_BUDGET: std::time::Duration = std::time::Duration::from_secs(30);

/// One C/C++ file's tree-sitter baseline symbols, queued for the async LSP/gtags
/// augmentation pass that cannot run inside the rayon parse closure.
struct CxxFileSymbols {
    abs_path: PathBuf,
    relative_path: String,
    symbols: Vec<Symbol>,
}

/// What a provenance annotation describes. Only the gtags-only wording differs:
/// gtags reports references, not resolved calls.
#[derive(Clone, Copy)]
enum ProvenanceSubject {
    Symbol,
    CallEdge,
}

/// All known backends, highest priority first — iterated to list which *enabled*
/// backends failed to confirm a datum.
const PROVENANCE_BACKENDS: [SourceSet; 4] = [
    SourceSet::CLANGD,
    SourceSet::CCLS,
    SourceSet::TREE_SITTER,
    SourceSet::GTAGS,
];

/// Render a backend-provenance annotation, or `None` when nothing is worth
/// surfacing. Annotates only on divergence: returns `None` when fewer than two
/// backends were enabled for the repo (no cross-validation possible) or when
/// every enabled backend confirmed the datum with no line conflict. Otherwise
/// it names the disagreement so the consumer reasons about it instead of
/// trusting one backend blindly.
fn render_provenance(
    subject: ProvenanceSubject,
    enabled: SourceSet,
    confirmed: SourceSet,
    canonical_line: usize,
    conflicts: &[SourceLine],
) -> Option<String> {
    if enabled.count() < 2 {
        return None;
    }

    // Enabled backends that did not confirm this datum.
    let mut missing = SourceSet::empty();
    for backend in PROVENANCE_BACKENDS {
        if enabled.contains(backend) && !confirmed.contains(backend) {
            missing.insert(backend);
        }
    }
    if missing.is_empty() && conflicts.is_empty() {
        return None; // full agreement, no dissent — silent
    }

    let mut parts: Vec<String> = Vec::new();

    if matches!(subject, ProvenanceSubject::CallEdge) && confirmed == SourceSet::GTAGS {
        // global -rx reports references, not resolved calls.
        parts.push("reference-derived (gtags) — unverified call".to_string());
    } else if missing.is_empty() {
        parts.push(format!("confirmed by {}", confirmed.labels().join(", ")));
    } else {
        parts.push(format!(
            "confirmed by {}; not by {}",
            confirmed.labels().join(", "),
            missing.labels().join(", ")
        ));
    }

    if !conflicts.is_empty() {
        let label = |source: SourceSet| source.labels().first().copied().unwrap_or("?");
        let mut entries = vec![format!("{} {}", label(confirmed.highest()), canonical_line)];
        for conflict in conflicts {
            entries.push(format!("{} {}", label(conflict.source), conflict.line));
        }
        parts.push(format!("WARNING line disagreement: {}", entries.join(", ")));
    }

    Some(parts.join("; "))
}

/// Merge one backend's `incoming` symbols into `existing`, keyed by (name, file)
/// with nearest-line matching inside [`SYMBOL_MATCH_WINDOW`]. Mirrors
/// `callgraph::CallGraph::fold_edge`: `confirmed_by` accumulates, priority
/// ([`SourceSet::rank`]) wins the canonical location and metadata, and divergent
/// lines are retained in `line_conflicts`. A symbol no prior backend saw is
/// inserted standalone (genuine overloads stay separate).
fn merge_symbols(existing: &mut Vec<Symbol>, incoming: Vec<Symbol>, source: SourceSet) {
    // A scan of `existing` per incoming symbol is quadratic in the symbols of a file.
    let mut by_name: HashMap<(String, String), Vec<usize>> = HashMap::new();
    for (index, sym) in existing.iter().enumerate() {
        by_name
            .entry((sym.name.clone(), sym.file_path.clone()))
            .or_default()
            .push(index);
    }
    for inc in incoming {
        let key = (inc.name.clone(), inc.file_path.clone());
        let candidates = by_name.entry(key).or_default();
        let best = candidates
            .iter()
            .copied()
            .filter(|&index| {
                existing[index].start_line.abs_diff(inc.start_line) <= SYMBOL_MATCH_WINDOW
            })
            .min_by_key(|&index| existing[index].start_line.abs_diff(inc.start_line));

        match best {
            Some(index) => fold_symbol(&mut existing[index], inc, source),
            None => {
                let mut sym = inc;
                sym.confirmed_by = source;
                sym.line_conflicts = Vec::new();
                candidates.push(existing.len());
                existing.push(sym);
            }
        }
    }
}

/// Fold a `source` confirmation into an existing symbol. Priority decides the
/// canonical location and which source's metadata is kept; the loser's line is
/// retained in `line_conflicts`. A lower-priority source never erases richer
/// metadata (e.g. gtags supplies only name+line), so its fields are taken only
/// when it outranks the current confirmer and actually carries them.
fn fold_symbol(existing: &mut Symbol, incoming: Symbol, source: SourceSet) {
    let old_canonical = existing.confirmed_by.highest();
    // tree-sitter parsed the file as it is now; an LSP server may answer from
    // its index of an older version, with an end line in unrelated code.
    let keep_parsed_end = existing.confirmed_by.contains(SourceSet::TREE_SITTER);
    // clangd reports a C or C++ typedef as a Class.
    let keep_parsed_kind = keep_parsed_end && existing.kind == SymbolKind::TypeAlias;
    // tree-sitter starts a C function at its return type, an LSP server at its name.
    let inside_parsed_range = old_canonical == SourceSet::TREE_SITTER
        && (existing.start_line..=existing.end_line).contains(&incoming.start_line);
    existing.confirmed_by.insert(source);

    if source.rank() > old_canonical.rank() {
        if existing.start_line != incoming.start_line && !inside_parsed_range {
            existing.line_conflicts.push(SourceLine {
                source: old_canonical,
                line: existing.start_line,
            });
        }
        existing.start_line = incoming.start_line;
        if !keep_parsed_end {
            existing.end_line = incoming.end_line;
        }

        // Metadata follows the highest-priority source that supplies it.
        if incoming.kind != SymbolKind::Unknown && !keep_parsed_kind {
            existing.kind = incoming.kind;
        }
        // Except a C signature: clang answers `int` for a parameter whose type
        // it could not resolve (implicit int, a C-only recovery), so a failing
        // translation unit would replace the text the file actually holds.
        let keep_source_signature =
            existing.signature.is_some() && get_language_from_path(&existing.file_path) == "c";
        if incoming.signature.is_some() && !keep_source_signature {
            existing.signature = incoming.signature;
        }
        if incoming.qualified_name.is_some() {
            existing.qualified_name = incoming.qualified_name;
        }
        if incoming.doc_comment.is_some() {
            existing.doc_comment = incoming.doc_comment;
        }
    } else if incoming.start_line != existing.start_line && !inside_parsed_range {
        existing.line_conflicts.push(SourceLine {
            source,
            line: incoming.start_line,
        });
    }
}

fn get_language_from_path(path: &str) -> String {
    match path.rsplit('.').next() {
        Some("rs") => "rust",
        Some("py") => "python",
        Some("js") | Some("jsx") => "javascript",
        Some("ts") | Some("tsx") => "typescript",
        Some("go") => "go",
        Some("java") => "java",
        Some("c") | Some("h") => "c",
        Some("cpp") | Some("hpp") | Some("cc") | Some("cxx") | Some("hxx") | Some("hh")
        | Some("c++") | Some("h++") | Some("C") | Some("H") => "cpp",
        Some("cs") => "csharp",
        _ => "unknown",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_file(path: &Path, content: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    #[test]
    fn test_hover_with_empty_struct_body_is_left_out() {
        let empty_body = "struct widget\n\nSize: 16 bytes\n\nstruct widget\n{\n}";
        let full_body = "struct widget\n{\n    int count;\n}";

        assert!(hover_hides_type_body(&SymbolKind::Struct, empty_body));
        assert!(hover_hides_type_body(
            &SymbolKind::Struct,
            "struct widget { }"
        ));
        assert!(!hover_hides_type_body(&SymbolKind::Struct, full_body));
        assert!(!hover_hides_type_body(
            &SymbolKind::Function,
            "int f(int x = {})"
        ));
    }

    /// Run a git command in `dir`, asserting success. gpg signing is disabled
    /// and identity is set via env so the test does not depend on global config.
    fn run_git(dir: &Path, args: &[&str]) {
        let out = std::process::Command::new("git")
            .arg("-c")
            .arg("commit.gpgsign=false")
            .args(args)
            .current_dir(dir)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@e")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@e")
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn is_merge_conflict_artifact_matches_known_shapes() {
        assert!(is_merge_conflict_artifact(Path::new(
            "src/sqe_op_BACKUP_324467.c"
        )));
        assert!(is_merge_conflict_artifact(Path::new(
            "src/sqe_op_BASE_324467.c"
        )));
        assert!(is_merge_conflict_artifact(Path::new(
            "src/sqe_op_LOCAL_324467.c"
        )));
        assert!(is_merge_conflict_artifact(Path::new(
            "src/sqe_op_REMOTE_324467.c"
        )));
        assert!(is_merge_conflict_artifact(Path::new("src/mount.c.orig")));
        assert!(is_merge_conflict_artifact(Path::new("src/mount.c.rej")));

        assert!(!is_merge_conflict_artifact(Path::new("src/sqe_op.c")));
        assert!(!is_merge_conflict_artifact(Path::new(
            "src/backup_service.c"
        )));
    }

    /// git finds no function at an indented line, so a method body edit
    /// needs the indexed lines of the method.
    #[tokio::test]
    async fn get_symbol_history_follows_an_indented_method() {
        let dir = TempDir::new().unwrap();
        let repo_path = dir.path();
        run_git(repo_path, &["init", "-q"]);
        let source = "pub struct XyzType;\n\n\
                      impl XyzType {\n    \
                      pub fn xyz_method(&self) -> u32 {\n        1\n    }\n}\n\n\
                      pub fn xyz_other() -> u32 {\n    5\n}\n";
        write_file(&repo_path.join("xyz.rs"), source);
        run_git(repo_path, &["add", "xyz.rs"]);
        run_git(repo_path, &["commit", "-q", "-m", "add xyz_method"]);
        let source = source.replace("        1\n", "        2\n");
        write_file(&repo_path.join("xyz.rs"), &source);
        run_git(
            repo_path,
            &["commit", "-qa", "-m", "edit the xyz_method body"],
        );
        let source = source.replace("    5\n", "    6\n");
        write_file(&repo_path.join("xyz.rs"), &source);
        run_git(
            repo_path,
            &["commit", "-qa", "-m", "edit the xyz_other body"],
        );

        let temp = TempDir::new().unwrap();
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo_path.to_path_buf()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(repo_path).unwrap();

        let output = engine
            .get_symbol_history(&repo_key, "", "xyz_method", 10)
            .await
            .unwrap();
        assert!(output.contains("**Method**: git log -L"), "{output}");
        assert!(output.contains("edit the xyz_method body"), "{output}");
        assert!(!output.contains("edit the xyz_other body"), "{output}");
    }

    /// A branch far ahead of its upstream, with a large working tree, used
    /// to dump every commit subject and every changed path unbounded.
    #[tokio::test]
    async fn get_branch_info_caps_unpushed_commits_and_modified_files() {
        let dir = TempDir::new().unwrap();
        let repo_path = dir.path();
        run_git(repo_path, &["init", "-q"]);
        write_file(&repo_path.join("a.txt"), "base");
        run_git(repo_path, &["add", "a.txt"]);
        run_git(repo_path, &["commit", "-q", "-m", "base"]);
        run_git(repo_path, &["branch", "up"]);
        run_git(repo_path, &["branch", "--set-upstream-to=up"]);

        // 25 unpushed commits, well past the default limit of 20.
        for step in 0..25 {
            write_file(&repo_path.join("a.txt"), &step.to_string());
            run_git(repo_path, &["commit", "-qa", "-m", &format!("step {step}")]);
        }
        // 25 untracked (modified) files, same shape.
        for file_idx in 0..25 {
            write_file(&repo_path.join(format!("untracked_{file_idx}.txt")), "x");
        }

        let temp = TempDir::new().unwrap();
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo_path.to_path_buf()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_key = canonical_repo_key(repo_path).unwrap();

        let output = engine
            .get_branch_info(&repo_key, response_budget::ListWindow::new(0, 20), false)
            .await
            .unwrap();
        assert_eq!(
            output.matches(" step ").count(),
            20,
            "limit=20 should cap unpushed commits at 20, got:\n{output}"
        );
        assert_eq!(
            output.matches("- `untracked_").count(),
            20,
            "limit=20 should cap modified files at 20, got:\n{output}"
        );
        assert!(
            output.contains("Showing 20 of 25"),
            "footer should name the total and next page:\n{output}"
        );

        // limit=0 is the documented escape hatch for "give me everything".
        let output = engine
            .get_branch_info(&repo_key, response_budget::ListWindow::new(0, 0), false)
            .await
            .unwrap();
        assert_eq!(output.matches(" step ").count(), 25);
        assert_eq!(output.matches("- `untracked_").count(), 25);
    }

    /// get_recent_changes counted every commit but listed 20 without saying so.
    #[tokio::test]
    async fn get_recent_changes_pages_with_limit_and_offset() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        for step in 0..25 {
            write_file(&repo.join("xyz.txt"), &step.to_string());
            run_git(&repo, &["add", "xyz.txt"]);
            run_git(&repo, &["commit", "-q", "-m", &format!("xyz step {step}")]);
        }
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_arg = repo.to_str().unwrap();

        let first = engine
            .get_recent_changes(
                repo_arg,
                7,
                None,
                None,
                &[],
                response_budget::ListWindow::new(0, 20),
            )
            .await
            .unwrap();
        assert!(first.contains("Found 25 commits"), "output: {first}");
        assert_eq!(first.matches("xyz step").count(), 20, "output: {first}");
        assert!(first.contains("Showing 20 of 25"), "output: {first}");
        assert!(first.contains("offset=20"), "output: {first}");

        let rest = engine
            .get_recent_changes(
                repo_arg,
                7,
                None,
                None,
                &[],
                response_budget::ListWindow::new(20, 20),
            )
            .await
            .unwrap();
        assert_eq!(rest.matches("xyz step").count(), 5, "output: {rest}");
        assert!(!rest.contains("Showing"), "output: {rest}");

        let all = engine
            .get_recent_changes(
                repo_arg,
                7,
                None,
                None,
                &[],
                response_budget::ListWindow::new(0, 0),
            )
            .await
            .unwrap();
        assert_eq!(all.matches("xyz step").count(), 25, "output: {all}");
    }

    /// `branches` adds the local and remote branches to get_branch_info.
    #[tokio::test]
    async fn get_branch_info_lists_branches_on_request() {
        let temp = TempDir::new().unwrap();
        let origin = temp.path().join("origin");
        let repo = temp.path().join("repo");
        std::fs::create_dir(&origin).unwrap();
        run_git(&origin, &["init", "-q"]);
        write_file(&origin.join("xyz.txt"), "one");
        run_git(&origin, &["add", "xyz.txt"]);
        run_git(&origin, &["commit", "-q", "-m", "xyz base"]);
        run_git(&origin, &["branch", "xyz-remote-only"]);
        run_git(temp.path(), &["clone", "-q", "origin", "repo"]);
        run_git(&repo, &["branch", "xyz-local-only"]);

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_arg = repo.to_str().unwrap();

        let plain = engine
            .get_branch_info(repo_arg, response_budget::ListWindow::new(0, 20), false)
            .await
            .unwrap();
        assert!(!plain.contains("## Branches"), "output: {plain}");

        let listed = engine
            .get_branch_info(repo_arg, response_budget::ListWindow::new(0, 20), true)
            .await
            .unwrap();
        assert!(listed.contains("## Branches"), "output: {listed}");
        assert!(listed.contains("- xyz-local-only "), "output: {listed}");
        assert!(
            listed.contains("- origin/xyz-remote-only "),
            "output: {listed}"
        );
        assert!(listed.contains("xyz base"), "output: {listed}");

        let paged = engine
            .get_branch_info(repo_arg, response_budget::ListWindow::new(0, 1), true)
            .await
            .unwrap();
        assert!(paged.contains("Showing 1 of"), "output: {paged}");
    }

    /// `file_pattern` makes get_project_structure list the indexed files
    /// whose path matches, instead of the directory tree.
    #[tokio::test]
    async fn get_project_structure_with_file_pattern_lists_matching_files() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        write_file(&repo.join("src/xyz_one.c"), "int xyz_one;\n");
        write_file(&repo.join("src/deep/xyz_two.c"), "int xyz_two;\n");
        write_file(&repo.join("src/xyz_three.h"), "int xyz_three;\n");
        write_file(&repo.join("other/xyz_four.c"), "int xyz_four;\n");

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.reindex_all().await.unwrap();
        let repo_arg = repo.to_str().unwrap();

        let listed = engine
            .get_project_structure(repo_arg, 4, 40, 600, Some("src/*.c"))
            .await
            .unwrap();
        assert!(listed.contains("Found 2 files"), "listing: {listed}");
        assert!(
            listed.contains("- `src/xyz_one.c` (13 bytes)"),
            "listing: {listed}"
        );
        assert!(
            listed.contains("- `src/deep/xyz_two.c`"),
            "listing: {listed}"
        );
        assert!(!listed.contains("xyz_three") && !listed.contains("xyz_four"));

        let braced = engine
            .get_project_structure(repo_arg, 4, 40, 600, Some("src/*.{c,h}"))
            .await
            .unwrap();
        assert!(braced.contains("Found 3 files"), "listing: {braced}");

        let capped = engine
            .get_project_structure(repo_arg, 4, 40, 1, Some("*.c"))
            .await
            .unwrap();
        assert!(capped.contains("Found 3 files"), "listing: {capped}");
        assert!(capped.contains("Showing 1 of 3"), "listing: {capped}");

        let bad = engine
            .get_project_structure(repo_arg, 4, 40, 600, Some("[unclosed"))
            .await;
        assert!(bad.is_err());

        let tree = engine
            .get_project_structure(repo_arg, 4, 40, 600, None)
            .await
            .unwrap();
        assert!(tree.contains("Project Structure"), "tree: {tree}");
    }

    /// A call without `repo` named every indexed repository in its error,
    /// which on a daemon with many repositories is a page of paths.
    #[tokio::test]
    async fn a_missing_repo_error_does_not_list_the_repos() {
        let temp = TempDir::new().unwrap();
        let first = temp.path().join("xyz_first");
        let second = temp.path().join("xyz_second");
        std::fs::create_dir(&first).unwrap();
        std::fs::create_dir(&second).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![first, second])
            .await
            .unwrap();
        engine.reindex_all().await.unwrap();

        let message = engine.resolve_repo("").unwrap_err().to_string();
        assert_eq!(
            message,
            "repo is required; pass repo=<path> (list_repos lists the indexed repositories)"
        );
    }

    /// gtags answers with every use of a name. These are the ones that made
    /// `dash_prefixed` its own caller and turned its `what`/`value` parameters
    /// into calls to unrelated functions of those names.
    #[test]
    fn only_a_call_becomes_an_edge() {
        assert!(is_call_site(
            "\tret = dash_prefixed(progname, what);",
            "dash_prefixed"
        ));
        assert!(is_call_site("\tif (mount_opt (arg))", "mount_opt"));

        // The definition's own signature line, a parameter, an address-of use
        // and a comment: all uses, none of them calls.
        assert!(!is_call_site(
            "static int dash_prefixed(const char *progname, const char *what, const char *value)",
            "what"
        ));
        assert!(!is_call_site(
            "\thandler = &dash_prefixed;",
            "dash_prefixed"
        ));
        assert!(!is_call_site(
            "// dash_prefixed() builds the -o string",
            "dash_prefixed"
        ));
        // A longer name that merely ends with the one asked about.
        assert!(!is_call_site(
            "\tret = my_dash_prefixed(x);",
            "dash_prefixed"
        ));
    }

    /// Two examples in one repo each define a static `update_fs_loop`. The
    /// answer carries the edges of both, so it has to say so, name them, and
    /// say how to ask for one alone.
    #[test]
    fn a_repeated_function_name_names_its_other_definitions() {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_c::LANGUAGE.into())
            .unwrap();

        let source = "static void update_fs_loop(int fd) { (void)fd; }\n";
        let files: Vec<(String, String, tree_sitter::Tree)> =
            ["example/invalidate_path.c", "example/notify_prune.c"]
                .iter()
                .map(|path| {
                    (
                        path.to_string(),
                        source.to_string(),
                        parser.parse(source, None).unwrap(),
                    )
                })
                .collect();

        let call_graph = CallGraph::new();
        call_graph.build_from_files(&files).unwrap();

        let note = ambiguity_note(&call_graph, "update_fs_loop");
        assert!(note.contains("has 2 definitions"));
        assert!(note.contains("`example/invalidate_path.c::update_fs_loop`"));
        assert!(note.contains("`example/notify_prune.c::update_fs_loop`"));

        // A name defined once says nothing at all.
        assert!(ambiguity_note(&call_graph, "no_such_function").is_empty());
    }

    /// A commit's file list is what a review compares against; it has to
    /// survive the response budget even when the hunks do not.
    #[test]
    fn a_diff_splits_into_one_section_per_file() {
        let diff = "\
diff --git a/test/conftest.py b/test/conftest.py
deleted file mode 100644
--- a/test/conftest.py
+++ /dev/null
@@ -1,2 +0,0 @@
-import pytest
diff --git a/old_name.c b/new_name.c
similarity index 90%
--- a/old_name.c
+++ b/new_name.c
@@ -1 +1 @@
-int old;
+int new;
";
        let files = split_diff_by_file(diff);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].path, "test/conftest.py");
        assert!(files[0].text.contains("-import pytest"));
        // A rename is named by what the commit leaves behind.
        assert_eq!(files[1].path, "new_name.c");
        assert!(files[1].text.contains("+int new;"));

        assert!(split_diff_by_file("").is_empty());
    }

    /// End to end on the tool: a commit too big for the response budget still
    /// says what it touched, and the file it deletes can be asked for by name.
    #[tokio::test]
    async fn a_commit_diff_lists_its_files_and_serves_a_deleted_one() {
        fn run_git(dir: &Path, args: &[&str]) {
            let out = std::process::Command::new("git")
                .arg("-c")
                .arg("commit.gpgsign=false")
                .args(args)
                .current_dir(dir)
                .env("GIT_AUTHOR_NAME", "t")
                .env("GIT_AUTHOR_EMAIL", "t@e")
                .env("GIT_COMMITTER_NAME", "t")
                .env("GIT_COMMITTER_EMAIL", "t@e")
                .output()
                .expect("run git");
            assert!(out.status.success(), "git {:?} failed", args);
        }
        // Two files whose rewrite alone outgrows the budget, so the third
        // (deleted) file can only survive in the inventory.
        fn bulk(tag: &str) -> String {
            (0..2000)
                .map(|line| format!("{} line {}\n", tag, line))
                .collect()
        }

        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        write_file(&repo.join("bulk_a.txt"), &bulk("before"));
        write_file(&repo.join("bulk_b.txt"), &bulk("before"));
        write_file(&repo.join("test_ctests.py"), "import pytest\n");
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "base"]);

        write_file(&repo.join("bulk_a.txt"), &bulk("after"));
        write_file(&repo.join("bulk_b.txt"), &bulk("after"));
        run_git(&repo, &["rm", "-q", "test_ctests.py"]);
        run_git(&repo, &["commit", "-q", "-am", "drop the pytest suite"]);

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_arg = repo.to_str().unwrap();

        let diff = engine
            .get_commit_diff(repo_arg, "HEAD", None, None, None, None, false)
            .await
            .unwrap();
        assert!(diff.contains("**Files changed**: 3"), "diff was: {}", diff);
        // Every file is named even though the hunks do not all fit.
        for file in ["bulk_a.txt", "bulk_b.txt", "test_ctests.py"] {
            assert!(diff.contains(file), "{} missing from the inventory", file);
        }
        assert!(diff.contains("## Files not shown"));
        assert!(diff.contains("get_commit_diff(commit=\"HEAD\""));

        // The deleted file is gone from the working tree; its diff is not.
        let deleted = engine
            .get_commit_diff(
                repo_arg,
                "HEAD",
                None,
                Some("test_ctests.py"),
                None,
                None,
                false,
            )
            .await
            .unwrap();
        assert!(deleted.contains("-import pytest"), "diff was: {}", deleted);

        // A caller comparing two commits in one answer asks for less.
        let capped = engine
            .get_commit_diff(repo_arg, "HEAD", None, None, Some(6 * 1024), None, false)
            .await
            .unwrap();
        assert!(capped.len() < diff.len(), "max_bytes did not shrink");
        assert!(capped.contains("## Files not shown"));
    }

    /// A pathspec that matches no file still answers with the commit
    /// message; a matching path shows the message exactly once.
    #[tokio::test]
    async fn a_commit_diff_keeps_the_message_when_the_path_matches_nothing() {
        fn run_git(dir: &Path, args: &[&str]) {
            let out = std::process::Command::new("git")
                .arg("-c")
                .arg("commit.gpgsign=false")
                .args(args)
                .current_dir(dir)
                .env("GIT_AUTHOR_NAME", "t")
                .env("GIT_AUTHOR_EMAIL", "t@e")
                .env("GIT_COMMITTER_NAME", "t")
                .env("GIT_COMMITTER_EMAIL", "t@e")
                .output()
                .expect("run git");
            assert!(out.status.success(), "git {:?} failed", args);
        }

        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        write_file(&repo.join("msg_a.txt"), "zero\n");
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "base"]);
        write_file(&repo.join("msg_a.txt"), "one\n");
        run_git(
            &repo,
            &[
                "commit",
                "-qa",
                "-m",
                "keep the widget paused\n\nThe body says why.",
            ],
        );

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_arg = repo.to_str().unwrap();

        let missed = engine
            .get_commit_diff(
                repo_arg,
                "HEAD",
                None,
                Some("no/such/file.txt"),
                None,
                None,
                false,
            )
            .await
            .unwrap();
        assert!(
            missed.contains("**Files changed**: 0"),
            "diff was: {}",
            missed
        );
        assert!(missed.contains("keep the widget paused"), "{}", missed);
        assert!(missed.contains("The body says why"), "{}", missed);

        let matched = engine
            .get_commit_diff(repo_arg, "HEAD", None, Some("msg_a.txt"), None, None, false)
            .await
            .unwrap();
        assert_eq!(
            matched.matches("keep the widget paused").count(),
            1,
            "{}",
            matched
        );
    }

    /// `base` turns get_commit_diff into the combined diff from `base` to
    /// `commit`: a file changed by two commits shows once, with both edits.
    #[tokio::test]
    async fn get_commit_diff_with_base_shows_the_combined_diff() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        write_file(&repo.join("xyz_a.txt"), "zero\n");
        write_file(&repo.join("xyz_b.txt"), "zero\n");
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "xyz base"]);
        write_file(&repo.join("xyz_a.txt"), "one\n");
        run_git(&repo, &["commit", "-qa", "-m", "xyz first"]);
        write_file(&repo.join("xyz_a.txt"), "two\n");
        write_file(&repo.join("xyz_b.txt"), "one\n");
        run_git(&repo, &["commit", "-qa", "-m", "xyz second"]);

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let repo_arg = repo.to_str().unwrap();

        let combined = engine
            .get_commit_diff(repo_arg, "HEAD", Some("HEAD~2"), None, None, None, false)
            .await
            .unwrap();
        assert!(
            combined.contains("**Files changed**: 2"),
            "diff: {combined}"
        );
        // One hunk from zero to two: the value "one" that the first commit
        // wrote and the second commit replaced never appears as a removal.
        assert!(combined.contains("-zero") && combined.contains("+two"));
        assert!(!combined.contains("-one"), "diff: {combined}");

        let one_file = engine
            .get_commit_diff(
                repo_arg,
                "HEAD",
                Some("HEAD~2"),
                Some("xyz_b.txt"),
                None,
                None,
                false,
            )
            .await
            .unwrap();
        assert!(
            one_file.contains("**Files changed**: 1"),
            "diff: {one_file}"
        );

        let bad = engine
            .get_commit_diff(repo_arg, "HEAD", Some("-x"), None, None, None, false)
            .await;
        assert!(bad.is_err());
    }

    /// `revision` makes search_code read the tree of that commit through git,
    /// so text that a later commit removed is still found.
    #[tokio::test]
    async fn search_code_with_revision_searches_the_old_tree() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        write_file(
            &repo.join("xyz_old.c"),
            "int Alpha_Marker(void);\nint keep;\n",
        );
        write_file(&repo.join("xyz_old.h"), "/* alpha_marker in a header */\n");
        write_file(
            &repo.join("xyz_split.c"),
            "int first_term;\n\nint second_term;\n",
        );
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "xyz old"]);
        run_git(
            &repo,
            &["rm", "-q", "xyz_old.c", "xyz_old.h", "xyz_split.c"],
        );
        write_file(&repo.join("xyz_new.c"), "int beta_marker(void);\n");
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "xyz new"]);

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.reindex_all().await.unwrap();
        let repo_arg = repo.to_str().unwrap();

        let now = engine
            .search_code(Some(repo_arg), "alpha_marker", None, 10, None, None, None)
            .await
            .unwrap();
        assert!(now.contains("Found 0 results"), "working tree: {now}");

        let old = engine
            .search_code(
                Some(repo_arg),
                "alpha_marker",
                None,
                10,
                None,
                None,
                Some("HEAD~1"),
            )
            .await
            .unwrap();
        assert!(old.contains("Found 2 results"), "old tree: {old}");
        assert!(old.contains("`xyz_old.c`") && old.contains("Alpha_Marker"));

        let only_header = engine
            .search_code(
                Some(repo_arg),
                "alpha_marker",
                Some("*.h"),
                10,
                None,
                None,
                Some("HEAD~1"),
            )
            .await
            .unwrap();
        assert!(only_header.contains("Found 1 results"), "{only_header}");

        let limited = engine
            .search_code(
                Some(repo_arg),
                "alpha_marker",
                None,
                1,
                None,
                None,
                Some("HEAD~1"),
            )
            .await
            .unwrap();
        assert!(limited.contains("Found 1 results"), "{limited}");

        let regex = engine
            .search_code(
                Some(repo_arg),
                "Alpha_M\\w+\\(void\\)",
                None,
                10,
                None,
                Some("regex"),
                Some("HEAD~1"),
            )
            .await
            .unwrap();
        assert!(regex.contains("Found 1 results"), "regex: {regex}");

        let apart = engine
            .search_code(
                Some(repo_arg),
                "first_term second_term",
                None,
                10,
                None,
                None,
                Some("HEAD~1"),
            )
            .await
            .unwrap();
        assert!(
            apart.contains("`xyz_split.c`"),
            "terms on two lines: {apart}"
        );

        let unknown = engine
            .search_code(
                Some(repo_arg),
                "alpha_marker",
                None,
                10,
                None,
                None,
                Some("no-such-rev"),
            )
            .await;
        assert!(unknown.is_err());
    }

    /// A file deleted by a later commit is absent from the working tree, and
    /// its history is still wanted.
    #[tokio::test]
    async fn get_file_history_answers_for_a_deleted_file() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        run_git(&repo, &["init", "-q"]);
        write_file(&repo.join("xyz_gone.txt"), "one\n");
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "add xyz_gone"]);
        run_git(&repo, &["rm", "-q", "xyz_gone.txt"]);
        run_git(&repo, &["commit", "-q", "-m", "remove xyz_gone"]);

        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                git_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let history = engine
            .get_file_history(repo.to_str().unwrap(), "xyz_gone.txt", 10)
            .await
            .unwrap();
        assert!(history.contains("add xyz_gone"), "history: {history}");
        assert!(history.contains("remove xyz_gone"), "history: {history}");

        let escape = engine
            .get_file_history(repo.to_str().unwrap(), "../outside.txt", 10)
            .await;
        assert!(escape.is_err());
    }

    /// The file a commit deletes is absent from the working tree, and it is
    /// exactly the file a review asks that commit's diff about.
    #[test]
    fn a_pathspec_need_not_exist_but_must_stay_in_the_repo() {
        assert!(validate_pathspec("test/test_ctests.py").is_ok());
        assert!(validate_pathspec("no/such/file/anywhere.c").is_ok());

        assert!(validate_pathspec("/etc/passwd").is_err());
        assert!(validate_pathspec("../outside.c").is_err());
        assert!(validate_pathspec("test/../../outside.c").is_err());
    }

    /// A repo's directory name is how it is talked about — in `--repos`, in a
    /// shell prompt, in the session's working directory — so it must resolve
    /// while it names exactly one indexed repo.
    #[tokio::test]
    async fn resolve_repo_accepts_an_unambiguous_bare_name() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("libfuse.git");
        std::fs::create_dir(&repo).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        assert_eq!(engine.resolve_repo("libfuse.git").unwrap(), repo_key);
        // `.git` is part of the directory name, not of the repo's name.
        assert_eq!(engine.resolve_repo("libfuse").unwrap(), repo_key);
        assert!(engine.resolve_repo("no-such-repo").is_err());
    }

    /// Two repos sharing a basename is exactly what passing a path settles, so
    /// the error has to name them rather than list every indexed repo.
    #[tokio::test]
    async fn resolve_repo_names_the_candidates_for_an_ambiguous_name() {
        let temp = TempDir::new().unwrap();
        let first = temp.path().join("a/linux.git");
        let second = temp.path().join("b/linux.git");
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        let engine = CodeIntelEngine::new(
            temp.path().join("index"),
            vec![first.clone(), second.clone()],
        )
        .await
        .unwrap();

        let err = engine.resolve_repo("linux").unwrap_err().to_string();
        assert!(err.contains("a/linux.git"), "{err}");
        assert!(err.contains("b/linux.git"), "{err}");
    }

    /// The qemu regression: mid-pass, list_repos said "No matching repository"
    /// and queries said "not found", so the client reindexed from scratch.
    #[tokio::test]
    async fn repo_without_a_finished_pass_answers_come_back_later() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap();
        let key = engine
            .register_unknown_repo(&repo.to_string_lossy())
            .expect("a directory with .git is adoptable");

        let busy = |error: anyhow::Error| {
            error
                .downcast_ref::<IndexBusy>()
                .is_some_and(|busy| busy.first_pass && busy.repo == key)
        };
        let listed = engine.list_repos_scoped(Some(&key), false).await;
        assert!(busy(listed.unwrap_err()));
        let queried = engine.get_symbol_definition(&key, "main", 0).await;
        assert!(busy(queried.unwrap_err()));
        let listing = engine.list_repos_scoped(None, false).await.unwrap();
        assert!(
            listing.contains("Being Indexed") && listing.contains(&key),
            "{listing}"
        );
    }

    /// get_excerpt with expand_to_scope returned the default window for a C
    /// function whose brace sits on its own line, starting in the function above.
    #[tokio::test]
    async fn excerpt_scope_is_the_enclosing_c_function() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(
            &repo.join("xyz.c"),
            "static int xyz_first(int value)\n\
             {\n\
             \tint doubled = value * 2;\n\
             \treturn doubled;\n\
             }\n\
             \n\
             static int xyz_second(int value)\n\
             {\n\
             \tint tripled = value * 3;\n\
             \tif (tripled > 9)\n\
             \t\ttripled = 9;\n\
             \treturn tripled;\n\
             }\n",
        );
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap();
        let key = engine
            .register_unknown_repo(&repo.to_string_lossy())
            .unwrap();
        engine.reindex(Some(&key)).await.unwrap();

        let excerpt = engine
            .get_excerpt(
                &key,
                "xyz.c",
                &[10],
                crate::extract::ExcerptConfig::default(),
            )
            .await
            .unwrap();
        assert!(excerpt.contains("Lines 7-13 "), "{excerpt}");
    }

    /// "(19/19 repos indexed)" was reported while qemu, adopted on top of 19
    /// configured repos, was still indexing; forgetting it then undercounted.
    #[tokio::test]
    async fn adopted_repo_counts_in_indexing_progress() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("main.c"), "int main(void) { return 0; }\n");
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap();
        let repo_arg = repo.to_string_lossy().into_owned();

        let key = engine.register_unknown_repo(&repo_arg).unwrap();
        // Registered but not indexed yet.
        assert_eq!(engine.indexing_progress(), (0, 1));
        engine.reindex(Some(&key)).await.unwrap();
        assert_eq!(engine.indexing_progress(), (1, 1));
        // A second pass adds nothing.
        engine.reindex(Some(&key)).await.unwrap();
        assert_eq!(engine.indexing_progress(), (1, 1));
        engine.forget_repo(&key).await.unwrap();
        assert_eq!(engine.indexing_progress(), (0, 0));
    }

    /// reindex on a new repo timed out on the update gate, and nothing ever
    /// indexed the repo it had just registered.
    #[tokio::test]
    async fn busy_reindex_of_a_new_repo_indexes_it_once_the_gate_is_free() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("main.c"), "int main(void) { return 0; }\n");
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap()
            .into_shared();
        let key = canonical_repo_key(&repo).unwrap();

        let other_update = engine.begin_update_window().await;
        let error = engine
            .reindex(Some(&repo.to_string_lossy()))
            .await
            .unwrap_err();
        assert!(
            error
                .downcast_ref::<IndexBusy>()
                .is_some_and(|busy| busy.first_pass),
            "{error}"
        );
        drop(other_update);

        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while !engine.repos.contains_key(&key) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{key} still unindexed 10s after the update gate was released"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    /// A cold reindex on the daemon path used to run the first pass inline,
    /// which on a large repo exceeds the upstream timeout. With the update
    /// gate free it now answers first-pass IndexBusy instead, and the
    /// deferred pass indexes the repo once reindex returns and drops its
    /// leases. A warm reindex still rebuilds inline.
    #[tokio::test]
    async fn cold_reindex_on_a_shared_engine_defers_the_first_pass() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("main.c"), "int main(void) { return 0; }\n");
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap()
            .into_shared();
        let key = canonical_repo_key(&repo).unwrap();

        let started = std::time::Instant::now();
        let error = engine
            .reindex(Some(&repo.to_string_lossy()))
            .await
            .unwrap_err();
        assert!(
            error
                .downcast_ref::<IndexBusy>()
                .is_some_and(|busy| busy.first_pass && busy.repo == key),
            "{error}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "cold reindex took {:?}, looks like it indexed inline",
            started.elapsed()
        );
        assert!(!engine.repos.contains_key(&key));

        // The deferred pass waits for reindex to drop its leases, indexes the
        // repo, and clears its marker when done.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while !engine.repos.contains_key(&key) || !engine.deferred_first_passes.lock().is_empty() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{key} still unindexed 10s after the deferred reindex"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let message = engine.reindex(Some(&repo.to_string_lossy())).await.unwrap();
        assert!(message.contains("Re-indexed"), "{message}");
    }

    /// get_index_status printed "Complete" next to "20/21 repositories" while
    /// a repo adopted after startup was still indexing.
    #[tokio::test]
    async fn index_status_is_not_complete_while_an_adopted_repo_is_unindexed() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("adopted");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("main.c"), "int main(void) { return 0; }\n");
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        let key = engine
            .register_unknown_repo(&repo.to_string_lossy())
            .unwrap();

        let status = engine.get_index_status(Some(&key)).await.unwrap();
        assert!(status.contains("In Progress"), "{status}");
        assert!(!status.contains("✓ Complete"), "{status}");

        engine.reindex(Some(&key)).await.unwrap();
        let status = engine.get_index_status(Some(&key)).await.unwrap();
        assert!(status.contains("✓ Complete"), "{status}");
    }

    /// With one indexed repo, naming it adds nothing the engine doesn't know.
    #[tokio::test]
    async fn resolve_repo_defaults_to_the_only_indexed_repo() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();

        assert_eq!(
            engine.resolve_repo("").unwrap(),
            canonical_repo_key(&repo).unwrap()
        );
    }

    /// Regression: a submodule path answered "Repository not found" although
    /// the parent repo's index holds the submodule's sources.
    #[tokio::test]
    async fn resolve_repo_maps_a_submodule_to_its_parent_repo() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        let submodule = repo.join("xyz_sub");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(
            &repo.join(".gitmodules"),
            "[submodule \"xyz_sub\"]\n\tpath = xyz_sub\n\turl = ../xyz_sub\n",
        );
        write_file(&submodule.join(".git"), "gitdir: ../.git/modules/xyz_sub\n");
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();

        assert_eq!(
            engine.resolve_repo(&submodule.to_string_lossy()).unwrap(),
            canonical_repo_key(&repo).unwrap()
        );
        let submodule_key = engine
            .register_unknown_repo(&submodule.to_string_lossy())
            .unwrap();
        assert_eq!(
            engine.resolve_repo(&submodule.to_string_lossy()).unwrap(),
            submodule_key
        );
    }

    /// Regression: a search naming two identifiers answered with one file that
    /// had them and four that had neither — the tokenizer indexes an
    /// identifier's parts, so a file using the common parts matched.
    #[tokio::test]
    async fn hybrid_search_keeps_only_results_carrying_a_typed_term() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        write_file(
            &repo.join("target.c"),
            "void widget_stop_engine(struct widget *w)\n{\n\tw->running = 0;\n}\n",
        );
        // Uses every part of the name, and never the name.
        let noise = "\tstop(engine);\n\twidget(engine);\n\tstop(widget);\n".repeat(40);
        write_file(&repo.join("noise.c"), &noise);

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.reindex_all().await.unwrap();

        let out = engine
            .hybrid_search(
                "widget_stop_engine",
                Some(repo.to_str().unwrap()),
                5,
                "hybrid",
                None,
            )
            .await
            .unwrap();

        assert!(out.contains("target.c"), "the file with the name: {out}");
        assert!(
            !out.contains("noise.c"),
            "a file with only the name's parts must not place: {out}"
        );
    }

    /// When nothing carries the name, the partial matches are the whole answer:
    /// returning them beats an empty result, as long as the answer says so.
    #[tokio::test]
    async fn hybrid_search_falls_back_to_partial_matches() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let noise = "\tstop(engine);\n\twidget(engine);\n\tstop(widget);\n".repeat(40);
        write_file(&repo.join("noise.c"), &noise);

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.reindex_all().await.unwrap();

        let out = engine
            .hybrid_search(
                "widget_stop_engine",
                Some(repo.to_str().unwrap()),
                5,
                "hybrid",
                None,
            )
            .await
            .unwrap();

        assert!(out.contains("noise.c"), "partial matches are kept: {out}");
        assert!(
            out.contains("match parts of them only"),
            "the answer has to say they are partial: {out}"
        );
    }

    /// Regression: a term on two consecutive lines came back as two results,
    /// one per line, each carrying the same context lines around it.
    #[tokio::test]
    async fn search_code_returns_a_region_once() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        write_file(
            &repo.join("optparse.c"),
            "static void usage(void)\n\
             {\n\
             \tprintf(\" --verbose\\t print more\\n\"\n\
             \t       \" --verbose=all  print everything\\n\");\n\
             \texit(1);\n\
             }\n",
        );

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.reindex_all().await.unwrap();

        let out = engine
            .search_code(
                Some(repo.to_str().unwrap()),
                "--verbose",
                None,
                10,
                None,
                None,
                None,
            )
            .await
            .unwrap();

        assert_eq!(
            out.matches("`optparse.c`").count(),
            1,
            "consecutive matches are one region: {out}"
        );
    }

    /// A search whose hits all lie outside the index_filter answers with
    /// the filter named as the reason, not a bare zero.
    #[tokio::test]
    async fn search_code_names_index_filter_as_the_reason_for_zero() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        write_file(&repo.join("kept/xyz_kept.rs"), "pub fn xyz_kept() {}\n");
        write_file(&repo.join("other/xyz_other.rs"), "pub fn xyz_other() {}\n");
        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                index_filter: vec!["kept".to_string()],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let missed = engine
            .search_code(
                Some(&repo_key),
                "xyz_other",
                Some("other/*"),
                100,
                None,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(missed.contains("Found 0 results"), "{}", missed);
        assert!(missed.contains("indexes only `kept`"), "{}", missed);
        assert!(missed.contains("`other/*`"), "{}", missed);

        let found = engine
            .search_code(Some(&repo_key), "xyz_kept", None, 100, None, None, None)
            .await
            .unwrap();
        assert!(found.contains("xyz_kept"), "{}", found);
        assert!(!found.contains("indexes only"), "{}", found);
    }

    /// Regression: six results were the same location, one per index
    /// generation the file had been through.
    #[tokio::test]
    async fn semantic_search_returns_a_location_once() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        write_file(&repo.join("sample.c"), "int validate_tag(void);\n");

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        // Re-index a file without removing what the last generation left.
        for _ in 0..6 {
            engine
                .search_index
                .index_file(&repo_key, "sample.c", "int validate_tag(void);\n");
        }

        let out = engine
            .semantic_search(Some(&repo_key), "validate tag", 6, None, None)
            .await
            .unwrap();

        assert_eq!(
            out.matches("sample.c (score").count(),
            1,
            "one location, one result: {out}"
        );
    }

    /// Regression: a request for lines 1-5000 of a large file was answered
    /// with a `Lines 1-5000` header over a body that stopped at line 1346 —
    /// the budget was applied after the header had been written.
    #[tokio::test]
    async fn get_file_header_names_the_range_it_returns() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let long_file = (1..=5000)
            .map(|n| format!("\tsome_call_number_{}(argument, argument, argument);", n))
            .collect::<Vec<_>>()
            .join("\n");
        write_file(&repo.join("big.c"), &long_file);

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let out = engine
            .get_file(
                repo.to_str().unwrap(),
                "big.c",
                Some(1),
                Some(5000),
                None,
                false,
            )
            .await
            .unwrap();

        let header = out.lines().find(|l| l.starts_with("Lines ")).unwrap();
        let last_line: usize = header
            .trim_start_matches("Lines 1-")
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();

        assert!(last_line < 5000, "budget must bite for this file: {header}");
        assert!(
            out.contains(&format!("some_call_number_{}(", last_line)),
            "header names line {last_line}, which the body does not contain"
        );
        assert!(
            !out.contains(&format!("some_call_number_{}(", last_line + 1)),
            "body runs past the line the header names"
        );
        assert!(out.contains(&format!("start_line={}", last_line + 1)));
    }

    /// Regression: both bounds index into the line vector, so a range the file
    /// cannot satisfy used to abort the whole tool call with a slice panic.
    #[tokio::test]
    async fn get_file_refuses_a_range_the_file_cannot_satisfy() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        write_file(&repo.join("short.c"), "one\ntwo\nthree\n");

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let repo = repo.to_str().unwrap();

        let past_eof = engine
            .get_file(repo, "short.c", Some(99000), Some(99010), None, false)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            past_eof.contains("past the end") && past_eof.contains("3 lines"),
            "error must name the file length: {past_eof}"
        );

        let reversed = engine
            .get_file(repo, "short.c", Some(3), Some(1), None, false)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            reversed.contains("start_line 3 is after end_line 1"),
            "error must name both bounds: {reversed}"
        );

        // The bounds a short file does satisfy still answer.
        let clamped = engine
            .get_file(repo, "short.c", Some(2), Some(99), None, false)
            .await
            .unwrap();
        assert!(clamped.contains("Lines 2-3 of 3"), "{clamped}");
    }

    /// A long file read without a line range answers with its symbol outline,
    /// so the caller asks for the range it needs instead of the whole file.
    #[tokio::test]
    async fn get_file_returns_an_outline_for_a_long_file() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let mut long_file = String::from("int xyz_fn(int a)\n{\n\treturn a;\n}\n");
        for n in 5..=496 {
            long_file.push_str(&format!("/* filler {} */\n", n));
        }
        long_file.push_str("int xyz_other(int b)\n{\n\treturn b;\n}\n");
        write_file(&repo.join("xyz.c"), &long_file);
        write_file(
            &repo.join("short.c"),
            "int xyz_short(void)\n{\n\treturn 0;\n}\n",
        );

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let outline = engine
            .get_file(&repo_key, "xyz.c", None, None, None, false)
            .await
            .unwrap();
        assert!(outline.contains("500 lines"), "{outline}");
        assert!(outline.contains("Function xyz_fn 1-4"), "{outline}");
        assert!(outline.contains("Function xyz_other 497-500"), "{outline}");
        assert!(outline.contains("full=true"), "{outline}");
        assert!(
            !outline.contains("filler"),
            "outline must not carry the content: {outline}"
        );

        let full = engine
            .get_file(&repo_key, "xyz.c", None, None, None, true)
            .await
            .unwrap();
        assert!(full.contains("filler 250"), "{full}");

        let short = engine
            .get_file(&repo_key, "short.c", None, None, None, false)
            .await
            .unwrap();
        assert!(short.contains("return 0;"), "{short}");
    }

    /// The lease is what a query consults to decide between answering and
    /// EAGAIN: while an update holds the write side no read lease is handed
    /// out, and the grace bounds how long the query waits to find that out.
    #[tokio::test]
    async fn query_lease_is_refused_while_an_update_holds_the_repo() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        assert!(engine.try_query_lease(&repo_key).await.is_some());

        let update = engine
            .index_update_leases(std::slice::from_ref(&repo_key))
            .await;
        let waited = std::time::Instant::now();
        assert!(engine.try_query_lease(&repo_key).await.is_none());
        assert!(waited.elapsed() >= INDEX_LEASE_GRACE);

        drop(update);
        assert!(engine.try_query_lease(&repo_key).await.is_some());
    }

    /// A second `reindex` colliding with an update already running for the
    /// same repo must return EAGAIN within the lease grace, not queue
    /// behind however long that update takes.
    #[tokio::test]
    async fn reindex_returns_eagain_when_colliding_with_a_running_update() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();
        // First pass already completed, so the collision below exercises the
        // "update in progress" message, not the first-pass one.
        engine.reindex(Some(&repo_key)).await.unwrap();

        let update = engine
            .index_update_leases(std::slice::from_ref(&repo_key))
            .await;
        let waited = std::time::Instant::now();
        let err = engine.reindex(Some(&repo_key)).await.unwrap_err();
        assert!(
            waited.elapsed() < INDEX_LEASE_GRACE + std::time::Duration::from_secs(5),
            "blocked instead of returning EAGAIN: {:?}",
            waited.elapsed()
        );
        assert!(err.to_string().contains("EAGAIN"), "{err}");
        drop(update);
    }

    /// get_index_status's "Not indexed yet" line must say whether indexing
    /// is actively running for this repo (its write lease held) or only
    /// queued (registered, lease not taken yet) — a caller deciding whether
    /// to wait needs that difference, not a flat "not indexed".
    #[tokio::test]
    async fn index_status_distinguishes_active_indexing_from_queued() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![])
            .await
            .unwrap();
        let repo_key = engine
            .register_unknown_repo(&repo.to_string_lossy())
            .unwrap();

        let status = engine.get_index_status(Some(&repo_key)).await.unwrap();
        assert!(status.contains("Queued for indexing"), "{status}");

        let update = engine
            .index_update_leases(std::slice::from_ref(&repo_key))
            .await;
        let status = engine.get_index_status(Some(&repo_key)).await.unwrap();
        assert!(status.contains("Indexing in progress"), "{status}");
        drop(update);
    }

    /// A linked worktree has no config.yaml entry of its own; it must
    /// inherit its main repo's index_filter rather than falling back to
    /// the group defaults applied to every other unlisted repo.
    #[tokio::test]
    async fn worktree_inherits_its_main_repos_index_filter() {
        let temp = TempDir::new().unwrap();
        let main = temp.path().join("main");
        std::fs::create_dir_all(&main).unwrap();
        run_git(&main, &["init", "-q"]);
        run_git(&main, &["commit", "--allow-empty", "-q", "-m", "init"]);

        let worktree = temp.path().join("worktree");
        run_git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                worktree.to_str().unwrap(),
                "-b",
                "wt",
            ],
        );

        let options = EngineOptions {
            repo_settings: vec![crate::config::schema::RepoEntrySettings {
                path: main.clone(),
                index_filter: vec!["only-this".to_string()],
                ..Default::default()
            }],
            ..EngineOptions::default()
        };
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![main.clone(), worktree.clone()],
            options,
        )
        .await
        .unwrap();

        let main_filter = engine.repo_settings_for_path(&main).index_filter.len();
        let worktree_filter = engine.repo_settings_for_path(&worktree).index_filter.len();
        assert_eq!(
            worktree_filter, main_filter,
            "worktree did not inherit the main repo's index_filter"
        );
        assert_eq!(worktree_filter, 1);
    }

    /// A worktree first seen by reindex, after the engine was built, must
    /// get its main repo's settings in index_filter lookups too.
    #[tokio::test]
    async fn worktree_registered_after_startup_inherits_index_filter() {
        let temp = TempDir::new().unwrap();
        let main = temp.path().join("main");
        std::fs::create_dir_all(&main).unwrap();
        run_git(&main, &["init", "-q"]);
        run_git(&main, &["commit", "--allow-empty", "-q", "-m", "init"]);

        let worktree = temp.path().join("worktree");
        run_git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                worktree.to_str().unwrap(),
                "-b",
                "wt",
            ],
        );

        let options = EngineOptions {
            repo_settings: vec![crate::config::schema::RepoEntrySettings {
                path: main.clone(),
                index_filter: vec!["only-this".to_string()],
                ..Default::default()
            }],
            ..EngineOptions::default()
        };
        let engine =
            CodeIntelEngine::with_options(temp.path().join("index"), vec![main.clone()], options)
                .await
                .unwrap();
        let worktree_key = engine
            .register_unknown_repo(&worktree.to_string_lossy())
            .unwrap();

        assert_eq!(engine.repo_index_filter_rules(&worktree_key).len(), 1);
        assert_eq!(
            engine
                .repo_settings_for_path(Path::new(&worktree_key))
                .index_filter
                .len(),
            1
        );
    }

    /// list_repos and get_index_status must say which repo a worktree
    /// belongs to, not show it as an unrelated repository.
    #[tokio::test]
    async fn list_repos_and_index_status_name_a_worktrees_main_repo() {
        let temp = TempDir::new().unwrap();
        let main = temp.path().join("main");
        std::fs::create_dir_all(&main).unwrap();
        run_git(&main, &["init", "-q"]);
        run_git(&main, &["commit", "--allow-empty", "-q", "-m", "init"]);

        let worktree = temp.path().join("worktree");
        run_git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                worktree.to_str().unwrap(),
                "-b",
                "wt",
            ],
        );

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![main.clone()])
            .await
            .unwrap();
        let main_key = canonical_repo_key(&main).unwrap();
        engine.reindex(Some(&main_key)).await.unwrap();
        let worktree_key = engine
            .register_unknown_repo(&worktree.to_string_lossy())
            .unwrap();

        let status = engine.get_index_status(Some(&worktree_key)).await.unwrap();
        assert!(
            status.contains(&format!("Worktree of: `{}`", main_key)),
            "{status}"
        );

        engine.reindex(Some(&worktree_key)).await.unwrap();
        let listing = engine
            .list_repos_scoped(Some(&worktree_key), false)
            .await
            .unwrap();
        assert!(
            listing.contains("Worktree of") && listing.contains(&main_key),
            "{listing}"
        );

        let main_listing = engine
            .list_repos_scoped(Some(&main_key), false)
            .await
            .unwrap();
        assert!(!main_listing.contains("Worktree of"), "{main_listing}");
    }

    /// The watcher grows one `IndexUpdateLeases` as file-change events for
    /// different repos land, rather than acquiring the full set only once a
    /// debounce batch is known — this is what lets a repo's write lease start
    /// at its first change event instead of at the batch flush. A repo not
    /// yet `add()`ed must stay answerable; one just added must not.
    #[tokio::test]
    async fn update_window_grows_incrementally_across_repos() {
        let temp = TempDir::new().unwrap();
        let repo_a = temp.path().join("repo_a");
        let repo_b = temp.path().join("repo_b");
        std::fs::create_dir(&repo_a).unwrap();
        std::fs::create_dir(&repo_b).unwrap();
        let engine = CodeIntelEngine::new(
            temp.path().join("index"),
            vec![repo_a.clone(), repo_b.clone()],
        )
        .await
        .unwrap();
        let key_a = canonical_repo_key(&repo_a).unwrap();
        let key_b = canonical_repo_key(&repo_b).unwrap();

        let mut window = engine.begin_update_window().await;
        assert!(!window.covers(&key_a));
        assert!(!window.covers(&key_b));
        assert!(engine.try_query_lease(&key_a).await.is_some());
        assert!(engine.try_query_lease(&key_b).await.is_some());

        window.add(&engine, &key_a).await;
        assert!(window.covers(&key_a));
        assert!(engine.try_query_lease(&key_a).await.is_none());
        assert!(engine.try_query_lease(&key_b).await.is_some());

        window.add(&engine, &key_b).await;
        assert!(window.covers(&key_b));
        assert!(engine.try_query_lease(&key_b).await.is_none());

        drop(window);
        assert!(engine.try_query_lease(&key_a).await.is_some());
        assert!(engine.try_query_lease(&key_b).await.is_some());
    }

    /// Regression: a repo the server did not know got the status of every
    /// other repo, which read as if it were indexed or simply missing.
    #[tokio::test]
    async fn index_status_answers_for_the_requested_repo_only() {
        let temp = TempDir::new().unwrap();
        let repo_a = temp.path().join("repo_a");
        let repo_b = temp.path().join("repo_b");
        let unknown = temp.path().join("unknown");
        for repo in [&repo_a, &repo_b, &unknown] {
            std::fs::create_dir_all(repo.join(".git")).unwrap();
            std::fs::write(repo.join("lib.rs"), "pub fn f() -> u32 { 1 }\n").unwrap();
        }
        let engine = CodeIntelEngine::new(
            temp.path().join("index"),
            vec![repo_a.clone(), repo_b.clone()],
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let key_a = canonical_repo_key(&repo_a).unwrap();
        let key_b = canonical_repo_key(&repo_b).unwrap();

        assert!(engine
            .get_index_status(Some(unknown.to_str().unwrap()))
            .await
            .is_err());

        let scoped = engine.get_index_status(Some(&key_a)).await.unwrap();
        assert!(scoped.contains(&format!("`{}`", key_a)), "{scoped}");
        assert!(!scoped.contains(&format!("`{}`", key_b)), "{scoped}");
        assert!(!scoped.contains("## Enabled Features"), "{scoped}");

        let all = engine.get_index_status(None).await.unwrap();
        assert!(all.contains(&format!("`{}`", key_b)), "{all}");
        assert!(all.contains("## Enabled Features"), "{all}");
    }

    /// Regression: after an INDEX_LOGIC_VERSION bump, unchanged C/C++ files
    /// reused the symbols the older indexer had persisted.
    #[tokio::test]
    async fn prior_symbols_from_another_logic_version_are_not_reused() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(repo.join("lib.rs"), "pub fn f() -> u32 { 1 }\n").unwrap();
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                persist_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();

        let prior = engine.load_prior_file_symbols(&repo).unwrap();
        assert!(prior.contains_key("lib.rs"), "{:?}", prior.keys());

        let store = engine.index_store.as_ref().unwrap();
        let mut persisted = store.load_repo(&repo).unwrap();
        persisted.logic_version = crate::persist::INDEX_LOGIC_VERSION - 1;
        store.save_full(&persisted).unwrap();
        assert!(engine.load_prior_file_symbols(&repo).is_none());
    }

    /// Regression: with --persist, an index built without index_filter was
    /// served unchanged after the filter was set, git HEAD being the same.
    #[tokio::test]
    async fn persisted_index_is_rebuilt_when_index_filter_changes() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        write_file(&repo.join("kept/xyz_kept.rs"), "pub fn xyz_kept() {}\n");
        write_file(&repo.join("other/xyz_other.rs"), "pub fn xyz_other() {}\n");
        run_git(&repo, &["init", "-q"]);
        run_git(&repo, &["add", "."]);
        run_git(&repo, &["commit", "-q", "-m", "init"]);

        let open_engine = |index_filter: Vec<String>| {
            CodeIntelEngine::with_options(
                temp.path().join("index"),
                vec![repo.clone()],
                EngineOptions {
                    persist_enabled: true,
                    index_filter,
                    ..Default::default()
                },
            )
        };
        let unfiltered = open_engine(Vec::new()).await.unwrap();
        unfiltered.complete_initialization().await.unwrap();
        drop(unfiltered);

        let filtered = open_engine(vec!["kept".to_string()]).await.unwrap();
        filtered.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();
        let names: Vec<String> = filtered
            .symbols
            .get(&repo_key)
            .unwrap()
            .iter()
            .map(|symbol| symbol.name.clone())
            .collect();
        assert!(names.contains(&"xyz_kept".to_string()), "{names:?}");
        assert!(!names.contains(&"xyz_other".to_string()), "{names:?}");
    }

    /// The sweep exists to bound what stdio delegation adds to a long-running
    /// server, so it must leave the repos that server was started with alone
    /// however long they sit -- those are its declared set.
    #[tokio::test]
    async fn idle_sweep_drops_the_adopted_repo_and_keeps_the_configured_one() {
        let temp = TempDir::new().unwrap();
        let configured = temp.path().join("configured");
        let adopted = temp.path().join("adopted");
        for repo in [&configured, &adopted] {
            std::fs::create_dir_all(repo.join(".git")).unwrap();
            std::fs::write(repo.join("lib.rs"), "pub fn f() -> u32 { 1 }\n").unwrap();
        }

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![configured.clone()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        engine
            .reindex(Some(adopted.to_str().unwrap()))
            .await
            .expect("adopting a repo the engine was not started with");

        // Age every stamp past the deadline: origin, not idleness, is what must
        // decide here.
        for repo in engine.repo_paths.read().iter() {
            repo.last_used.store(0, Ordering::Relaxed);
        }
        engine
            .sweep_idle_repos(std::time::Duration::from_secs(60))
            .await;

        let surviving = engine.registered_repo_paths();
        assert!(
            surviving.iter().any(|path| path == &configured),
            "a configured repo must survive any idle time: {surviving:?}"
        );
        assert!(
            !surviving.iter().any(|path| path == &adopted),
            "an idle adopted repo must be dropped: {surviving:?}"
        );
    }

    /// `UblkClient.start` is how the source and a review note name the method;
    /// the symbol table holds it under `start`.
    #[tokio::test]
    async fn a_dotted_method_name_resolves_to_its_definition() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(
            repo.join("run-system-tests.py"),
            "class UblkClient:\n    def start(self):\n        return 1\n",
        )
        .unwrap();

        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();

        let definition = engine
            .get_symbol_definition(repo.to_str().unwrap(), "UblkClient.start", 2)
            .await
            .expect("a dotted method name must reach the method");
        assert!(
            definition.contains("def start"),
            "definition of the dotted name: {definition}"
        );
    }

    /// A repo the server was not started with — every adopted one, since
    /// adoption is a reindex over HTTP — must get the git tools too.
    #[tokio::test]
    async fn a_repo_registered_after_startup_answers_the_git_tools() {
        fn git(repo: &Path, args: &[&str]) {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(repo)
                .status()
                .expect("git");
            assert!(status.success(), "git {args:?}");
        }

        let temp = TempDir::new().unwrap();
        let configured = temp.path().join("configured");
        let adopted = temp.path().join("adopted");
        for repo in [&configured, &adopted] {
            std::fs::create_dir_all(repo).unwrap();
            std::fs::write(repo.join("lib.rs"), "pub fn f() -> u32 { 1 }\n").unwrap();
        }
        git(&adopted, &["init", "-q"]);
        git(&adopted, &["add", "lib.rs"]);
        git(
            &adopted,
            &[
                "-c",
                "user.name=narsil",
                "-c",
                "user.email=narsil@example.com",
                "commit",
                "-q",
                "-m",
                "add lib.rs",
            ],
        );

        let options = EngineOptions {
            git_enabled: true,
            ..EngineOptions::default()
        };
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![configured.clone()],
            options,
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();

        engine
            .reindex(Some(adopted.to_str().unwrap()))
            .await
            .expect("adopting a repo the engine was not started with");

        let history = engine
            .get_file_history(adopted.to_str().unwrap(), "lib.rs", 5)
            .await
            .expect("an adopted repo must answer the git tools");
        assert!(
            history.contains("add lib.rs"),
            "history of the adopted repo: {history}"
        );
    }

    #[tokio::test]
    async fn callers_answer_once_the_asked_repo_finished_its_startup_pass() {
        let temp = TempDir::new().unwrap();
        let indexed = temp.path().join("indexed");
        let waiting = temp.path().join("waiting");
        for repo in [&indexed, &waiting] {
            std::fs::create_dir_all(repo.join(".git")).unwrap();
            write_file(
                &repo.join("lib.rs"),
                "pub fn target() {}\npub fn caller() { target(); }\n",
            );
        }
        let engine = Arc::new(
            CodeIntelEngine::with_options(
                temp.path().join("index"),
                vec![indexed.clone(), waiting.clone()],
                EngineOptions {
                    call_graph_enabled: true,
                    ..EngineOptions::default()
                },
            )
            .await
            .unwrap(),
        );
        let indexed_key = engine.resolve_repo(indexed.to_str().unwrap()).unwrap();
        let waiting_key = engine.resolve_repo(waiting.to_str().unwrap()).unwrap();

        // The query lease keeps complete_initialization() waiting before the second repo.
        let lease = engine.try_query_lease(&waiting_key).await.unwrap();
        let initialization = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move { engine.complete_initialization().await }
        });
        let callers = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let window = response_budget::ListWindow::new(0, 0);
                let answer = engine
                    .get_callers(&indexed_key, "target", false, 1, None, window)
                    .await;
                if let Ok(callers) = answer {
                    return callers;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("get_callers refused a repo whose startup pass had finished");
        assert!(callers.contains("caller"), "{callers}");
        assert!(!engine.is_fully_initialized());

        drop(lease);
        initialization.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn cached_repo_answers_find_symbols_during_its_startup_pass() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        write_file(
            &repo.join("lib.rs"),
            "pub fn xyz_target() {}\npub fn xyz_caller() { xyz_target(); }\n",
        );
        run_git(&repo, &["init", "-q"]);
        run_git(&repo, &["add", "."]);
        run_git(&repo, &["commit", "-q", "-m", "init"]);
        let open_engine = || {
            CodeIntelEngine::with_options(
                temp.path().join("index"),
                vec![repo.clone()],
                EngineOptions {
                    persist_enabled: true,
                    call_graph_enabled: true,
                    ..EngineOptions::default()
                },
            )
        };
        let first = open_engine().await.unwrap();
        first.complete_initialization().await.unwrap();
        drop(first);

        let engine = Arc::new(open_engine().await.unwrap());
        let repo_key = canonical_repo_key(&repo).unwrap();
        let registry = crate::tool_handlers::ToolRegistry::new();

        // The query lease keeps complete_initialization() queued on the write lease.
        let lease = engine.try_query_lease(&repo_key).await.unwrap();
        let initialization = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move { engine.complete_initialization().await }
        });
        while engine.index_lease(&repo_key).try_read().is_ok() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let symbols = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            registry.dispatch(
                "find_symbols",
                &engine,
                serde_json::json!({ "repo": repo_key, "pattern": "xyz_target" }),
            ),
        )
        .await
        .expect("find_symbols waited for the startup pass")
        .unwrap();
        assert!(symbols.contains("xyz_target"), "{symbols}");
        let callers = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            registry.dispatch(
                "get_callers",
                &engine,
                serde_json::json!({ "repo": repo_key, "function": "xyz_target" }),
            ),
        )
        .await;
        assert!(callers.is_err(), "get_callers answered: {callers:?}");

        drop(lease);
        initialization.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_repo_adopted_after_watch_startup_reports_new_callers() {
        let temp = TempDir::new().unwrap();
        let configured = temp.path().join("configured");
        let adopted = temp.path().join("adopted");
        for repo in [&configured, &adopted] {
            std::fs::create_dir_all(repo.join(".git")).unwrap();
            write_file(
                &repo.join("lib.rs"),
                "pub fn target() {}\npub fn caller() {}\n",
            );
        }
        let engine = Arc::new(
            CodeIntelEngine::with_options(
                temp.path().join("index"),
                vec![configured],
                EngineOptions {
                    watch_enabled: true,
                    call_graph_enabled: true,
                    ..EngineOptions::default()
                },
            )
            .await
            .unwrap(),
        );
        engine.complete_initialization().await.unwrap();
        let (_watcher, mut changes) = Arc::clone(&engine).create_async_file_watcher().unwrap();
        let repo = adopted.to_str().unwrap();
        engine.reindex(Some(repo)).await.unwrap();
        assert!(engine
            .call_graphs
            .get(repo)
            .unwrap()
            .get_callers("target")
            .is_empty());

        let source = adopted.join("lib.rs");
        write_file(
            &source,
            "pub fn target() {}\npub fn caller() { target(); }\n",
        );
        let batch = tokio::time::timeout(std::time::Duration::from_secs(5), changes.recv())
            .await
            .expect("no file-change event for the adopted repository")
            .expect("watcher stopped");
        assert!(batch.changes.iter().any(|change| change.path == source));
        engine.process_file_changes(&batch.changes).await.unwrap();
        drop(batch);
        let graph = engine.call_graphs.get(repo).unwrap();
        let callers = graph.get_callers("target");
        assert_eq!(callers.len(), 1);
        assert_eq!(callers[0].target, "lib.rs::caller");
    }

    /// The watch batch that carries `path`, skipping earlier batches.
    async fn watch_batch_with(
        batches: &mut tokio::sync::mpsc::Receiver<crate::persist::WatchBatch>,
        path: &Path,
    ) -> crate::persist::WatchBatch {
        loop {
            let batch = tokio::time::timeout(std::time::Duration::from_secs(5), batches.recv())
                .await
                .unwrap_or_else(|_| panic!("no watch batch with {path:?}"))
                .expect("watcher stopped");
            if batch.changes.iter().any(|change| change.path == path) {
                return batch;
            }
        }
    }

    /// A query is answered while the watcher applies an ignored file or a
    /// file outside --index-filter, which only reaches the definition map.
    #[tokio::test]
    async fn a_watch_batch_takes_the_repo_lease_only_for_changes_a_query_can_see() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("src/caller.rs"), "pub fn caller_fn() {}\n");
        write_file(&repo.join("lib/helper.rs"), "pub fn helper_fn() {}\n");
        let engine = Arc::new(
            CodeIntelEngine::with_options(
                temp.path().join("index"),
                vec![repo.clone()],
                EngineOptions {
                    watch_enabled: true,
                    persist_enabled: true,
                    index_filter: vec!["src".to_string()],
                    ..EngineOptions::default()
                },
            )
            .await
            .unwrap(),
        );
        engine.complete_initialization().await.unwrap();
        engine.catch_up_on_definition_maps().await;
        let store = engine.index_store.as_ref().unwrap();
        assert!(store.definition_stats(&repo).is_some(), "no definition map");
        let repo_key = canonical_repo_key(&repo).unwrap();
        let (_watcher, mut batches) = Arc::clone(&engine).create_async_file_watcher().unwrap();

        let hidden = repo.join("src/.cache/caller.rs");
        write_file(&hidden, "pub fn hidden_copy_fn() {}\n");
        let batch = watch_batch_with(&mut batches, &hidden).await;
        assert!(
            engine.index_lease(&repo_key).try_read().is_ok(),
            "a batch with a hidden file holds the repo lease"
        );
        drop(batch);

        let out_of_scope = repo.join("lib/helper.rs");
        write_file(&out_of_scope, "pub fn helper_added_later_fn() {}\n");
        let batch = watch_batch_with(&mut batches, &out_of_scope).await;
        assert!(
            engine.index_lease(&repo_key).try_read().is_ok(),
            "a batch with a file outside --index-filter holds the repo lease"
        );
        engine.process_file_changes(&batch.changes).await.unwrap();
        drop(batch);
        let hits = store
            .definitions_of(&repo, &["helper_added_later_fn".to_string()])
            .unwrap();
        assert_eq!(hits.len(), 1, "the definition map missed the edit");

        let in_scope = repo.join("src/caller.rs");
        write_file(&in_scope, "pub fn caller_changed_fn() {}\n");
        let batch = watch_batch_with(&mut batches, &in_scope).await;
        assert!(
            engine.index_lease(&repo_key).try_read().is_err(),
            "a batch with an in-scope file leaves the repo open to queries"
        );
        drop(batch);
    }

    /// get_symbol_definition answers for a symbol whose defining file sits
    /// outside --index-filter: the symbol tables hold only indexed files, but
    /// the definition map is built from every walked file and names the
    /// out-of-scope file, which is then re-parsed for the line span.
    #[tokio::test]
    async fn get_symbol_definition_falls_back_to_the_definition_map() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("src/caller.c"), "void helper_fn(void) {}\n");
        write_file(
            &repo.join("kernel/fork.c"),
            "void __put_task_struct(void) {\n\tint released = 0;\n\t(void)released;\n}\n",
        );
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                persist_enabled: true,
                index_filter: vec!["src".to_string()],
                ..EngineOptions::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        engine.catch_up_on_definition_maps().await;
        let repo_key = canonical_repo_key(&repo).unwrap();

        // The out-of-scope file contributes no symbols to the index.
        let output = engine
            .find_symbols(&repo_key, None, Some("__put_task_struct"), None, None, 100)
            .await
            .unwrap();
        assert!(
            output.contains("Found 0 symbols"),
            "kernel/fork.c should be outside the index, got:\n{output}"
        );

        let output = engine
            .get_symbol_definition(&repo_key, "__put_task_struct", 3)
            .await
            .unwrap();
        assert!(
            output.contains("kernel/fork.c"),
            "definition map fallback should name the out-of-scope file, got:\n{output}"
        );
        assert!(
            output.contains("definition map"),
            "the answer should say the definition map located it, got:\n{output}"
        );
        assert!(
            output.contains("__put_task_struct(void)"),
            "the re-parsed definition should be shown, got:\n{output}"
        );
    }

    /// get_callers names the defining file when an index filter dropped it,
    /// instead of reporting the symbol as not found: the definition map is
    /// built from every walked file, so it still names the out-of-scope file,
    /// but the call graph holds no nodes for it.
    #[tokio::test]
    async fn get_callers_names_the_file_an_index_filter_dropped() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write_file(&repo.join("src/caller.c"), "void helper_fn(void) {}\n");
        write_file(
            &repo.join("kernel/fork.c"),
            "void __put_task_struct(void) {\n\tint released = 0;\n\t(void)released;\n}\n",
        );
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                persist_enabled: true,
                call_graph_enabled: true,
                index_filter: vec!["src".to_string()],
                ..EngineOptions::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        engine.catch_up_on_definition_maps().await;
        let repo_key = canonical_repo_key(&repo).unwrap();

        let err = engine
            .get_callers(
                &repo_key,
                "__put_task_struct",
                false,
                1,
                None,
                response_budget::ListWindow::new(0, 0),
            )
            .await
            .expect_err("an out-of-scope definition has no callers to list");
        let message = format!("{err}");
        assert!(
            message.contains("kernel/fork.c"),
            "the error should name the defining file, got: {message}"
        );
        assert!(
            message.contains("not indexed"),
            "the error should say the file is not indexed, got: {message}"
        );
        assert!(
            message.contains("--index-filter"),
            "the error should name the filter that dropped the file, got: {message}"
        );
    }

    /// A repo named by a query is stamped, which is what keeps one in active
    /// use out of the sweep however long the server runs.
    #[tokio::test]
    async fn resolving_a_repo_stamps_it_as_used() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();

        for registered in engine.repo_paths.read().iter() {
            registered.last_used.store(0, Ordering::Relaxed);
        }
        engine
            .resolve_repo(repo.to_str().unwrap())
            .expect("resolve");

        let stamp = engine.repo_paths.read()[0]
            .last_used
            .load(Ordering::Relaxed);
        assert!(stamp > 0, "resolve_repo must record the use");
    }

    /// A watch batch names files; the update window needs the repos they belong
    /// to, once each, so one checkout burst takes one lease per repo.
    #[tokio::test]
    async fn repos_for_changes_maps_files_to_their_repo_once() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        let engine = CodeIntelEngine::new(temp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();

        let changes = vec![
            crate::persist::FileChange {
                path: repo.join("a.rs"),
                change_type: crate::persist::ChangeType::Modified,
            },
            crate::persist::FileChange {
                path: repo.join("sub/b.rs"),
                change_type: crate::persist::ChangeType::Created,
            },
            crate::persist::FileChange {
                path: temp.path().join("outside/c.rs"),
                change_type: crate::persist::ChangeType::Modified,
            },
        ];

        assert_eq!(
            engine.repos_for_changes(&changes),
            vec![canonical_repo_key(&repo).unwrap()]
        );
    }

    /// linux.git has 41k contributor identities; the default page must show the
    /// top of the ranking and say what it left out.
    #[test]
    fn render_contributors_caps_and_keeps_the_ranking() {
        let contributors: Vec<(String, usize)> = (0..100)
            .map(|rank| (format!("dev{} <d{}@e>", rank, rank), 100 - rank))
            .collect();

        let mut output = String::new();
        render_contributors(
            &contributors,
            response_budget::ListWindow::new(0, 30),
            &mut output,
        );

        assert_eq!(output.matches("commits)").count(), 30);
        assert!(output.starts_with("- dev0 <d0@e> (100 commits)\n"));
        assert!(output.contains("Showing 30 of 100"));
        assert!(output.contains("get_contributors(offset=30)"));
    }

    #[test]
    fn render_contributors_limit_zero_lists_everyone() {
        let contributors: Vec<(String, usize)> = (0..100)
            .map(|rank| (format!("dev{} <d{}@e>", rank, rank), 100 - rank))
            .collect();

        let mut output = String::new();
        render_contributors(
            &contributors,
            response_budget::ListWindow::new(0, 0),
            &mut output,
        );

        assert_eq!(output.matches("commits)").count(), 100);
        assert!(!output.contains("Showing"));
    }

    #[test]
    fn merge_references_unions_both_sources() {
        // Regression for the find_references LSP-wins bug: text search found the
        // definition and a call site; LSP found only the declaration. The union
        // must keep all three locations, not just the LSP one.
        let text = vec![
            ("chunk_remove.c".to_string(), 397, "def".to_string()),
            ("nisd_write.c".to_string(), 581, "call".to_string()),
            ("chunk_remove.h".to_string(), 53, "decl".to_string()),
        ];
        let lsp = vec![("chunk_remove.h".to_string(), 53, "lsp-decl".to_string())];

        let merged = CodeIntelEngine::merge_references(text, lsp);

        assert_eq!(
            merged.len(),
            3,
            "duplicate (path,line) must collapse: {merged:?}"
        );
        assert!(merged.contains(&("chunk_remove.c".to_string(), 397, "def".to_string())));
        assert!(merged.contains(&("nisd_write.c".to_string(), 581, "call".to_string())));
        // primary (text) content wins on the shared declaration location.
        assert!(merged.contains(&("chunk_remove.h".to_string(), 53, "decl".to_string())));
    }

    #[test]
    fn merge_references_keeps_lsp_only_locations() {
        // A location only LSP knows about must survive the merge.
        let text = vec![("a.c".to_string(), 1, "a".to_string())];
        let lsp = vec![("b.c".to_string(), 2, "b".to_string())];
        let merged = CodeIntelEngine::merge_references(text, lsp);
        assert_eq!(merged.len(), 2);
        assert!(merged.contains(&("b.c".to_string(), 2, "b".to_string())));
    }

    #[test]
    fn submodule_paths_parses_gitmodules() {
        let dir = TempDir::new().unwrap();
        write_file(
            &dir.path().join(".gitmodules"),
            "[submodule \"niova-core\"]\n\tpath = niova-core\n\turl = ../niova-core.git\n\
             [submodule \"other\"]\n\tpath = vendor/other\n",
        );
        let mut paths = submodule_paths(dir.path());
        paths.sort();
        assert_eq!(
            paths,
            vec!["niova-core".to_string(), "vendor/other".to_string()]
        );
    }

    #[test]
    fn submodule_paths_empty_without_gitmodules() {
        let dir = TempDir::new().unwrap();
        assert!(submodule_paths(dir.path()).is_empty());
    }

    #[test]
    fn is_filename_like_distinguishes_files_from_symbols() {
        assert!(is_filename_like("mount_i_linux.h"));
        assert!(is_filename_like("chunk_remove.c"));
        assert!(is_filename_like("index.rs"));
        // Symbols, not files.
        assert!(!is_filename_like("CodeIntelEngine"));
        assert!(!is_filename_like("Type::method"));
        assert!(!is_filename_like("fn foo("));
        assert!(!is_filename_like("validate_path"));
    }

    #[test]
    fn cxx_parser_language_names_drive_augmentation_gate() {
        // Regression: index_repo gates the clangd/ccls/gtags augmentation pass on
        // is_cxx_language(parsed.language). The parser names C "c" and C++ "cpp"
        // (lowercase); a stale uppercase "C"/"C++" comparison made the gate always
        // false, so no C/C++ symbol was ever cross-validated. Couple the two so
        // they cannot drift apart again.
        let parser = crate::parser::LanguageParser::new().unwrap();
        for (path, src) in [
            ("a.c", "int f(void) { return 0; }\n"),
            ("a.cpp", "int g() { return 0; }\n"),
        ] {
            let parsed = parser.parse_file(Path::new(path), src).unwrap();
            assert!(
                is_cxx_language(&parsed.language),
                "parser language {:?} for {} is not recognized by is_cxx_language",
                parsed.language,
                path
            );
        }
    }

    fn sym(name: &str, line: usize, source: SourceSet) -> Symbol {
        Symbol {
            name: name.to_string(),
            kind: if source == SourceSet::GTAGS {
                SymbolKind::Unknown
            } else {
                SymbolKind::Function
            },
            file_path: "a.c".to_string(),
            start_line: line,
            end_line: line,
            signature: (source != SourceSet::GTAGS).then(|| format!("sig@{}", line)),
            qualified_name: None,
            doc_comment: None,
            confirmed_by: source,
            line_conflicts: Vec::new(),
        }
    }

    /// A C function symbol: a definition in a `.c` file, or the prototype for
    /// it in a header.
    fn cxx_symbol(name: &str, file: &str, start_line: usize, end_line: usize) -> Symbol {
        Symbol {
            name: name.to_string(),
            kind: SymbolKind::Function,
            file_path: file.to_string(),
            start_line,
            end_line,
            signature: None,
            qualified_name: None,
            doc_comment: None,
            confirmed_by: SourceSet::CCLS,
            line_conflicts: Vec::new(),
        }
    }

    /// Regression: a caller list held the queried function itself, at its own
    /// definition line, and two entries naming a header at the line numbers of
    /// the `.c` file that includes it.
    #[test]
    fn only_a_call_site_counts_as_a_caller() {
        let symbols = vec![
            cxx_symbol("spawn_helper", "src/helper.c", 101, 140),
            cxx_symbol("obtain_fd", "src/helper.c", 660, 710),
            cxx_symbol("spawn_helper", "src/helper_i.h", 246, 246),
        ];

        // A real call site.
        assert!(CodeIntelEngine::reference_is_a_call(
            &symbols,
            "spawn_helper",
            "src/helper.c",
            695,
            "res = spawn_helper(&fd, argv);"
        ));

        // The definition line of the function itself.
        assert!(!CodeIntelEngine::reference_is_a_call(
            &symbols,
            "spawn_helper",
            "src/helper.c",
            101,
            "static int spawn_helper(int *fd, char **argv)"
        ));

        // A prototype in a header.
        assert!(!CodeIntelEngine::reference_is_a_call(
            &symbols,
            "spawn_helper",
            "src/helper_i.h",
            246,
            "int spawn_helper(int *fd, char **argv);"
        ));

        // ccls reporting the header path with the .c file's line number: the
        // named line does not mention the function at all.
        assert!(!CodeIntelEngine::reference_is_a_call(
            &symbols,
            "spawn_helper",
            "src/helper_linux.h",
            695,
            "#define HELPER_LINUX_H"
        ));
    }

    #[test]
    fn enclosing_function_prefers_the_tightest_range() {
        let symbols = vec![
            cxx_symbol("session_stop", "include/api.h", 2420, 6000),
            cxx_symbol("session_start", "include/api.h", 5300, 5320),
        ];

        let found = CodeIntelEngine::enclosing_function_at(&symbols, "include/api.h", 5310)
            .expect("a symbol covers the line");
        assert_eq!(found.name, "session_start");
    }

    /// clangd reports a C typedef as a Class, which outranked the TypeAlias
    /// tree-sitter parsed.
    #[test]
    fn merge_keeps_the_parsed_typedef_kind() {
        let mut parsed = sym("xyz_t", 10, SourceSet::TREE_SITTER);
        parsed.kind = SymbolKind::TypeAlias;
        let mut clangd = sym("xyz_t", 10, SourceSet::CLANGD);
        clangd.kind = SymbolKind::Class;
        let mut existing = vec![parsed];

        merge_symbols(&mut existing, vec![clangd], SourceSet::CLANGD);

        assert_eq!(existing[0].kind, SymbolKind::TypeAlias);
    }

    #[test]
    fn merge_higher_priority_wins_line_and_records_conflict() {
        // tree-sitter at 10, clangd at 11 within the window: clangd wins the
        // canonical line, tree-sitter's line is retained as a conflict.
        let mut existing = vec![sym("foo", 10, SourceSet::TREE_SITTER)];
        merge_symbols(
            &mut existing,
            vec![sym("foo", 11, SourceSet::CLANGD)],
            SourceSet::CLANGD,
        );

        assert_eq!(existing.len(), 1);
        let foo = &existing[0];
        assert_eq!(foo.start_line, 11);
        assert!(foo.confirmed_by.contains(SourceSet::TREE_SITTER));
        assert!(foo.confirmed_by.contains(SourceSet::CLANGD));
        assert_eq!(foo.line_conflicts.len(), 1);
        assert_eq!(foo.line_conflicts[0].source, SourceSet::TREE_SITTER);
        assert_eq!(foo.line_conflicts[0].line, 10);
    }

    /// Regression: a function ending at line 20 was reported to end at line
    /// 90, the end line ccls gave from its index of an older file version.
    #[test]
    fn merge_keeps_the_end_line_tree_sitter_parsed() {
        let mut existing = vec![Symbol {
            end_line: 20,
            ..sym("foo", 10, SourceSet::TREE_SITTER)
        }];
        merge_symbols(
            &mut existing,
            vec![Symbol {
                end_line: 90,
                ..sym("foo", 11, SourceSet::CCLS)
            }],
            SourceSet::CCLS,
        );

        assert_eq!(existing.len(), 1);
        assert_eq!(existing[0].start_line, 11);
        assert_eq!(existing[0].end_line, 20);

        // Without a tree-sitter parse, the backend's end line is all there is.
        let mut gtags_only = vec![sym("foo", 10, SourceSet::GTAGS)];
        merge_symbols(
            &mut gtags_only,
            vec![Symbol {
                end_line: 30,
                ..sym("foo", 11, SourceSet::CCLS)
            }],
            SourceSet::CCLS,
        );
        assert_eq!(gtags_only[0].end_line, 30);
    }

    /// find_symbols warned "line disagreement: ccls 11, tree-sitter 10" for a
    /// C function whose return type sits on the line above its name.
    #[test]
    fn a_line_inside_the_parsed_range_is_no_line_disagreement() {
        let enabled = source_set(&[SourceSet::TREE_SITTER, SourceSet::CCLS]);
        let warning = |ccls_line: usize| {
            let mut parsed = Symbol {
                end_line: 20,
                ..sym("foo", 10, SourceSet::TREE_SITTER)
            };
            fold_symbol(
                &mut parsed,
                sym("foo", ccls_line, SourceSet::CCLS),
                SourceSet::CCLS,
            );
            render_provenance(
                ProvenanceSubject::Symbol,
                enabled,
                parsed.confirmed_by,
                parsed.start_line,
                &parsed.line_conflicts,
            )
            .is_some_and(|annotation| annotation.contains("WARNING line disagreement"))
        };

        assert!(!warning(11));
        assert!(warning(30));
    }

    #[test]
    fn merge_lower_priority_keeps_line_but_adds_confirmer() {
        // gtags ranks below tree-sitter: it confirms existence and records its
        // divergent line, but never wins the canonical line or erases metadata.
        let mut existing = vec![sym("foo", 10, SourceSet::TREE_SITTER)];
        merge_symbols(
            &mut existing,
            vec![sym("foo", 9, SourceSet::GTAGS)],
            SourceSet::GTAGS,
        );

        let foo = &existing[0];
        assert_eq!(foo.start_line, 10);
        assert_eq!(foo.kind, SymbolKind::Function);
        assert_eq!(foo.signature.as_deref(), Some("sig@10"));
        assert!(foo.confirmed_by.contains(SourceSet::GTAGS));
        assert_eq!(
            foo.line_conflicts,
            vec![SourceLine {
                source: SourceSet::GTAGS,
                line: 9
            }]
        );
    }

    #[test]
    fn merge_beyond_window_keeps_overloads_separate() {
        // Two same-name definitions far apart are distinct overloads, not a
        // single symbol two backends disagree about.
        let mut existing = vec![sym("foo", 10, SourceSet::TREE_SITTER)];
        merge_symbols(
            &mut existing,
            vec![sym("foo", 40, SourceSet::CLANGD)],
            SourceSet::CLANGD,
        );

        assert_eq!(existing.len(), 2);
    }

    #[test]
    fn merge_inserts_symbol_no_prior_backend_saw() {
        // A macro-defined symbol only gtags found is added standalone.
        let mut existing = vec![sym("foo", 10, SourceSet::TREE_SITTER)];
        merge_symbols(
            &mut existing,
            vec![sym("BAR", 5, SourceSet::GTAGS)],
            SourceSet::GTAGS,
        );

        assert_eq!(existing.len(), 2);
        let bar = existing.iter().find(|s| s.name == "BAR").unwrap();
        assert_eq!(bar.confirmed_by, SourceSet::GTAGS);
    }

    /// clang assumes int for a parameter whose type it cannot resolve, so a
    /// translation unit missing the typedef reports fuse_req_t as int. The
    /// signature must stay the text the file holds.
    #[test]
    fn a_c_signature_survives_a_backend_that_could_not_resolve_a_type() {
        let source_text = "int fuse_req_get_payload(fuse_req_t req, unsigned *len)";
        let mut existing = vec![Symbol {
            signature: Some(source_text.to_string()),
            ..sym("fuse_req_get_payload", 10, SourceSet::TREE_SITTER)
        }];
        merge_symbols(
            &mut existing,
            vec![Symbol {
                signature: Some("int (int, unsigned int *)".to_string()),
                ..sym("fuse_req_get_payload", 10, SourceSet::CCLS)
            }],
            SourceSet::CCLS,
        );

        assert_eq!(existing.len(), 1);
        assert_eq!(existing[0].signature.as_deref(), Some(source_text));
        // The backend still wins everything it ranks for.
        assert!(existing[0].confirmed_by.contains(SourceSet::CCLS));

        // C++ keeps taking the backend's resolved, qualified rendering.
        let mut cxx = vec![Symbol {
            file_path: "a.cc".to_string(),
            signature: Some("auto run(T t)".to_string()),
            ..sym("run", 10, SourceSet::TREE_SITTER)
        }];
        merge_symbols(
            &mut cxx,
            vec![Symbol {
                file_path: "a.cc".to_string(),
                signature: Some("void Runner::run(Task &&)".to_string()),
                ..sym("run", 10, SourceSet::CCLS)
            }],
            SourceSet::CCLS,
        );
        assert_eq!(
            cxx[0].signature.as_deref(),
            Some("void Runner::run(Task &&)")
        );
    }

    fn source_set(bits: &[SourceSet]) -> SourceSet {
        let mut set = SourceSet::empty();
        for bit in bits {
            set.insert(*bit);
        }
        set
    }

    #[test]
    fn provenance_silent_without_cross_validation() {
        // Only one backend enabled — nothing to cross-validate against.
        let out = render_provenance(
            ProvenanceSubject::Symbol,
            SourceSet::TREE_SITTER,
            SourceSet::TREE_SITTER,
            10,
            &[],
        );
        assert!(out.is_none());
    }

    #[test]
    fn provenance_silent_on_full_agreement() {
        let enabled = source_set(&[SourceSet::TREE_SITTER, SourceSet::CLANGD]);
        assert!(render_provenance(ProvenanceSubject::Symbol, enabled, enabled, 10, &[]).is_none());
    }

    #[test]
    fn provenance_reports_existence_disagreement() {
        let enabled = source_set(&[SourceSet::TREE_SITTER, SourceSet::CLANGD, SourceSet::CCLS]);
        let msg = render_provenance(
            ProvenanceSubject::Symbol,
            enabled,
            SourceSet::CLANGD,
            10,
            &[],
        )
        .unwrap();
        assert!(msg.contains("confirmed by clangd"));
        assert!(msg.contains("not by"));
        assert!(msg.contains("ccls") && msg.contains("tree-sitter"));
    }

    #[test]
    fn provenance_flags_gtags_only_edge_as_unverified() {
        let enabled = source_set(&[SourceSet::TREE_SITTER, SourceSet::CLANGD, SourceSet::GTAGS]);
        let msg = render_provenance(
            ProvenanceSubject::CallEdge,
            enabled,
            SourceSet::GTAGS,
            10,
            &[],
        )
        .unwrap();
        assert!(msg.contains("reference-derived (gtags)"));
    }

    #[test]
    fn provenance_reports_line_disagreement() {
        let enabled = source_set(&[SourceSet::TREE_SITTER, SourceSet::CLANGD]);
        let conflicts = vec![SourceLine {
            source: SourceSet::TREE_SITTER,
            line: 9,
        }];
        let msg =
            render_provenance(ProvenanceSubject::Symbol, enabled, enabled, 10, &conflicts).unwrap();
        assert!(msg.contains("WARNING line disagreement"));
        assert!(msg.contains("clangd 10"));
        assert!(msg.contains("tree-sitter 9"));
    }

    #[test]
    fn anchor_lands_on_name_not_return_type() {
        // `foo` starts at column 4, past the `int ` return type.
        let src = "int foo(void) { return 0; }\n";
        let pos = CodeIntelEngine::locate_name_anchor(src, "foo", 1, 1);
        assert_eq!(pos, Some((0, 4)));
    }

    #[test]
    fn anchor_follows_name_onto_a_later_line() {
        // Return type on its own line pushes the name down one line.
        let src = "static int\nfoo(void)\n{\n}\n";
        let pos = CodeIntelEngine::locate_name_anchor(src, "foo", 1, 4);
        assert_eq!(pos, Some((1, 0)));
    }

    #[test]
    fn anchor_requires_whole_word_match() {
        // `foo` must not match inside `foobar`; the real definition is line 2.
        let src = "int foobar(void);\nint foo(void) { return 0; }\n";
        let pos = CodeIntelEngine::locate_name_anchor(src, "foo", 1, 2);
        assert_eq!(pos, Some((1, 4)));
    }

    #[test]
    fn anchor_returns_none_when_name_absent() {
        let src = "int bar(void) { return 0; }\n";
        assert_eq!(CodeIntelEngine::locate_name_anchor(src, "foo", 1, 1), None);
    }

    #[test]
    fn resolve_relative_file_via_directory_field() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        let src = repo.join("src/foo.c");
        write_file(&src, "int foo(void) { return 0; }\n");
        let build = repo.join("build");
        std::fs::create_dir_all(&build).unwrap();

        let resolved = resolve_compile_command_file("../src/foo.c", Some(&build), None)
            .expect("relative file with valid directory must resolve");

        assert_eq!(resolved, src.canonicalize().unwrap());
    }

    #[test]
    fn resolve_absolute_file_is_used_as_is() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        let src = repo.join("src/foo.c");
        write_file(&src, "");

        let abs = src.canonicalize().unwrap();
        let abs_str = abs.to_string_lossy();

        let resolved =
            resolve_compile_command_file(&abs_str, Some(Path::new("/nonexistent/build")), None)
                .expect("absolute file path must resolve regardless of directory");

        assert_eq!(resolved, abs);
    }

    #[test]
    fn resolve_falls_back_to_json_parent_when_directory_is_stale() {
        // Simulates a compile_commands.json generated on another machine:
        // `directory` points at a path that does not exist on this
        // filesystem, but the JSON itself sits in the real build dir, so
        // resolving against the JSON's parent yields the correct file.
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        let src = repo.join("src/foo.c");
        write_file(&src, "");
        let build = repo.join("build");
        std::fs::create_dir_all(&build).unwrap();

        let stale = Path::new("/this/path/does/not/exist/build");
        let resolved = resolve_compile_command_file("../src/foo.c", Some(stale), Some(&build))
            .expect("json-parent fallback must resolve when directory is stale");

        assert_eq!(resolved, src.canonicalize().unwrap());
    }

    #[test]
    fn resolve_returns_none_when_no_strategy_succeeds() {
        let tmp = TempDir::new().unwrap();
        let build = tmp.path().join("build");
        std::fs::create_dir_all(&build).unwrap();

        let resolved = resolve_compile_command_file(
            "no_such_file.c",
            Some(Path::new("/nonexistent/build")),
            Some(&build),
        );

        assert!(
            resolved.is_none(),
            "must return None when neither directory nor json-parent resolves"
        );
    }

    #[test]
    fn load_filter_resolves_meson_style_relative_paths() {
        // End-to-end: a meson-shaped compile_commands.json with `directory`
        // pointing at <repo>/build and `file` as `../lib/foo.c`. Confirms
        // that load_compile_commands_filter populates the set with the
        // canonical path that the walker would also emit — closing the
        // empty-set failure mode that drops every C source at the retain
        // filter.
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        let foo = repo.join("lib/foo.c");
        write_file(&foo, "");
        let build = repo.join("build");
        std::fs::create_dir_all(&build).unwrap();
        let json_path = build.join("compile_commands.json");
        let json = format!(
            r#"[{{"directory": "{}", "command": "cc -c ../lib/foo.c", "file": "../lib/foo.c"}}]"#,
            build.canonicalize().unwrap().display()
        );
        std::fs::write(&json_path, json).unwrap();

        let set = load_compile_commands_filter(repo, &[Path::new("build/compile_commands.json")]);

        assert_eq!(set.len(), 1, "must load exactly one entry");
        assert!(
            set.contains(&foo.canonicalize().unwrap()),
            "set must contain canonical path to lib/foo.c, got: {:?}",
            set
        );
    }

    /// find_symbols on a file the compile_commands filter dropped must say
    /// so, not read as "this file genuinely has no symbols".
    #[tokio::test]
    async fn find_symbols_names_compile_commands_filter_as_the_reason_for_zero() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        // 5 sources clears COMPILE_COMMANDS_MIN_CXX_SOURCES; listing 4 of them
        // (80%) clears the coverage threshold, so the filter engages and
        // drops exactly the one file left off the manifest: e.c.
        let listed_names = ["a.c", "b.c", "c.c", "d.c"];
        for name in listed_names {
            write_file(
                &repo.join(name),
                &format!("void {}(void) {{}}\n", name.replace('.', "_")),
            );
        }
        write_file(&repo.join("e.c"), "void e_func(void) {}\n");

        let entries: Vec<String> = listed_names
            .iter()
            .map(|name| {
                format!(
                    r#"{{"directory": "{}", "command": "cc -c {}", "file": "{}"}}"#,
                    repo.display(),
                    name,
                    repo.join(name).canonicalize().unwrap().display()
                )
            })
            .collect();
        write_file(
            &repo.join("compile_commands.json"),
            &format!("[{}]", entries.join(",")),
        );

        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.to_path_buf()],
            EngineOptions {
                use_compile_commands: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(repo).unwrap();

        let output = engine
            .find_symbols(&repo_key, None, Some("*"), Some("e.c"), None, 100)
            .await
            .unwrap();

        assert!(
            output.contains("Found 0 symbols"),
            "e.c should be excluded from the index, got:\n{output}"
        );
        assert!(
            output.contains("compile_commands.json") && output.contains("e.c"),
            "zero-symbol answer must name the compile_commands filter as the reason, got:\n{output}"
        );

        // A listed file is unaffected and carries no such note.
        let output = engine
            .find_symbols(&repo_key, None, Some("*"), Some("a.c"), None, 100)
            .await
            .unwrap();
        assert!(
            output.contains("a_c"),
            "a.c's own symbol should be found:\n{output}"
        );
        assert!(
            !output.contains("compile_commands.json"),
            "a listed file must not carry the exclusion note:\n{output}"
        );
    }

    #[tokio::test]
    async fn deleted_compile_commands_keeps_c_sources_indexed() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        let names = ["a.c", "b.c", "c.c", "d.c", "e.c"];
        for name in names {
            write_file(
                &repo.join(name),
                &format!(
                    "int {}(struct widget *w) {{ return w->widget_count; }}\n",
                    name.replace('.', "_")
                ),
            );
        }
        let entries: Vec<String> = names
            .iter()
            .map(|name| {
                format!(
                    r#"{{"directory": "{}", "command": "cc -c {}", "file": "{}"}}"#,
                    repo.display(),
                    name,
                    repo.join(name).canonicalize().unwrap().display()
                )
            })
            .collect();
        let cdb = repo.join("compile_commands.json");
        write_file(&cdb, &format!("[{}]", entries.join(",")));

        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                use_compile_commands: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();
        let output = engine
            .find_symbol_usages(&repo_key, "widget_count", true, None)
            .await
            .unwrap();
        assert!(output.contains("a.c"), "a.c not indexed:\n{output}");

        std::fs::remove_file(&cdb).unwrap();
        let deleted = crate::persist::FileChange {
            path: repo.canonicalize().unwrap().join("compile_commands.json"),
            change_type: crate::persist::ChangeType::Deleted,
        };
        engine.process_file_changes(&[deleted]).await.unwrap();

        let output = engine
            .find_symbol_usages(&repo_key, "widget_count", true, None)
            .await
            .unwrap();
        for name in names {
            assert!(output.contains(name), "{name} lost its usage:\n{output}");
        }
    }

    #[tokio::test]
    async fn find_symbol_usages_greps_compile_commands_dropped_sources() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        // 20 files, 5 listed = 25% coverage: the filter engages and drops
        // the 15 unlisted sources.
        let listed = ["a.c", "b.c", "c.c", "d.c", "e.c"];
        let dropped = ["x.c", "y.c", "z.c", "w.c", "v.c", "u.c", "t.c", "s.c",
                        "r.c", "q.c", "p.c", "o.c", "n.c", "m.c", "l.c"];
        for name in listed.iter().chain(dropped.iter()) {
            write_file(
                &repo.join(name),
                &format!("int {}(void) {{ return helper_target(); }}\n", name.replace('.', "_")),
            );
        }
        // The dropped files use the symbol; a listed file defines it.
        write_file(&repo.join("a.c"), "int helper_target(void) { return 42; }\n");
        write_file(
            &repo.join("x.c"),
            "int x_c(void) { return helper_target(); }\n",
        );
        let entries: Vec<String> = listed
            .iter()
            .map(|name| {
                format!(
                    r#"{{"directory": "{}", "command": "cc -c {}", "file": "{}"}}"#,
                    repo.display(),
                    name,
                    repo.join(name).canonicalize().unwrap().display()
                )
            })
            .collect();
        let cdb = repo.join("compile_commands.json");
        write_file(&cdb, &format!("[{}]", entries.join(",")));

        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                use_compile_commands: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let output = engine
            .find_symbol_usages(&repo_key, "helper_target", true, None)
            .await
            .unwrap();

        // The dropped file's usage must appear, labelled as not indexed.
        assert!(
            output.contains("x.c"),
            "dropped file x.c usage missing:\n{output}"
        );
        assert!(
            output.contains("not indexed"),
            "dropped file hit not labelled:\n{output}"
        );
    }

    #[tokio::test]
    async fn file_pattern_bare_name_matches_any_depth_and_bad_glob_is_an_error() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        write_file(&repo.join("src/widget.rs"), "pub fn widget_fn() {}\n");
        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.to_path_buf()],
            EngineOptions::default(),
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(repo).unwrap();

        let output = engine
            .find_symbols(&repo_key, None, Some("*"), Some("widget.rs"), None, 100)
            .await
            .unwrap();
        assert!(output.contains("widget_fn"), "got:\n{output}");

        let err = engine
            .find_symbols(&repo_key, None, Some("*"), Some("[oops"), None, 100)
            .await
            .expect_err("find_symbols answered for every file");
        assert!(err.to_string().contains("glob"), "got: {err}");
        let err = engine
            .search_code(
                Some(&repo_key),
                "widget_fn",
                Some("[oops"),
                10,
                None,
                None,
                None,
            )
            .await
            .expect_err("search_code answered for every file");
        assert!(err.to_string().contains("glob"), "got: {err}");
    }

    #[tokio::test]
    async fn resolve_repo_maps_repo_at_branch_to_the_worktree() {
        let dir = TempDir::new().unwrap();
        let main = dir.path().join("widget");
        std::fs::create_dir_all(&main).unwrap();
        run_git(&main, &["init", "-q"]);
        write_file(&main.join("lib.rs"), "pub fn widget_fn() {}\n");
        run_git(&main, &["add", "."]);
        run_git(&main, &["commit", "-qm", "init"]);
        let worktree = dir.path().join("widget-wt");
        run_git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                worktree.to_str().unwrap(),
                "-b",
                "wt-branch",
            ],
        );

        let engine = CodeIntelEngine::with_options(
            dir.path().join("index"),
            vec![main.clone()],
            EngineOptions::default(),
        )
        .await
        .unwrap();
        let main_key = canonical_repo_key(&main).unwrap();
        let alias = format!("{main_key}@wt-branch");
        let err = engine.resolve_repo(&alias).unwrap_err().to_string();
        assert!(err.contains("reindex"), "got: {err}");

        let worktree_key = engine
            .register_unknown_repo(&worktree.to_string_lossy())
            .unwrap();
        assert_eq!(engine.resolve_repo(&alias).unwrap(), worktree_key);
        assert_eq!(
            engine.resolve_repo("widget@wt-branch").unwrap(),
            worktree_key
        );
        let err = engine.resolve_repo("widget@no-such-branch").unwrap_err();
        assert!(err.to_string().contains("no git worktree"), "got: {err}");
    }

    #[tokio::test]
    async fn get_hotspots_follows_renames_and_reports_complexity() {
        let dir = TempDir::new().unwrap();
        let repo_path = dir.path();
        run_git(repo_path, &["init", "-q"]);
        let tangled = "pub fn tangled(a: u32) -> u32 {\n    if a > 1 {\n        if a > 2 {\n            return 2;\n        }\n        return 1;\n    }\n    0\n}\n";
        write_file(&repo_path.join("old.rs"), tangled);
        write_file(
            &repo_path.join("plain.rs"),
            "pub fn plain() -> u32 {\n    1\n}\n",
        );
        write_file(&repo_path.join("gone.rs"), "pub fn gone() {}\n");
        run_git(repo_path, &["add", "."]);
        run_git(repo_path, &["commit", "-qm", "one"]);
        write_file(&repo_path.join("old.rs"), &format!("{tangled}// touched\n"));
        run_git(repo_path, &["commit", "-qam", "two"]);
        run_git(repo_path, &["mv", "old.rs", "new.rs"]);
        run_git(repo_path, &["rm", "-q", "gone.rs"]);
        run_git(repo_path, &["commit", "-qm", "rename"]);

        let temp = TempDir::new().unwrap();
        let engine = CodeIntelEngine::with_options(
            temp.path().join("index"),
            vec![repo_path.to_path_buf()],
            EngineOptions {
                git_enabled: true,
                call_graph_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(repo_path).unwrap();

        let out = engine.get_hotspots(&repo_key, 30, None).await.unwrap();
        let new_row = out
            .lines()
            .find(|l| l.contains("`new.rs`"))
            .unwrap_or_default();
        assert!(
            new_row.starts_with("| `new.rs` | 3 |"),
            "history before the rename is lost:\n{out}"
        );
        assert!(
            new_row.contains("`tangled`"),
            "most complex function missing:\n{out}"
        );
        assert!(!out.contains("old.rs"), "renamed-away path listed:\n{out}");
        assert!(!out.contains("gone.rs"), "deleted file listed:\n{out}");

        let filtered = engine.get_hotspots(&repo_key, 30, Some(2)).await.unwrap();
        assert!(
            filtered.contains("`new.rs`") && !filtered.contains("`plain.rs`"),
            "min_complexity not applied:\n{filtered}"
        );
    }

    #[test]
    fn expand_braces_plain_pattern_is_identity() {
        assert_eq!(expand_braces("src/**/*.rs").unwrap(), vec!["src/**/*.rs"]);
    }

    #[test]
    fn expand_braces_single_group() {
        assert_eq!(
            expand_braces("**/*.{json,md,yml}").unwrap(),
            vec!["**/*.json", "**/*.md", "**/*.yml"]
        );
    }

    #[test]
    fn expand_braces_nested_and_multiple_groups() {
        assert_eq!(
            expand_braces("{src,tests}/**/*.{rs,{yml,yaml}}").unwrap(),
            vec![
                "src/**/*.rs",
                "src/**/*.yml",
                "src/**/*.yaml",
                "tests/**/*.rs",
                "tests/**/*.yml",
                "tests/**/*.yaml",
            ]
        );
    }

    #[test]
    fn expand_braces_rejects_unbalanced() {
        assert!(expand_braces("**/*.{json,md").is_err());
        assert!(expand_braces("**/*.json}").is_err());
    }

    #[test]
    fn compile_file_pattern_brace_glob_matches_each_alternative() {
        let fp = compile_file_pattern("**/*.{json,md,yml}").unwrap();
        assert!(fp.matches("docs/api/operation.json"));
        assert!(fp.matches("README.md"));
        assert!(fp.matches("deploy/values.yml"));
        assert!(!fp.matches("src/main.go"));
    }

    #[test]
    fn unescape_grep_pattern_strips_backslash_before_metacharacters() {
        assert_eq!(unescape_grep_pattern(r"unlocked_ioctl\(file"), "unlocked_ioctl(file");
        assert_eq!(unescape_grep_pattern(r"SYSCALL_DEFINE3\(ioctl\)"), "SYSCALL_DEFINE3(ioctl)");
        assert_eq!(unescape_grep_pattern(r"foo\[bar\]"), "foo[bar]");
        assert_eq!(unescape_grep_pattern(r"a\\b"), "a\\b");
        // A backslash before a non-metacharacter is left alone.
        assert_eq!(unescape_grep_pattern(r"foo\dbar"), r"foo\dbar");
        assert_eq!(unescape_grep_pattern("plain"), "plain");
    }

    #[test]
    fn compile_file_pattern_bare_names_in_braces_match_any_depth() {
        let fp = compile_file_pattern("{widget.go,gadget.go}").unwrap();
        assert!(fp.matches("test/helper/widget/widget.go"));
        assert!(fp.matches("internal/usecase/gadget/impl/gadget.go"));
        assert!(!fp.matches("internal/usecase/gizmo/impl/gizmo.go"));

        let mixed = compile_file_pattern("{internal/config/*.go,widget.go}").unwrap();
        assert!(mixed.matches("internal/config/config.go"));
        assert!(mixed.matches("test/helper/widget/widget.go"));
    }

    #[test]
    fn compile_file_pattern_rejects_unbalanced_brace() {
        assert!(compile_file_pattern("**/*.{json").is_err());
    }

    /// find_symbols headed each kind with its Debug name plus "s", which
    /// gave "## TypeAliass" for a C typedef.
    #[tokio::test]
    async fn find_symbols_headings_are_english_plurals() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path();
        write_file(&repo.join("xyz.c"), "typedef int xyz_t;\n");
        let engine = CodeIntelEngine::new(tmp.path().join("index"), vec![repo.to_path_buf()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(repo).unwrap();

        let output = engine
            .find_symbols(&repo_key, None, Some("xyz_t"), None, None, 100)
            .await
            .unwrap();

        assert!(output.contains("## Type aliases\n"), "{output}");
    }

    /// One row per symbol: a second sighting of the same row collapses into
    /// the first, and an Unknown-kind sighting drops when the name is
    /// already listed under a known kind.
    #[tokio::test]
    async fn find_symbols_collapses_duplicate_rows() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        write_file(&repo.join("dedup.c"), "int dedup_fn(void) { return 0; }\n");
        let engine = CodeIntelEngine::new(tmp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let symbol = |name: &str, kind: SymbolKind, line: usize| Symbol {
            name: name.to_string(),
            kind,
            file_path: "dedup.c".to_string(),
            start_line: line,
            end_line: line,
            signature: None,
            qualified_name: None,
            doc_comment: None,
            confirmed_by: SourceSet::TREE_SITTER,
            line_conflicts: Vec::new(),
        };
        // The same row twice, an Unknown-kind sighting of the listed name,
        // and an Unknown-kind symbol no known kind lists.
        engine.symbols.insert(
            repo_key.clone(),
            vec![
                symbol("dedup_fn", SymbolKind::Function, 1),
                symbol("dedup_fn", SymbolKind::Function, 1),
                symbol("dedup_fn", SymbolKind::Unknown, 1),
                symbol("dedup_extra", SymbolKind::Unknown, 5),
            ],
        );

        let output = engine
            .find_symbols(&repo_key, None, Some("dedup"), None, None, 100)
            .await
            .unwrap();
        assert_eq!(output.matches("**dedup_fn**").count(), 1, "{}", output);
        assert!(output.contains("## Functions\n"), "{}", output);
        assert!(output.contains("**dedup_extra**"), "{}", output);
        assert!(output.contains("Found 2 symbols"), "{}", output);
    }

    /// Regression: the superproject's compile_commands.json lists none of a
    /// submodule's sources, and the filter dropped them all, so get_callers
    /// found nothing for a function defined in the submodule.
    #[tokio::test]
    async fn submodule_sources_survive_a_superproject_manifest() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        let listed_names = ["a.c", "b.c", "c.c", "d.c"];
        for name in listed_names {
            write_file(
                &repo.join(name),
                &format!("void {}(void) {{}}\n", name.replace('.', "_")),
            );
        }
        write_file(
            &repo.join(".gitmodules"),
            "[submodule \"xyz_sub\"]\n\tpath = xyz_sub\n\turl = ../xyz_sub\n",
        );
        write_file(
            &repo.join("xyz_sub/src/xyz_callee.c"),
            "void xyz_callee(void) {}\n",
        );
        write_file(
            &repo.join("xyz_sub/src/xyz_caller.c"),
            "void xyz_callee(void);\nvoid xyz_caller(void) { xyz_callee(); }\n",
        );
        let entries: Vec<String> = listed_names
            .iter()
            .map(|name| {
                format!(
                    r#"{{"directory": "{}", "command": "cc -c {}", "file": "{}"}}"#,
                    repo.display(),
                    name,
                    repo.join(name).canonicalize().unwrap().display()
                )
            })
            .collect();
        write_file(
            &repo.join("compile_commands.json"),
            &format!("[{}]", entries.join(",")),
        );

        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                use_compile_commands: true,
                call_graph_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let output = engine
            .find_symbols(&repo_key, None, Some("xyz_callee"), None, None, 100)
            .await
            .unwrap();
        assert!(output.contains("xyz_sub/src/xyz_callee.c"), "{output}");
        let callers = engine
            .call_graphs
            .get(&repo_key)
            .unwrap()
            .get_callers("xyz_callee");
        assert!(
            callers
                .iter()
                .any(|edge| edge.target.ends_with("::xyz_caller")),
            "{callers:?}"
        );
    }

    /// Regression: find_symbols told every repo with a .gitmodules that its
    /// submodules were indexed separately, which index_repo() does not do.
    #[tokio::test]
    async fn find_symbols_prints_no_submodule_note() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        write_file(
            &repo.join(".gitmodules"),
            "[submodule \"xyz_sub\"]\n\tpath = xyz_sub\n\turl = ../xyz_sub\n",
        );
        write_file(&repo.join("xyz_sub/xyz.c"), "void xyz_fn(void) {}\n");
        let engine = CodeIntelEngine::new(tmp.path().join("index"), vec![repo.clone()])
            .await
            .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let output = engine
            .find_symbols(&repo_key, None, Some("xyz_fn"), None, None, 100)
            .await
            .unwrap();
        assert!(output.contains("xyz_sub/xyz.c"), "{output}");
        assert!(!output.contains("submodule"), "{output}");
    }

    /// Regression: find_symbols answered a lookup outside the index_filter
    /// with a bare zero, as if the symbol did not exist.
    #[tokio::test]
    async fn find_symbols_names_index_filter_as_the_reason_for_zero() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        write_file(&repo.join("kept/xyz_kept.rs"), "pub fn xyz_kept() {}\n");
        write_file(&repo.join("other/xyz_other.rs"), "pub fn xyz_other() {}\n");
        let engine = CodeIntelEngine::with_options(
            tmp.path().join("index"),
            vec![repo.clone()],
            EngineOptions {
                index_filter: vec!["kept".to_string()],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        engine.complete_initialization().await.unwrap();
        let repo_key = canonical_repo_key(&repo).unwrap();

        let by_name = engine
            .find_symbols(&repo_key, None, Some("xyz_other"), None, None, 100)
            .await
            .unwrap();
        assert!(by_name.contains("Found 0 symbols"), "{by_name}");
        assert!(by_name.contains("indexes only `kept`"), "{by_name}");
        assert!(by_name.contains("`xyz_other`"), "{by_name}");

        let by_file = engine
            .find_symbols(&repo_key, None, Some("*"), Some("other/*"), None, 100)
            .await
            .unwrap();
        assert!(by_file.contains("indexes only `kept`"), "{by_file}");
        assert!(by_file.contains("`other/*`"), "{by_file}");

        let found = engine
            .find_symbols(&repo_key, None, Some("xyz_kept"), None, None, 100)
            .await
            .unwrap();
        assert!(!found.contains("index_filter"), "{found}");
    }

    #[test]
    fn return_freed_heap_to_os_lowers_rss() {
        const BLOCK_BYTES: usize = 4 * 1024;
        const TOTAL_BYTES: usize = 256 * 1024 * 1024;
        // One live block per 1 MiB keeps the heap top in use, so free() alone
        // returns almost nothing to the kernel.
        const KEEP_EVERY: usize = 256;

        let mut blocks = Vec::new();
        for _ in 0..TOTAL_BYTES / BLOCK_BYTES {
            blocks.push(vec![1u8; BLOCK_BYTES]);
        }
        let peak = CodeIntelEngine::process_rss_bytes().expect("VmRSS");

        let mut kept = Vec::new();
        for (block_idx, block) in blocks.into_iter().enumerate() {
            if block_idx % KEEP_EVERY == 0 {
                kept.push(block);
            }
        }
        CodeIntelEngine::return_freed_heap_to_os();
        let after = CodeIntelEngine::process_rss_bytes().expect("VmRSS");

        let released = peak.saturating_sub(after);
        assert!(
            released >= TOTAL_BYTES / 2,
            "RSS went from {peak} to {after} bytes, only {released} returned"
        );
        drop(kept);
    }

    // A file of an unsupported type or with non-UTF-8 content is stamped with no definitions.
    #[tokio::test]
    async fn definition_map_stamps_unsupported_files() {
        let temp = TempDir::new().unwrap();
        let repo = temp.path().join("repo");
        write_file(&repo.join("a.c"), "int alpha_fn(void) { return 1; }\n");
        write_file(&repo.join("notes.txt"), "plain notes\n");
        std::fs::write(repo.join("logo.gif"), [0x47, 0x49, 0x46, 0xff, 0xfe]).unwrap();
        let files = vec![
            repo.join("a.c"),
            repo.join("notes.txt"),
            repo.join("logo.gif"),
        ];
        let store = Arc::new(crate::persist::IndexStore::new(temp.path().join("idx")).unwrap());
        let parser = Arc::new(LanguageParser::new().unwrap());

        let first = build_definition_map(
            Arc::clone(&store),
            Arc::clone(&parser),
            repo.clone(),
            "repo".to_string(),
            files.clone(),
        )
        .await;
        assert!(first);
        let second = build_definition_map(store, parser, repo, "repo".to_string(), files).await;
        assert!(!second, "second build must find nothing changed");
    }
}
