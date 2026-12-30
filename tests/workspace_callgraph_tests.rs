//! Workspace call-graph traversal: cross-repo links, the syscall gateway and
//! the kernel boundary, walked through the engine's workspace methods.

use narsil_xref::callgraph::SymbolLocation;
use narsil_xref::config::schema::RepoEntrySettings;
use narsil_xref::index::{CodeIntelEngine, EngineOptions};
use narsil_xref::response_budget::{ListWindow, DEFAULT_LIST_LIMIT};
use narsil_xref::tool_handlers::ToolRegistry;
use std::path::Path;

/// The repo key the engine indexes under: the canonical path string.
fn repo_key(repo: &Path) -> String {
    repo.canonicalize()
        .expect("canonicalize repo path")
        .to_string_lossy()
        .into_owned()
}

fn write_file(repo: &Path, relative: &str, content: &str) {
    let path = repo.join(relative);
    std::fs::create_dir_all(path.parent().expect("file has a parent")).expect("create parent dir");
    std::fs::write(path, content).expect("write test file");
}

/// In-process engine over the given repos with call graphs enabled; returns
/// after the first index pass and the workspace federation build have run.
/// `links_to` lists, per repo, the repo paths its calls may link into.
async fn engine_for(
    repos: &[&Path],
    links_to: &[(&Path, &[&Path])],
    index_dir: &Path,
) -> CodeIntelEngine {
    let repo_settings = links_to
        .iter()
        .map(|(repo, targets)| RepoEntrySettings {
            path: repo.to_path_buf(),
            links_to: targets
                .iter()
                .map(|target| target.to_string_lossy().into_owned())
                .collect(),
            ..Default::default()
        })
        .collect();
    let engine = CodeIntelEngine::with_options(
        index_dir.to_path_buf(),
        repos.iter().map(|repo| repo.to_path_buf()).collect(),
        EngineOptions {
            call_graph_enabled: true,
            repo_settings,
            ..Default::default()
        },
    )
    .await
    .expect("engine");
    engine
        .complete_initialization()
        .await
        .expect("initialization");
    engine
}

/// Whether the walk result holds a location in `repo` whose key ends with
/// `key_suffix` ("::name").
fn reached(out: &[(SymbolLocation, usize)], repo: &str, key_suffix: &str) -> bool {
    out.iter()
        .any(|(loc, _)| loc.repo == repo && loc.key.ends_with(key_suffix))
}

/// The node keys of a walk result, for assertion messages.
fn keys(out: &[(SymbolLocation, usize)]) -> Vec<&str> {
    out.iter().map(|(loc, _)| loc.key.as_str()).collect()
}

/// Setup: repo A calls `helper`, which only repo B defines.
/// Action: walk the workspace callees of A's caller, list A's per-repo
/// callees and find the workspace call path to B's helper. Checked result:
/// the workspace walk reaches B's definition, the path runs from A's caller
/// to B's helper, and the per-repo answer names the unresolved `helper` leaf
/// and never B.
#[tokio::test]
async fn workspace_walk_crosses_a_unique_cross_repo_link() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "int call_helper(void) { return helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[(repo_a.path(), &[repo_b.path()])], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());

    let (out, walk_stats) = engine
        .get_callees_workspace(&key_a, "call_helper", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_b, "::helper"),
        "walk must reach B's helper definition: {:?}",
        keys(&out)
    );
    assert_eq!(walk_stats.kernel_to_user, 0);
    assert_eq!(walk_stats.syscall_only, 0);

    let per_repo = engine
        .get_callees(
            &key_a,
            "call_helper",
            false,
            8,
            None,
            ListWindow::new(0, DEFAULT_LIST_LIMIT),
        )
        .await
        .expect("per-repo callees");
    assert!(
        per_repo.contains("`helper`"),
        "per-repo answer must still report the unresolved leaf: {}",
        per_repo
    );
    assert!(
        !per_repo.contains(&key_b),
        "per-repo answer must not name repo B: {}",
        per_repo
    );

    let (path, _) = engine
        .find_call_path_workspace(&key_a, "call_helper", &key_b, "helper")
        .await
        .expect("workspace call path");
    let path = path.expect("the cross-repo link must make B's helper reachable");
    assert_eq!(
        path.iter().map(|loc| loc.key.as_str()).collect::<Vec<_>>(),
        vec!["a.c::call_helper", "b.c::helper"]
    );
}

/// Setup: repos B and C both define `helper`; repo A calls it and also calls
/// its own `local`. Action: walk the workspace callees of A's caller and find
/// the workspace call path to B's helper. Checked result: the walk reaches
/// A's `local` but neither B's nor C's `helper`, and no path exists. A name
/// with several definitions stays unlinked.
#[tokio::test]
async fn workspace_walk_leaves_an_ambiguous_name_unlinked() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let repo_c = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "static int local(void) { return 1; }\nint call_helper(void) { return local() + helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    write_file(repo_c.path(), "c.c", "int helper(void) { return 43; }\n");
    let engine = engine_for(
        &[repo_a.path(), repo_b.path(), repo_c.path()],
        &[],
        index_dir.path(),
    )
    .await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());
    let key_c = repo_key(repo_c.path());

    let (out, _) = engine
        .get_callees_workspace(&key_a, "call_helper", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_a, "::local"),
        "walk must still reach A's own callee: {:?}",
        keys(&out)
    );
    assert!(!reached(&out, &key_b, "::helper"), "{:?}", keys(&out));
    assert!(!reached(&out, &key_c, "::helper"), "{:?}", keys(&out));

    let (path, _) = engine
        .find_call_path_workspace(&key_a, "call_helper", &key_b, "helper")
        .await
        .expect("workspace call path");
    assert!(
        path.is_none(),
        "an ambiguous name must stay unreachable: {:?}",
        path
    );
}

/// Setup: userspace repo U traps into `foo` via syscall(__NR_foo, 1);
/// kernel-role repo K defines SYSCALL_DEFINE1(foo, ...) whose body calls
/// khelper. Action: walk workspace callees from U's trap function, then
/// workspace callers of K's foo entry. Checked result: the callees walk
/// reaches K's foo node and continues to khelper; the callers walk on foo
/// lists U's trap function (the gateway reversal).
#[tokio::test]
async fn workspace_walk_crosses_the_syscall_gateway() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#define __NR_foo 421\nlong syscall(long number, ...);\n\nlong trap_foo(void)\n{\n\treturn syscall(__NR_foo, 1);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "static int khelper(int x) { return x + 1; }\n\nSYSCALL_DEFINE1(foo, int, x)\n{\n\treturn khelper(x);\n}\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "trap_foo", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::foo"),
        "walk must cross the gateway into K's foo entry: {:?}",
        keys(&out)
    );
    assert!(
        reached(&out, &key_k, "::khelper"),
        "walk must continue to the intra-kernel callee: {:?}",
        keys(&out)
    );

    let (callers, _) = engine
        .get_callers_workspace(&key_k, "foo", 8)
        .await
        .expect("workspace callers");
    assert!(
        reached(&callers, &key_u, "::trap_foo"),
        "kernel entry must list its userspace trap caller: {:?}",
        keys(&callers)
    );
}

/// Setup: kernel-role repo K has a function outside tools/ calling `uhelper`,
/// which only userspace repo U defines, and a second kernel function calling
/// `thelper` under K's own tools/. Action: walk workspace callees from both K
/// functions. Checked result: the first walk reaches K's intra callee but
/// never U; the second skips the tools/ callee and counts it in
/// walk_stats.kernel_to_user.
#[tokio::test]
async fn workspace_walk_never_re_enters_userspace_from_kernel_code() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(repo_u.path(), "u.c", "int uhelper(void) { return 7; }\n");
    write_file(
        repo_k.path(),
        "k.c",
        "static int kintra(void) { return 1; }\n\nint kfunc(void) { return kintra() + uhelper(); }\n\nint kcall_tool(void) { return thelper(); }\n\nSYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    write_file(
        repo_k.path(),
        "tools/t.c",
        "int thelper(void) { return 2; }\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_k, "kfunc", 8)
        .await
        .expect("workspace callees of kfunc");
    assert!(
        reached(&out, &key_k, "::kintra"),
        "walk must reach the intra-kernel callee: {:?}",
        keys(&out)
    );
    assert!(
        !out.iter().any(|(loc, _)| loc.repo == key_u),
        "walk from kernel code must never reach repo U: {:?}",
        keys(&out)
    );

    let (out, walk_stats) = engine
        .get_callees_workspace(&key_k, "kcall_tool", 8)
        .await
        .expect("workspace callees of kcall_tool");
    assert!(
        !reached(&out, &key_k, "::thelper"),
        "walk must not enter tools/ from kernel code: {:?}",
        keys(&out)
    );
    assert_eq!(walk_stats.kernel_to_user, 1);
}

/// Setup: kernel-role repo K has tools/t.c calling `helper`, which userspace
/// repo U defines. Action: walk workspace callers of U's helper.
/// Checked result: the walk lists K's tools/t.c caller. effective_role treats
/// the tools/ node as userspace, so the edge is allowed and not counted
/// kernel_to_user.
#[tokio::test]
async fn workspace_walk_treats_kernel_tools_dir_as_userspace() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(repo_u.path(), "u.c", "int helper(void) { return 3; }\n");
    write_file(
        repo_k.path(),
        "k.c",
        "SYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    write_file(
        repo_k.path(),
        "tools/t.c",
        "int tool_call(void) { return helper(); }\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_k.path(), &[repo_u.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, walk_stats) = engine
        .get_callers_workspace(&key_u, "helper", 8)
        .await
        .expect("workspace callers");
    assert!(
        reached(&out, &key_k, "::tool_call"),
        "walk must list the tools/ caller: {:?}",
        keys(&out)
    );
    assert_eq!(walk_stats.kernel_to_user, 0);
}

/// Setup: kernel-role repo K defines both SYSCALL_DEFINE3(ioctl, ...) and
/// COMPAT_SYSCALL_DEFINE3(ioctl, ...); userspace repo U traps __NR_ioctl.
/// Action: walk workspace callees from U's trap function and workspace callers
/// of the compat entry. Checked result: the walk reaches K's native ::ioctl
/// and never the compat_sys_ioctl node, which exists but has no callers. The
/// boundary binds the native entry only.
#[tokio::test]
async fn workspace_walk_binds_the_native_syscall_entry_only() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#define __NR_ioctl 16\nlong syscall(long number, ...);\n\nlong trap_ioctl(void)\n{\n\treturn syscall(__NR_ioctl, 1);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "SYSCALL_DEFINE3(ioctl, unsigned int, fd, unsigned int, cmd, unsigned long, arg)\n{\n\treturn 0;\n}\n\nCOMPAT_SYSCALL_DEFINE3(ioctl, unsigned int, fd, unsigned int, cmd, unsigned long, arg)\n{\n\treturn 1;\n}\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "trap_ioctl", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::ioctl"),
        "walk must reach the native ioctl entry: {:?}",
        keys(&out)
    );
    assert!(
        !out.iter().any(|(loc, _)| loc.key.contains("compat_sys")),
        "walk must never reach the compat entry: {:?}",
        keys(&out)
    );

    let (compat_callers, _) = engine
        .get_callers_workspace(&key_k, "compat_sys_ioctl", 8)
        .await
        .expect("the compat entry node exists");
    assert!(
        compat_callers.is_empty(),
        "nothing calls the compat entry: {:?}",
        keys(&compat_callers)
    );
}

/// Setup: userspace repo U traps with a variable number (syscall(nr, 1)) and
/// also calls its own `ulocal`; kernel-role repo K defines
/// SYSCALL_DEFINE1(foo, ...). Action: walk workspace callees from U's trap
/// function. Checked result: the walk reaches U's `ulocal` but never crosses
/// into K. A non-literal trap number yields no SyscallEdge.
#[tokio::test]
async fn workspace_walk_ignores_a_trap_with_a_variable_number() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#define __NR_foo 421\nlong syscall(long number, ...);\n\nstatic int ulocal(void) { return 1; }\n\nlong trap_var(void)\n{\n\tlong nr = __NR_foo;\n\treturn syscall(nr, 1) + ulocal();\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "SYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "trap_var", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_u, "::ulocal"),
        "walk must still reach U's own callee: {:?}",
        keys(&out)
    );
    assert!(
        !out.iter().any(|(loc, _)| loc.repo == key_k),
        "walk must not cross into K without a literal trap number: {:?}",
        keys(&out)
    );
}

/// Args for a transitive cross_repo dispatch on `function` in `repo`; the
/// default max_depth of 5 covers every walk these tests build.
fn cross_repo_args(repo: &str, function: &str) -> serde_json::Value {
    serde_json::json!({
        "repo": repo,
        "function": function,
        "cross_repo": true,
        "transitive": true,
    })
}

/// Setup: repo A calls `helper`, which only repo B defines. Action: dispatch
/// get_callees with cross_repo absent, false and true, then per-repo and
/// workspace again. Checked result: the schema accepts the flag while a
/// typo'd flag is still refused, the absent and false answers equal the
/// direct per-repo answer byte for byte, the true answer names repo B with
/// the [cross-repo, Unique] tag, the depth and the drop-count footer under
/// the plan's labels, and the cache never serves one mode's page for the
/// other mode's query.
#[tokio::test]
async fn cross_repo_flag_defaults_to_the_per_repo_answer() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "int call_helper(void) { return helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[(repo_a.path(), &[repo_b.path()])], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());
    let registry = ToolRegistry::new();

    let direct = engine
        .get_callees(
            &key_a,
            "call_helper",
            false,
            5,
            None,
            ListWindow::new(0, DEFAULT_LIST_LIMIT),
        )
        .await
        .expect("per-repo callees");
    let absent = registry
        .dispatch(
            "get_callees",
            &engine,
            serde_json::json!({"repo": key_a, "function": "call_helper"}),
        )
        .await
        .expect("cross_repo absent is accepted");
    assert_eq!(
        absent, direct,
        "absent cross_repo must not change the answer"
    );
    let off = registry
        .dispatch(
            "get_callees",
            &engine,
            serde_json::json!({"repo": key_a, "function": "call_helper", "cross_repo": false}),
        )
        .await
        .expect("cross_repo=false is accepted");
    assert_eq!(off, direct, "cross_repo=false must not change the answer");
    let typo = registry
        .dispatch(
            "get_callees",
            &engine,
            serde_json::json!({"repo": key_a, "function": "call_helper", "cross_repos": true}),
        )
        .await
        .expect_err("an undeclared flag is still refused");
    assert!(
        typo.to_string().contains("does not take cross_repos"),
        "{typo}"
    );

    let workspace = registry
        .dispatch(
            "get_callees",
            &engine,
            cross_repo_args(&key_a, "call_helper"),
        )
        .await
        .expect("cross_repo=true is accepted");
    assert!(
        workspace.contains("# Callees of `call_helper` (workspace)"),
        "{workspace}"
    );
    assert!(
        workspace.contains(&key_b),
        "workspace answer must name repo B: {workspace}"
    );
    assert!(workspace.contains("[cross-repo, Unique]"), "{workspace}");
    assert!(workspace.contains("(depth: 1)"), "{workspace}");
    assert!(
        workspace.contains("(this walk: 0 kernel->user, 0 syscall-only; build totals:"),
        "{workspace}"
    );
    assert!(workspace.contains("syscall-only-by-name"), "{workspace}");
    assert!(workspace.contains("not-listed"), "{workspace}");
    assert!(workspace.contains("trap-number-not-literal"), "{workspace}");

    // The cache keeps the two modes apart in either order: the per-repo query
    // after the workspace query still returns the per-repo page, and a
    // repeated workspace query returns the identical string.
    let per_repo_after = registry
        .dispatch(
            "get_callees",
            &engine,
            serde_json::json!({"repo": key_a, "function": "call_helper"}),
        )
        .await
        .expect("per-repo answer after the workspace query");
    assert_eq!(per_repo_after, direct);
    let workspace_again = registry
        .dispatch(
            "get_callees",
            &engine,
            cross_repo_args(&key_a, "call_helper"),
        )
        .await
        .expect("repeated workspace query");
    assert_eq!(workspace_again, workspace);
}

/// Setup: repo A's call_helper calls its own `local` and repo B's `helper`,
/// which calls B's own `blocal`. Action: dispatch get_callees cross_repo with
/// and without transitive. Checked result: without transitive the walk stops
/// at depth 1 and never reaches blocal; with transitive it reaches blocal at
/// depth 2 over an [intra] edge.
#[tokio::test]
async fn cross_repo_walk_keeps_the_transitive_depth_semantics() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "static int local(void) { return 1; }\nint call_helper(void) { return local() + helper(); }\n",
    );
    write_file(
        repo_b.path(),
        "b.c",
        "static int blocal(void) { return 2; }\nint helper(void) { return blocal() + 42; }\n",
    );
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[(repo_a.path(), &[repo_b.path()])], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let registry = ToolRegistry::new();

    let shallow = registry
        .dispatch(
            "get_callees",
            &engine,
            serde_json::json!({"repo": key_a, "function": "call_helper", "cross_repo": true}),
        )
        .await
        .expect("shallow workspace callees");
    assert!(shallow.contains("(depth: 1)"), "{shallow}");
    assert!(
        !shallow.contains("blocal"),
        "depth 1 must not reach blocal: {shallow}"
    );

    let deep = registry
        .dispatch(
            "get_callees",
            &engine,
            cross_repo_args(&key_a, "call_helper"),
        )
        .await
        .expect("transitive workspace callees");
    assert!(deep.contains("blocal"), "{deep}");
    assert!(deep.contains("(depth: 2)"), "{deep}");
    assert!(deep.contains("[intra]"), "{deep}");
}

/// Setup: userspace repo U traps into `foo` via syscall(__NR_foo, 1);
/// kernel-role repo K defines SYSCALL_DEFINE1(foo, ...) whose body calls
/// khelper. Action: dispatch get_callees cross_repo from U's trap function
/// and get_callers cross_repo on K's foo entry. Checked result: the callees
/// answer tags the hop into K [syscall gateway] and the walk inside K
/// [kernel intra]; the callers answer lists U's trap function over the
/// gateway reversal.
#[tokio::test]
async fn cross_repo_output_tags_the_syscall_gateway_and_kernel_intra() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#define __NR_foo 421\nlong syscall(long number, ...);\n\nlong trap_foo(void)\n{\n\treturn syscall(__NR_foo, 1);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "static int khelper(int x) { return x + 1; }\n\nSYSCALL_DEFINE1(foo, int, x)\n{\n\treturn khelper(x);\n}\n",
    );
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());
    let registry = ToolRegistry::new();

    let callees = registry
        .dispatch("get_callees", &engine, cross_repo_args(&key_u, "trap_foo"))
        .await
        .expect("workspace callees of the trap function");
    assert!(callees.contains("[syscall gateway]"), "{callees}");
    assert!(callees.contains("[kernel intra]"), "{callees}");
    assert!(callees.contains(&key_k), "{callees}");
    assert!(callees.contains("khelper"), "{callees}");

    let callers = registry
        .dispatch("get_callers", &engine, cross_repo_args(&key_k, "foo"))
        .await
        .expect("workspace callers of the kernel entry");
    assert!(callers.contains(&key_u), "{callers}");
    assert!(callers.contains("trap_foo"), "{callers}");
    assert!(callers.contains("[syscall gateway]"), "{callers}");
}

/// Setup: repo A's call_helper calls its own `local` and repo B's `helper`.
/// Action: dispatch find_call_path cross_repo to B's helper with to_repo, and
/// to A's own local without to_repo. Checked result: the schema accepts
/// to_repo, the first answer names both repos and tags the hop [cross-repo,
/// Unique] with the start hop marked, and the second defaults to_repo to repo
/// and tags the hop [intra].
#[tokio::test]
async fn find_call_path_cross_repo_names_repos_and_tags_per_hop() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "static int local(void) { return 1; }\nint call_helper(void) { return local() + helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[(repo_a.path(), &[repo_b.path()])], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());
    let registry = ToolRegistry::new();

    let cross = registry
        .dispatch(
            "find_call_path",
            &engine,
            serde_json::json!({
                "repo": key_a,
                "from": "call_helper",
                "to": "helper",
                "cross_repo": true,
                "to_repo": key_b,
            }),
        )
        .await
        .expect("cross_repo and to_repo are accepted");
    assert!(cross.contains("Found path with 1 steps"), "{cross}");
    assert!(cross.contains(&key_a), "{cross}");
    assert!(cross.contains(&key_b), "{cross}");
    assert!(cross.contains("(start)"), "{cross}");
    assert!(cross.contains("[cross-repo, Unique]"), "{cross}");

    let intra = registry
        .dispatch(
            "find_call_path",
            &engine,
            serde_json::json!({
                "repo": key_a,
                "from": "call_helper",
                "to": "local",
                "cross_repo": true,
            }),
        )
        .await
        .expect("to_repo defaults to repo");
    assert!(intra.contains("Found path with 1 steps"), "{intra}");
    assert!(intra.contains("(start)"), "{intra}");
    assert!(intra.contains("[intra]"), "{intra}");
    assert!(!intra.contains(&key_b), "{intra}");
}

/// Setup: repo A's call_helper calls repo B's `helper` and `testonly`, which
/// lives in A's tests/t.c. Action: dispatch get_callees cross_repo with
/// exclude_tests, without it, and with limit=1. Checked result: exclude_tests
/// drops the tests/t.c row but keeps the cross-repo row, and limit=1 caps the
/// list with a footer naming the total whose follow-up call keeps
/// cross_repo=true.
#[tokio::test]
async fn cross_repo_output_applies_exclude_tests_and_the_list_cap() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "int call_helper(void) { return helper() + testonly(); }\n",
    );
    write_file(
        repo_a.path(),
        "tests/t.c",
        "int testonly(void) { return 5; }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[(repo_a.path(), &[repo_b.path()])], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let registry = ToolRegistry::new();

    let mut filtered_args = cross_repo_args(&key_a, "call_helper");
    filtered_args["exclude_tests"] = serde_json::json!(true);
    let filtered = registry
        .dispatch("get_callees", &engine, filtered_args)
        .await
        .expect("exclude_tests is accepted");
    assert!(!filtered.contains("testonly"), "{filtered}");
    assert!(filtered.contains("[cross-repo, Unique]"), "{filtered}");

    let unfiltered = registry
        .dispatch(
            "get_callees",
            &engine,
            cross_repo_args(&key_a, "call_helper"),
        )
        .await
        .expect("workspace callees without exclude_tests");
    assert!(unfiltered.contains("testonly"), "{unfiltered}");

    let mut capped_args = cross_repo_args(&key_a, "call_helper");
    capped_args["limit"] = serde_json::json!(1);
    let capped = registry
        .dispatch("get_callees", &engine, capped_args)
        .await
        .expect("limit is accepted");
    assert!(capped.contains("Showing 1 of 2"), "{capped}");
    assert!(
        capped.contains("cross_repo=true"),
        "the cap footer must page the same workspace query: {capped}"
    );
}

/// Kernel-role marker files: role inference reads Kbuild, Kconfig and
/// MAINTAINERS all present at the repo root as a kernel signal.
fn mark_kernel_repo(repo: &Path) {
    for name in ["Kbuild", "Kconfig", "MAINTAINERS"] {
        write_file(repo, name, "");
    }
}

/// Tests that write a workspace manifest serialize on this lock: the manifest
/// path is relative to the process working directory, so each such test
/// points the working directory at its own tempdir for the engine build.
static MANIFEST_DIR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Setup: userspace repo U includes <linux/ublk_cmd.h> and submits
/// IORING_OP_URING_CMD through io_uring_prep_uring_cmd; kernel-role repo K
/// defines ublk_ctrl_uring_cmd. Action: walk workspace callees from U's submit and
/// workspace callers of K's handler. Checked result: the callees walk reaches
/// K's ublk_ctrl_uring_cmd over the recorded cross-repo edge, and the callers walk
/// lists U's submit (the inbound reversal).
#[tokio::test]
async fn uring_cmd_walk_crosses_to_the_header_named_handler() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <linux/ublk_cmd.h>\nvoid submit(void)\n{\n\tio_uring_prep_uring_cmd(0, 0);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "int ublk_ctrl_uring_cmd(void) { return 0; }\n",
    );
    mark_kernel_repo(repo_k.path());
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "submit", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::ublk_ctrl_uring_cmd"),
        "walk must reach the handler named by the included header: {:?}",
        keys(&out)
    );

    let (callers, _) = engine
        .get_callers_workspace(&key_k, "ublk_ctrl_uring_cmd", 8)
        .await
        .expect("workspace callers");
    assert!(
        reached(&callers, &key_u, "::submit"),
        "handler must list its userspace submitter: {:?}",
        keys(&callers)
    );
}

/// Setup: userspace repo U includes <linux/acme_cmd.h> and assigns
/// IORING_OP_URING_CMD to sqe.opcode directly; a user manifest row maps that
/// header to acme_uring_cmd, which kernel-role repo K defines. Action: build
/// the engine with the working directory on the manifest and walk workspace
/// callees from U's submit. Checked result: the walk reaches K's
/// acme_uring_cmd; without the user row the header maps to nothing.
#[tokio::test]
async fn uring_cmd_user_manifest_row_maps_a_new_header() {
    let _guard = MANIFEST_DIR_LOCK.lock().unwrap();
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    let manifest_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <linux/acme_cmd.h>\nstruct io_uring_sqe { int opcode; };\nvoid submit(void)\n{\n\tstruct io_uring_sqe sqe;\n\tsqe.opcode = IORING_OP_URING_CMD;\n}\n",
    );
    write_file(repo_k.path(), "k.c", "int acme_uring_cmd(void) { return 0; }\n");
    mark_kernel_repo(repo_k.path());
    write_file(
        manifest_dir.path(),
        ".narsil/workspace.json",
        "{\"uring_cmd_handlers\": {\"linux/acme_cmd.h\": [\"acme_uring_cmd\"]}}",
    );
    let previous_dir = std::env::current_dir().unwrap();
    std::env::set_current_dir(manifest_dir.path()).unwrap();
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    std::env::set_current_dir(previous_dir).unwrap();
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "submit", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::acme_uring_cmd"),
        "walk must reach the handler named by the user manifest row: {:?}",
        keys(&out)
    );
}

/// Setup: userspace repo U includes <linux/nvme_ioctl.h> and submits via
/// io_uring_prep_uring_cmd; a user manifest row replaces the built-in
/// nvme_ioctl.h handler list with ["my_nvme_handler"]. Kernel-role repo K
/// defines both my_nvme_handler and the built-in nvme_dev_uring_cmd. Action:
/// build the engine with the working directory on the manifest and walk
/// workspace callees. Checked result: the edge goes to the override handler,
/// and no built-in handler is reached.
#[tokio::test]
async fn uring_cmd_user_row_overrides_a_builtin_header() {
    let _guard = MANIFEST_DIR_LOCK.lock().unwrap();
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    let manifest_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <linux/nvme_ioctl.h>\nvoid submit(void)\n{\n\tio_uring_prep_uring_cmd(0, 0);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "int my_nvme_handler(void) { return 0; }\nint nvme_dev_uring_cmd(void) { return 0; }\n",
    );
    mark_kernel_repo(repo_k.path());
    write_file(
        manifest_dir.path(),
        ".narsil/workspace.json",
        "{\"uring_cmd_handlers\": {\"linux/nvme_ioctl.h\": [\"my_nvme_handler\"]}}",
    );
    let previous_dir = std::env::current_dir().unwrap();
    std::env::set_current_dir(manifest_dir.path()).unwrap();
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    std::env::set_current_dir(previous_dir).unwrap();
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "submit", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::my_nvme_handler"),
        "walk must reach the override handler: {:?}",
        keys(&out)
    );
    assert!(
        !reached(&out, &key_k, "::nvme_dev_uring_cmd"),
        "the user row replaces the whole built-in list: {:?}",
        keys(&out)
    );
}

/// Setup: userspace repo U includes <linux/fuse.h> and submits via
/// io_uring_prep_uring_cmd; kernel-role repo K defines no fuse_uring_cmd.
/// Action: dispatch get_callees cross_repo from U's submit. Checked result:
/// no edge into K, and the build totals count one unresolved URING_CMD
/// handler lookup.
#[tokio::test]
async fn uring_cmd_unresolved_handler_is_counted_not_linked() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <linux/fuse.h>\nvoid submit(void)\n{\n\tio_uring_prep_uring_cmd(0, 0);\n}\n",
    );
    write_file(repo_k.path(), "k.c", "int kunrelated(void) { return 0; }\n");
    mark_kernel_repo(repo_k.path());
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());
    let registry = ToolRegistry::new();

    let answer = registry
        .dispatch("get_callees", &engine, cross_repo_args(&key_u, "submit"))
        .await
        .expect("workspace callees");
    assert!(
        !answer.contains(&key_k),
        "no handler node exists, so no edge may appear: {answer}"
    );
    assert!(
        answer.contains("1 uring-cmd-handler-unresolved"),
        "the missing handler must be counted: {answer}"
    );
}

/// Setup: userspace repo U assigns IORING_OP_URING_CMD to sqe->opcode but
/// includes only <stdio.h>, no mapped header; kernel-role repo K does define
/// ublk_ctrl_uring_cmd. Action: dispatch get_callees cross_repo from U's submit.
/// Checked result: no edge into K and no unresolved-handler count; the
/// opcode alone never links without a mapped include.
#[tokio::test]
async fn uring_cmd_without_a_mapped_include_is_not_counted() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <stdio.h>\nstruct io_uring_sqe { int opcode; };\nvoid submit(void)\n{\n\tstruct io_uring_sqe *sqe;\n\tsqe->opcode = IORING_OP_URING_CMD;\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "int ublk_ctrl_uring_cmd(void) { return 0; }\n",
    );
    mark_kernel_repo(repo_k.path());
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());
    let registry = ToolRegistry::new();

    let answer = registry
        .dispatch("get_callees", &engine, cross_repo_args(&key_u, "submit"))
        .await
        .expect("workspace callees");
    assert!(
        !answer.contains(&key_k),
        "no mapped include means no edge, even with a handler node present: {answer}"
    );
    assert!(
        answer.contains("0 uring-cmd-handler-unresolved"),
        "an unmapped include must not be counted: {answer}"
    );
}

/// Setup: userspace repo U includes <linux/ublk_cmd.h> and submits via
/// io_uring_prep_uring_cmd; the built-in row names three handlers, and
/// kernel-role repo K defines two of them (ublk_ctrl_uring_cmd,
/// ublk_ch_uring_cmd) but not ublk_ch_batch_io_uring_cmd. Action: walk
/// workspace callees from U's submit and dispatch get_callees cross_repo.
/// Checked result: the walk reaches each defined handler, and the build
/// totals count one unresolved handler: one site times one missing name.
#[tokio::test]
async fn uring_cmd_list_links_defined_handlers_and_counts_the_missing_one() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include <linux/ublk_cmd.h>\nvoid submit(void)\n{\n\tio_uring_prep_uring_cmd(0, 0);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "int ublk_ctrl_uring_cmd(void) { return 0; }\nint ublk_ch_uring_cmd(void) { return 0; }\n",
    );
    mark_kernel_repo(repo_k.path());
    let engine = engine_for(&[repo_u.path(), repo_k.path()], &[(repo_u.path(), &[repo_k.path()])], index_dir.path()).await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "submit", 8)
        .await
        .expect("workspace callees");
    for handler in ["::ublk_ctrl_uring_cmd", "::ublk_ch_uring_cmd"] {
        assert!(
            reached(&out, &key_k, handler),
            "walk must reach each defined handler: {:?}",
            keys(&out)
        );
    }

    let registry = ToolRegistry::new();
    let answer = registry
        .dispatch("get_callees", &engine, cross_repo_args(&key_u, "submit"))
        .await
        .expect("workspace callees");
    assert!(
        answer.contains("1 uring-cmd-handler-unresolved"),
        "one site times one missing handler name must count once: {answer}"
    );
}

/// Setup: repo A calls `helper`, which only repo B defines, and A lists no
/// links_to. Action: walk the workspace callees of A's caller and find the
/// workspace call path to B's helper. Checked result: no edge and no path; a
/// definition in another repo links only when that repo is listed.
#[tokio::test]
async fn workspace_walk_without_links_to_links_nothing() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "int call_helper(void) { return helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    let engine = engine_for(&[repo_a.path(), repo_b.path()], &[], index_dir.path()).await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());

    let (out, _) = engine
        .get_callees_workspace(&key_a, "call_helper", 8)
        .await
        .expect("workspace callees");
    assert!(
        !reached(&out, &key_b, "::helper"),
        "no links_to means no link, even for a unique definition: {:?}",
        keys(&out)
    );

    let (path, _) = engine
        .find_call_path_workspace(&key_a, "call_helper", &key_b, "helper")
        .await
        .expect("workspace call path");
    assert!(path.is_none(), "no links_to means no path: {:?}", path);
}

/// Setup: repos B and C both define `helper`; repo A calls it and lists
/// [B, C] in links_to. Action: walk the workspace callees of A's caller.
/// Checked result: the walk reaches B's helper, the first listed repo, and
/// never C's.
#[tokio::test]
async fn workspace_walk_links_the_first_listed_repo() {
    let repo_a = tempfile::TempDir::new().unwrap();
    let repo_b = tempfile::TempDir::new().unwrap();
    let repo_c = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_a.path(),
        "a.c",
        "int call_helper(void) { return helper(); }\n",
    );
    write_file(repo_b.path(), "b.c", "int helper(void) { return 42; }\n");
    write_file(repo_c.path(), "c.c", "int helper(void) { return 43; }\n");
    let engine = engine_for(
        &[repo_a.path(), repo_b.path(), repo_c.path()],
        &[(repo_a.path(), &[repo_b.path(), repo_c.path()])],
        index_dir.path(),
    )
    .await;
    let key_a = repo_key(repo_a.path());
    let key_b = repo_key(repo_b.path());
    let key_c = repo_key(repo_c.path());

    let (out, _) = engine
        .get_callees_workspace(&key_a, "call_helper", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_b, "::helper"),
        "the first listed repo must win: {:?}",
        keys(&out)
    );
    assert!(
        !reached(&out, &key_c, "::helper"),
        "the second listed repo must not also link: {:?}",
        keys(&out)
    );
}

/// Setup: userspace repo U traps __NR_foo and lists only the main kernel K in
/// links_to; a worktree W of K defines the same SYSCALL_DEFINE1(foo). Action:
/// walk workspace callees from U's trap and workspace callers of W's foo
/// entry. Checked result: the trap reaches K's foo, never W's, and W's entry
/// has no callers; the unlisted worktree shadows nothing.
#[tokio::test]
async fn workspace_walk_trap_reaches_the_listed_kernel_not_a_worktree() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let repo_w = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#define __NR_foo 421\nlong syscall(long number, ...);\n\nlong trap_foo(void)\n{\n\treturn syscall(__NR_foo, 1);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "SYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    write_file(
        repo_w.path(),
        "k.c",
        "SYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    let engine = engine_for(
        &[repo_u.path(), repo_k.path(), repo_w.path()],
        &[(repo_u.path(), &[repo_k.path()])],
        index_dir.path(),
    )
    .await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());
    let key_w = repo_key(repo_w.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "trap_foo", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::foo"),
        "the trap must reach the listed kernel: {:?}",
        keys(&out)
    );
    assert!(
        !reached(&out, &key_w, "::foo"),
        "the unlisted worktree must not shadow the main repo: {:?}",
        keys(&out)
    );

    let (callers, _) = engine
        .get_callers_workspace(&key_w, "foo", 8)
        .await
        .expect("workspace callers");
    assert!(
        callers.is_empty(),
        "the worktree has no links: {:?}",
        keys(&callers)
    );
}

/// Setup: kernel-role repo K defines SYSCALL_DEFINE1(foo) and its tools/t.c
/// selftest traps __NR_foo; no repo lists any links_to. Action: walk workspace
/// callees from the selftest's trap function. Checked result: the walk reaches
/// K's own foo entry; a kernel repo's tools/ code traps into its own kernel
/// without links_to.
#[tokio::test]
async fn workspace_walk_kernel_tools_selftest_reaches_its_own_syscall() {
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_k.path(),
        "k.c",
        "SYSCALL_DEFINE1(foo, int, x)\n{\n\treturn x;\n}\n",
    );
    write_file(
        repo_k.path(),
        "tools/t.c",
        "#define __NR_foo 421\nlong syscall(long number, ...);\n\nlong selftest_trap(void)\n{\n\treturn syscall(__NR_foo, 1);\n}\n",
    );
    let engine = engine_for(&[repo_k.path()], &[], index_dir.path()).await;
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_k, "selftest_trap", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::foo"),
        "the tools/ selftest must reach its own kernel's entry: {:?}",
        keys(&out)
    );
}

/// Setup: userspace repo U includes "fuse_kernel.h" with quotes and submits
/// via io_uring_prep_uring_cmd; kernel-role repo K defines fuse_uring_cmd.
/// Action: walk workspace callees from U's submit. Checked result: the walk
/// reaches K's fuse_uring_cmd; a quoted include maps like an angle-bracket
/// one.
#[tokio::test]
async fn uring_cmd_quoted_include_reaches_the_handler() {
    let repo_u = tempfile::TempDir::new().unwrap();
    let repo_k = tempfile::TempDir::new().unwrap();
    let index_dir = tempfile::TempDir::new().unwrap();
    write_file(
        repo_u.path(),
        "u.c",
        "#include \"fuse_kernel.h\"\nvoid submit(void)\n{\n\tio_uring_prep_uring_cmd(0, 0);\n}\n",
    );
    write_file(
        repo_k.path(),
        "k.c",
        "int fuse_uring_cmd(void) { return 0; }\n",
    );
    mark_kernel_repo(repo_k.path());
    let engine = engine_for(
        &[repo_u.path(), repo_k.path()],
        &[(repo_u.path(), &[repo_k.path()])],
        index_dir.path(),
    )
    .await;
    let key_u = repo_key(repo_u.path());
    let key_k = repo_key(repo_k.path());

    let (out, _) = engine
        .get_callees_workspace(&key_u, "submit", 8)
        .await
        .expect("workspace callees");
    assert!(
        reached(&out, &key_k, "::fuse_uring_cmd"),
        "a quoted include must reach the handler: {:?}",
        keys(&out)
    );
}
