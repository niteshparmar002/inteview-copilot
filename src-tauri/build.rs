fn main() {
    // Build scripts run on the host: check the *target* OS via Cargo's env.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        swift_link_paths();
    }
    // `IC_CROSS_CHECK=1 cargo check --target <other-os>` type-checks platform
    // adapters from any host without the target's resource compiler.
    if std::env::var("IC_CROSS_CHECK").as_deref() == Ok("1") {
        println!("cargo:rustc-check-cfg=cfg(desktop)");
        println!("cargo:rustc-cfg=desktop");
        println!("cargo:rustc-check-cfg=cfg(mobile)");
        // Lets `generate_context!` target the right OS (normally set by tauri-build).
        println!(
            "cargo:rustc-env=TAURI_ENV_TARGET_TRIPLE={}",
            std::env::var("TARGET").unwrap_or_default()
        );
        return;
    }
    tauri_build::build()
}

/// The ScreenCaptureKit Swift bridge needs the Swift compatibility libraries
/// at link time. The `screencapturekit` crate only searches the full-Xcode
/// toolchain path; add the Command Line Tools location too so builds work
/// with either installation.
fn swift_link_paths() {
    let Ok(out) = std::process::Command::new("xcode-select").arg("-p").output() else {
        return;
    };
    let dev = String::from_utf8_lossy(&out.stdout).trim().to_string();
    for p in [
        format!("{dev}/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/macosx"),
        format!("{dev}/usr/lib/swift/macosx"),
    ] {
        if std::path::Path::new(&p).exists() {
            println!("cargo:rustc-link-search=native={p}");
        }
    }
}
