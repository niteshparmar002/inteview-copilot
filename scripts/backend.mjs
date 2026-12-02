#!/usr/bin/env node
/**
 * Cross-platform helper for the Python sidecar (Node is the one runtime every
 * contributor already has).
 *
 *   node scripts/backend.mjs setup    create backend/.venv and install deps
 *   node scripts/backend.mjs test     run pytest
 *   node scripts/backend.mjs bundle   freeze with PyInstaller into
 *                                     src-tauri/resources/backend/ic-backend/
 */
import { spawnSync } from "node:child_process";
import { existsSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const backend = path.join(root, "backend");
const win = process.platform === "win32";
const venvPy = path.join(backend, ".venv", win ? "Scripts/python.exe" : "bin/python");

function run(cmd, args, opts = {}) {
  console.log(`$ ${cmd} ${args.join(" ")}`);
  const r = spawnSync(cmd, args, { stdio: "inherit", cwd: backend, ...opts });
  if (r.status !== 0) process.exit(r.status ?? 1);
}

function systemPython() {
  const candidates = process.env.PYTHON ? [[process.env.PYTHON]] : win ? [["py", "-3"], ["python"]] : [["python3"], ["python"]];
  for (const [cmd, ...pre] of candidates) {
    const r = spawnSync(cmd, [...pre, "-c", "import sys; assert sys.version_info >= (3, 11); print(sys.version)"], {
      encoding: "utf8",
    });
    if (r.status === 0) return [cmd, pre];
  }
  console.error("Python 3.11+ not found. Install it or set PYTHON=/path/to/python.");
  process.exit(1);
}

const tasks = {
  setup() {
    if (!existsSync(venvPy)) {
      const [cmd, pre] = systemPython();
      run(cmd, [...pre, "-m", "venv", ".venv"]);
    }
    run(venvPy, ["-m", "pip", "install", "--upgrade", "pip"]);
    run(venvPy, ["-m", "pip", "install", "-e", ".[dev]"]);
  },
  test() {
    run(venvPy, ["-m", "pytest", "-q"]);
  },
  bundle() {
    const dist = path.join(root, "src-tauri", "resources", "backend");
    rmSync(path.join(dist, "ic-backend"), { recursive: true, force: true });
    run(venvPy, [
      "-m", "PyInstaller",
      "--noconfirm", "--clean", "--onedir",
      "--name", "ic-backend",
      "--distpath", dist,
      "--workpath", path.join(backend, "build"),
      "--specpath", path.join(backend, "build"),
      // Explicit uvicorn protocol modules (chosen in app/main.py).
      "--hidden-import", "uvicorn.protocols.http.h11_impl",
      "--hidden-import", "uvicorn.protocols.websockets.websockets_sansio_impl",
      "--hidden-import", "uvicorn.loops.asyncio",
      // Speech stack for Phase 2 — bundled now so packaging is proven early.
      "--collect-all", "faster_whisper",
      "--collect-all", "ctranslate2",
      "--collect-binaries", "onnxruntime",
      "--collect-data", "onnxruntime",
      "--hidden-import", "app.stt_probe",
      "run_backend.py",
    ]);
    console.log(`\nBundled backend → ${path.join(dist, "ic-backend")}`);
  },
};

const task = tasks[process.argv[2]];
if (!task) {
  console.error(`usage: node scripts/backend.mjs <${Object.keys(tasks).join("|")}>`);
  process.exit(2);
}
task();
