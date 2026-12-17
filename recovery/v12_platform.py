# Paths and launcher for the harness binary.

import os, shutil, subprocess, sys
import platform as _pf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
IS_WINDOWS = (os.name == "nt")
HARNESS_ROOT = os.environ.get("AIDS_HARNESS_ROOT") or os.path.normpath(os.path.join(REPO, "..", "HarnessApp"))
MANIFESTS = os.environ.get("AIDS_MANIFESTS") or os.path.join(HARNESS_ROOT, "manifests")
LOGS = os.environ.get("AIDS_HARNESS_LOGS") or os.path.join(HARNESS_ROOT, "logs")
_NATIVE = os.path.join(HARNESS_ROOT, "build", "linux", "HarnessApp")
_WINEXE = os.path.join(HARNESS_ROOT, "bin", "x64", "Release", "HarnessApp.exe")
_WINEDIR_EXE = os.path.join(HARNESS_ROOT, "bin", "x64", "Wine", "HarnessApp.exe")
HARNESS_EXE = os.environ.get("AIDS_HARNESS_EXE") or (_NATIVE if (not IS_WINDOWS and os.path.exists(_NATIVE)) else (_WINEDIR_EXE if (not IS_WINDOWS and os.path.exists(_WINEDIR_EXE)) else _WINEXE))
CORPUS = os.path.join(MANIFESTS, "out_m5_corpus")
BLEND_VAL = os.path.join(MANIFESTS, "out_v1_1", "blend_val")
BLEND_TEST = os.path.join(MANIFESTS, "out_v1_1", "blend")
TWIN = os.path.join(MANIFESTS, "out_v1", "checkpoints", "twin_best.pt")

PRIME_ENV = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__NV_PRIME_RENDER_OFFLOAD_PROVIDER": "NVIDIA-G0", "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
             "__VK_LAYER_NV_optimus": "NVIDIA_only", "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"}


def is_elf(path):
    try:
        with open(path, "rb") as f: return f.read(4) == b"\x7fELF"
    except OSError: return False


def launcher():
    mode = os.environ.get("AIDS_HARNESS_LAUNCHER", "auto")
    if IS_WINDOWS: return "native"
    if mode == "auto": return "native" if is_elf(HARNESS_EXE) else "wine"
    return mode


def harness_cmd(*args):
    if launcher() == "wine":
        wine = shutil.which("wine") or "wine"
        return [wine, HARNESS_EXE, *map(str, args)]
    return [HARNESS_EXE, *map(str, args)]


def harness_env():
    env = dict(os.environ)
    if not IS_WINDOWS: env.update(PRIME_ENV)
    if launcher() == "wine":
        env.pop("DISPLAY", None); env.setdefault("WAYLAND_DISPLAY", "wayland-1")
        env.setdefault("WINEPREFIX", os.path.expanduser("~/.wine-aids")); env.setdefault("WINEDEBUG", "-all,+err")
    return env


def git_state():
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    por = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()
    return head, por != "", por


def run_harness(*args, log_path=None, cwd=None, timeout=None, require_clean=False, provenance_dir=None):
    import json, time
    head0, dirty0, por0 = git_state()
    if require_clean and dirty0: raise RuntimeError("Lib tree is dirty; refusing to render:\n" + por0)
    cmd = harness_cmd(*args); os.makedirs(LOGS, exist_ok=True)
    log_path = log_path or os.path.join(LOGS, "harness_%d.log" % os.getpid())
    if provenance_dir is None and args and str(args[0]).endswith(".json"):
        mp = os.path.join(cwd or HARNESS_ROOT, str(args[0]).replace("\\", "/"))
        try: provenance_dir = os.path.join(os.path.dirname(mp), json.load(open(mp))["output_dir"])
        except Exception: provenance_dir = None
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(log_path, "ab") as log:
        rc = subprocess.run(cmd, cwd=cwd or HARNESS_ROOT, env=harness_env(), stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
    t1 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); head1, dirty1, por1 = git_state()
    rec = {"launcher": "ml/v1_2/v12_platform.run_harness", "ruling": "7 (2026-10-27): launcher-side provenance accepted; git state recorded, not asserted",
           "mode": launcher(), "cmd": cmd, "start_utc": t0, "end_utc": t1, "rc": rc,
           "lib_head_before": head0, "lib_dirty_before": dirty0, "porcelain_before": por0, "lib_head_after": head1, "lib_dirty_after": dirty1, "porcelain_after": por1,
           "harness_exe_sha256": _sha256(HARNESS_EXE), "host": os.uname().nodename if hasattr(os, "uname") else None, "env": {k: harness_env().get(k) for k in ("WINEPREFIX", "WAYLAND_DISPLAY", "__EGL_VENDOR_LIBRARY_FILENAMES", "__NV_PRIME_RENDER_OFFLOAD")}}
    if provenance_dir:
        os.makedirs(provenance_dir, exist_ok=True)
        if dirty0 or dirty1:
            patch = os.path.join(provenance_dir, "_launcher_tree_diff_%s.patch" % t0.replace(":", "").replace("-", ""))
            open(patch, "w").write(subprocess.run(["git", "-C", REPO, "diff"], capture_output=True, text=True).stdout); rec["tree_diff_patch"] = os.path.basename(patch)
        pf = os.path.join(provenance_dir, "_launcher_provenance.json"); hist = []
        if os.path.exists(pf):
            try: hist = json.load(open(pf)); hist = hist if isinstance(hist, list) else [hist]
            except Exception: hist = []
        hist.append(rec); json.dump(hist, open(pf, "w"), indent=1)
    return rc, log_path


def _sha256(path):
    import hashlib
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
        return h.hexdigest()
    except OSError: return None


def patch_v11_common(V):
    V.H = HARNESS_ROOT; V.MANIFESTS = MANIFESTS; V.CORPUS = CORPUS; V.BLEND_VAL = BLEND_VAL; V.TWIN = TWIN
    return V


def host_summary():
    return {"os": _pf.system(), "release": _pf.release(), "python": sys.version.split()[0], "harness_root": HARNESS_ROOT, "manifests": MANIFESTS,
            "harness_exe": HARNESS_EXE, "launcher": launcher(), "exe_exists": os.path.exists(HARNESS_EXE)}


if __name__ == "__main__":
    import json
    a = sys.argv[1:]
    if a and a[0] == "run":
        log = None
        if "--log" in a: i = a.index("--log"); log = a[i + 1]; a = a[:i] + a[i + 2:]
        rc, lp = run_harness(*a[1:], log_path=log); print("[v12_platform] rc=%d log=%s" % (rc, lp)); sys.exit(rc)
    print(json.dumps(host_summary(), indent=1))
