"""一鍵啟動 GUI：建置前端 (需要時) → 啟動後端 → 準備好後自動開啟瀏覽器。

python GUI/launcher.py           啟動 GUI (start_gui.html 點下去執行的就是這個)
python GUI/launcher.py --setup   第一次設定 (setup_gui.bat 執行的就是這個)：登記 start_gui.html 要用的連結

瀏覽器不允許 .html 直接執行程式，所以在 Windows 登記自訂連結 signlang-gui://，由它執行這支程式。
只寫在目前使用者的 HKCU\\Software\\Classes\\signlang-gui，不需要系統管理員權限。
"""
import ctypes
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

GUI = Path(__file__).resolve().parent
ROOT = GUI.parent
BACKEND = GUI / "Backend"
FRONTEND = GUI / "Frontend"
HOST, PORT = "127.0.0.1", 8000          # 跟 Backend/app.py 相同
URL = f"http://{HOST}:{PORT}"
AUTO_EXIT = True                        # 關掉所有 GUI 網頁後自動停止後端；要長時間公開到網路上時改成 False
SCHEME = "signlang-gui"                 # 跟 start_gui.html 相同
PACKAGES = ["fastapi", "uvicorn", "python_multipart", "cv2", "numpy", "mediapipe",
            "ultralytics", "torch", "scipy", "anthropic", "google.genai"]

sys.path.insert(0, str(BACKEND))
import api_keys


class LaunchError(Exception):
    """要直接顯示給使用者看的錯誤。"""


def register(scheme=SCHEME):
    """登記 scheme:// 連結。命令裡故意不放 %1：網址的內容完全不會傳進來，別的網頁無法藉此帶參數。"""
    import winreg
    command = f'"{sys.executable}" "{Path(__file__).resolve()}"'
    base = rf"Software\Classes\{scheme}"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "URL:Sign Language GUI")
        winreg.SetValueEx(key, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base + r"\shell\open\command") as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, command)


def is_ready():
    """後端是否已經可以使用。"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 本機連線不走 proxy
        with opener.open(f"{URL}/api/health", timeout=2) as response:
            return json.loads(response.read()) == {"status": "ok"}
    except (OSError, ValueError):
        return False


def port_in_use():
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((HOST, PORT)) == 0


def first_instance():
    """避免連點兩次時同時啟動兩個後端。mutex 在程式結束時由 Windows 自動釋放。"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW(None, False, "Local\\signlang-gui-launcher")
    return ctypes.get_last_error() != 183     # ERROR_ALREADY_EXISTS


def installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def check_tools():
    missing = [p for p in PACKAGES if not installed(p)]
    if missing:
        raise LaunchError(f"缺少 Python 套件：{'、'.join(missing)}\n"
                          f"目前使用的 Python：{sys.executable}\n"
                          "請先照 README 的 (b)「Python 套件」安裝；套件裝在 .venv 時，裝好後重新執行 setup_gui.bat。")
    tools = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if tools:
        raise LaunchError(f"找不到 {'、'.join(tools)}：請安裝 ffmpeg 並把 bin 資料夾加進 PATH (見 README 的 (b))。")


def build_frontend():
    """dist 不存在，或前端原始碼比 dist 新時才重新建置。"""
    dist = FRONTEND / "dist" / "index.html"
    sources = [p for p in FRONTEND.iterdir() if p.is_file() and p.suffix != ".tsbuildinfo"]
    sources += [p for p in (FRONTEND / "src").rglob("*") if p.is_file()]
    if dist.exists() and dist.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        return
    npm = shutil.which("npm.cmd")       # 用 .cmd，不會被 PowerShell 的指令碼限制擋住
    if npm is None:
        raise LaunchError("找不到 npm：建置網頁需要 Node.js，請先安裝 https://nodejs.org/")
    commands = [["run", "build"]]
    if not (FRONTEND / "node_modules" / ".bin" / "vite.cmd").exists():
        commands.insert(0, ["install"])
    for args in commands:
        print(f"建置網頁：npm {' '.join(args)}")
        if subprocess.run([npm, *args], cwd=FRONTEND).returncode != 0:
            raise LaunchError(f"npm {' '.join(args)} 失敗，原因見上面的訊息。")


def launch():
    if is_ready():
        print("GUI 已經在執行，直接開啟網頁。")
        webbrowser.open(URL)
        return
    if not first_instance():
        print("GUI 正在另一個視窗啟動中，準備好後會自動開啟網頁。")
        time.sleep(4)
        return
    if port_in_use():
        raise LaunchError(f"{PORT} 連接埠已經被其他程式使用，請先關閉那個程式。")
    check_tools()
    build_frontend()
    api_keys.create_template()

    print("正在啟動後端並載入模型，請稍候……")
    command = [sys.executable, str(BACKEND / "app.py")] + (["--auto-exit"] if AUTO_EXIT else [])
    server = subprocess.Popen(command, cwd=ROOT)
    try:
        while not is_ready():
            if server.poll() is not None:
                raise LaunchError("後端啟動失敗，原因見上面的訊息。")
            time.sleep(0.5)
        print(f"\nGUI 已啟動：{URL}\n使用期間請不要關閉這個視窗。"
              + ("關掉 GUI 網頁後，這個視窗會自動結束。\n" if AUTO_EXIT else "要停止 GUI 時關閉這個視窗。\n"))
        webbrowser.open(URL)
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()


def setup():
    check_tools()
    build_frontend()
    register()
    created = api_keys.create_template()
    print("\n設定完成。")
    print(f"1. API 金鑰{'請填在' if created else '檔案'}：{api_keys.KEY_FILE}")
    print(f"2. 以後點兩下就能啟動 GUI：{ROOT / 'start_gui.html'}")
    print("專案資料夾搬移位置，或更換 Python 環境後，要再執行一次 setup_gui.bat。")


def main():
    is_setup = "--setup" in sys.argv[1:]
    try:
        setup() if is_setup else launch()
    except LaunchError as exc:
        print(f"\n[錯誤] {exc}")
    except Exception:
        import traceback
        traceback.print_exc()
    else:
        return 0
    if not is_setup:                 # setup_gui.bat 自己會 pause
        input("\n按 Enter 關閉視窗……")
    return 1


if __name__ == "__main__":
    sys.exit(main())
