import os
import time
import yt_dlp

# ===== 設定 =====
PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLGjeUzy1QRDDJh8UDReMiybGuEg6XSWTz"
# PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLGjeUzy1QRDCF5sL1V9drqDHL-quAOKmq"
SAVE_FOLDER = r"Data Preparation\videos\source_videos\23"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

BATCH_SIZE = 20                # 每批最多下載幾部
BATCH_REST = 60 * 60           # 每批之間休息秒數（1 小時）
BOT_REST = 6 * 60 * 60         # 被判定為機器人時休息秒數（6 小時）
RATE_LIMIT = 128 * 1024 * 1024   # 下載頻寬上限 8 MB/s
# =================

os.makedirs(SAVE_FOLDER, exist_ok=True)


class BotDetected(yt_dlp.utils.DownloadCancelled):
    pass


class Logger:
    def debug(self, msg):
        if not msg.startswith('[debug] '):
            print(msg)

    def info(self, msg):
        print(msg)

    def warning(self, msg):
        print(msg)

    def error(self, msg):
        print(msg)
        if 'not a bot' in msg:
            raise BotDetected('被 YouTube 判定為機器人')


ydl_opts = {
    'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
    'outtmpl': os.path.join(SAVE_FOLDER, '%(playlist_title)s', '%(title)s [%(id)s].%(ext)s'),
    'merge_output_format': 'mp4',
    'download_archive': os.path.join(SCRIPT_DIR, 'downloaded.txt'),
    'cookiesfrombrowser': ('firefox',),
    'js_runtimes': {'node': {}},
    'remote_components': ['ejs:github'],
    'ignoreerrors': True,
    'logger': Logger(),
    'noprogress': True,

    # --- 降低請求頻率 ---
    'sleep_interval': 10,
    'max_sleep_interval': 20,
    'sleep_interval_requests': 3,
    'sleep_interval_subtitles': 5,

    # --- 降低流量特徵 ---
    'ratelimit': RATE_LIMIT,
    'concurrent_fragment_downloads': 1,
    'lazy_playlist': True,

    # --- 失敗時以指數退避重試 ---
    'retries': 10,
    'fragment_retries': 10,
    'extractor_retries': 3,
    'retry_sleep_functions': {
        'http': lambda n: min(2 ** n, 120),
        'fragment': lambda n: min(2 ** n, 120),
        'extractor': lambda n: min(5 * 2 ** n, 300),
    },

    # --- 分批下載 ---
    'max_downloads': BATCH_SIZE,
}

print("開始下載影片...")

while True:
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([PLAYLIST_URL])
        break
    except BotDetected:
        print(f"被判定為機器人，休息 {BOT_REST // 3600} 小時後繼續...")
        time.sleep(BOT_REST)
    except yt_dlp.utils.MaxDownloadsReached:
        print(f"本批已下載 {BATCH_SIZE} 部，休息 {BATCH_REST // 60} 分鐘後繼續...")
        time.sleep(BATCH_REST)

print("下載程序結束！")
