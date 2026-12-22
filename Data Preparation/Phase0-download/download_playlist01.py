import csv
import re
import time
from datetime import datetime
from pathlib import Path

import yt_dlp

PLAYLIST_URL = "https://youtube.com/playlist?list=PLHybHfSlbzTVGAfLGXA29jHcVql9PcRso"

PART_SIZE = 50                 # 每個 part 放幾部影片 (1.mp4 ~ 50.mp4)，滿了自動換下一個 part

SCRIPT_DIR = Path(__file__).resolve().parent                 # Data Preparation/Phase0-download/
DP = SCRIPT_DIR.parent                                       # Data Preparation/
SOURCE_DIR = DP / "videos" / "source_videos"                 # 影片存到 source_videos/<part>/<n>.mp4
# 這些資料夾裡出現過的 part 編號都算「已經用過」，新影片從最大的編號之後開始放，不會跟處理過的 part 撞號
USED_PART_DIRS = [
    SOURCE_DIR,
    DP / "videos" / "part_videos",
    DP / "videos" / "keypoint_videos",
    DP.parent / "Data" / "03labels",
    DP.parent / "Data" / "03segments",
]
# 只出現在這些資料夾的 part = 已經開始處理，不再往裡面加影片
PROCESSED_PART_DIRS = USED_PART_DIRS[1:]
ARCHIVE_FILE = SCRIPT_DIR / "downloaded.txt"                 # 下載過的影片 ID (yt-dlp 的格式)，不會重複下載
LOG_FILE = SCRIPT_DIR / "download_log.csv"                   # 每部影片存到哪個 part、第幾號 (part 跟播放清單的對應)

BATCH_SIZE = 20                # 每批最多下載幾部
BATCH_REST = 60 * 60           # 每批之間休息秒數（1 小時）
BOT_REST = 6 * 60 * 60         # 被判定為機器人時休息秒數（6 小時）
RATE_LIMIT = 128 * 1024 * 1024   # 下載頻寬上限

VIDEO_NAME = re.compile(r"^(\d+)\.mp4$")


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


COMMON_OPTS = {
    'cookiesfrombrowser': ('firefox',),
    'js_runtimes': {'node': {}},
    'remote_components': ['ejs:github'],
    'logger': Logger(),
    'noprogress': True,
    'sleep_interval_requests': 3,
    'extractor_retries': 3,
}

DOWNLOAD_OPTS = {
    **COMMON_OPTS,
    'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
    'merge_output_format': 'mp4',
    'postprocessors': [{'key': 'FFmpegVideoRemuxer', 'preferedformat': 'mp4'}],   # 只有 webm 時也轉成 <n>.mp4
    'download_archive': str(ARCHIVE_FILE),
    'ignoreerrors': True,

    'sleep_interval': 10,
    'max_sleep_interval': 20,
    'sleep_interval_subtitles': 5,

    'ratelimit': RATE_LIMIT,
    'concurrent_fragment_downloads': 1,

    'retries': 10,
    'fragment_retries': 10,
    'retry_sleep_functions': {
        'http': lambda n: min(2 ** n, 120),
        'fragment': lambda n: min(2 ** n, 120),
        'extractor': lambda n: min(5 * 2 ** n, 300),
    },
}


def part_numbers(folder):
    """資料夾底下名稱是數字的子資料夾 → {part 編號, ...}。"""
    if not folder.is_dir():
        return set()
    return {int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit()}


def video_numbers(part_dir):
    """source_videos/<part>/ 裡的 <n>.mp4 → [n, ...]。"""
    if not part_dir.is_dir():
        return []
    return [int(m[1]) for p in part_dir.iterdir() if p.is_file() and (m := VIDEO_NAME.match(p.name))]


def next_slot():
    """下一部影片要存到哪裡 → (part, n)。
    最大的 part 只出現在 source_videos (還沒開始處理) 而且還沒滿 PART_SIZE 部時接著放；
    否則開一個新的 part (最大的編號 + 1；什麼都沒有時從 part 1 開始)。"""
    used = set().union(*(part_numbers(d) for d in USED_PART_DIRS))
    if used:
        last = max(used)
        processed = any(last in part_numbers(d) for d in PROCESSED_PART_DIRS)
        numbers = video_numbers(SOURCE_DIR / str(last))
        if not processed and len(numbers) < PART_SIZE:
            return last, max(numbers, default=0) + 1
        return last + 1, 1
    return 1, 1


def downloaded_ids():
    if not ARCHIVE_FILE.exists():
        return set()
    with open(ARCHIVE_FILE, encoding="utf-8") as f:
        return {parts[1] for line in f if len(parts := line.split()) == 2 and parts[0] == "youtube"}


def playlist_entries():
    """播放清單裡的影片 (依清單順序) → [(影片 ID, 標題), ...]，只讀清單、不下載。"""
    with yt_dlp.YoutubeDL({**COMMON_OPTS, 'extract_flat': True, 'ignoreerrors': True}) as ydl:
        info = ydl.extract_info(PLAYLIST_URL, download=False)
    entries = (info or {}).get("entries") or []
    return [(e["id"], e.get("title") or "") for e in entries if e and e.get("id")]


def write_log(part, n, video_id, title):
    new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["part", "n", "video_id", "title", "playlist", "time"])
        writer.writerow([part, n, video_id, title, PLAYLIST_URL, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])


def download_one(video_id, part, n):
    """下載一部影片到 source_videos/<part>/<n>.mp4 → 成功與否。"""
    part_dir = SOURCE_DIR / str(part)
    part_dir.mkdir(parents=True, exist_ok=True)
    opts = {**DOWNLOAD_OPTS, 'outtmpl': str(part_dir / f"{n}.%(ext)s")}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    return (part_dir / f"{n}.mp4").exists()


def main():
    print("讀取播放清單...")
    done = downloaded_ids()
    todo = [(vid, title) for vid, title in playlist_entries() if vid not in done]
    part, n = next_slot()
    print(f"播放清單裡還有 {len(todo)} 部沒下載；從 part {part} 的 {n}.mp4 開始 (每個 part {PART_SIZE} 部)")

    count = 0
    i = 0
    while i < len(todo):
        video_id, title = todo[i]
        part, n = next_slot()          # 每部都重新找，part 滿了就自動換下一個
        print(f"\n[{i + 1}/{len(todo)}] {title} → part {part} / {n}.mp4")
        try:
            ok = download_one(video_id, part, n)
        except BotDetected:
            print(f"被判定為機器人，休息 {BOT_REST // 3600} 小時後繼續...")
            time.sleep(BOT_REST)
            continue                   # 同一部重新下載
        i += 1
        if not ok:
            print(f"下載失敗 (影片可能已刪除或不公開)，跳過；{n}.mp4 留給下一部")
            continue
        write_log(part, n, video_id, title)
        count += 1
        if count % BATCH_SIZE == 0 and i < len(todo):
            print(f"本批已下載 {BATCH_SIZE} 部，休息 {BATCH_REST // 60} 分鐘後繼續...")
            time.sleep(BATCH_REST)

    print(f"\n下載程序結束！這次下載了 {count} 部")


if __name__ == "__main__":
    main()
