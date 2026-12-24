# 手語翻譯模型 Sign Language Translation Model



| 位置 | 內容 |
|---|---|
| `Data Preparation/` | 下載影片、篩選節目片段、字幕 OCR、抽關鍵點、依手語停頓切句。主要入口是視窗程式 `main.py` |
| `Data/` | 前處理輸出的訓練資料 (`03segments/`、`03labels/`)，以及金鑰檔 `API_KEY.txt` (GUI 與前處理共用)；不在 git 裡 |
| `Data Training/` | `Training.ipynb`：依序訓練 V2、V3 兩版模型，並產生推論程式 `keyword_predict.py` |
| `GUI/` | `Backend/` (FastAPI，影片 → 關鍵詞 → Claude / Gemini 造句)、`Frontend/` (React + Vite)、`launcher.py` (一鍵啟動) |
| `setup_gui.bat`、`start_gui.html` | 一鍵啟動 GUI：第一次先執行 `setup_gui.bat`，之後點 `start_gui.html`，見 (d) 第 6 步 |

---

## (a) 環境

### 硬體

| 項目 | 需求 | 開發時使用 |
|---|---|---|
| GPU | NVIDIA 顯卡 (CUDA)。YOLO、模型訓練用 GPU (MediaPipe 在 CPU 上跑)；ffmpeg 用顯卡解碼 (cuvid) 與編碼 (NVENC) | GeForce RTX 5060 Ti 8 GB，驅動 610.88 |
| 記憶體 | 訓練時會把整個訓練集讀進記憶體 | 16 GB (跑得完開發時的資料量，約 9.2 萬句) |
| 硬碟 | 影片與中間檔很大，見下表 | |

開發時跑完 part 1～23、25 (約 9.2 萬句) 佔用的空間，可以用來估計需要的硬碟大小：

| 資料夾 | 大小 | 說明 |
|---|---|---|
| `Data Preparation/videos/source_videos/` | 234 GB | 原始新聞影片 (開發時已經刪掉一部分處理完的 part，全部留著會更大；處理完的 part 可以刪) |
| `Data Preparation/videos/part_videos/` | 82 GB | Phase1 剪出的全幅片段 |
| `Data Preparation/videos/keypoint_videos/` | 75 GB | Phase1 裁好的手語員片段 (640×640) |
| `Data Preparation/Phase4-Keypoint/Keypoint_output/` | 26 GB | 每個片段的關鍵點 |
| `Data Preparation/Phase3-OCR/` 的輸出 | 18 GB | 字幕裁切與 OCR 結果 |
| `Data/` | 6.9 GB | 最後的訓練資料 |

### 作業系統與執行方式

- 在 **Windows 11** 上開發與測試；程式裡的路徑大多寫成 Windows 格式 (`\`)。
- 專案的完整路徑**不能包含中文**（例如放在 `C:\sign-language`），否則 MediaPipe 會讀不到模型檔。
- **所有 `Data Preparation/` 的程式都在專案根目錄 (`sign-language/`) 執行**，因為程式裡的路徑都是從根目錄算的，例如 `python "Data Preparation/main.py"`。
- `Data Training/Training.ipynb` 的工作目錄是 `Data Training/` (用 VS Code 或 Jupyter 開啟時的預設)。
- GUI 用 `setup_gui.bat` 和 `start_gui.html` 啟動，見 (d) 第 6 步。
- 影片以 **part** 為單位處理 (每個 part 最多 50 部影片，資料夾名稱就是 part 編號)。大部分程式執行時會詢問 `part:`，可以輸入 `3`、`1,2,5` 或 `all`；例外：`02signer_track.py`、`03clipV3.py` 不支援 `all`，`01get_fps.py`、`02find_sign_pauses.py` 一次只能輸入一個 part (用 `main.py` 執行時會自動逐一處理)。

---

## (b) 軟體

### 系統工具

| 軟體 | 版本 (開發時) | 用途 | 安裝 |
|---|---|---|---|
| Python | 3.11.7 | 所有程式 | <https://www.python.org/> (Windows 版內建 tkinter，`main.py` 的視窗需要它) |
| NVIDIA 驅動 + CUDA | CUDA 12.8 (PyTorch 內建) | GPU 運算 | 安裝最新的 NVIDIA 驅動即可，CUDA 由 PyTorch 安裝包提供 |
| ffmpeg | 8.1.1 (gyan.dev full build) | 剪輯、裁切、解碼影片；需要支援 `cuvid` / `nvenc` | <https://www.gyan.dev/ffmpeg/builds/>，把 `bin/` 加進 PATH (`ffmpeg`、`ffprobe` 都要) |
| Node.js + npm | 26.13 / 11.20 | 建置 GUI 前端；`yt-dlp` 下載 YouTube 時也需要 Node.js 解析網頁 | <https://nodejs.org/> |
| VS Code + Jupyter 擴充套件 | | 執行 `.ipynb` (也可以用 JupyterLab) | <https://code.visualstudio.com/> |
| Firefox | | `yt-dlp` 從瀏覽器讀 YouTube 登入的 cookie (避免被判定為機器人) | 先在 Firefox 登入 YouTube |
| Caddy (選用) | 2.11.9 | 把 GUI 用 HTTPS 公開到網路上 | <https://caddyserver.com/> |

### Python 套件

建議使用虛擬環境：

```powershell
python -m venv .venv
.venv\Scripts\activate

# 1. PyTorch (GPU 版，一定要從 PyTorch 的 index 安裝，否則會裝成 CPU 版)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. 資料前處理 + 訓練
pip install ultralytics mediapipe opencv-python numpy scipy pillow tqdm matplotlib easyocr google-genai yt-dlp jieba ipykernel

# 3. GUI 後端
pip install -r GUI/Backend/requirements.txt
```

執行 `activate` 時如果出現「因為這個系統上已停用指令碼執行」(running scripts is disabled on this system)，先執行下面這行 (只要一次，詢問時輸入 `Y`)，再重新執行：

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

開發時的版本 (遇到不相容時可以照這個版本安裝)：

| 套件 | 版本 | 用在 |
|---|---|---|
| `torch` / `torchvision` | 2.11.0+cu128 / 0.26.0+cu128 | 全部 |
| `ultralytics` | 8.4.115 | YOLO：找手語員、身體關鍵點、GUI 的字幕條分類 |
| `mediapipe` | 1.0.1 | 手部 (與臉部) 關鍵點 |
| `opencv-python` | 5.0.0.93 | 讀影片、影像處理 |
| `numpy` / `scipy` | 2.4.4 / 1.17.1 | 數值運算、停頓偵測的平滑 |
| `easyocr` | 1.7.2 | Phase3 字幕 OCR |
| `google-genai` | 2.34.0 | Phase3 用 Gemini 修正 OCR 錯字；GUI 沒有 Claude 金鑰時改用 Gemini 造句 |
| `yt-dlp` | 2026.11.23 | Phase0 下載 YouTube 影片 |
| `jieba` | 0.42.1 | 訓練時斷詞 (繁體詞典 `dict.txt.big` 第一次訓練時會自動下載到 `Data Training/V2/data/`) |
| `matplotlib` / `tqdm` / `pillow` | 3.10.9 / 4.67.3 / 13.0.0 | 畫圖、進度條、影像 |
| `fastapi` / `uvicorn` / `python-multipart` | 0.165.0 / 0.55.0 / 0.0.34 | GUI 後端 |
| `anthropic` | 2.17.0 | GUI 用 Claude 把關鍵詞造成完整句子、寫摘要 (有 Claude 金鑰時優先使用，沒有就改用 `google-genai` 的 Gemini) |

### 模型檔

程式需要的模型檔都已經附在專案裡 (包含我們訓練好的關鍵詞模型)，不用另外下載。唯一的例外是 EasyOCR 自己的模型：第一次執行 Phase3 的 EasyOCR 時會自動下載，需要網路。

| 檔案 | 已附在 | 用途 / 來源 |
|---|---|---|
| `yolo26n-pose.pt` (YOLO 人體姿勢) | `Data Preparation/models/Yolo_models/`、`GUI/Backend/models/pose/` | Phase1 找手語員、Phase4 身體關鍵點、GUI 抽關鍵點。遺失時可用 `python -c "from ultralytics import YOLO; YOLO('yolo26n-pose.pt')"` 重新下載 |
| `hand_landmarker.task` (MediaPipe 手部) | `Data Preparation/models/mediapipe_models/`、`GUI/Backend/models/mediapipe/` | Phase4 與 GUI 的手部關鍵點。遺失時可從 [這裡](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) 重新下載 |
| `face_landmarker.task` (MediaPipe 臉部) | 同上 | 目前的特徵不含臉，但 GUI 抽關鍵點時仍會載入。遺失時可從 [這裡](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) 重新下載 |
| `best~12.pt` (字幕條樣式分類，YOLO 分類，類別 `target` / `other`) | `GUI/Backend/models/style/` (資料夾裡只能有一個 `.pt`) | GUI 的 RAW 模式用它判斷哪些畫面是目標節目 |
| `keyword_model.pt` + `keyword_predict.py` (關鍵詞模型) | `GUI/Backend/models/keyword/` (只能有一個 `.pt`) | 開發時用 `Data Training/Training.ipynb` 訓練好的 V3 模型，GUI 可以直接用。自己重新訓練後的換法見 (d) 第 5 步 |

### API 金鑰

| 金鑰 | 用在 | 必要性 |
|---|---|---|
| `GEMINI_API_KEY` | Phase3 `01gemini_ocr_batch.py` (Gemini 修正字幕 OCR)；GUI 沒有 Claude 金鑰時也用它造句與摘要 | 跑前處理時必要；GUI 沒有 `ANTHROPIC_API_KEY` 時要有它才能造句 |
| `ANTHROPIC_API_KEY` | GUI 用 Claude 造句與摘要 | 選用；沒有填時自動改用 `GEMINI_API_KEY` 的 Gemini (`gemini-3.5-flash-lite`，跟 Phase3 相同)；兩個都沒填時會顯示錯誤，只能辨識關鍵詞，沒有完整句子 |

GUI 和前處理 (Phase3) 的金鑰都填在 `Data/API_KEY.txt`。程式只讀這個檔案；沒有填時會顯示錯誤 (前處理的 Gemini 步驟只看 `GEMINI_API_KEY`，沒填就不會執行)。若沒有事先進行修改，則會使用預設的API_KEY

---

## (c) Dataset：如何取得

### 來源

資料是 YouTube 上的**公視手語新聞**播放清單：新聞畫面角落有手語翻譯員，下方有中文字幕。
開發時用過的播放清單 (下載程式 `Data Preparation/Phase0-download/download_playlist01.py` 的 `PLAYLIST_URL` 目前填的是第一個，其他的要自己換上去)：

- <https://www.youtube.com/playlist?list=PLHybHfSlbzTVGAfLGXA29jHcVql9PcRso>
- <https://www.youtube.com/playlist?list=PLGjeUzy1QRDBPccXGN0Ja2vz6vVOLZc_S>
- <https://www.youtube.com/playlist?list=PLGjeUzy1QRDDJh8UDReMiybGuEg6XSWTz>
- <https://www.youtube.com/playlist?list=PLGjeUzy1QRDCF5sL1V9drqDHL-quAOKmq>

標籤不是人工標註的，而是**用 OCR 讀出畫面上的字幕**，再依手語員動作的停頓切成一句一句，讓每句手語對到一句字幕。

### 取得方式

專案裡只有程式，沒有附任何影片、關鍵點或訓練資料，**訓練資料要自己從頭產生**：

1. 依 (d) 第 2 步，用 `Phase0-download/download_playlist01.py` 下載上面的播放清單 (每個清單改一次 `PLAYLIST_URL` 各跑一次；從 part 1 開始自動分組，接著上一個清單的編號往下排)。
2. 依 (d) 第 3 步跑完前處理，會自動寫出 `Data/03segments/`、`Data/03labels/`。

播放清單裡的影片會增減 (下架、新增)，所以自己產生的資料量不會跟下面的參考規模完全一樣。

### 格式

```text
Data/
├─ 03segments/<part>/<n>/<start>_<end>_sXX.npy    一句手語的關鍵點，形狀 (格數, 156)，float32，約 30 fps
└─ 03labels/<part>/<n>/<start>_<end>.txt          這個片段每一句的字幕，每行「<start>_<end>_sXX: 字幕」
```

- `<part>` = 影片的分組 (新下載的每 50 部一組)，`<n>` = part 裡的第幾支影片，`<start>_<end>` = 片段在原影片中的起訖格，`sXX` = 片段裡的第幾句。
- 59.94 fps 的影片已經每 2 格取 1 格，所有資料的時間尺度都是約 30 fps。

每一格 156 維的內容：

| 維度 | 內容 |
|---|---|
| 0:63 / 63:126 | 左手 / 右手 21 點 (x, y, z)，以手腕為原點、依手掌大小縮放 |
| 126 / 127 | 左手 / 右手是否偵測到 |
| 128:155 | 身體 9 點 (鼻、左右肩、左右肘、左右腕、左右髖) 的 (x, y, 信心值) |
| 155 | 身體是否偵測到 |

參考規模：開發時跑完 24 個 part (1～23、25)，共 **92,247 句**。

---

## (d) 實作流程：從 0 建置到可以執行

> 專案已經附上訓練好的模型，不用下載資料集，也不用訓練：
> 做完第 1 步 (安裝環境) 後，直接跳到第 6 步 (啟動 GUI) 即可。
> 專案沒有附測試影片，請自行準備一部公視手語新聞的影片上傳 (例如 (c) 播放清單裡的影片)。
>
> 第 2～5 步是從頭產生資料、重新訓練模型的完整流程。

### 1. 安裝環境

1. 依 (b) 安裝系統工具 (Python、NVIDIA 驅動、ffmpeg、Node.js) 與 Python 套件。
2. 確認 (b)「模型檔」列出的已附模型都在對應的資料夾 (不用另外下載)。
3. 確認 GPU 可用：`python -c "import torch; print(torch.cuda.is_available())"` 要印出 `True`；`ffmpeg -version` 要能執行。

### 2. 下載影片 (Phase0)

1. 先在 Firefox 登入 YouTube。
2. 打開 `Data Preparation/Phase0-download/download_playlist01.py`，把開頭的 `PLAYLIST_URL` 改成要下載的播放清單。
3. 執行 `python "Data Preparation/Phase0-download/download_playlist01.py"` (在任何資料夾執行都可以)。
   - **自動分 part、自動編號**：影片直接存成 `source_videos/<part>/1.mp4`、`2.mp4`…`50.mp4` (依播放清單的順序)，
     每個 part 滿 `PART_SIZE` (50) 部就自動換下一個 part，不用再手動搬檔案或改名。
   - **從哪個 part 開始**：看 `source_videos`、`part_videos`、`keypoint_videos`、`Data/` 裡最大的 part 編號，從下一個 part 開始；
     最大的 part 如果還沒滿 50 部、也還沒開始處理 (只在 `source_videos` 裡)，就接著補滿它。全新的電腦從 part 1 開始。
     已經處理過的 part 不會再加入新影片，所以不會跟現有的資料撞號。
   - 每 20 部休息 1 小時；被判定為機器人時會自動休息 6 小時，再重新下載同一部。
   - 已經下載過的影片記錄在 `downloaded.txt`，不會重複下載；中斷後重新執行會接著下載。
   - 下載失敗 (影片已刪除或不公開) 的會跳過，編號留給下一部，所以每個 part 的編號都是連續的。
   - 每部影片存到哪個 part、第幾號，連同 YouTube ID、標題、播放清單記在 `Phase0-download/download_log.csv`。

完成後的結構：`Data Preparation/videos/source_videos/<part>/<n>.mp4`。

### 3. 資料前處理 (Phase1～5)

先把 Gemini 金鑰填進 `Data/API_KEY.txt` 的 `GEMINI_API_KEY=` 後面(若沒有進行填寫則使用預設API_KEY)，存檔。其餘全部在視窗程式裡完成：

```powershell
python "Data Preparation/main.py"
```

**分頁 1、2：篩選節目片段、找手語員 (Phase1)**

1. 左側選 part 與影片 (可以多選)，按「開始處理選取的影片」。
2. **選擇手語員**：程式用 YOLO 找出畫面中固定位置的人，以縮圖列出，勾選哪些是手語員。框錯時按「框錯了？從畫面裡點選手語員」修正。
3. **確認出現時間**：時間軸與區間列表顯示手語員出現的時段，雙擊或按空白鍵取消不要的區間。
4. **剪輯**：輸出全幅片段 (`videos/part_videos/`) 與裁成 640×640 的手語員片段 (`videos/keypoint_videos/`)。每支剪完自動換下一支。

**分頁 3：字幕 OCR → 關鍵點 → 切句 (Phase3～5)**

1. 選 part，按「設定字幕區間…」：每支影片用滑鼠框出字幕的位置 (盡量不要框到標題和人名)。
2. 勾選全部步驟，按「執行勾選的步驟」。程式依序執行：

   | 階段 | 步驟 | 輸出 |
   |---|---|---|
   | Phase3 字幕 OCR | 裁出字幕 → EasyOCR 逐格辨識 → 合併成句子 → 去雜訊 → 挑代表畫面 → Gemini 重新辨識修正錯字 → 合併 → 清掉名牌、標題、署名 | `Phase3-OCR/OCR_output/` |
   | Phase4 關鍵點 | MediaPipe 雙手 + YOLO 身體，合併成每格 156 維 | `Phase4-Keypoint/Keypoint_output/02combined/` |
   | Phase5 切句 | 讀 fps → 在字幕邊界附近找手語員動作停頓的地方當切點 → 裁掉句子頭尾沒有人的部分 → 切成一句一個 `.npy`，統一成約 30 fps | `Data/03segments/`、`Data/03labels/` |

   每一步會顯示已經有幾個片段完成。中斷後重新執行即可接著跑：已經有舊結果時會先詢問，選「否」就是留著舊結果接著跑 (選「是」會移走舊結果、全部重做)。
   裁出字幕、EasyOCR、Gemini 重新辨識、關鍵點這幾步會跳過已經處理過的片段；其他步驟 (合併、去雜訊、挑代表畫面、清理、Phase5) 會重新處理並覆蓋。
3. 檢查結果：分頁 3 的步驟列表會顯示每個 part 各步驟已完成幾個片段 (例如 `1: 812/812`)。
   停頓切點的檢查圖在 `Phase5-Pause/output/02check_plots/`。

各步驟的參數都在各支程式的開頭修改。

### 4. 訓練模型

1. 用 VS Code 開啟 `Data Training/Training.ipynb`，選擇第 1 步建立的 Python 環境當作 kernel。
2. 按「全部執行 (Run All)」。notebook 會依序做：
   - **寫出推論程式**：在 `Data Training/` 產生 `keyword_predict_v2.py`、`keyword_predict.py`。
   - **第一部分 V2**：依影片把資料分成訓練 / 驗證 / 測試 (8:1:1)，用 jieba 斷詞選出候選詞，兩階段訓練 Transformer，挑門檻，輸出到 `V2/`。
   - **第二部分 V3**：第一次執行時沿用 V2 的資料切分 (之後測試集固定不變)，用卷積 + Transformer、速度特徵、多 seed 集成、每個詞各自校準訓練，最後跟 V2 比較，輸出到 `V3/`。
3. 中斷後再按一次「全部執行」會從斷掉的地方接著跑 (已完成、設定沒變的階段直接讀結果)。

常用設定 (各部分的第一個程式格)：

| 設定 | 說明 |
|---|---|
| `REBUILD` (第一部分) | 只影響 V2：要讓 V2 也用到新影片時改成 `True`，重新切分資料、重新訓練 (舊結果會先備份)；跑完改回 `False`。V3 (GUI 用的模型) 不用改這個設定，按「全部執行」就會自動把新影片加進訓練 / 驗證集並重新訓練。V2 重新切分後，測試集會跟 V3 不同，最後的比較只看兩邊共同的句子 |
| `QUICK_TEST` (第二部分) | 改成 `True` 只用少量資料、每階段 2 個 epoch，幾分鐘跑完，用來確認流程；結果放在 `V3/quick_test/` |
| `MIN_WORD_COUNT` | 訓練集出現幾句以上的詞才列為候選詞 |
| `TARGET_PRECISION` | 「有把握」的詞在驗證集要達到的準確率 |


### 5. 把模型放進 GUI

專案已經附上我們訓練好的 V3 模型，不訓練也可以直接跳到第 6 步啟動 GUI，先看看效果。

自己訓練完要改用新模型時，把訓練結果複製到 `GUI/Backend/models/keyword/`，覆蓋原本的兩個檔案 (資料夾裡只能有一個 `.pt`)：

```powershell
copy "Data Training\V3\keyword_model\keyword_model.pt" GUI\Backend\models\keyword\
copy "Data Training\keyword_predict.py" GUI\Backend\models\keyword\
```

兩個檔案要來自同一次訓練：`.pt` 只有權重，模型結構定義在 `keyword_predict.py`。要改用 V2 的模型時，改複製 `V2/keyword_model/` 的 `.pt`，並多複製 `keyword_predict_v2.py`。

`pose/`、`mediapipe/`、`style/` 的模型不用換。

### 6. 啟動 GUI

1. **只有第一次**：點兩下 `sign-language/setup_gui.bat`。它會檢查套件、建置網頁，並替目前的 Windows 使用者登記 `start_gui.html` 要用的連結 `signlang-gui://` 。
2. 把金鑰填進 `Data/API_KEY.txt` (`ANTHROPIC_API_KEY=` 或 `GEMINI_API_KEY=` 後面，若沒有特別進行修改，則會使用預設金鑰)。
3. 以後點兩下 `sign-language/start_gui.html`，瀏覽器詢問時選「開啟」。黑色視窗會載入模型，完成後自動打開 GUI 網頁。
4. 要停止時，關掉 GUI 網頁即可：所有 GUI 網頁都關掉約 10 秒後，後端和黑色視窗會自動結束。影片還在處理時會等它處理完、存進紀錄才結束。

專案資料夾搬移位置、或更換 Python 環境後，要再執行一次 `setup_gui.bat`。有 `.venv` 資料夾時會自動使用裡面的 Python。前端有修改時，下次啟動會自動重新建置。
要移除登記的連結：`Remove-Item HKCU:\Software\Classes\signlang-gui -Recurse`。

**造句與摘要用哪個服務**：後端啟動時自動決定，之後都用同一個 (更換金鑰後要重新啟動後端)。

| `Data/API_KEY.txt` 填的金鑰 | 使用 |
|---|---|
| `ANTHROPIC_API_KEY` (不論有沒有填 Gemini) | Claude (`claude-haiku-5-5`) |
| 只填 `GEMINI_API_KEY` | Gemini (`gemini-3.5-flash-lite`，跟 Phase3 字幕 OCR 相同) |
| 兩個都沒填 | 黑色視窗與網頁最上方顯示錯誤「沒有填 API 金鑰」；仍可辨識每句的關鍵詞，但沒有造句與摘要。填好存檔後重新整理網頁即可，不用重新啟動 |

兩個金鑰都有時一律用 Claude；想改用 Gemini，在 `Data/API_KEY.txt` 只填 `GEMINI_API_KEY`。
金鑰錯誤時不會重送，結果頁會直接顯示「Claude 造句失敗」或「Gemini 造句失敗」與原因。

黑色視窗顯示「模型暖機完成」後，下一行會顯示造句用的是 Claude 還是 Gemini (兩個金鑰都沒填時顯示錯誤)。網頁沒有自動打開時，用瀏覽器開 <http://127.0.0.1:8000>。上傳影片時可以選兩種模式：

| 模式 | 適合的影片 | 流程 |
|---|---|---|
| RAW | 完整的新聞影片 | 判斷節目片段 → 找手語員 → 抽關鍵點 → 切句與辨識 → Claude / Gemini 造句 |
| 片段 | 已經裁好、只有手語員的影片 | 抽關鍵點 → 切句與辨識 → Claude / Gemini 造句 |

結果會列出每句的時間、關鍵詞、造出的句子與整段的重點摘要；最近 10 筆紀錄保存在 `GUI/Backend/history.json`。
上傳 59.94 / 60 fps 的影片時，每句會先每 2 格取 1 格再辨識，跟訓練資料一樣是約 30 fps。

**開發前端時**：另開一個視窗在 `GUI/Frontend` 執行 `npm run dev`，開 <http://127.0.0.1:5173> (會把 `/api` 轉給 8000 的後端)。Vite 開發伺服器只能在本機用，不要加 `--host`。

**公開到網路上 (選用)**：後端只聽 `127.0.0.1`，要讓其他裝置連線時用 Caddy 提供 HTTPS。GUI 沒有登入密碼，公開後任何知道網址的人都能上傳影片 (會用到你的顯示卡與 API 額度)、觀看和清除歷史紀錄，不用時記得關掉 Caddy：

1. 把 `GUI/launcher.py` 開頭的 `AUTO_EXIT` 改成 `False`，後端才不會在沒有人開網頁時自動結束。
2. 把 `GUI/Caddyfile` 裡的網域 (開頭註解下面、`{` 前面的 `signprojectfinal.duckdns.org`) 換成自己的網域 (例如 DuckDNS 的免費網域)。
3. 路由器只轉送 TCP 80、443 到這台電腦 (不要轉送 5173、8000)。
4. 在 `GUI/` 執行 `caddy run --config Caddyfile`，Caddy 會自動申請憑證。
