# Монгол улсын дугаар таних систем (Mongolian ALPR) — v2

YOLO11n илрүүлэгч → grayscale CRNN+CTC уншигч (дугаарын дүрмээр хязгаарласан декод) → олон кадрын санал → зогсоолын хаалганы шийдвэр.

* Дугаарын формат: **4 орон + 3 үсэг** (`1234 УБА`), дипломат дугаар **4 орон + ДК** (`1234 ДК`, зөвхөн 2 үсэг). ДК-ээс өөр үсгээр эхэлсэн бол заавал 3 үсэг.
* Нэг мөрт ба хоёр мөрт (дөрвөлжин) дугаар хоёуланг уншина.
* Demo: зураг, бичлэг, **зогсоолын систем** (орох/гарах хаалга, сесс, төлбөр, оператор засвар).

## 1. Суулгах (Windows / macOS / Linux, Python 3.10–3.14)

```bash
git clone https://github.com/Gantulga0/ocr.git
cd ocr
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1      (cmd: .venv\Scripts\activate.bat)
# macOS / Linux:         source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # PyTorch (CPU) автоматаар суулгагдана
python scripts/check_install.py          # бүх зүйл зөв суусныг шалгана
python app/gradio_app.py                 # хөтөч дээр http://127.0.0.1:7860 нээнэ
```

NVIDIA GPU-тэй бол `requirements.txt`-ээс **өмнө** CUDA хувилбарын PyTorch суулгана:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
GPU байхгүй бол бүх зүйл автоматаар CPU дээр ажиллана. Сургасан жингүүд (`models/*.pt`) репод орсон тул сургах шаардлагагүй.

### Түгээмэл асуудал
| Шинж тэмдэг | Шалтгаан ба засвар |
|---|---|
| `pip install -r requirements.txt` нь `editdistance` / `onnx` build хийх гээд унадаг (Microsoft C++ Build Tools шаардсан) | v1-ийн `requirements.txt`-д байсан эдгээр багц Windows/macOS дээр Python 3.13+-д бэлэн wheel-гүй. v2-д `editdistance`-ийг цэвэр Python кодоор сольсон, `onnx`-ийг нэмэлт болгосон. `git pull` хийгээд дахин суулгана. |
| `http://0.0.0.0:7860` нээгдэхгүй | v1 апп `0.0.0.0` гэж хэвлэдэг байсан. v2 `http://127.0.0.1:7860` хэвлэнэ. LAN-д нээх бол `HOST=0.0.0.0 python app/gradio_app.py`. |
| Үр дүнгийн бичлэг хөтөч дээр тоглохгүй | v2 бичлэгийг кадраар нь шууд харуулдаг (кодекгүй). Оролтын бичлэг HEVC/H.265 бол хөтөч урьдчилан харуулахгүй ч боловсруулалт ажиллана. |
| `Address already in use` | `PORT=7861 python app/gradio_app.py` |
| `check_install.py` загварын файл 1 KB гэж хэлвэл | Git LFS pointer татагдсан байна. Репог дахин clone хийх эсвэл `models/`-ийг гараар хуулна. |

## 2. Demo
* **Зураг** таб: дугаар, бүс (аймаг/хот, ДК = дипломат), хэлбэр, итгэл, уншигчид орж буй grayscale тайралт, хугацаа.
* **Бичлэг** таб: кадар бүрийн үр дүн шууд, мөр бүрийн олон кадрын санал (margin, нийцэл).
* **Зогсоолын систем** таб: орох хаалга сесс нээж хаалга өргөнө; гарах хаалга дугаарыг нээлттэй сессүүдтэй (яг эсвэл 1 тэмдэгтийн зөрүүтэй) тулгаж төлбөр бодно; баталгаажаагүй уншилт операторт шилжинэ; оператор засвар бүртгэгдэнэ (`parking_data/parking.db`). Жишээ: `samples/parking/`, `samples/video/`.

Кодоос:
```python
from mn_alpr.pipeline import ALPR
import cv2
alpr = ALPR()                                    # GPU байвал cuda, үгүй бол cpu
results, timing = alpr.process_frame(cv2.imread("samples/sample_two_line.jpg"))
print([(r["pretty"], r["region"], r["rec_conf"]) for r in results], timing)
```

## 3. Үр дүн (v2)
Эцсийн загвар **v3** (`models/`): YOLO11n + grayscale CRNN-CTC, дүрмийн декод, налуу засалт. Бүх тоо `scripts/eval_v2.py`-аас.

| Хэмжүүр | v1 (1-р явц) | **v3 (эцсийн)** |
|---|---|---|
| Илрүүлэлт mAP50, 68 монгол зураг, 5 хэсэгт CV | — (18 зураг дээр 0.992, өрөөсгөл) | **0.984 ± 0.020** (grayscale 0.982) |
| Бүтэн зөв уншилт, MLUB test 1,007 дугаар (val-аар сонгосон) | 97.1%* | **97.0%** (CER 0.67%) |
| Төгсгөл хүртэлх, GitHub 19 бүтэн дүрс | 73.7% | **94.7%** (алдаа нь илрүүлэгч) |
| Бичлэг, 28 гар шошготой мөр, олон кадрын санал | 46.4% | **67.9%** |
| Хаалганы дүрэм (28 мөр): зөв / буруу / оператор | 11 / 1 / 16 | **11 / 0 / 17** |
| ДК дипломат дугаар (синтетик / бүтэн дүрсэнд оруулсан) | 0% / 0 of 8 | **79.5% / 7 of 8** |
| Эргэлттэй дугаар 30° (бүтэн дүрс) | 5% | **84%** |
| Дээрээс харах өнцөг 45° (бүтэн дүрс) | 68% | **84%** |
| Хугацаа, 1080p кадр | 7.3 мс (GPU) | **11.4 мс GPU / 22.9 мс CPU** |

\* v1-ийн эпохыг эдгээр тест дугаар орсон олонлог дээр сонгосон тул өрөөсгөл.

## 4. Дахин сургах, үнэлэх
```bash
pip install -r requirements-dev.txt
python scripts/prepare_github_data.py && python scripts/prepare_hf_data.py
python scripts/synth_plates.py --n 60000 --out data/rec/synth_v2 --seed 1         # ДК, камерын өнцөг, өргөн зах
python scripts/prepare_mlub_data.py && python scripts/prepare_rec_v2.py          # train/val/test, дугаараар хуваасан
python scripts/train_det.py                                                       # YOLO11n (A үе ерөнхий, B үе монгол)
python scripts/det_cv.py                                                          # илрүүлэгчийн 5 хэсэгт CV, grayscale тест
python scripts/synth_plates.py --n 60000 --out data/rec/synth_v3 --seed 2         # + урвуу өнгөтэй энгийн дугаар
python scripts/train_rec_v2.py --v3 1 --synth data/rec/synth_v3 --out runs/rec_v3/full   # уншигч v3
python scripts/eval_v2.py                                                         # бүх үнэлгээ -> runs/eval_v2/
python scripts/make_figures_v2.py                                                 # тайлангийн зургууд
```

## 5. Бүтэц
* `mn_alpr/plate_rules.py` — дүрэм (`4 орон + ДК | 3 үсэг`), аймгийн код, дүрмийн автомат
* `mn_alpr/decode.py` — greedy ба дүрмээр хязгаарласан CTC beam search, тэмдэгтийн итгэл
* `mn_alpr/crnn.py` — CRNN, grayscale урьдчилсан боловсруулалт, checkpoint
* `mn_alpr/pipeline.py` — илрүүлэх → томруулсан тайралт → (налуу засалт) → мөр хуваах → унших → мөрдөх/санал
* `mn_alpr/geometry.py` — камерын өнцгийн (дээрээс/хажуунаас) хувиргалт
* `mn_alpr/parking.py` — зогсоолын логик (SQLite, тариф, хаалганы дүрэм)
* `app/gradio_app.py` — demo; `scripts/` — өгөгдөл, сургалт, үнэлгээ; `eval/video_gt.json` — бичлэгийн гар шошго

## 6. Тайлан
* `report/Явц2_тайлан_LaTeX_2026-11-26.pdf` — бакалаврын явц 2-ын тайлан (эх: `report/latex/`, зургууд `scripts/make_figures_v2.py`)
* `report/Явцын_тайлан_LaTeX_2026-10-30.pdf` — явц 1-ийн тайлан; `report/report.pdf` — v1-ийн англи IEEE тайлан
* `report/HAMGAALALT_QA.md` — хамгаалалтын асуулт, хариулт
* `report/TAILBAR_MN.md` — техникийн бүрэн тайлбар
