# Active Learning Object Detection Benchmark

Benchmark bốn chiến lược chọn mẫu cho object detection với cùng detector
YOLOv8n, cùng tập khởi tạo, ngân sách, seed và cấu hình train.

| Strategy | Cách chọn | Nguồn |
|---|---|---|
| `random` | Uniform random, đối chứng | Settles, 2009 |
| `ppal` | DCUS uncertainty → CCMS diversity | Yang et al., CVPR 2024, arXiv:2211.11612 |
| `rarity_aware` | Rarity/focal composite score → stratified quota + free TopK | Benhafid & Selouani, Applied Sciences 2026, 16(3), 1236 |
| `entropy` | Binary entropy → ENMS → DivProto | Wu et al., CVPR 2022, arXiv:2204.07965 |

Metric chính là AUBC của `test_mAP50_95`, báo cáo mean ± standard deviation
trên đúng ba seed. Không dùng ground truth của unlabeled pool để chọn ảnh.

## Protocol đã chốt

- Dataset: SortWaste official split, 3.705 train / 780 val / 776 test.
- Model: COCO-pretrained `yolov8n.pt`, input 640×640.
- Ba seed đầu trong `configs/seeds.yaml`; mọi strategy nhận cùng random `L0`
  ở mỗi seed.
- Ngân sách: `L0=5%`, mỗi round `+2.5%`, dừng ở `20%`.
- Mỗi round train đúng 100 epoch, `warmup_epochs=0`, `close_mosaic=0`,
  `patience=0`, `batch=64`, `rect=false`, `max_det=300`.
- Mọi lần standalone validation/test dùng cùng cấu hình khóa: kích thước ảnh và
  batch của run, `conf=0.001`, `iou=0.7`, FP32, không test-time augmentation.
  Ngưỡng này không được truyền sang selector PPAL/Rarity-aware.
- Training vẫn dùng AMP; validation trong lúc train dùng FP32 để tránh
  Ultralytics 8.4.51 cộng BCE float16 bị overflow ở batch 64.
- Dataloader cố định 2 workers. Mức này tránh cơ chế spawn trên Windows nhân
  RAM quá mạnh và được đưa vào resume fingerprint, vì đổi số worker có thể đổi
  worker RNG stream dùng cho stochastic augmentation.
- Mỗi round dựng lại từ cùng pretrained `yolov8n.pt` (`resume=false`) và dùng
  đúng `last.pt` của round hiện tại để evaluate/acquire. Đây là protocol chung
  được khóa sau khi đối chiếu PPAL, CALD, MI-AOD và AL-MDN; warm-start
  `best.pt` chỉ thuộc native protocol của paper rarity-aware và không được trộn
  vào benchmark chung.
- Preflight reload cả `best.pt` và `last.pt` bằng đúng một validator trên
  validation split. Chênh lệch tối đa 0.02 chỉ là gate hội tụ; `best.pt` không
  bao giờ được dùng để report, test hoặc acquisition.
- Ultralytics 8.4.x không được tự hạ batch khi OOM. Nếu batch 64 không vừa GPU,
  run dừng rõ ràng thay vì âm thầm thành thí nghiệm batch 32/16.

`L0=185` nhìn nhỏ theo số ảnh nhưng mỗi seed có 3.092–3.172 ground-truth boxes
(16,7–17,1 boxes/ảnh) và đủ cả 8 lớp. Lớp hiếm nhất vẫn có 30–40 ảnh và 34–55
boxes tùy seed. Vì vậy đây là một low-budget fine-tuning hợp lệ với pretrained,
nhưng độ lệch chuẩn đầu đường cong có thể cao. Code kiểm mỗi lớp có ít nhất 20
ảnh và 30 boxes, toàn L0 có ít nhất 2.500 boxes, background-only không quá 5%;
nếu fail thì dừng và báo seed đó, tuyệt đối không bốc lại L0 theo ground truth.

Các frame đến từ hai sequence nên số mẫu độc lập hiệu dụng thấp hơn số ảnh.
Kết quả được diễn giải là frame-level benchmark trên official split, không phải
generalization sang conveyor/video mới.

`max_det=300` là giới hạn evaluation và Rarity-aware, không phải quy tắc
warm-start/checkpoint. Supplementary Rarity-aware có đúng 300 prediction trên
mỗi ảnh. PPAL dùng cap riêng theo code chính thức: 200 detection cho DCUS
uncertainty và 100 cho CCMS diversity. Với SortWaste, max ground-truth chỉ 36
boxes/ảnh nên cap evaluation 300 không cắt ground truth.

PPAL DCUS quan sát trực tiếp mọi positive prediction từ YOLOv8
`TaskAlignedAssigner` trong lúc train, không chạy NMS/threshold/matching GT lần
hai. CCMS dùng vector sigmoid class đã chuẩn hóa và KL divergence vì ba YOLOv8
classification branch có weights/channel spaces riêng; không cosine các neck
feature khác scale. Adapter giữ nguyên loss, gradient và tuple assigner trả về.

SORTWASTE có imbalance ratio khoảng 21×, nên chỉ dùng một profile rarity-aware:

```yaml
gamma: 2.0
beta: 0.6
alpha_min: 0.8
alpha_max: 2.5
rho: 0.5
score_thr: 0.0001
iou: 0.7
kmeans_iter: 100
```

`gamma`, `beta`, clipping và `rho` theo profile severe-imbalance/YOLOv10 của
paper. `score_thr`, NMS IoU và tie/quota-shortage policy là phần thích nghi cho
YOLOv8: paper dùng YOLOv10 NMS-free, còn supplementary có confidence thấp tới
khoảng 0.00026.

Strategy `entropy` là đầy đủ phương pháp Wu et al. (binary entropy + ENMS +
DivProto), không phải baseline entropy đơn thuần. Eq. (1)–(5), Algorithm 1 và
Algorithm 2 giữ nguyên. Adapter YOLOv8 dùng confidence của lớp dự đoán sau NMS
(YOLOv8 không có objectness head riêng) và vector object feature 64 chiều lấy từ
đầu vào Detect head, căn hàng một-một với box sau NMS. `score_thr=0.05`,
`nms_iou=0.7` và `max_det=300` là cấu hình adapter đã khóa vì paper không quy
định ba giá trị này cho YOLOv8; không được diễn giải chúng là công thức của
paper.

Bốn ảnh background-only của official SortWaste được giữ cho cả bốn strategy;
không selector nào được đọc nhãn candidate để lọc riêng. Đây là stress-test đã
khai báo so với thí nghiệm lobster của paper, nơi authors lọc empty conveyor
frames trước AL. Với seed-13 pilot, Rarity-aware đã route cả bốn ảnh vào quota
Metal do 300 dự đoán rất yếu; kết quả này phải được báo cáo, không threshold-tune
sau khi xem ground truth.

Ảnh không có detection được xử lý độc lập:

- PPAL: DCUS=0; loại khỏi CCMS bị undefined; seeded-random fill nếu thiếu.
- Rarity-aware: D/I/C/G=0, embedding vẫn hợp lệ; slot stratified không route
  được chuyển sang free TopK. Không đọc nhãn thật của candidate.
- Entropy: score=0, không có prototype/presence; ảnh chỉ có thể vào phần fill
  theo thứ tự score rồi path nếu ngân sách còn thiếu.

## Cấu trúc

```text
albench/
  config.py                 merge, resolve và validate protocol
  al/
    loop.py                 AL loop, state/CSV consistency, fingerprint
    select_random.py        Random selector
    select_ppal.py          PPAL selector
    ppal_*.py, ccms.py      PPAL-only math/features/diagnostics
    select_rarity.py        Eq. (1)–(17) rarity-aware + YOLOv8 adapter
    select_entropy.py       Wu Algorithm 2 + labeled-instance quotas
    entropy_core.py         Eq. (1)–(5), ENMS và DivProto
    entropy_features.py     post-NMS YOLOv8 object-feature adapter
    protocol.py             khóa batch/epoch/warmup, FP32 val, cấm auto-reduce
    charts.py, health.py    figures và health checks
  data/                     label/dataset audit utilities
configs/
  base.yaml                 protocol và bốn strategy
  datasets/sortwaste.yaml   dataset-specific config
scripts/
  00_prepare_sortwaste.py   dựng portable official 3-split YOLO dataset
  05_train_baseline.py      full-data baseline
  06_run_al.py              chạy strategy × seed
  07_al_report.py           AUBC, figures, tables, provenance
  08_pack_kaggle.py         code ZIP + multipart data ZIP + manifests
  09_preflight_l0.py        train/val L0 audit, không mở test
kaggle/
  kaggle_baseline.ipynb
  kaggle_al.ipynb
tests/                      formula/no-oracle/PPAL regression tests
```

PPAL, rarity-aware và entropy không gọi lẫn nhau. Shared touchpoint chỉ là
registry, generic loop/state/CSV và chart style. Diagnostics cũng tách tên:
`ppal_acq_*.npz`, `rarity_acq_*.npz` và `entropy_acq_*.npz`.

## Cài môi trường Windows

Chạy trong PowerShell tại root repo:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --force-reinstall `
  torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Kiểm tra nhanh:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\density_stats.py --config sortwaste --split train
```

## Dataset

Dataset portable:

```text
datasets/export_sortwaste/
  data.yaml
  train/images + train/labels
  val/images   + val/labels
  test/images  + test/labels
```

Nếu cần dựng lại từ package chính thức:

```powershell
.\.venv\Scripts\python.exe scripts\00_prepare_sortwaste.py
```

Audit hiện tại:

- Train: 3.705 ảnh, 61.842 boxes, 4 background-only images.
- Val: 780 ảnh, 13.065 boxes, không có background-only image.
- Test: 776 ảnh, 12.618 boxes, không có background-only image.
- Imbalance: 21.0×; PETOil là lớp hiếm nhất trong train.

## Chạy local

Các lệnh train dài nên chạy trực tiếp trong terminal:

```powershell
# Full-data ceiling
.\.venv\Scripts\python.exe scripts\05_train_baseline.py --config sortwaste --frac 1.0

# L0 preflight chỉ dùng train/val, không mở test và không ghi AL state
.\.venv\Scripts\python.exe scripts\09_preflight_l0.py --config sortwaste --seed 13

# Toàn bộ 4 strategy × 3 seed × 7 round (rất dài)
.\.venv\Scripts\python.exe scripts\06_run_al.py --config sortwaste

# Hoặc chia nhỏ
.\.venv\Scripts\python.exe scripts\06_run_al.py --config sortwaste --strategy ppal --seed 13
.\.venv\Scripts\python.exe scripts\06_run_al.py --config sortwaste --strategy rarity_aware --seed 13

# Report
.\.venv\Scripts\python.exe scripts\07_al_report.py --config sortwaste
```

### Ограничение RTX 3070 для полного benchmark

На NVIDIA GeForce RTX 3070 с 7,66 GiB видеопамяти preflight seed 13 с
протокольным `batch=64` завершается ошибкой `CUDA out of memory`: процессу
требуется около 7,00 GiB, после чего не удаётся выделить ещё 132 MiB. Уменьшать
`batch` или `imgsz` для этого benchmark запрещено протоколом. Запускайте
preflight и полный цикл на GPU с большей памятью либо в Kaggle. С закреплённым
окружением из `requirements.txt` команды для Linux:

```bash
export DATA_ROOT="$PWD"
export ALBENCH_WORK="$PWD"
export ALBENCH_DEVICE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/09_preflight_l0.py --config sortwaste --seed 13
.venv/bin/python scripts/06_run_al.py --config sortwaste
.venv/bin/python scripts/07_al_report.py --config sortwaste
```

`results.csv` được khóa khi nhiều GPU ghi đồng thời. Resume kiểm cả hai chiều
state↔CSV và fingerprint của config, code, model, dataset; không cho trộn round
cũ với protocol mới. Pilot 30 epoch được giữ ở đường dẫn cũ và không được
resume; protocol bốn strategy dùng namespace
`fresh_terminal_100e_close0_entropy_v1`. Kết quả ba strategy trước merge vẫn
được giữ nguyên trong namespace `fresh_terminal_100e_close0_v1`.

## Chạy Kaggle

Tạo artifact, mặc định cắt dataset thành part payload tối đa 2 GiB:

```powershell
.\.venv\Scripts\python.exe scripts\08_pack_kaggle.py --config sortwaste --force
```

Output ở `dist/kaggle/sortwaste/`:

- Code Dataset: `albench-code.zip` + `albench-code-manifest.json`.
- Data Dataset: toàn bộ `sortwaste-data-NN.zip` +
  `sortwaste-data-manifest.json` trong cùng một Kaggle Dataset.

Code ZIP chứa source, notebooks, tests, requirements/lock, `pyproject.toml` và
đúng pretrained `yolov8n.pt`; notebook không tải weight. Data ZIP không chứa
`labels.cache` có path Windows. Packer kiểm union member, duplicate, size, CRC
và SHA-256 của archive. Kaggle giải nén các part và giữ cấu trúc
`export_sortwaste/`; notebook đối chiếu toàn bộ file/size với manifest nên thiếu
một part sẽ dừng trước train.

Trong notebook, chỉ sửa:

```python
CODE_DIR   = "/kaggle/input/<code-slug>"
EXPORT_DIR = "/kaggle/input/<data-slug>/export_sortwaste"
CONFIG     = "sortwaste"
```

Hai notebook không có knob đổi batch/imgsz/epochs. `ONLY_STRATEGIES` và
`ONLY_SEEDS` chỉ chia job, không đổi protocol. Subprocess/report có exit code
khác 0 đều làm notebook fail rõ ràng.

Để resume: Save Version, Add Input output của session cũ, đặt `RESUME_DIR`, rồi
Run All. Phải dùng đúng code/config/data đã tạo state; fingerprint mismatch sẽ
chặn resume.

## Output chính

```text
runs/sortwaste/fresh_terminal_100e_close0_entropy_v1/baseline/  baseline runs + weights
runs/sortwaste/fresh_terminal_100e_close0_entropy_v1/al/        strategy/seed/round runs
state/sortwaste/fresh_terminal_100e_close0_entropy_v1/al/       atomic resume state
splits/sortwaste/fresh_terminal_100e_close0_entropy_v1/         labeled manifests + YAML
reports/sortwaste/fresh_terminal_100e_close0_entropy_v1/al/
  results.csv                  metrics, true labeled counts, labeled/query hashes
  rarity_acq_*.npz             rarity score/quota/no-detection diagnostics
  ppal_acq_*.npz               PPAL Stage-1/Stage-2 diagnostics
  AUBC.png, tbl_aubc.*         primary summary
  endpoint_by_seed.md          mọi pairwise gap theo seed
  PROVENANCE                   protocol, selector params, sources, versions
```

`labeled_sha` định danh tập dùng để train round hiện tại; `query_sha` định danh
query vừa chọn sau round đó; `next_labeled_sha` định danh tập sẽ train ở round
kế tiếp. Vì selector chỉ chạy sau khi train round 0, các strategy phải có cùng
`labeled_sha` ở round 0 nhưng thường có `query_sha` khác nhau.

## Nguồn chính

- PPAL: https://arxiv.org/abs/2211.11612
- Rarity-aware stratified AL: https://doi.org/10.3390/app16031236
- Ultralytics embedding API: https://docs.ultralytics.com/modes/predict/
- Kaggle archive behavior: https://www.kaggle.com/docs/datasets
