[![English](https://img.shields.io/badge/lang-English-blue)](README.md)
[![Tiếng Việt](https://img.shields.io/badge/lang-Ti%E1%BA%BFng%20Vi%E1%BB%87t-red)](README.vi.md)

# Dự đoán giá nhà (Hồi quy tuyến tính tự cài đặt)

Chương trình dự đoán giá nhà chỉ dùng **NumPy** (không dùng scikit-learn): hồi quy tuyến tính huấn luyện bằng full-batch gradient descent, xử lý dữ liệu bằng Pandas và vẽ đồ thị bằng Matplotlib.

Pipeline **không phụ thuộc vào một dataset cụ thể**. Mọi thứ riêng của từng dataset (tên cột, cách làm sạch, các cột phân loại) nằm gọn trong một file nhỏ `properties.py` đặt trong thư mục của dataset đó. Thêm dataset mới không cần sửa gì trong `src/`. Hiện có sẵn hai dataset: dữ liệu nhà ở New York (`NYHouseDataset`) và dữ liệu bán nhà ở King County / Seattle (`homedata`).

![Đồ thị loss khi huấn luyện](runs/20261220055814/train_loss.png)

## Tính năng

- Hồi quy tuyến tính tự cài đặt (lan truyền thuận, loss MSE, gradient, full-batch gradient descent).
- Target là `log1p(giá)`, nên model học sai số tương đối thay vì sai số tuyệt đối; khi dự đoán, kết quả được đổi về đô la bằng `expm1`.
- Các feature số được chuẩn hoá; các feature phân loại được one-hot encode.
- Mỗi lần huấn luyện được lưu trong `runs/<run_id>/` (trọng số, thống kê tiền xử lý, config, đồ thị loss, kết quả đánh giá), nên có thể đánh giá hoặc dự đoán lại bất kỳ lần chạy nào sau này.
- Toàn bộ tham số nằm trong một file `config.json`.

## Cài đặt

Đã thử với Python 3.12.

```bash
git clone https://github.com/AxFm24/House-price-prediction.git
cd House-price-prediction
pip install -r requirements.txt
```

`requirements.txt` chỉ cần `numpy`, `pandas` và `matplotlib`.

## Cách dùng

**1. Cấu hình** `config.json` (giá trị ví dụ):

```json
{
    "dataset": "homedata",
    "seed": 42,
    "train_frac": 0.8,
    "lr": 0.01,
    "epochs": 10000
}
```

`dataset` là tên một thư mục trong `data/`. `train_frac` là tỉ lệ dòng dùng để huấn luyện, phần còn lại dành cho đánh giá. Cùng một `seed` được dùng lại lúc đánh giá để dựng đúng lại phép chia dữ liệu.

**2. Huấn luyện**

```bash
python -m main
```

Tạo thư mục `runs/<run_id>/` (ID là ngày giờ huấn luyện) gồm `weights.npz`, `preprocessing.json`, `config.json`, `input.json` và `train_loss.png`.

**3. Đánh giá**

```bash
python -m evaluate
```

Chọn một lần chạy trong danh sách. Chương trình ghi `runs/<run_id>/eval.json` gồm MSE, RMSE, MAE, R² (đều tính trên thang log giá) và tỉ lệ dự đoán nằm trong khoảng ±15% so với giá thật.

**4. Dự đoán**

Mở `runs/<run_id>/input.json`, đây là file mẫu do bước huấn luyện sinh ra, mỗi feature một giá trị `null`. Điền giá trị cho mọi feature rồi chạy:

```bash
python -m predict
```

Chọn đúng lần chạy đó và giá dự đoán (đơn vị đô la) sẽ được in ra.

## Cấu trúc dự án

```
house_price_prediction/
├── data/
│   ├── homedata/                # mỗi dataset một thư mục
│   │   ├── homedata.csv
│   │   └── properties.py        # feature, cách làm sạch, categories riêng của dataset
│   └── NYHouseDataset/
│       ├── NYHouseDataset.csv
│       └── properties.py
├── src/
│   ├── dataset.py               # đọc dataset qua properties.py, chia tập, chuẩn hoá, one-hot
│   ├── model.py                 # hồi quy tuyến tính bằng gradient descent
│   ├── metrics.py               # MSE, RMSE, MAE, R², tỉ lệ trong ngưỡng sai số
│   └── plot.py                  # đồ thị loss khi huấn luyện
├── runs/                        # mỗi lần huấn luyện một thư mục
├── assets/                      # ảnh dùng trong README
├── config.json                  # tham số và lựa chọn dataset
├── main.py                      # huấn luyện
├── evaluate.py                  # đánh giá một lần chạy
├── predict.py                   # dự đoán một giá từ input.json
└── requirements.txt
```

## Thêm dataset mới

1. Tạo `data/<tên>/` và đặt file CSV vào đó với tên `data/<tên>/<tên>.csv` (tên thư mục và tên file phải trùng nhau).
2. Viết `data/<tên>/properties.py` chứa class `Properties`. Cách dễ nhất là copy `data/homedata/properties.py` rồi sửa. Class cần có:
   - `features`: các cột dùng làm đầu vào của model (sau khi làm sạch).
   - `encode`: tập con của `features` là cột phân loại cần one-hot (có thể là `[]`).
   - `target`: cột mục tiêu, ví dụ `["PRICE"]`.
   - `categories`: dict từ mỗi cột trong `encode` sang danh sách giá trị hợp lệ (có thể là `{}`).
   - `cols`: các feature số cần chuẩn hoá.
   - `clean(df)`: đổi tên, ánh xạ giá trị, loại dòng lỗi và giá trị thiếu.
   - `get_mean`, `get_std`, `normalize`: chuẩn hoá các cột trong `cols`.
3. Đặt `"dataset": "<tên>"` trong `config.json` rồi chạy `python -m main`.

`dataset.py`, `model.py`, `evaluate.py` và `predict.py` đều lấy mọi thứ riêng của dataset từ `properties.py` và các file đã lưu của lần chạy, nên không cần sửa.

## Kết quả

King County (`homedata`), chia 80/20, các chỉ số tính trên `log1p(giá)`:

| Chỉ số | Giá trị |
|---|---|
| MSE | 0.0656 |
| RMSE | 0.256 |
| MAE | 0.198 |
| R² | 0.762 |
| Dự đoán nằm trong ±15% giá thật | 48.1% |

MSE của tập huấn luyện và tập đánh giá gần như bằng nhau (khoảng 0.065), nên model không bị overfit. Model hội tụ chỉ sau vài trăm epoch.

## Hạn chế và hướng phát triển

- Mô hình tuyến tính không nắm được các ảnh hưởng phi tuyến như vị trí. Vĩ độ và kinh độ chỉ được dùng như feature tuyến tính thông thường. One-hot mã zip hoặc dùng mô hình phi tuyến sẽ cải thiện được.
- `evaluate` chuẩn hoá tập đánh giá bằng mean và độ lệch chuẩn của chính tập đó, thay vì thống kê của tập huấn luyện lưu trong `preprocessing.json`. Ảnh hưởng nhỏ với dataset cỡ này, nhưng dùng thống kê của tập huấn luyện sẽ đúng hơn.
- Thứ tự cột one-hot hiện được cố định bằng cách sắp tên category theo alphabet. Lưu chính xác tên các cột lúc huấn luyện vào `preprocessing.json` và căn lại cột khi dự đoán sẽ chắc chắn hơn.

## Ghi nhận

Do Kim Trường Thành ([@AxFm24](https://github.com/AxFm24)) thực hiện, là dự án cá nhân cho môn học Python. Các trợ lý AI (Gemini, ChatGPT, Claude) được tham khảo để gợi ý thư viện, hàm và hỗ trợ gỡ lỗi; pipeline do tác giả tự viết.