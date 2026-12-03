# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

> **Cách gán nhãn.** Bộ test và vòng 0 được tôi tự gán nhãn thủ công từ đầu theo guideline (cao ≥ 16 px, bỏ vùng capo) trên giao diện gán nhãn, phóng to kiểm tra kỹ từng ảnh để vẽ, đổi lớp, xóa và thêm box rồi duyệt. Ở vòng 1, 2 và 3, tôi dùng nhãn gợi ý do model của mình tạo làm điểm xuất phát rồi tự soát, sửa và duyệt từng ảnh. Train chạy trên GPU của laptop (RTX 3050 4 GB) bằng `tools/train.py`, với cấu hình mặc định của bài.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng chung cho baseline và mọi vòng. Cấu hình mặc định: 50 epoch, imgsz 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh. `car` 85, `truck` 9, `pedestrian` 12. Có 4 ảnh không có vật đạt tiêu chí, được duyệt với 0 box: `d19_035`, `d19_068`, `d19_139` và `d19_267`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi giữ danh sách do `al.py init --seed 42` gợi ý. Danh sách lấy đều từ cả 7 đoạn ghi trong pool: 3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh R10. Các ảnh cách nhau ít nhất 3 giây. Tập train đầu vì vậy có nhiều bối cảnh: nắng gắt, ngược sáng, chiều tối, đường phố đông xe, ngã tư, xe tải chở hàng và người đi bộ. Lựa chọn này không dựa vào điểm test.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - Van trắng thân kín, không thấy cửa kính bên (`d19_024`, van Ford bên trái; `d19_008`, van có logo) → `truck`.
  - Pickup thùng thấp, kể cả có giá nóc hoặc kéo rơ-moóc (`d19_037`, `d19_220`, `d19_184`, `d19_212`) → `car`. Box chỉ ôm xe kéo, không gồm rơ-moóc.
  - Pickup lắp thùng dụng cụ cao (`d19_070`, `d19_272`) → `truck`.
  - Người ngồi trong cabin (`d19_037`) hoặc đứng trên thùng xe (`d19_007`) → bỏ.
  - Người đạp xe (`d19_253`, bên phải) → bỏ, không gán `pedestrian`.
  - Shuttle hoặc xe buýt (`d19_084`, `d19_184`, `d19_156`) → bỏ.
  - Biển quảng cáo, thùng rác và mặt tiền nhà dễ gây nhầm với `truck` (`d19_267`, `d19_017`, `d19_086`, `d19_093`) → bỏ.
  - Người cầm biển điều tiết giao thông đứng dưới lòng đường (`d19_137`) → `pedestrian`.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.710 | 0.827 | 0.764 | 0.794 | 0.887 | 0.444 | 0.799 |
| round0 | 20 | 0.779 | 0.842 | 0.802 | 0.821 | 0.917 | 0.662 | 0.756 |
| round1 | 35 | 0.794 | 0.827 | 0.858 | 0.843 | 0.932 | 0.678 | 0.771 |
| round2 | 50 | 0.843 | 0.827 | 0.858 | 0.843 | 0.952 | 0.734 | 0.841 |
| round3 | 65 | 0.822 | 0.823 | 0.877 | 0.849 | 0.952 | 0.734 | 0.779 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

TP / FP / FN ở ngưỡng tin cậy 0,25 (từ `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 68 / 7 / 17 | 6 / 9 / 3 | 7 / 1 / 5 |
| round0 | 73 / 7 / 12 | 5 / 7 / 4 | 7 / 2 / 5 |
| round1 | 76 / 8 / 9 | 6 / 7 / 3 | 9 / 4 / 3 |
| round2 | 77 / 11 / 8 | 6 / 5 / 3 | 8 / 3 / 4 |
| round3 | 77 / 10 / 8 | 7 / 7 / 2 | 9 / 3 / 3 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 66 / 0 / 1 / 9 / 3 | `d19_121` (0,92): xe nhỏ ở xa và một người đứng cạnh cột đèn. `d19_263` (0,91): hàng xe đỗ trong bóng cây, và model bỏ sót một người đứng tối (tôi thêm). `d19_075`: pickup trắng bị model gọi là `truck` (tôi đổi thành `car`). |
| round2 | 15 / 15 | 57 / 0 / 1 / 4 / 4 | `d19_237` (0,90): hàng xe đỗ chồng nhau ngược sáng lúc chiều tối. `d19_086` (0,73) và `d19_093`: model nhận nhầm mặt tiền cửa hàng và tòa nhà thành `truck` (tôi xóa). `d19_008`: van có logo bị gọi là `car` (tôi đổi thành `truck`). |
| round3 (tự chọn) | 15 / 15 | 28 / 0 / 0 / 3 / 5 | `d19_057`, `d19_061`: ảnh 0 box, được chọn vì model không thấy gì (điểm 0,5). `d19_040`: sạp báo và cửa hàng bên lề bị gọi là `truck`. `d19_225`, `d19_277`: bụi cây bị gọi là `car` (tôi xóa). `d19_003`: model sót xe tải thùng phía trước trong ảnh ngược sáng (tôi thêm). |

Ghi chú: cột "chỉnh" bằng 0 vì tôi giữ nguyên tọa độ box gợi ý khi box đã ôm khá sát vật. Chỉ những box sai lớp, thừa hoặc thiếu mới bị sửa.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,710 lên 0,843 (+0,133) sau 50 ảnh (round2). Round3 (65 ảnh) đạt 0,822: recall tăng lên 0,877 và F1 lên 0,849, nhưng AP50 `pedestrian` giảm từ 0,841 xuống 0,779, còn `car` và `truck` giữ nguyên. `truck` tăng mạnh nhất (0,444 → 0,734). `car` tăng từ 0,887 lên 0,952, và recall `car` tăng từ 68/85 lên 77/85. `pedestrian` giảm ở round0 (0,799 → 0,756), rồi tăng lên 0,841 ở round2.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất. Baseline COCO coi mọi pickup là `truck`: `d19_037`, `d19_084`, `d19_184` và `d19_220` đều là FP `truck` trùng vị trí một box `car`. Quy ước của bài xếp pickup thùng thấp vào `car`, và model học được ranh giới này sau khi train. Dù vậy, `truck` vẫn là lớp kém nhất. Bộ test chỉ có 9 box, nên một lỗi làm AP thay đổi khoảng 0,1. Ranh giới van/pickup/truck lại khó và train chỉ có khoảng 19 box `truck`. `pedestrian` cũng ít mẫu (15 box train), nên dao động giữa các vòng.
- Round3 thêm 15 ảnh nhưng chỉ có 31 box (27 `car`, 1 `truck`, 3 `pedestrian`), và nhiều ảnh nền hoặc ảnh thưa vật. Dữ liệu mới gần như không thêm thông tin cho `truck` và `pedestrian`. Mức giảm AP `pedestrian` (12 box test, TP 8 → 9) nhiều khả năng là nhiễu do thứ tự điểm tin cậy thay đổi, không phải model kém đi rõ rệt. Đây là ví dụ cho thấy thêm ảnh không chắc làm tăng mAP trên bộ test nhỏ.
- **Lỗi theo ID ảnh** (round2):
  - *Bỏ sót:* `d19_037`, pickup trắng chạy ngang có giá nóc (box `car` cao 88 px). Không có dự đoán nào ≥ 0,25. Giả thuyết: model vẫn phân vân giữa `car` và `truck` với pickup nhìn ngang, nên điểm bị chia cho hai lớp và cả hai đều rơi dưới ngưỡng. Pickup nhìn ngang hầu như không có trong tập train. Ví dụ thứ hai: `d19_170` sót 3 xe ở xa hoặc bị cắt ở mép phải, cao 18–24 px. Vật nhỏ gần ngưỡng 16 px rất nhạy với vài pixel lệch.
  - *Nhận nhầm:* `d19_267`, thùng rác và biển hiệu bên lề bị báo `truck` (0,48), dù ảnh có 0 box. Giả thuyết: khối chữ nhật tối có cạnh thẳng giống thùng xe tải. Tập train mới có vài ảnh nền "trống" kiểu này. Ví dụ thứ hai: `d19_253`, người đạp xe bên phải bị báo `pedestrian` (0,73). Đây là quy ước của bài (người đạp xe → bỏ) mà COCO không phân biệt.
  - `d19_024`: van trắng tôi gán `truck` bị model gọi là `car` (0,69). Đây là ca ranh giới. Có thể quy ước "van thân kín" của tôi chưa nhất quán với ảnh train.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 trải đều 7 đoạn ghi và có nhiều ảnh thưa vật (`d19_039`, `d19_278` có 0 box). Model lại chọn ảnh đông xe: trung bình khoảng 5 box/ảnh ở vòng 1 và 4 box/ảnh ở vòng 2, so với 2,6 box/ảnh ở vòng 0. Đó là các ảnh có hàng xe đỗ chồng nhau, ngược sáng, chiều tối, pickup hoặc van, và biển hiệu dễ nhầm với `truck`. Ảnh vòng 1 và 2 chủ yếu đến từ các đoạn R01, R03, R07, R08, vì 4 đoạn này chiếm 240/258 ảnh pool.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test chỉ có 9 `truck` và 12 `pedestrian`. Mỗi lỗi của hai lớp này làm AP thay đổi khoảng 0,05–0,1, nên chênh lệch round0 → round1 (+0,015 mAP50) nằm trong mức nhiễu. Chỉ xu hướng chung baseline → round2 là đáng tin. Ba đoạn ghi cũng không đại diện cho mọi điều kiện ánh sáng và loại đường. Thêm hai điểm cần nói rõ:
  1. Bộ test do tôi tự gán thủ công từ đầu nên khó tránh khỏi sai số chủ quan ở các ca ranh giới (xe tải/pickup/van) hoặc các vật nhỏ ở xa gần ngưỡng 16 px.
  2. Sau khi xem kết quả, tôi thấy nhãn test có lỗi `d19_253`: hai box `pedestrian` gần trùng ở vị trí (259–266, 146–174), nhiều khả năng là một người bị gán hai lần. Lỗi này làm mọi model có thêm một FN. Theo quy tắc, tôi giữ nguyên bộ test đã chốt và ghi lỗi tại đây.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi làm thêm round3 (vòng tự chọn, 15/15 ảnh) và dừng ở đó, vì công cụ chỉ hỗ trợ đến round3. `models/final.pt` là model của round3, vòng cuối đã train và nhập kết quả, theo hướng dẫn README. Lưu ý: round2 có mAP50 cao hơn (0,843 so với 0,822), nhưng tôi không chọn model theo điểm test để tránh dùng test cho việc lựa chọn. Nếu có thêm hai giờ, tôi sẽ:
  1. Chỉnh lại từng box ở vòng 1 và 2 cho sát hơn (hiện "chỉnh" = 0).
  2. Bổ sung có chủ đích pickup nhìn ngang, van và người đi bộ, vì round3 cho thấy chọn theo độ bất định đơn thuần dễ kéo về ảnh nền ít vật.
  3. Chạy lại mỗi vòng với 2–3 seed để biết mức nhiễu của mAP trên bộ test 30 ảnh trước khi kết luận vòng nào tốt hơn.
