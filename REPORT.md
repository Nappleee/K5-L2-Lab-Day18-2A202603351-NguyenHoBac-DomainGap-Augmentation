# Báo cáo Day 18

Mã số: 2A202603351
Link fork GitHub: https://github.com/Nappleee/K5-L2L3-Lab-Day18-2A202603351-NguyenHoBac-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, NVIDIA Tesla T4 15 GB, CUDA:0; Python 3.13.16, PyTorch 2.11.0+cu130, ultralytics 8.4.214.
Notebook: https://www.kaggle.com/code/napplee/notebookb4c2d2ec17/versions/1

## 1. Dữ liệu và rà nhãn

Dùng 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic làm nguồn train và 24 ảnh test_synth để đo gap. Hai lớp là person và car; car gồm cả xe tải/van, không gồm xe buýt. Nhãn được trợ lý AI kiểm tra trực quan qua ảnh tổng hợp và ảnh phóng to, theo yêu cầu người dùng; đây không phải xác nhận sinh viên đã tự rà. Nhật ký thay đổi nằm ở `results/label_review.csv`; XML cuối được cố định trước tất cả lượt train, cùng hash `45741c0f9aad`. Không dùng ảnh test_real làm dữ liệu train hoặc tham chiếu màu.

Kết quả lệnh `labels`:

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real | 107 | 22 | 127 | 0 | 2 | 16 |
| real_train | 137 | 13 | 146 | 0 | 4 | 31 |

Ví dụ, loại nhãn nắp capo của xe gắn camera trong `r045.jpg`, `r047.jpg` và `r019.jpg`; loại người đang đi xe đạp trong `r018.jpg`, `r025.jpg`, `r031.jpg`; bỏ box trùng trong `r077.jpg`. Bổ sung người đi bộ bị thiếu tại `r011.jpg` và `r058.jpg`. Trường hợp khó là nhóm người bị che bởi biển báo tại r058 và xe chỉ lộ nóc sau hàng rào trong `r062.jpg`: box bám phần nhìn thấy, không suy đoán phần bị che. Xe tải giao hàng ở `r011.jpg` vẫn thuộc car.

Một số box được thu gọn đáng kể, nên bộ so khớp của lệnh labels tính thành thêm/xóa khi IoU với box cũ dưới 0,5; vì vậy cột chỉnh bằng 0 không có nghĩa không sửa tọa độ. Công cụ cũng tự bỏ box có diện tích dưới 144 pixel vuông. Ảnh soát cuối: [test_labels](results/test_labels.jpg) và [train_labels](results/train_labels.jpg). Vật rất nhỏ hoặc tối vẫn có độ bất định khi rà bằng mắt.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.0 | 62.7 | 37.4 | 85.8 |
| synth_only | 30.4 | 38.0 | 22.9 | 95.5 |

Domain gap của synth_only là 95,5 − 30,4 = 65,1 điểm AP50. So với real_only, chỉ train synthetic làm AP50 thật giảm 19,6 điểm, mặc dù AP50 trên synthetic cao hơn. Recall thật của synth_only chỉ 25,6%, thấp hơn 58,1% của real_only, trong khi precision 78,6%: mô hình đưa ra ít dự đoán và bỏ sót nhiều đối tượng.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ô đầu là `r028.jpg`: xe bán tải bạc ở mép phải, nhãn car tại (349,126)–(480,247), có khung đỏ. Đối chiếu tệp dự đoán xác nhận không có dự đoán car với confidence ≥ 0,25 và IoU ≥ 0,5 khớp xe này. Các xe nhỏ và người ở phía trái cũng thường bị bỏ sót. Ảnh thật có bóng cây, ngược sáng, xe đỗ sát nhau và che khuất; ảnh mô phỏng thường có người nổi bật trên lòng đường, hình dáng và bề mặt lặp lại. Đây là các khác biệt quan sát được có thể giải thích gap, chưa phải phép thử xác định nguyên nhân riêng lẻ.

AP50 lấy từ hàm score của lab, tích phân đường precision–recall kiểu VOC. Precision/recall dùng confidence 0,25, IoU 0,5. Không thay AP50 của lab bằng mAP được in trong bước val của Ultralytics.

## 3. Quá trình thử nghiệm

Hai baseline và năm thử nghiệm đều khởi tạo từ YOLO26n pretrained, seed 0, mục tiêu 400 bước, imgsz 480, freeze 10, batch 8; giữ nguyên scripts/lab.py và hai JSON baseline. Không sửa scripts/augment.py. Các cấu hình được xác định thành một chuỗi trước khi chạy trên Kaggle; quyết định dưới đây là phân tích sau khi có kết quả của cả chuỗi, không phải tuyên bố đã điều chỉnh thích nghi giữa từng lượt.

| Lượt | Giả thuyết và yếu tố đổi so với cấu hình trước | AP50 thật | Chênh so với cấu hình trước | Quyết định từ kết quả |
|---|---|---:|---:|---|
| mix200 | Thêm 200 synthetic vào real_only để tăng đa dạng; 30 thật + 200 synth | 47.7 | -2.3 | Chưa hiệu quả; thử giảm lượng synthetic |
| mix100 | Chỉ giảm synthetic từ 200 xuống 100 | 48.8 | +1.1 | Tốt hơn mix200 nhưng vẫn dưới baseline; thử lật ngang |
| mix100_flip | Chỉ thêm fliplr=0.5 để giảm phụ thuộc hướng xe | 48.1 | -0.7 | Lật riêng chưa giúp AP50; giữ làm đối chứng khi thêm mosaic |
| mix100_mosaic | Chỉ thêm mosaic=0.5 trên nền mix100_flip | 51.8 | +3.7 | Có tín hiệu cải thiện; kiểm tra lọc điều kiện ngày/đêm |
| mix100_day | Chỉ thêm synth.night=0, giữ count=100 và augmentation | 54.0 | +2.2 | Chọn cấu hình này theo AP50 thật |

Nguồn synthetic không bị sửa nhãn. Bốn lượt đầu lấy mẫu từ cả 448 ảnh; lượt mix100_day lọc `night=0` trong data/synth.csv, còn 224 ảnh hợp lệ rồi lấy 100 ảnh theo seed 0. Không lọc theo rain/fog hay số vật thể và không dùng file exclude. Danh sách ảnh thực tế nằm trong `datasets/<tên>/train.txt`; đã đối chiếu 100 ảnh của mix100 là tập con của 200 ảnh trong mix200. Lọc ban ngày làm thay đổi danh tính mẫu được lấy, nên +2,2 điểm còn gắn với thay đổi mẫu cụ thể, không chỉ yếu tố ánh sáng.

Lượng ảnh thật chỉ chiếm 30/230 ≈ 13,0% ở mix200, so với 30/130 ≈ 23,1% ở mix100. Tỷ lệ này và ngân sách bước cố định có thể khiến việc thêm nhiều synthetic không giúp. Epoch được làm tròn: real_only chạy 100 epoch (400 batch), synth_only 8 epoch (448 batch), mix200 14 epoch (406 batch), các lượt 100 synth chạy 24 epoch (408 batch). Đây là quy trình sẵn có của lab; mục tiêu 400 bước không bảo đảm số batch thực hiện bằng nhau tuyệt đối.

Đã xem batch của cả bảy lượt. [real_only_batch.jpg](results/real_only_batch.jpg) giữ nguyên hình học, gồm r048, r069, r051; các box bám xe/người và không còn nhãn nắp capo. [synth_only_batch.jpg](results/synth_only_batch.jpg), [mix200_batch.jpg](results/mix200_batch.jpg) và [mix100_batch.jpg](results/mix100_batch.jpg) cho thấy nhiều ảnh synthetic đêm/mưa, người đứng nổi bật cạnh xe buýt; xe buýt không được gán nhãn car. Ở [mix100_flip_batch.jpg](results/mix100_flip_batch.jpg), hướng cảnh thay đổi nhưng box vẫn bám vật thể và vật còn nhận ra.

Trong [mix100_mosaic_batch.jpg](results/mix100_mosaic_batch.jpg), ô chứa train-s-03-0009 có nhiều mảnh cảnh, người và xe ở các tỷ lệ khác nhau; box được cắt theo vùng ảnh còn lại. Đường nối mosaic thiếu tự nhiên là một hạn chế. [mix100_day_batch.jpg](results/mix100_day_batch.jpg) vẫn có ảnh ban ngày mưa/sương, đúng vì bộ lọc chỉ tắt night; r059 và r046 giữ xe nhỏ có nhãn phù hợp. Mosaic đã tắt trong 5 epoch cuối theo close_mosaic của lab; fliplr vẫn hoạt động. Không dùng augmentation offline nên không có bản sao ảnh hay tệp augmented.jpg.

Trong [mix100_day_misses.jpg](results/mix100_day_misses.jpg), xe bán tải r028 chuyển sang khung xanh so với synth_only, nhưng nhiều xe xa vẫn đỏ. r032 còn bỏ sót người nhỏ; r024 còn bỏ sót một trong hai người đi bộ lớn. Vì vậy tăng AP50 chung chưa giải quyết toàn bộ lỗi person và vật nhỏ.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.0 | 62.7 | 37.4 | 58.1 | 69.4 | 85.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.4 | 38.0 | 22.9 | 25.6 | 78.6 | 95.5 |
| mix100_day | 30+100+0 | 400 | 480 | 10 | 54.0 | 68.4 | 39.5 | 54.3 | 75.3 | 99.8 |
| mix100_mosaic | 30+100+0 | 400 | 480 | 10 | 51.8 | 66.8 | 36.8 | 53.5 | 71.9 | 99.8 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 48.8 | 65.0 | 32.5 | 51.9 | 72.8 | 100.0 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 48.1 | 65.4 | 30.7 | 55.0 | 75.5 | 98.0 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 47.7 | 64.0 | 31.4 | 51.9 | 74.4 | 99.8 |

Cấu hình đã chọn: **mix100_day**, tệp `experiments/mix100_day.json`: 30 ảnh thật + 100 synthetic ban ngày, fliplr 0,5, mosaic 0,5, iterations 400, imgsz 480, freeze 10, seed 0. AP50 thật đạt **54,0**, tăng **4,0 điểm AP50** so với real_only 50,0. AP50 car tăng từ 62,7 lên 68,4 (+5,7), person tăng từ 37,4 lên 39,5 (+2,1). Chênh của trung bình có thể lệch 0,1 so với tính từ các lớp do làm tròn. Precision tăng từ 69,4% lên 75,3%, nhưng recall giảm từ 58,1% xuống 54,3%; cấu hình tốt nhất theo AP50 không phải cấu hình bắt được nhiều vật nhất ở ngưỡng 0,25.

Bằng chứng chỉ gồm một seed và 24 ảnh thật được dùng lặp lại để chọn giữa nhiều cấu hình. Việc chọn cấu hình trên cùng tập có thể làm kết quả lạc quan; không có khoảng tin cậy hay kết quả tập chấm riêng nên không khẳng định mức tăng sẽ tổng quát hóa, cũng không suy ra đạt mục thưởng 15 điểm AP50. Test_real chỉ có 22 person và tập train có 13 person, nên AP của lớp này nhạy với một vài lỗi và chất lượng nhãn. Cần chạy nhiều seed và đánh giá một tập thật độc lập trước khi kết luận chắc chắn. Hướng tiếp theo là tăng trọng số lặp ảnh thật hoặc kiểm tra độ phân giải 640 trong các thử nghiệm riêng, chưa được tính là kết quả của bài này.

Kết quả gốc gồm JSON metrics, dự đoán cho cả hai miền, batch/misses và manifest của đủ bảy lượt. Notebook Kaggle phiên bản 1 đã chạy hoàn tất; mọi số liệu trong bảng lấy từ các tệp đó. Báo cáo và notebook có sử dụng hỗ trợ AI để chuẩn bị nhãn, cấu hình và phân tích kết quả.
