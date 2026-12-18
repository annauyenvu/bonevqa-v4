# Hướng dẫn demo BoneVQA (hệ thống JF)

## 1. Khởi động: một lệnh

```bash
bash ~/Downloads/BONEVQA/demo.sh
```

Lệnh này nạp mô hình JF (checkpoint fold 0, YOLOv8 hai lớp và lớp tin cậy), chờ máy chủ sẵn sàng (khoảng 15–20 giây trên máy này), chạy một lượt làm nóng ở chế độ nền, rồi mở trình duyệt tại http://127.0.0.1:8021. Nếu demo đang chạy, lệnh chỉ mở trình duyệt.

| Lệnh | Việc làm |
|---|---|
| `bash ~/Downloads/BONEVQA/demo.sh` | Khởi động (nếu chưa chạy) và mở trình duyệt |
| `bash ~/Downloads/BONEVQA/demo.sh status` | Kiểm tra trạng thái |
| `bash ~/Downloads/BONEVQA/demo.sh stop` | Dừng máy chủ demo |
| `bash ~/Downloads/BONEVQA/demo.sh restart` | Khởi động lại |
| `bash ~/Downloads/BONEVQA/demo.sh video` | Quay lại video demo theo kịch bản (khoảng 7 phút quay và 2 phút ghép) |

Mọi thứ chạy cục bộ, chỉ dùng CPU, không cần mạng. Nhật ký máy chủ: `v4_grounded_next/demo_jf/server.log`.

## 2. Trực quan hoá kết quả thử nghiệm theo kịch bản

Trang http://127.0.0.1:8021/static/ket_qua.html, hoặc nút **Kết quả thử nghiệm** trên giao diện demo.

- 13 cảnh, mỗi cảnh trả lời một câu hỏi: rò rỉ → detector → chế độ định vị → 5 fold → so sánh → nguồn gốc lợi ích → kiểm tra ngoại → u xương → lớp tin cậy → nhóm câu hỏi → tốc độ → tổng kết.
- Mỗi cảnh có biểu đồ (rê chuột để xem số), **Kết luận**, **Lời dẫn** để đọc khi trình bày, nguồn (bảng của bài báo), và nút **Hiện bảng số liệu**.
- Phím ← / → để chuyển cảnh. **Chế độ trình chiếu** ẩn mục lục và phóng chữ. **Tự chạy** tự chuyển cảnh sau mỗi 15 giây. **Tải kịch bản (.md)** tải toàn bộ lời dẫn.
- Kịch bản dạng văn bản: `results/KICH_BAN_KET_QUA.md`.
- Số liệu không gõ tay: `results/build_ket_qua.py` đọc các bảng của bản thảo bài báo (`output/ieee_access_jf_20261122/sources/manuscript.md`, bản 08/12/2026) và `benchmark.json`, rồi ghi `web/ket_qua_data.js`. Nếu bảng trong bài báo thay đổi, chạy lại:

```bash
python3 -I ~/Downloads/BONEVQA/v4_grounded_next/demo_jf/results/build_ket_qua.py
```

## 3. Video quay chương trình thực thi theo kịch bản

- Video: `video/out/BoneVQA_demo.mp4`, 1920×1080, có lời dẫn tiếng Việt (giọng "Linh" của macOS) và phụ đề in trên hình; phụ đề rời `BoneVQA_demo.srt`.
- Kịch bản có mốc thời gian: `video/out/KICH_BAN_VIDEO.md`. Nguồn kịch bản để sửa: `video/kich_ban.mjs` (lời dẫn, thao tác, câu trả lời mong đợi).
- 10 cảnh: mở đầu → khởi động bằng một lệnh → giao diện → ca gãy xương có vùng gợi ý → ca không gãy → lớp tin cậy chuyển bác sĩ → ca u xương → giới hạn và phản hồi của bác sĩ → kết quả thử nghiệm → kết thúc.
- Video được quay tự động trên giao diện thật: Chrome không giao diện, hồ sơ tạm riêng, xoá sau khi quay. Mọi câu trả lời là câu trả lời thật của mô hình lúc quay. Máy quay đối chiếu từng câu trả lời với kịch bản và báo nếu khác.
- Muốn thay giọng máy bằng giọng thật: dùng `KICH_BAN_VIDEO.md` làm lời đọc, ghi âm theo mốc thời gian, rồi ghép bằng phần mềm dựng phim. Hoặc sửa lời trong `kich_ban.mjs` rồi quay lại.

### Bản nhạc nền (16/12)

| File | Nội dung |
|---|---|
| `BoneVQA_demo_nhac_nen.mp4` | Hình giữ nguyên, bỏ tiếng đọc máy, thay bằng nhạc nền không lời (piano và pad, 64 nhịp/phút) |
| `BoneVQA_demo_khong_tieng.mp4` | Hình giữ nguyên, không có âm thanh: dùng làm nền để tự ghi lời đọc |
| `nhac_nen.m4a` | Riêng bản nhạc, dài đúng bằng video (6:54), mở dần 3 giây và tắt dần 6 giây |

Nhạc được tổng hợp bằng code (`video/nhac_nen.py`), không dùng bản ghi có bản quyền. Để chèn lời đọc sau này, đặt video `khong_tieng` lên một rãnh trong phần mềm dựng phim (iMovie, CapCut…), đặt `nhac_nen.m4a` lên rãnh thứ hai và hạ xuống khoảng −10 dB khi có tiếng nói, rồi thêm file ghi âm lời đọc lên rãnh thứ ba. Đọc theo `KICH_BAN_VIDEO.md` hoặc `BoneVQA_demo.srt` để khớp mốc thời gian; phụ đề in trên hình đã có sẵn lời này.

## Ghi chú

- Mỗi lệnh `demo.sh video` xoá và ghi lại thư mục `video/out/`. Bản đã chốt được chép sang `output/demo_jf_20261215/`.
- Lần gọi đầu tiên sau một thời gian không dùng có thể chậm (10–15 giây) vì macOS đã đẩy trọng số mô hình ra bộ nhớ swap. Lệnh khởi động đã có bước làm nóng; trước khi trình bày trực tiếp, nên hỏi thử một câu của mỗi loại.
- Công cụ nghiên cứu, không dùng để chẩn đoán hay điều trị.
