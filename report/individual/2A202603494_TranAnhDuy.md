# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Trần Anh Duy
- MSSV: 2A202603494
- Link repo: [Repo cá nhân theo remote `origin`](https://github.com/duyanhtran2005/K5-L3A-Track3-Day18-TranAnhDuy-2A202603494-MemorySystems4Agent)
- Phiên bản kiểm tra: commit [`deefb22`](https://github.com/duyanhtran2005/K5-L3A-Track3-Day18-TranAnhDuy-2A202603494-MemorySystems4Agent/commit/deefb226a1c8e8028ccb4f783b75f25683540f59) chứa code CP1–CP5 và ba log.
- Môi trường đã kiểm tra: Windows, Python 3.13.0, pytest 8.4.2, python-dotenv 1.0.1 và tabulate 0.9.0.

Từ thư mục lab, các lệnh dưới đây dùng Python trong môi trường ảo trên Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.\.venv\Scripts\python.exe lab/tools/check_frozen.py
.\.venv\Scripts\python.exe lab/tools/test_lab.py --smoke -q
```

Bản làm việc CP1–CP5 khớp 39/39 file khóa. Toàn bộ 55 test đạt, gồm 27 autograder, 8 test cá nhân và 20 test hạ tầng. Lệnh chạy toàn bộ là `.\.venv\Scripts\python.exe lab/tools/test_lab.py -q`.

## Thiết kế CP1–CP3

Hai agent dùng chung `estimate_tokens()`. Hàm bỏ khoảng trắng ở đầu và cuối, chia số ký tự còn lại cho bốn rồi làm tròn lên.

Baseline lưu các lượt user và assistant trong RAM theo cặp user và thread. Khi tạo câu trả lời offline, agent lấy fact từ lịch sử của phiên đó. Một thread mới bắt đầu với lịch sử rỗng, kể cả với cùng user. [agent_baseline.py](../../lab/src/agent_baseline.py)

Advanced lưu fact bền vững dưới dạng các dòng Markdown `- field: value` trong `User.md`. `UserProfileStore` dùng thư mục riêng cho mỗi ID, từ chối dấu phân cách đường dẫn và dùng hex cho các ID cần chuyển đổi, gồm ID chữ hoa để tránh trùng thư mục trên Windows. Nếu đường dẫn phân giải sang vị trí khác, kho hồ sơ từ chối truy cập. `edit_text()` chỉ sửa lần xuất hiện đầu tiên, còn `_update_profile()` thay giá trị của trường bị đính chính và giữ ghi chú ngoài trường đó. [memory_store.py](../../lab/src/memory_store.py), [agent_advanced.py](../../lab/src/agent_advanced.py)

`CompactMemoryManager` dùng hai phần trong mỗi thread. `messages` giữ các lượt gần nhất ở dạng gốc. `summary` hợp nhất fact đã có với fact mới từ lịch sử cũ và giữ tối đa sáu đoạn trích ngắn. Bộ đếm chỉ tăng khi vượt ngưỡng và có lượt cũ được đưa vào summary. [memory_store.py](../../lab/src/memory_store.py)

Trong mỗi lượt Advanced, agent trích fact, cập nhật hồ sơ nếu có thay đổi, thêm câu user rồi đo prompt. Agent tạo câu trả lời trước khi thêm lượt assistant và cộng bộ đếm. Fact trong hồ sơ được ưu tiên khi một thread vẫn chứa giá trị cũ. Bộ trích lọc các mẫu câu hỏi, lời yêu cầu nhắc lại, câu đùa và mô tả chuyến đi. Với nơi ở, bộ trích kiểm tra dấu hiệu lưu trú ngắn hạn trước khi rút gọn nội dung thành tên địa danh. [agent_advanced.py](../../lab/src/agent_advanced.py), [memory_store.py](../../lab/src/memory_store.py)

## Hai bảng benchmark CP4

### Standard

Conversations 10 | Training turns 101 | Recall questions 14

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|:---------|--------------------:|--------------------------:|-----------------------:|-------------------:|------------------------:|--------------:|
| Baseline |                2444 |                     11029 |                 0.0000 |             0.0000 |                       0 |             0 |
| Advanced |                2491 |                     18029 |                 0.8571 |             4.3929 |                     292 |             0 |

### Long-Context Stress

Conversations 1 | Training turns 16 | Recall questions 3

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|:---------|--------------------:|--------------------------:|-----------------------:|-------------------:|------------------------:|--------------:|
| Baseline |                2580 |                     21222 |                 0.0000 |             0.0000 |                       0 |             0 |
| Advanced |                2639 |                      8481 |                 1.0000 |             5.0000 |                     292 |             7 |

Nguồn số liệu là [log benchmark](../../lab/results/benchmark.txt). Hai lần chạy bằng lệnh dưới đây cho output trùng nhau theo SHA-256. Số liệu được lưu cùng code tại commit `deefb22`.

```powershell
.\.venv\Scripts\python.exe lab/src/benchmark.py
```

Sau mỗi conversation, benchmark hỏi từng câu recall trên một thread riêng. Profile được giữ giữa các conversation trong cùng suite. Standard và Stress bắt đầu với state tạm riêng ở mỗi lần chạy. Agent chỉ nhận câu hỏi. `expected_contains` được sử dụng ở bước chấm.

Cả hai thước đo chuẩn hóa NFC rồi dùng `casefold()` trước khi dò chuỗi. Recall cho 1 điểm nếu khớp đủ, 0,5 nếu khớp một phần và 0 nếu không khớp. Quality của một câu bằng `5 × số chuỗi kỳ vọng khớp / tổng số chuỗi kỳ vọng`. Danh sách kỳ vọng rỗng được 0 ở cả hai thước đo. Mỗi cột là trung bình qua các câu recall. Quality phản ánh tỷ lệ chuỗi khớp, nên một câu chứa cả fact đúng lẫn fact cũ vẫn có thể được điểm cao.

Agent tokens tính nội dung user và assistant một lần cho mỗi lượt. Prompt tokens tính ngữ cảnh xử lý ở từng lượt, gồm lịch sử và câu hiện tại ở Baseline, hoặc profile, summary và recent ở Advanced. Các bộ đếm token và compact cộng cả thread huấn luyện lẫn thread recall. Memory growth tính chênh lệch tổng kích thước profile của các user trong suite theo byte.

## Phân tích và test CP5

Ở Standard, Advanced xử lý 18.029 token prompt so với 11.029 của Baseline, tăng khoảng 63,5%. Advanced đưa hồ sơ vào mỗi lượt, còn không thread nào trong suite chạm ngưỡng compact. Ở Stress, Advanced compact 7 lần và giảm từ 21.222 xuống 8.481 token prompt, khoảng 60%. Agent tokens ở Stress chỉ tăng từ 2.580 lên 2.639. Chênh lệch lớn nằm ở lượng lịch sử được xử lý lại trong prompt.

Baseline có recall bằng 0 trên thread mới của cả hai suite. Advanced đạt 0,8571 ở Standard và 1,0000 ở Stress. Phép thử tạo lại instance xác nhận Advanced đọc lại từ đĩa: sau khi Vân Chi chuyển từ Đồng Hới sang Tuy Hòa, câu trả lời ở phiên mới có Tuy Hòa và không nhắc lại Đồng Hới. Câu hỏi chứa Đồng Hới cũng không đổi hồ sơ.

Dung lượng hồ sơ Advanced tăng 292 byte ở mỗi suite. Mỗi trường lưu một giá trị, nên một sở thích mới có thể ghi đè sở thích cũ dù cả hai vẫn đúng. Ví dụ, ở Standard, một câu trả lời giữ được từ “bullet ngắn” nhưng thiếu chuỗi kỳ vọng “ngắn gọn”. Một lượt khác chỉ nhớ sở thích Markdown sau khi hồ sơ đã từng ghi Python và AI. Summary giữ các đoạn trích ngắn, vì vậy những chi tiết ngoài fact và phần recent có thể mất. Hai điểm recall và quality đo so khớp chuỗi trên dữ liệu offline. Ước lượng token cũng chỉ dựa trên số ký tự.

Tám trường hợp kiểm tra cá nhân dùng `tmp_path`. Các test tạo agent đều ép offline.

| Test | Hành vi được kiểm tra |
|---|---|
| `test_user_markdown_read_write_edit` | Đọc hồ sơ mới, sửa lần xuất hiện đầu tiên, đọc lại bằng store mới, kiểm tra số byte UTF-8 và hồ sơ riêng của user thứ hai. |
| `test_compact_trigger` | Compact ít nhất hai lần, vẫn giữ tên Vân Chi trong summary và giữ nguyên các message gần nhất. Thread độc lập có lịch sử và bộ đếm riêng. |
| `test_cross_session_recall` | Baseline nhớ trong thread cũ. Advanced tạo lại instance vẫn nhớ, dùng địa danh mới sau đính chính và tách user dùng chung mã thread. |
| `test_compact_reduces_prompt_load_on_long_thread` | Hai agent có cùng tổng token hội thoại. Advanced compact và xử lý ít token prompt hơn trên luồng dài. |
| `test_residence_updates_outside_dataset` | Ba ca độc lập kiểm tra chuyển nơi ở, chuyến thăm ngắn hạn và câu hỏi thiếu dấu `?`. |
| `test_residence_updates_in_same_conversation` | Kiểm tra cả ba tình huống trong cùng hội thoại, rồi tạo lại agent để xác nhận hồ sơ và câu trả lời đều dùng địa danh mới. |

Bộ trích từng lưu chuyến thăm Hà Nội vài hôm thành nơi ở, coi câu hỏi kết thúc bằng “à” là lời khẳng định và bỏ sót câu “Tôi đã chuyển đến Cần Thơ.” Sau khi sửa, test xác nhận hai lượt đầu giữ nguyên hồ sơ ở Huế. Lượt đính chính cập nhật hồ sơ sang Cần Thơ, và agent đọc đúng địa danh mới khi được tạo lại. Kiểm tra bổ sung cho thấy cả 17 lượt recall trên hai dataset đều giữ nguyên hồ sơ.

Kết quả kiểm tra lưu trong [log autograder](../../lab/results/pytest-core.txt), [log test cá nhân](../../lab/results/pytest-student.txt) và [log benchmark](../../lab/results/benchmark.txt).

## Bonus và tự đánh giá

Tự đối chiếu theo rubric được **98/100 cho phần bắt buộc** và **0/10 bonus**. Điểm tham khảo dựa trên code và log hiện có.

| Tiêu chí | Tự chấm | Căn cứ |
|---|---:|---|
| C1 | 5/5 | Hai agent dùng chung estimator và test biên đạt. |
| C2 | 10/10 | Đọc, ghi và sửa hồ sơ theo user. Test đường dẫn và số byte UTF-8 đạt. |
| C3 | 15/15 | Giữ fact qua nhiều lần compact, giữ nguyên recent và giảm prompt ở luồng dài. |
| C4 | 10/10 | Baseline nhớ trong phiên và các bộ đếm được đối chiếu theo lượt. |
| C5 | 15/15 | Tạo instance mới vẫn recall từ file. Prompt bao gồm profile, summary và recent. |
| C6 | 9/10 | Test đính chính, chuyến thăm ngắn, câu hỏi thiếu dấu `?` và tách user đều đạt. Bộ trích vẫn phụ thuộc vào các mẫu câu và mỗi trường chỉ giữ một giá trị. |
| C7 | 10/10 | Hai bảng đủ sáu chỉ số, có công thức recall và quality. |
| C8 | 10/10 | Test spy xác nhận thứ tự và thread recall riêng. Hai lần benchmark cho log trùng nhau. |
| C9 | 5/5 | Tám trường hợp kiểm tra cá nhân đạt, gồm bốn ca bổ sung cho nơi ở. |
| C10 | 9/10 | Báo cáo và ba log khớp lần chạy của code tại commit `deefb22`. |

B1, B2 và B3 đều 0 điểm. Bài chạy offline.

## AI, tài liệu tham khảo và khó khăn

Trong phiên hướng dẫn và rà soát, Codex thiết lập môi trường offline, gợi ý công thức ước lượng token, hướng dẫn CP1–CP5 và chạy lại test, benchmark. Codex cũng chuẩn bị bản nháp theo mẫu và đối chiếu hai bảng trong báo cáo với output của chương trình.

 Tôi kiểm tra việc cập nhật nơi ở bằng các ca ngoài dataset và đối chiếu kết quả benchmark từ hai lần chạy với state sạch.

Tài liệu đã dùng gồm [quy định](../../docs/RULES.md), [hướng dẫn thực hành](../../docs/student_guide.md), [hợp đồng phép đo](../../docs/contracts.md), [rubric](../../docs/RUBRIC.md) và [hướng dẫn nộp](../../docs/SUBMISSION.md).
