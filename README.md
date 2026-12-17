# BPKB-NLP-vs-LLM

So sánh NLP và LLM trong phân tích quy trình nghiệp vụ: tái hiện bài báo của De Nicola và cộng sự (2024) trên ví dụ PizzaPazza.

- Bài báo gốc: De Nicola, A., Formica, A., Mele, I., Missikoff, M., Taglino, F. (2024). *A comparative study of LLMs and NLP approaches for supporting business process analysis*. Enterprise Information Systems, 18(10). https://doi.org/10.1080/17517575.2024.2415578
- Mã nguồn, dữ liệu và prompt gốc của các tác giả: https://github.com/idamele/BPKB_NLP_LLM
- Nhóm thực hiện: Lê Hoài Nam, Phạm Quang Nhật

## Mục tiêu

Xây phần lõi cơ sở tri thức quy trình nghiệp vụ (BPKB core) từ văn bản mô tả quy trình đặt pizza, theo hai cách:

1. **NLP truyền thống:** SpaCy (kèm kết quả đồng tham chiếu của AllenNLP và WordNet).
2. **LLM:** Gemini với prompt zero-shot (ZS) và few-shot (FS).

Kết quả được so với 12 bộ ba `<Actor, Process, Object>` của chuyên gia bằng Precision, Recall và F1 (chấm thủ công, cách chấm rộng).

## Đáp án của chuyên gia (12 bộ ba)

Lấy từ cột "Human Judgement" trong bài báo gốc, dùng làm chuẩn để chấm.

| # | Actor | Process | Object |
|---|---|---|---|
| 1 | customer | to fill in | order |
| 2 | customer | to submit | order |
| 3 | shop | to receive | order |
| 4 | shop | to produce | dough |
| 5 | customer | to provide | payment |
| 6 | cook | to put | order |
| 7 | cook | to prepare | pizza |
| 8 | cook | to cook | pizza |
| 9 | cook | to alert | delivery-boy |
| 10 | delivery-boy | to collect | pizza |
| 11 | delivery-boy | to start | delivery trip |
| 12 | delivery-boy | to achieve | delivery |

## Cấu trúc thư mục

| Thư mục / file | Nội dung |
|---|---|
| `Gemini/` | Prompt gốc của tác giả cho Gemini: `tasks_*.txt`, `categorization_*.txt`, `glossary_*.txt` (ZS và FS) |
| `NLP/` | Mã nguồn gốc của tác giả (`code/`), đầu vào (`input/`), kết quả đồng tham chiếu (`coreferencing_resolution/`) |
| `Our_experiment/run_nlp_fixed.py` | Bản chỉnh sửa của nhóm để chạy được phần SpaCy trên máy cá nhân |
| `Our_experiment/output_ours/` | Kết quả chạy SpaCy của nhóm: `actors.txt`, `verbs.txt`, `direct_objects.txt`, `triples.txt`, `glossary_wordnet.txt`, … |
| `Our_experiment/gemini_results/` | Đầu ra Gemini (bản Fast) của nhóm: `ket_qua_task_*.txt`, `ket_qua_categorization_*.txt`, `ket_qua_glossary_*.txt` |

## Cách chạy phần SpaCy

Yêu cầu: Python 3, các thư viện `spacy` và `nltk`, mô hình `en_core_web_sm`.

```bash
pip install spacy nltk
python -m spacy download en_core_web_sm

cd Our_experiment
python run_nlp_fixed.py
```

Chương trình in danh sách bộ ba ra màn hình và ghi kết quả vào thư mục `output_ours`. Phần AllenNLP không chạy lại, chương trình dùng kết quả đồng tham chiếu có sẵn trong `NLP/coreferencing_resolution/`.

So với mã gốc, `run_nlp_fixed.py` đổi đường dẫn tính từ vị trí file, bỏ phần chạy AllenNLP và `nltk.download()` tương tác, đọc và ghi file bằng UTF-8, và ghi kết quả vào thư mục riêng để không đè lên kết quả của tác giả.

## Cách chạy phần Gemini

Mở giao diện web của Gemini (nhóm dùng bản Fast), dán nội dung `Gemini/tasks_ZS.txt` hoặc `Gemini/tasks_FS.txt` vào một cuộc trò chuyện mới và lưu đầu ra. Đầu ra các lần chạy của nhóm nằm trong `Our_experiment/gemini_results/`.

## Kết quả của nhóm (ví dụ PizzaPazza, cách chấm rộng)

Lần chạy đầu:

| Cách làm | TP | FP | FN | F1 |
|---|---|---|---|---|
| SpaCy | 9 | 4 | 3 | 0,72 |
| Gemini zero-shot | 8 | 1 | 4 | 0,76 |
| Gemini few-shot | 9 | 1 | 3 | 0,82 |

Kịch bản 3 (nhóm bổ sung, mỗi prompt chạy ba lần): F1 trung bình của zero-shot là 0,82 ± 0,06, của few-shot là 0,72 ± 0,09, của zero-shot kèm ràng buộc định dạng là 0,78 ± 0,11.

## Hạn chế

Chỉ dùng một ví dụ, mỗi trường hợp chạy một đến ba lần, việc chấm điểm do nhóm tự làm thủ công, và danh sách Actor trong mã SpaCy của tác giả được viết cứng cho bài toán pizza. Các kết luận chỉ mang tính chỉ báo.

