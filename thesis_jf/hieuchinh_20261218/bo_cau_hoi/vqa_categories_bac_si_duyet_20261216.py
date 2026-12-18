"""Bảng duyệt loại câu hỏi VQA cho bác sĩ (16/12/2026).

Đọc các file Q-A thật của dự án (chỉ đọc, không sửa) và xuất
output/vqa_categories_bac_si_duyet_20261216.xlsx.

    yolo_pilot/venv/bin/python -I output/vqa_categories_bac_si_duyet_20261216.py

Nguồn:
  FracAtlas thô   data/BONE_VQA\\BaoYen_work\\data\\fracatlas\\vqa_{train,val,test}.json   (fracatlas_vqa.py, seed 42)
  FracAtlas lọc   .evaluation_runtime/data/fracatlas_component_cv_v3/fold_k/vqa_{role}.json (seal_fracatlas_components_v3.py)
  Gói 14/12       output/bonevqa_qa_dataset_20261214/BoneVQA_QA_dataset/ (build_package.py; đối chiếu bằng assert)
  BTXRD           yolo_pilot/datasets/btxrd_vqa/vqa_{train,val,test,external}.json (make_btxrd_vqa.py, seed 20261116)
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
OUT = ROOT / "output/vqa_categories_bac_si_duyet_20261216.xlsx"
RAW = ROOT / "data"
CV = ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3"
PKG = ROOT / "output/bonevqa_qa_dataset_20261214/BoneVQA_QA_dataset"
BTY = ROOT / "yolo_pilot/datasets/btxrd_vqa"
REP = ROOT / "refactor_v2/reports"
ROLES = ("train", "model_val", "calibration", "test")


def load(p):
    return json.loads(Path(p).read_text())


key = lambda r: (r["image_id"], r["question"], r["answer"])

# ---------------------------------------------------------------- đọc dữ liệu
raw_split = {s: load(RAW / f"BONE_VQA\\BaoYen_work\\data\\fracatlas\\vqa_{s}.json") for s in ("train", "val", "test")}
raw = [dict(r, raw_split=s) for s, rows in raw_split.items() for r in rows]
cv = {k: {role: load(CV / f"fold_{k}/vqa_{role}.json") for role in ROLES} for k in range(5)}
manifest = load(CV / "manifest.json")
pkg_all = load(PKG / "fracatlas_vqa/fracatlas_vqa_all.json")
for k in range(5):  # gói 14/12 phải trùng từng dòng với cv_v3
    for role in ROLES:
        a = Counter(map(key, cv[k][role]))
        b = Counter(map(key, load(PKG / f"fracatlas_vqa/folds/fold_{k}/{role}.json")))
        assert a == b, (k, role)
fa_final = [dict(r, fold=k) for k in range(5) for r in cv[k]["test"]]
assert Counter(map(key, fa_final)) == Counter(map(key, pkg_all))
assert len({r["image_id"] for r in fa_final}) == len({(r["image_id"], r["fold"]) for r in fa_final})  # mỗi ảnh test đúng 1 fold
for k in range(5):  # mỗi fold phủ đúng cùng một tập câu
    assert Counter(key(r) for role in ROLES for r in cv[k][role]) == Counter(map(key, fa_final)), k

excluded = set(manifest["excluded_component_images"])
removed = Counter(map(key, raw)) - Counter(map(key, fa_final))
assert not Counter(map(key, fa_final)) - Counter(map(key, raw)), "có câu sau lọc không có trong bản thô"
assert {k[0] for k in removed.elements()} == excluded, "câu bị loại không trùng tập ảnh bị loại"
assert sum(removed.values()) == sum(1 for r in raw if r["image_id"] in excluded)

# lý do loại từng ảnh (tái hiện seal_fracatlas_components_v3.py)
quar = load(REP / "strict_decoder_quarantine_impact_v3.json")
decode_fail, contra = set(quar["strict_decode_failed_ids"]), set(quar["contradictory_ids"])
label = {r["image_id"]: r["fractured"] for r in raw}
parent = {i: i for i in label}


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def union(a, b):
    if a in parent and b in parent:
        parent[find(a)] = find(b)


for comp in load(ROOT / ".evaluation_runtime/data/fracatlas_component_clean/component_split_manifest.json")["components"]:
    for i in comp[1:]:
        union(comp[0], i)
for e in load(REP / "fracatlas_verified_candidate_edges_v3.json")["selected_edges"]:
    union(Path(e["left"].replace("\\", "/")).stem, Path(e["right"].replace("\\", "/")).stem)
groups = defaultdict(list)
for i in label:
    groups[find(i)].append(i)
excl_reason = {}
for comp in groups.values():
    labels = {label[i] for i in comp}
    if len(labels) > 1 or (decode_fail | contra) & set(comp):
        for i in comp:
            if i in decode_fail:
                excl_reason[i] = ("Lỗi giải mã ảnh", "Tệp ảnh không giải mã được ở chế độ nghiêm ngặt (strict decoder)")
            elif i in contra:
                excl_reason[i] = ("Ảnh trùng, nhãn mâu thuẫn",
                                  "Ảnh trùng điểm ảnh với một ảnh khác nhưng nhãn gãy/không gãy ngược nhau")
            else:
                others = sorted(set(comp) - {i})
                why = "nhóm có nhãn gãy lẫn không gãy" if len(labels) > 1 else "nhóm chứa ảnh bị loại"
                excl_reason[i] = ("Cùng nhóm ảnh với ảnh bị loại",
                                  f"Thuộc cùng nhóm ảnh gần trùng ({why}) với {', '.join(others)}")
assert set(excl_reason) == excluded, (len(excl_reason), len(excluded))

bt = {s: load(BTY / f"vqa_{s}.json") for s in ("train", "val", "test", "external")}
bt_pkg = {s: load(PKG / f"btxrd_vqa/{s}.json") for s in ("train", "val", "test")}
assert Counter(map(key, bt["train"])) == Counter(map(key, bt_pkg["train"]))
assert Counter(map(key, bt["val"])) == Counter(map(key, bt_pkg["val"]))
assert Counter(map(key, bt["test"] + bt["external"])) == Counter(map(key, bt_pkg["test"]))
bt_all = [dict(r, role_src=s) for s, rows in bt.items() for r in rows]
bt_stats = load(BTY / "stats.json")

# ---------------------------------------------------------------- mẫu câu hỏi
SUBTYPES = ["multiple osteochondromas", "osteochondroma", "simple bone cyst", "giant cell tumor", "osteofibroma",
            "synovial osteochondroma", "osteosarcoma", "other benign bone tumor", "other malignant bone tumor"]
PATTERNS = [  # (nguồn, regex, mẫu hiển thị, nhóm thay thế)
    ("FA", r"^Is this an X-ray of the (.+)\?$", "Is this an X-ray of the [vùng]?"),
    ("FA", r"^Is the (.+) fractured\?$", "Is the [vùng] fractured?"),
    ("*", r"^Is this an? (\w+) view X-ray\?$", "Is this a/an [tư thế] view X-ray?"),
    ("BT", r"^Is this an X-ray of the (.+)\?$", "Is this an X-ray of the [vùng chi]?"),
    ("BT", r"^Is the diagnosis (.+)\?$", "Is the diagnosis [chẩn đoán]?"),
    ("BT", r"^Is the lesion located in the (.+)\?$", "Is the lesion located in the [xương]?"),
    ("BT", r"^The patient is an? (\d+-year-old \w+)\. What is the most likely diagnosis\?$",
     "The patient is a/an [tuổi]-year-old [giới]. What is the most likely diagnosis?"),
]


def template(q, src):
    for s, rx, tpl in PATTERNS:
        if s in ("*", src):
            m = re.match(rx, q)
            if m:
                return tpl, m.group(1)
    return q, None


# Thông tin mô tả từng mẫu, viết tay từ fracatlas_vqa.py / make_btxrd_vqa.py.
# (mã, họ VI, họ EN, dịch nghĩa, điều kiện sinh, endpoint, điểm cần chú ý)
META = {
    ("FA", "Is there a fracture in this X-ray?"): (
        "FA-01", "Có gãy xương (câu chuẩn)", "Fracture presence (canonical)", "Có gãy xương trên phim X-quang này không?",
        "Bắt buộc: mọi ảnh đều có đúng 1 câu này. Đáp án = cờ fractured của FracAtlas.", "Có (endpoint gãy xương)",
        "Câu endpoint chính của luận văn. Đáp án lấy nguyên nhãn gãy của FracAtlas (ảnh có dụng cụ kim loại gần như luôn được gán gãy)."),
    ("FA", "Is this an X-ray of the [vùng]?"): (
        "FA-02", "Vùng cơ thể (có/không)", "Body region (yes/no)", "Đây có phải phim X-quang [vùng] không?",
        "Tùy chọn (câu đóng). Biến thể 'yes' dùng đúng vùng của ảnh (có thể ghép nhiều vùng, vd 'hand and leg'); biến thể 'no' dùng 1 vùng ngẫu nhiên không có trong ảnh.", "Không",
        "Vùng ghép ('hand and leg', 'leg and hip'…) là cách ghi của bộ sinh, không phải thuật ngữ lâm sàng. Bộ cân bằng yes/no toàn cục nên tỉ lệ yes của mẫu này không 50%."),
    ("FA", "Is the [vùng] fractured?"): (
        "FA-03", "Vùng có gãy (có/không)", "Region fractured (yes/no)", "[Vùng] có bị gãy không?",
        "Tùy chọn. Biến thể đúng vùng: đáp án = nhãn gãy của cả ảnh. Biến thể vùng sai (vùng không có trên ảnh): đáp án luôn 'no'.", "Không",
        "Biến thể vùng sai hỏi gãy ở vùng không có trên phim, đáp án 'no' về mặt lâm sàng là 'không đánh giá được'. Nhãn gãy là theo ảnh, không theo từng vùng khi ảnh có nhiều vùng."),
    ("FA", "Is there any orthopedic hardware or implant visible?"): (
        "FA-04", "Dụng cụ kim loại (có/không)", "Hardware (yes/no)", "Có thấy dụng cụ chỉnh hình hoặc vật cấy ghép không?",
        "Tùy chọn. Đáp án = cờ hardware của FracAtlas (chỉ cấp ảnh, không có hộp, không có loại dụng cụ).", "Không",
        "Rất ít đáp án 'yes' (xem cột phân bố đáp án); 98% ảnh có dụng cụ kim loại được gán gãy, nên đây là lối tắt cho câu gãy xương. Giữ trong bộ dữ liệu, nhưng không học/đo được một cách tin cậy."),
    ("FA", "Are there multiple fractures?"): (
        "FA-05", "Nhiều ổ gãy (có/không)", "Multiple fractures (yes/no)", "Có nhiều ổ gãy không?",
        "Tùy chọn, chỉ ở ảnh có gãy. 'yes' khi số ổ gãy > 1 (số ổ = max(fracture_count, số hộp)).", "Không",
        "Chỉ hỏi ở ảnh có gãy, nên câu hỏi tự ngầm báo có gãy. Số ổ suy từ số hộp chú thích."),
    ("FA", "Is this a/an [tư thế] view X-ray?"): (
        "FA-06", "Tư thế chụp (có/không)", "View (yes/no)", "Đây có phải phim chụp tư thế [thẳng/nghiêng/chếch] không?",
        "Tùy chọn. 'yes': một tư thế có trong metadata của ảnh; 'no': một tư thế không có.", "Không",
        "Bộ cân bằng toàn cục làm mẫu 'frontal' gần như luôn 'yes' (lối tắt theo mẫu câu). Tư thế lấy từ metadata FracAtlas, chưa được bác sĩ kiểm."),
    ("FA", "Does this image contain more than one scan?"): (
        "FA-07", "Nhiều phim trong một ảnh (có/không)", "Multiple scans (yes/no)", "Ảnh này có ghép nhiều phim chụp không?",
        "Tùy chọn. Đáp án = cờ multiscan của FracAtlas.", "Không", "Câu về bố cục ảnh, không phải câu lâm sàng."),
    ("FA", "Which body region is shown in this X-ray?"): (
        "FA-08", "Vùng cơ thể (mở)", "Body region (open)", "Phim X-quang này chụp vùng nào?",
        "Câu mở; mỗi ảnh có câu này hoặc câu mô tả (50/50) và thêm 0–2 câu mở khác. Đáp án = các vùng trong metadata, ghép bằng 'and'.", "Không",
        "Chỉ 4 vùng thô (hand, leg, hip, shoulder); không có tên xương cụ thể."),
    ("FA", "What abnormality is seen in this X-ray?"): (
        "FA-09", "Bất thường (mở)", "Abnormality (open)", "Thấy bất thường gì trên phim?",
        "Câu mở tùy chọn. Đáp án chỉ có 'fracture' hoặc 'no abnormality'.", "Không",
        "Ảnh không gãy được gán 'no abnormality' dù có thể có bất thường khác (dụng cụ kim loại, thoái hóa…)."),
    ("FA", "What type of imaging is this?"): (
        "FA-10", "Phương thức chụp (mở)", "Modality (open)", "Đây là loại hình ảnh gì?",
        "Câu mở tùy chọn. Đáp án luôn là 'x-ray'.", "Không", "Đáp án hằng số: không mang thông tin lâm sàng."),
    ("FA", "How many fracture sites are visible?"): (
        "FA-11", "Số ổ gãy (mở)", "Fracture count (open)", "Thấy bao nhiêu ổ gãy?",
        "Câu mở tùy chọn. Ảnh không gãy: 'zero'; ảnh gãy: số ổ viết bằng chữ.", "Không",
        "Số ổ suy từ số hộp chú thích, có thể khác cách đếm ổ gãy lâm sàng."),
    ("FA", "Where is the fracture located?"): (
        "FA-12", "Vị trí gãy (mở)", "Fracture location (open)", "Ổ gãy nằm ở đâu?",
        "Câu mở tùy chọn, chỉ ở ảnh gãy có hộp. Đáp án = ô lưới 3×3 của tâm hộp trên ảnh + 'of the [vùng]'.", "Không",
        "Vị trí là ô lưới trên ẢNH (upper-left…), không phải vị trí giải phẫu; 'left/right' là trái/phải của ảnh, không phải bên bệnh nhân."),
    ("FA", "Describe the finding."): (
        "FA-13", "Mô tả (mở)", "Description (open)", "Mô tả dấu hiệu thấy được.",
        "Câu mở; ghép tự động từ số ổ gãy, vùng và vị trí lưới.", "Không",
        "Câu mô tả theo khuôn, không phải mô tả X-quang của bác sĩ; kế thừa các hạn chế của vị trí lưới và số ổ."),
    ("BT", "Is there a bone tumor in this X-ray?"): (
        "BT-01", "Có u xương (câu chuẩn)", "Tumor presence (canonical)", "Có u xương trên phim X-quang này không?",
        "Bắt buộc: mọi ảnh có 1 câu này. Đáp án = cờ tumor của BTXRD.", "Có (endpoint có u)", "Endpoint chính phía BTXRD."),
    ("BT", "Is the bone lesion malignant?"): (
        "BT-02", "Ác tính (có/không)", "Malignancy (yes/no)", "Tổn thương xương có ác tính không?",
        "Bắt buộc ở ảnh có u. Đáp án = cờ malignant của BTXRD.", "Có (endpoint lành/ác)",
        "Chỉ hỏi ở ảnh có u (câu hỏi ngầm báo có tổn thương)."),
    ("BT", "Is the bone lesion benign?"): (
        "BT-03", "Lành tính (có/không)", "Benign (yes/no)", "Tổn thương xương có lành tính không?",
        "Tùy chọn ở ảnh có u; đáp án là phần bù của câu ác tính.", "Không", "Trùng thông tin với BT-02 (đảo đáp án)."),
    ("BT", "Is the diagnosis [chẩn đoán]?"): (
        "BT-04", "Chẩn đoán (có/không)", "Diagnosis (yes/no)", "Chẩn đoán có phải là [bệnh] không?",
        "Tùy chọn ở ảnh u có đúng 1 phân nhóm. 'yes': đúng phân nhóm (chỉ 7 phân nhóm có tên); 'no': phân nhóm khác rút theo tần suất train. U xương sụn và đa u xương sụn không làm phương án sai của nhau.", "Không",
        "Hai nhóm 'other benign/malignant bone tumor' không bao giờ có biến thể 'yes'. Tên bệnh theo nhãn BTXRD."),
    ("BT", "Is the lesion located in the [xương]?"): (
        "BT-05", "Vị trí xương (có/không)", "Lesion bone (yes/no)", "Tổn thương có nằm ở [xương] không?",
        "Tùy chọn ở ảnh u có ghi xương. 'yes': một xương trong metadata; 'no': xương khác rút theo tần suất train.", "Không",
        "Tên xương chỉ có ở ảnh u (BTXRD không ghi xương cho ảnh bình thường), nên không hỏi ở ảnh bình thường."),
    ("BT", "Are there multiple bone lesions?"): (
        "BT-06", "Nhiều tổn thương (có/không)", "Multiple lesions (yes/no)", "Có nhiều tổn thương xương không?",
        "Tùy chọn ở ảnh u có hộp. 'yes' khi số hộp > 1.", "Không", "Số tổn thương suy từ số hộp chú thích."),
    ("BT", "Is this an X-ray of the [vùng chi]?"): (
        "BT-07", "Vùng chi (có/không)", "Body region (yes/no)", "Đây có phải phim X-quang [chi trên/chi dưới/khung chậu] không?",
        "Tùy chọn. Cân bằng yes/no riêng cho mẫu này; vùng sai rút theo tần suất train.", "Không", "Chỉ 3 vùng thô."),
    ("BT", "Is this a/an [tư thế] view X-ray?"): (
        "BT-08", "Tư thế chụp (có/không)", "View (yes/no)", "Đây có phải phim chụp tư thế [thẳng/nghiêng/chếch] không?",
        "Tùy chọn. Cân bằng yes/no riêng cho mẫu này.", "Không", "Tư thế theo metadata BTXRD."),
    ("BT", "Which body region is shown in this X-ray?"): (
        "BT-09", "Vùng chi (mở)", "Body region (open)", "Phim X-quang này chụp vùng nào?",
        "Câu mở tùy chọn. Đáp án: upper limb / lower limb / pelvis.", "Không", ""),
    ("BT", "What abnormality is seen in this X-ray?"): (
        "BT-10", "Bất thường (mở)", "Abnormality (open)", "Thấy bất thường gì trên phim?",
        "Câu mở tùy chọn. Đáp án chỉ có 'bone tumor' hoặc 'no abnormality'.", "Không",
        "Ảnh bình thường của BTXRD được gán 'no abnormality'."),
    ("BT", "What type of imaging is this?"): (
        "BT-11", "Phương thức chụp (mở)", "Modality (open)", "Đây là loại hình ảnh gì?",
        "Câu mở tùy chọn. Đáp án luôn là 'x-ray'.", "Không", "Đáp án hằng số."),
    ("BT", "How many bone lesions are visible?"): (
        "BT-12", "Số tổn thương (mở)", "Lesion count (open)", "Thấy bao nhiêu tổn thương xương?",
        "Câu mở tùy chọn. Ảnh bình thường: 'zero'; ảnh u: số hộp viết bằng chữ.", "Không",
        "Số tổn thương suy từ số hộp. Bộ đổi số ra chữ chỉ đến 'six', nên ảnh có trên 6 hộp nhận đáp án bằng chữ số (vd '7', '9'): định dạng đáp án không thống nhất."),
    ("BT", "Describe the finding."): (
        "BT-13", "Mô tả (mở)", "Description (open)", "Mô tả dấu hiệu thấy được.",
        "Câu mở; ghép từ chẩn đoán (hoặc lành/ác), vị trí xương/khớp và ô lưới.", "Không",
        "Mô tả theo khuôn; vị trí lưới là trên ảnh, không phải giải phẫu."),
    ("BT", "What is the most likely diagnosis?"): (
        "BT-14", "Chẩn đoán (mở)", "Diagnosis (open)", "Chẩn đoán khả dĩ nhất là gì?",
        "Bắt buộc ở ảnh u có đúng 1 phân nhóm (9 đáp án). Ảnh có 2 phân nhóm không có câu này.", "Có (endpoint chẩn đoán)",
        "Chẩn đoán chỉ từ phim, chưa có lâm sàng/giải phẫu bệnh trong câu hỏi; vài lớp hiếm có rất ít ảnh."),
    ("BT", "The patient is a/an [tuổi]-year-old [giới]. What is the most likely diagnosis?"): (
        "BT-15", "Chẩn đoán kèm tuổi, giới (mở)", "Diagnosis with clinical context (open)",
        "Bệnh nhân [nam/nữ] [tuổi] tuổi. Chẩn đoán khả dĩ nhất là gì?",
        "Câu mở tùy chọn ở ảnh u có chẩn đoán và đủ tuổi, giới; clinical_context = true.", "Không (endpoint dùng câu không kèm thông tin)",
        "Tuổi, giới lấy từ metadata BTXRD. Có thể lọc bỏ bằng trường clinical_context."),
    ("BT", "Is the bone lesion benign or malignant?"): (
        "BT-16", "Lành hay ác (mở)", "Benign or malignant (open)", "Tổn thương lành tính hay ác tính?",
        "Câu mở tùy chọn ở ảnh u.", "Không", "Trùng thông tin với BT-02/BT-03."),
    ("BT", "Which bone or joint is affected by the lesion?"): (
        "BT-17", "Xương/khớp tổn thương (mở)", "Lesion site (open)", "Tổn thương ở xương hoặc khớp nào?",
        "Câu mở tùy chọn ở ảnh u có ghi xương/khớp. Đáp án ghép các xương và khớp trong metadata.", "Không",
        "Xương/khớp theo metadata BTXRD (tên thô: 'hip bone', 'knee joint'…)."),
    ("BT", "Where is the lesion located?"): (
        "BT-18", "Vị trí tổn thương trên ảnh (mở)", "Lesion position (open)", "Tổn thương nằm ở đâu?",
        "Câu mở tùy chọn ở ảnh u có hộp. Đáp án = ô lưới 3×3 + 'of the [xương/khớp]'.", "Không",
        "Vị trí là ô lưới trên ẢNH, không phải vị trí giải phẫu; trái/phải là của ảnh."),
}

PKG_RULES = [
    ("Chẩn đoán", r"diagnosis"), ("Phương thức chụp", r"^What type of imaging"), ("Mô tả", r"^Describe the finding"),
    ("Đếm", r"^How many|^Are there multiple"), ("Vị trí tổn thương", r"^Where is the|^Which bone or joint|^Is the lesion located"),
    ("Tính chất tổn thương", r"malignant|benign"),
    ("Phát hiện bất thường", r"^Is there a fracture|^Is there a bone tumor|^Is the .* fractured\?|^What abnormality"),
    ("Dụng cụ kim loại", r"hardware|implant"), ("Tư thế và bố cục chụp", r"view X-ray|more than one scan"),
    ("Vùng giải phẫu", r"^Is this an X-ray of the|^Which body region")]


def pkg_cat(q):
    return next(c for c, rx in PKG_RULES if re.search(rx, q))


def tkey(r, src):
    return (src, template(r["question"], src)[0])


for rows, src in ((raw, "FA"), (fa_final, "FA"), (bt_all, "BT")):
    for r in rows:
        assert tkey(r, src) in META, (src, r["question"])
for r in pkg_all[:2000] + bt_pkg["test"][:2000]:  # nhóm 10 loại của gói trùng với quy tắc
    assert r["category"] == pkg_cat(r["question"])

ORDER = sorted(META, key=lambda k: (k[0] != "FA", META[k][0]))

# ---------------------------------------------------------------- đếm
def by_t(rows, src):
    d = defaultdict(list)
    for r in rows:
        d[tkey(r, src)].append(r)
    return d


T_raw, T_fin, T_bt = by_t(raw, "FA"), by_t(fa_final, "FA"), by_t(bt_all, "BT")
T_rm = by_t([r for r in raw if r["image_id"] in excluded], "FA")


def vn(n):
    return f"{n:,}".replace(",", ".")


def answers_text(rows, limit=8):
    c = Counter(r["answer"] for r in rows)
    parts = [f"{a} ({vn(n)})" for a, n in c.most_common(limit)]
    if len(c) > limit:
        parts.append(f"… và {len(c) - limit} đáp án khác")
    return " · ".join(parts), len(c)


def slots_text(rows, src, limit=12):
    c = Counter(template(r["question"], src)[1] for r in rows)
    c.pop(None, None)
    if not c:
        return "—"
    parts = [f"{v} ({vn(n)})" for v, n in c.most_common(limit)]
    if len(c) > limit:
        parts.append(f"… và {len(c) - limit} giá trị khác")
    return " · ".join(parts)


def yes_rate(rows):
    if rows[0]["answer_type"] != "CLOSED":
        return None
    return sum(r["answer"] == "yes" for r in rows) / len(rows)


def imgs(rows):
    return len({r["image_id"] for r in rows})


overview = []
for k in ORDER:
    src, tpl = k
    code, fam_vi, fam_en, dich, cond, endpoint, note = META[k]
    if src == "FA":
        fin, rw, rm = T_fin.get(k, []), T_raw.get(k, []), T_rm.get(k, [])
        f0 = {role: [r for r in cv[0][role] if tkey(r, "FA") == k] for role in ROLES}
        ans, nans = answers_text(fin)
        hw_extra = ""
        if code == "FA-04":
            per = []
            for f in range(5):
                rows = [r for r in cv[f]["train"] if tkey(r, "FA") == k]
                per.append(f"fold {f}: {sum(r['answer'] == 'yes' for r in rows)}/{len(rows)}")
            hw_extra = " Số câu 'yes' ở train từng fold: " + "; ".join(per) + "."
            himg = {r["image_id"]: r for r in fa_final if r["hardware"] == 1}
            hw_extra += (f" Sau lọc: {len(himg)} ảnh có dụng cụ kim loại, {sum(r['fractured'] for r in himg.values())} ảnh "
                         f"trong số đó được gán gãy.")
        if code == "FA-06":
            per = []
            for v in ("frontal", "lateral", "oblique"):
                rows = [r for r in fin if template(r["question"], "FA")[1] == v]
                per.append(f"{v}: {sum(r['answer'] == 'yes' for r in rows)}/{len(rows)} 'yes'")
            hw_extra = " Sau lọc theo từng tư thế: " + "; ".join(per) + "."
        overview.append(dict(
            code=code, src="FracAtlas", cat=pkg_cat(fin[0]["question"]), fam_vi=fam_vi, fam_en=fam_en, tpl=tpl, dich=dich,
            slots=slots_text(fin, "FA"), kind="Đóng (yes/no)" if fin[0]["answer_type"] == "CLOSED" else "Mở",
            endpoint=endpoint, cond=cond, ans=ans, nans=nans,
            raw_q=len(rw), raw_i=imgs(rw), rm_q=len(rm), rm_i=imgs(rm), fin_q=len(fin), fin_i=imgs(fin),
            tr=len(f0["train"]), va=len(f0["model_val"]), ca=len(f0["calibration"]), te=len(f0["test"]), te23=None,
            pooled=len(fin), yes=yes_rate(fin),
            status="Giữ" + (" (có cảnh báo)" if code in ("FA-04", "FA-06", "FA-10", "FA-12") else ""),
            note=note + hw_extra))
    else:
        rows = T_bt[k]
        by_role = Counter(r["role_src"] for r in rows)
        ext = [r for r in rows if r["role_src"] == "external"]
        ans, nans = answers_text(rows)
        overview.append(dict(
            code=code, src="BTXRD", cat=pkg_cat(rows[0]["question"]), fam_vi=fam_vi, fam_en=fam_en, tpl=tpl, dich=dich,
            slots=slots_text(rows, "BT"), kind="Đóng (yes/no)" if rows[0]["answer_type"] == "CLOSED" else "Mở",
            endpoint=endpoint, cond=cond, ans=ans, nans=nans,
            raw_q=len(rows), raw_i=imgs(rows), rm_q=0, rm_i=0, fin_q=len(rows), fin_i=imgs(rows),
            tr=by_role["train"], va=by_role["val"], ca=None, te=by_role["test"], te23=by_role["external"],
            pooled=by_role["test"] + by_role["external"], yes=yes_rate(rows),
            status="Giữ" + (" (có cảnh báo)" if code in ("BT-11",) else ""), note=note))

# ---------------------------------------------------------------- định dạng chung
FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_DOC = PatternFill("solid", fgColor="C55A11")
DOC_FILL = PatternFill("solid", fgColor="FFF2CC")
FA_FILL = PatternFill("solid", fgColor="EAF1FB")
BT_FILL = PatternFill("solid", fgColor="EEF7EE")
WARN_FILL = PatternFill("solid", fgColor="FCE4E4")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)
NUM = "#,##0"


def header(ws, row, cols, doc_cols=()):
    for j, (name, width) in enumerate(cols, 1):
        c = ws.cell(row=row, column=j, value=name)
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = HDR_DOC if name in doc_cols else HDR_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[row].height = 48


def put(ws, row, col, value, fmt=None, fill=None, align=WRAP, bold=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name=FONT, size=10, bold=bold)
    c.alignment = align
    c.border = BORDER
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    return c


wb = Workbook()
DOC_COLS = ("Duyệt (Đồng ý / Sửa / Loại)", "Đề xuất sửa câu hỏi", "Đề xuất sửa đáp án", "Ghi chú của bác sĩ")

# ---------------------------------------------------------------- sheet 1: tổng quan
ws1 = wb.active
ws1.title = "1. Tổng quan"
cols1 = [("STT", 5), ("Mã loại", 8), ("Nguồn dữ liệu", 11), ("Nhóm câu hỏi (10 nhóm của gói dữ liệu)", 16),
         ("Loại câu hỏi (họ)", 22), ("Tên gốc (EN)", 20), ("Mẫu câu hỏi (template)\n[…] = phần thay đổi", 34),
         ("Dịch nghĩa tiếng Việt", 30), ("Giá trị thay vào […] (số câu, sau lọc)", 30), ("Dạng câu", 10),
         ("Câu endpoint?", 13), ("Điều kiện sinh câu hỏi (theo script)", 42), ("Các đáp án có thể có (số câu, sau lọc)", 42),
         ("Số đáp án khác nhau", 9), ("GĐ1 Sinh thô: số câu", 10), ("GĐ1: số ảnh", 9),
         ("GĐ2 Bị loại: số câu", 9), ("GĐ2: số ảnh bị loại", 9), ("GĐ3 Sau lọc: số câu", 10), ("GĐ3: số ảnh", 9),
         ("Train\n(FA: fold 0; BT: TT1)", 10), ("Val / model_val\n(FA: fold 0; BT: TT1)", 11),
         ("Calibration\n(FA: fold 0)", 10), ("Test\n(FA: fold 0; BT: TT1)", 10), ("Test TT2–3\n(chỉ BTXRD)", 10),
         ("Test gộp\n(FA: 5 fold; BT: 3 trung tâm)", 12), ("Tỉ lệ đáp án 'yes' (sau lọc)", 10),
         ("Kiểm tra: thô − loại = sau lọc", 11), ("Trạng thái", 12), ("Điểm cần bác sĩ chú ý / lý do", 52)] + \
        [(DOC_COLS[0], 14), (DOC_COLS[1], 34), (DOC_COLS[2], 34), (DOC_COLS[3], 34)]
header(ws1, 1, cols1, DOC_COLS)
for i, o in enumerate(overview, 2):
    fill = FA_FILL if o["src"] == "FracAtlas" else BT_FILL
    vals = [i - 1, o["code"], o["src"], o["cat"], o["fam_vi"], o["fam_en"], o["tpl"], o["dich"], o["slots"], o["kind"],
            o["endpoint"], o["cond"], o["ans"], o["nans"], o["raw_q"], o["raw_i"], o["rm_q"], o["rm_i"], o["fin_q"], o["fin_i"],
            o["tr"], o["va"], o["ca"], o["te"], o["te23"], o["pooled"], o["yes"]]
    for j, v in enumerate(vals, 1):
        fmt = "0.0%" if j == 27 else (NUM if j >= 14 else None)
        put(ws1, i, j, "—" if v is None else v, fmt=fmt, fill=fill if j <= 3 else None,
            align=CENTER if j in (1, 2, 3, 10, 11) or j >= 14 else WRAP, bold=(j == 2))
    put(ws1, i, 28, f'=IF(O{i}-Q{i}=S{i},"Khớp","LỆCH")', align=CENTER)
    put(ws1, i, 29, o["status"], align=CENTER, fill=WARN_FILL if "cảnh báo" in o["status"] else None)
    put(ws1, i, 30, o["note"])
    for j in range(31, 35):
        put(ws1, i, j, None, fill=DOC_FILL)
    ws1.row_dimensions[i].height = 120
last1 = len(overview) + 1
ws1.freeze_panes = "C2"
ws1.auto_filter.ref = f"A1:{get_column_letter(len(cols1))}{last1}"
dv = DataValidation(type="list", formula1='"Đồng ý,Sửa,Loại"', allow_blank=True, showErrorMessage=True,
                    errorTitle="Giá trị không hợp lệ", error="Chọn Đồng ý, Sửa hoặc Loại.",
                    promptTitle="Duyệt", prompt="Chọn Đồng ý / Sửa / Loại", showInputMessage=True)
ws1.add_data_validation(dv)
dv.add(f"AE2:AE{last1}")
ws1.cell(row=1, column=19).comment = Comment(
    "GĐ3 = câu còn lại sau khi loại 70 ảnh FracAtlas; với FracAtlas bằng tổng 5 tập test (mỗi ảnh nằm trong test của đúng 1 fold). "
    "BTXRD không có bước lọc.", "BoneVQA")
ws1.cell(row=1, column=21).comment = Comment(
    "FracAtlas: số câu ở fold 0 (các fold khác ở sheet 4). BTXRD: trung tâm 1, chia theo nhóm bệnh nhân giả định.", "BoneVQA")

# ---------------------------------------------------------------- sheet 2: ví dụ
ws2 = wb.create_sheet("2. Ví dụ")
cols2 = [("Mã loại", 8), ("Nguồn", 10), ("Loại câu hỏi", 22), ("Mẫu câu hỏi", 32), ("Câu hỏi cụ thể", 40), ("Đáp án", 30),
         ("Dạng", 8), ("Tên ảnh (đường dẫn trong bộ gốc)", 32), ("Mã ảnh", 14), ("Vai trò / fold", 16),
         ("Nhãn gốc của ảnh (dùng để sinh đáp án)", 52),
         ("Đáp án đúng với ảnh? (Đúng / Sai / Không chắc)", 14), ("Ghi chú của bác sĩ về ví dụ", 40)]
header(ws2, 1, cols2, ("Đáp án đúng với ảnh? (Đúng / Sai / Không chắc)", "Ghi chú của bác sĩ về ví dụ"))
rng = random.Random(20261216)


def pick_examples(rows, n=5):
    by_ans = defaultdict(list)
    for r in rows:
        by_ans[r["answer"]].append(r)
    chosen = []
    for a in sorted(by_ans, key=lambda a: -len(by_ans[a]))[:3]:
        chosen.append(rng.choice(by_ans[a]))
    pool = [r for r in rows if r not in chosen]
    rng.shuffle(pool)
    seen = {r["image_id"] for r in chosen}
    for r in pool:
        if len(chosen) >= n:
            break
        if r["image_id"] not in seen:
            chosen.append(r)
            seen.add(r["image_id"])
    return chosen


def labels_fa(r):
    return (f"gãy={r['fractured']}; dụng cụ kim loại={r['hardware']}; số ổ gãy={r['fracture_count']}; "
            f"vùng={r['region']}; tư thế={', '.join(r['views']) or '—'}")


def labels_bt(r):
    s = f"u={r['tumor']}; trung tâm={r['center']}; vùng chi={r['region']}; tư thế={', '.join(r['views']) or '—'}"
    if r["tumor"]:
        s += (f"; ác tính={r['malignant']}; chẩn đoán={r['diagnosis'] or '— (≥2 phân nhóm)'}; "
              f"xương={', '.join(r['bones']) or '—'}; khớp={', '.join(r['joints']) or '—'}; số hộp={len(r['boxes'] or [])}")
    s += f"; tuổi={r['age']}; giới={r['gender']}"
    return s


ROLE_VI = {"train": "train", "val": "val", "test": "test (TT1)", "external": "test (TT2–3)"}
row = 2
n_examples = 0
for k in ORDER:
    src, tpl = k
    code, fam_vi = META[k][0], META[k][1]
    rows = T_fin[k] if src == "FA" else T_bt[k]
    for r in pick_examples(rows):
        if src == "FA":
            role = f"test fold {r['fold']}"
            lab = labels_fa(r)
        else:
            role = ROLE_VI[r["role_src"]]
            lab = labels_bt(r)
        fill = FA_FILL if src == "FA" else BT_FILL
        vals = [code, "FracAtlas" if src == "FA" else "BTXRD", fam_vi, tpl, r["question"], r["answer"],
                "Đóng" if r["answer_type"] == "CLOSED" else "Mở", r["image"], r["image_id"], role, lab]
        for j, v in enumerate(vals, 1):
            put(ws2, row, j, v, fill=fill if j <= 2 else None, align=CENTER if j in (1, 2, 7) else WRAP, bold=(j == 1))
        put(ws2, row, 12, None, fill=DOC_FILL)
        put(ws2, row, 13, None, fill=DOC_FILL)
        row += 1
        n_examples += 1
ws2.freeze_panes = "B2"
ws2.auto_filter.ref = f"A1:M{row - 1}"
dv2 = DataValidation(type="list", formula1='"Đúng,Sai,Không chắc"', allow_blank=True, showErrorMessage=True,
                     error="Chọn Đúng, Sai hoặc Không chắc.")
ws2.add_data_validation(dv2)
dv2.add(f"L2:L{row - 1}")

# ---------------------------------------------------------------- sheet 3: quy trình
ws3 = wb.create_sheet("3. Quy trình lọc")
cols3 = [("Bước", 6), ("Nguồn", 10), ("Giai đoạn", 26), ("Mô tả (đã đối chiếu với script và file)", 70),
         ("Số ảnh vào", 10), ("Số câu vào", 10), ("Số ảnh bị loại", 10), ("Số câu bị loại", 10),
         ("Số ảnh còn lại", 10), ("Số câu còn lại", 10), ("Kiểm tra", 9), ("Lý do loại", 40), ("Script / file nguồn", 48)]
header(ws3, 1, cols3)
fa_imgs_raw, fa_q_raw = imgs(raw), len(raw)
rm_rows = [r for r in raw if r["image_id"] in excluded]
reason_cnt = Counter(excl_reason[i][0] for i in excluded)
reason_q = Counter(excl_reason[r["image_id"]][0] for r in rm_rows)
split_txt = ", ".join(f"{s} {vn(imgs(rows))} ảnh / {vn(len(rows))} câu" for s, rows in raw_split.items())
f0_txt = ", ".join(f"{role} {vn(imgs(cv[0][role]))} / {vn(len(cv[0][role]))}" for role in ROLES)
inter = {}
for name in ("fracatlas_audit_filtered_v3", "fracatlas_strict_development_v3"):
    rows = [r for role in ROLES for r in load(ROOT / f".evaluation_runtime/data/{name}/vqa_{role}.json")]
    inter[name] = (imgs(rows), len(rows))
bt_gen = {s: (imgs(rows), len(rows)) for s, rows in bt.items()}
bt_img, bt_q = imgs(bt_all), len(bt_all)
ctx = sum(bool(r.get("clinical_context")) for r in bt_all)
two_sub = bt_stats["images_with_two_subtypes_no_diagnosis_question"]

steps = [
    (1, "FracAtlas", "Sinh thô (chưa lọc)",
     "Đọc dataset.csv + chú thích COCO của FracAtlas (4.083 ảnh). Mỗi ảnh: 1 câu bắt buộc 'Is there a fracture in this X-ray?', "
     "1–2 câu đóng tùy chọn (chọn bằng bộ cân bằng yes/no toàn cục) và 1–3 câu mở (luôn có câu vùng cơ thể hoặc câu mô tả). "
     f"Hạt giống 42. Phép chia ban đầu 70/15/15 theo nhãn gãy: {split_txt}. "
     "Ở bước sinh không có câu nào bị bỏ: câu nào không áp dụng cho ảnh (vd câu vị trí gãy ở ảnh không gãy) thì đơn giản là không được sinh.",
     None, None, None, None, fa_imgs_raw, fa_q_raw, None, "—",
     "refactor_v2/src/data/fracatlas_vqa.py (bản sao: gói 14/12 scripts/fracatlas_vqa.py) → data/BONE_VQA\\BaoYen_work\\data\\fracatlas\\vqa_{train,val,test}.json"),
    (2, "FracAtlas", "Gom nhóm ảnh trùng/gần trùng (component)",
     "Chia lại các câu thô theo nhóm ảnh (component) để ảnh trùng/gần trùng không nằm ở hai tập khác nhau. "
     "Đã đối chiếu: tập câu hỏi giữ nguyên từng dòng so với bước 1 (cùng 18.318 câu).",
     fa_imgs_raw, fa_q_raw, 0, 0, fa_imgs_raw, fa_q_raw, None, "Không loại câu nào",
     ".evaluation_runtime/data/fracatlas_component_clean/ (và fracatlas_content/, cùng nội dung)"),
    (3, "FracAtlas", "Loại ảnh lỗi / nhãn mâu thuẫn",
     f"Loại {len(excluded)} ảnh (toàn bộ câu của chúng): {reason_cnt['Lỗi giải mã ảnh']} ảnh lỗi giải mã "
     f"({reason_q['Lỗi giải mã ảnh']} câu); {reason_cnt['Ảnh trùng, nhãn mâu thuẫn']} ảnh trùng điểm ảnh nhưng nhãn gãy ngược nhau "
     f"({reason_q['Ảnh trùng, nhãn mâu thuẫn']} câu); {reason_cnt['Cùng nhóm ảnh với ảnh bị loại']} ảnh cùng nhóm với ảnh bị loại "
     f"({reason_q['Cùng nhóm ảnh với ảnh bị loại']} câu). Danh sách ở sheet 5. "
     "Đã đối chiếu: mọi câu bị mất đều thuộc 70 ảnh này; không có câu nào bị loại vì loại câu hỏi.",
     fa_imgs_raw, fa_q_raw, len(excluded), len(rm_rows), fa_imgs_raw - len(excluded), fa_q_raw - len(rm_rows), None,
     "Ảnh không giải mã được; ảnh trùng có nhãn mâu thuẫn; ảnh cùng nhóm với các ảnh đó",
     "refactor_v2/scripts/seal_fracatlas_components_v3.py; refactor_v2/reports/strict_decoder_quarantine_impact_v3.json"),
    (4, "FracAtlas", "Chia 5 fold theo nhóm ảnh",
     "Chia các nhóm ảnh còn lại thành 5 fold, phân tầng theo nhãn gãy (seed 20261017). Mỗi fold có 4 vai trò: train, model_val, "
     f"calibration, test; mỗi ảnh nằm trong test của đúng 1 fold. Fold 0 (ảnh / câu): {f0_txt}. "
     f"Test gộp 5 fold = {vn(len(fa_final))} câu / {vn(imgs(fa_final))} ảnh.",
     fa_imgs_raw - len(excluded), fa_q_raw - len(rm_rows), 0, 0, imgs(fa_final), len(fa_final), None, "Không loại câu nào",
     ".evaluation_runtime/data/fracatlas_component_cv_v3/fold_{0..4}/vqa_{role}.json + manifest.json"),
    (5, "FracAtlas", "Lọc theo loại câu hỏi",
     "KHÔNG có bước loại câu hỏi theo loại. Cả 13 mẫu câu (kể cả câu dụng cụ kim loại, câu phương thức chụp có đáp án hằng số) "
     "đều được giữ nguyên. Các vấn đề của từng mẫu được ghi ở cột 'Điểm cần bác sĩ chú ý' (sheet 1) để bác sĩ quyết định. "
     "Việc 'chỉ dùng ảnh + câu hỏi' của hệ thống mới là ràng buộc về ĐẦU VÀO mô hình (không đưa nhãn/metadata vào), không phải bước lọc câu hỏi.",
     imgs(fa_final), len(fa_final), 0, 0, imgs(fa_final), len(fa_final), None, "—", "—"),
    (6, "FracAtlas", "Đóng gói 14/12/2026",
     "Bỏ hộp và đa giác chú thích, thêm trường category (10 nhóm). Đã đối chiếu: trùng từng dòng với bước 4 ở cả 5 fold × 4 vai trò.",
     imgs(fa_final), len(fa_final), 0, 0, imgs(pkg_all), len(pkg_all), None, "Không loại câu nào",
     "output/bonevqa_qa_dataset_20261214/BoneVQA_QA_dataset/fracatlas_vqa/ (scripts/build_package.py)"),
    ("(tham khảo)", "FracAtlas", "Phiên bản trung gian không dùng cho kết quả cuối",
     f"fracatlas_audit_filtered_v3: {vn(inter['fracatlas_audit_filtered_v3'][0])} ảnh / {vn(inter['fracatlas_audit_filtered_v3'][1])} câu (chỉ loại ảnh nhãn mâu thuẫn); "
     f"fracatlas_strict_development_v3: {vn(inter['fracatlas_strict_development_v3'][0])} ảnh / {vn(inter['fracatlas_strict_development_v3'][1])} câu "
     "(loại thêm ảnh lỗi giải mã). Cả hai là bản chia 1 lần, đã được thay bằng 5 fold ở bước 4.",
     None, None, None, None, None, None, None, "—", ".evaluation_runtime/data/fracatlas_{audit_filtered,strict_development}_v3/"),
    (1, "BTXRD", "Sinh câu hỏi u xương",
     f"Đọc dataset.xlsx + chú thích BTXRD ({vn(bt_img)} ảnh). Mỗi ảnh: câu bắt buộc 'Is there a bone tumor in this X-ray?'; ảnh u thêm "
     "'Is the bone lesion malignant?' và (nếu có đúng 1 phân nhóm) 'What is the most likely diagnosis?'; 1–2 câu đóng tùy chọn "
     "(cân bằng yes/no riêng từng mẫu) và 1–3 câu mở. Hạt giống 20261116. Quy tắc loại ngay khi sinh (không sinh, không phải xóa sau): "
     f"ảnh có 2 phân nhóm không có câu chẩn đoán ({len(two_sub)} ảnh: {', '.join(two_sub)}); ảnh bình thường không có câu nào nêu tên xương/khớp "
     "(BTXRD chỉ ghi xương ở ảnh u); không sinh câu gãy xương / dụng cụ kim loại (BTXRD không có nhãn này). "
     f"{vn(ctx)} câu có kèm tuổi, giới (clinical_context).",
     None, None, None, None, bt_img, bt_q, None, "—",
     "yolo_pilot/code/make_btxrd_vqa.py → yolo_pilot/datasets/btxrd_vqa/vqa_{train,val,test,external}.json"),
    (2, "BTXRD", "Lọc sau khi sinh",
     "KHÔNG có bước lọc: toàn bộ câu sinh ra đều được giữ. Đã đối chiếu: gói 14/12 trùng từng dòng với file sinh.",
     bt_img, bt_q, 0, 0, bt_img, bt_q, None, "Không loại câu nào", "—"),
    (3, "BTXRD", "Chia train / val / test",
     "Trung tâm 1 chia theo nhóm bệnh nhân giả định: "
     f"train {vn(bt_gen['train'][0])} ảnh / {vn(bt_gen['train'][1])} câu, val {vn(bt_gen['val'][0])} / {vn(bt_gen['val'][1])}, "
     f"test {vn(bt_gen['test'][0])} / {vn(bt_gen['test'][1])}. Trung tâm 2–3 (file 'external'): {vn(bt_gen['external'][0])} ảnh / "
     f"{vn(bt_gen['external'][1])} câu, được gộp vào test trong gói 14/12 (test gộp {vn(bt_gen['test'][0] + bt_gen['external'][0])} ảnh / "
     f"{vn(bt_gen['test'][1] + bt_gen['external'][1])} câu). Trung tâm 2–3 cùng bộ dữ liệu, không phải kiểm định ngoài độc lập.",
     bt_img, bt_q, 0, 0, bt_img, bt_q, None, "Không loại câu nào",
     "yolo_pilot/datasets/btxrd_pilot/gt.json; output/bonevqa_qa_dataset_20261214/BoneVQA_QA_dataset/btxrd_vqa/"),
]
for i, s in enumerate(steps, 2):
    fill = FA_FILL if s[1] == "FracAtlas" else BT_FILL
    for j, v in enumerate(s, 1):
        if j == 11:
            continue
        put(ws3, i, j, "—" if v is None else v, fmt=NUM if 5 <= j <= 10 else None, fill=fill if j <= 2 else None,
            align=CENTER if j in (1, 2) or 5 <= j <= 10 else WRAP, bold=(j == 3))
    if all(isinstance(s[j], int) for j in range(4, 10)):
        put(ws3, i, 11, f'=IF(AND(E{i}-G{i}=I{i},F{i}-H{i}=J{i}),"Khớp","LỆCH")', align=CENTER)
    else:
        put(ws3, i, 11, "—", align=CENTER)
    ws3.row_dimensions[i].height = 135
last3 = len(steps) + 1
# bảng tóm tắt bằng công thức lấy từ sheet 1
r0 = last3 + 3
put(ws3, r0 - 1, 1, "Tóm tắt theo nguồn (công thức cộng từ sheet '1. Tổng quan')", bold=True, align=WRAP)
ws3.merge_cells(start_row=r0 - 1, start_column=1, end_row=r0 - 1, end_column=6)
sum_cols = [("Nguồn", None), ("Số loại câu hỏi", None), ("GĐ1 Sinh thô (câu)", "O"), ("GĐ2 Bị loại (câu)", "Q"),
            ("GĐ3 Sau lọc (câu)", "S"), ("Train", "U"), ("Val / model_val", "V"), ("Calibration", "W"), ("Test", "X"),
            ("Test TT2–3", "Y"), ("Test gộp", "Z")]
for j, (name, _) in enumerate(sum_cols, 1):
    c = put(ws3, r0, j, name, bold=True, align=CENTER)
    c.fill, c.font = HDR_FILL, Font(name=FONT, bold=True, color="FFFFFF", size=10)
for k2, srcname in enumerate(("FracAtlas", "BTXRD")):
    rr = r0 + 1 + k2
    put(ws3, rr, 1, srcname, bold=True, align=CENTER)
    put(ws3, rr, 2, f"=COUNTIF('1. Tổng quan'!$C$2:$C${last1},A{rr})", fmt=NUM, align=CENTER)
    for j, (_, col) in enumerate(sum_cols[2:], 3):
        put(ws3, rr, j, f"=SUMIF('1. Tổng quan'!$C$2:$C${last1},$A{rr},'1. Tổng quan'!{col}$2:{col}${last1})", fmt=NUM, align=CENTER)
put(ws3, r0 + 3, 1, "Ghi chú: cột Train/Val/Calibration/Test của FracAtlas là fold 0; các fold khác ở sheet 4. "
    "Test gộp FracAtlas = tổng 5 tập test = toàn bộ câu sau lọc.", align=WRAP)
ws3.merge_cells(start_row=r0 + 3, start_column=1, end_row=r0 + 3, end_column=11)
ws3.row_dimensions[r0 + 3].height = 30
ws3.freeze_panes = "D2"
ws3.auto_filter.ref = f"A1:M{last3}"

# ---------------------------------------------------------------- sheet 4: theo fold
ws4 = wb.create_sheet("4. Theo fold")
cols4 = [("Mã loại", 8), ("Loại câu hỏi", 24), ("Thô: train (70%)", 9), ("Thô: val (15%)", 9), ("Thô: test (15%)", 9)]
for f in range(5):
    for role in ROLES:
        cols4.append((f"Fold {f}\n{role}", 9))
cols4.append(("Test gộp 5 fold", 10))
cols4.append(("Kiểm tra: mỗi fold = test gộp", 11))
header(ws4, 1, cols4)
for i, k in enumerate([k for k in ORDER if k[0] == "FA"], 2):
    put(ws4, i, 1, META[k][0], bold=True, fill=FA_FILL, align=CENTER)
    put(ws4, i, 2, META[k][1])
    j = 3
    for s in ("train", "val", "test"):
        put(ws4, i, j, sum(tkey(r, "FA") == k for r in raw_split[s]), fmt=NUM, align=CENTER)
        j += 1
    for f in range(5):
        for role in ROLES:
            put(ws4, i, j, sum(tkey(r, "FA") == k for r in cv[f][role]), fmt=NUM, align=CENTER)
            j += 1
    put(ws4, i, j, len(T_fin[k]), fmt=NUM, align=CENTER)
    tot = get_column_letter(j)
    checks = [f"SUM({get_column_letter(6 + 4 * f)}{i}:{get_column_letter(9 + 4 * f)}{i})={tot}{i}" for f in range(5)]
    put(ws4, i, j + 1, f'=IF(AND({",".join(checks)}),"Khớp","LỆCH")', align=CENTER)
fa_last = 1 + sum(1 for k in ORDER if k[0] == "FA")
rr = fa_last + 1
put(ws4, rr, 1, "Tổng", bold=True, align=CENTER)
put(ws4, rr, 2, "FracAtlas", bold=True)
for j in range(3, len(cols4)):
    L = get_column_letter(j)
    put(ws4, rr, j, f"=SUM({L}2:{L}{fa_last})", fmt=NUM, align=CENTER, bold=True)
# BTXRD
b0 = rr + 3
put(ws4, b0 - 1, 1, "BTXRD: số câu theo vai trò và trung tâm", bold=True, align=WRAP)
ws4.merge_cells(start_row=b0 - 1, start_column=1, end_row=b0 - 1, end_column=8)
bt_cols = [("Mã loại", None), ("Loại câu hỏi", None), ("Train (TT1)", ("train", 1)), ("Val (TT1)", ("val", 1)),
           ("Test (TT1)", ("test", 1)), ("Test TT2", ("external", 2)), ("Test TT3", ("external", 3)), ("Tổng", None)]
for j, (name, _) in enumerate(bt_cols, 1):
    c = put(ws4, b0, j, name, bold=True, align=CENTER)
    c.fill, c.font = HDR_FILL, Font(name=FONT, bold=True, color="FFFFFF", size=10)
bt_keys = [k for k in ORDER if k[0] == "BT"]
for i, k in enumerate(bt_keys, b0 + 1):
    put(ws4, i, 1, META[k][0], bold=True, fill=BT_FILL, align=CENTER)
    put(ws4, i, 2, META[k][1])
    for j, (_, spec) in enumerate(bt_cols[2:7], 3):
        put(ws4, i, j, sum(r["role_src"] == spec[0] and r["center"] == spec[1] for r in T_bt[k]), fmt=NUM, align=CENTER)
    put(ws4, i, 8, f"=SUM(C{i}:G{i})", fmt=NUM, align=CENTER, bold=True)
bl = b0 + len(bt_keys)
put(ws4, bl + 1, 1, "Tổng", bold=True, align=CENTER)
put(ws4, bl + 1, 2, "BTXRD", bold=True)
for j in range(3, 9):
    L = get_column_letter(j)
    put(ws4, bl + 1, j, f"=SUM({L}{b0 + 1}:{L}{bl})", fmt=NUM, align=CENTER, bold=True)
ws4.freeze_panes = "C2"

# ---------------------------------------------------------------- sheet 5: ảnh bị loại
ws5 = wb.create_sheet("5. Ảnh bị loại")
cols5 = [("STT", 5), ("Mã ảnh", 13), ("Tên ảnh (đường dẫn trong FracAtlas)", 34), ("Nhãn gãy", 8), ("Tập ở phép chia thô", 11),
         ("Lý do loại", 26), ("Chi tiết", 56), ("Số câu bị loại", 9), ("Các câu bị loại", 70)]
header(ws5, 1, cols5)
by_img = defaultdict(list)
for r in rm_rows:
    by_img[r["image_id"]].append(r)
for i, iid in enumerate(sorted(excluded), 2):
    rows = by_img[iid]
    vals = [i - 1, iid, rows[0]["image"], rows[0]["fractured"], rows[0]["raw_split"], excl_reason[iid][0], excl_reason[iid][1],
            len(rows), " | ".join(f"{r['question']} → {r['answer']}" for r in rows)]
    for j, v in enumerate(vals, 1):
        put(ws5, i, j, v, fmt=NUM if j == 8 else None, align=CENTER if j in (1, 4, 5, 8) else WRAP)
    ws5.row_dimensions[i].height = 45
l5 = len(excluded) + 1
put(ws5, l5 + 1, 7, "Tổng số câu bị loại", bold=True)
put(ws5, l5 + 1, 8, f"=SUM(H2:H{l5})", fmt=NUM, bold=True, align=CENTER)
ws5.freeze_panes = "C2"
ws5.auto_filter.ref = f"A1:I{l5}"

# ---------------------------------------------------------------- sheet 0: hướng dẫn
ws0 = wb.create_sheet("Hướng dẫn", 0)
ws0.column_dimensions["A"].width = 30
ws0.column_dimensions["B"].width = 100
lines = [
    ("BẢNG DUYỆT CÁC LOẠI CÂU HỎI VQA – DỰ ÁN BoneVQA", None),
    ("Ngày xuất", "16/12/2026. Mọi con số được đếm trực tiếp từ các file JSON của dự án (script: output/vqa_categories_bac_si_duyet_20261216.py)."),
    ("Mục đích", "Bác sĩ kiểm tra từng loại (mẫu) câu hỏi–đáp án được sinh tự động từ nhãn của FracAtlas (gãy xương) và BTXRD (u xương), "
                 "rồi đánh dấu Đồng ý / Sửa / Loại và đề xuất cách sửa."),
    ("Quy mô", f"{len(overview)} loại câu hỏi: {sum(o['src'] == 'FracAtlas' for o in overview)} loại FracAtlas, "
               f"{sum(o['src'] == 'BTXRD' for o in overview)} loại BTXRD. FracAtlas: {vn(fa_q_raw)} câu thô ({vn(fa_imgs_raw)} ảnh) → "
               f"loại {vn(len(rm_rows))} câu của {len(excluded)} ảnh → {vn(len(fa_final))} câu ({vn(imgs(fa_final))} ảnh). "
               f"BTXRD: {vn(bt_q)} câu ({vn(bt_img)} ảnh), không có bước lọc."),
    ("Các sheet", "1. Tổng quan: mỗi loại câu hỏi một dòng (bác sĩ điền ở 4 cột cuối).\n2. Ví dụ: 5 câu hỏi–đáp án thật cho mỗi loại, kèm tên ảnh và nhãn gốc.\n"
                  "3. Quy trình lọc: các bước sinh → lọc → chia tập, số câu/ảnh bị loại ở mỗi bước và lý do.\n"
                  "4. Theo fold: số câu từng loại ở từng fold/vai trò (FracAtlas) và từng trung tâm (BTXRD).\n5. Ảnh bị loại: 70 ảnh FracAtlas bị loại và lý do."),
    ("Ô bác sĩ điền", "Các ô nền VÀNG NHẠT, tiêu đề màu CAM. Sheet 1: cột 'Duyệt (Đồng ý / Sửa / Loại)' (chọn từ danh sách), "
                      "'Đề xuất sửa câu hỏi', 'Đề xuất sửa đáp án', 'Ghi chú của bác sĩ'. Sheet 2: cột 'Đáp án đúng với ảnh?' (Đúng / Sai / Không chắc) và ghi chú. "
                      "Các ô khác là dữ liệu, xin không sửa."),
    ("Ví dụ cách điền (minh họa, không phải ý kiến thật)",
     "Duyệt = Sửa · Đề xuất sửa câu hỏi = 'Ổ gãy ở xương nào, đầu gần/thân/đầu xa?' · Đề xuất sửa đáp án = 'Dùng vị trí giải phẫu thay cho ô lưới trên ảnh' · "
     "Ghi chú = 'Trái/phải trên ảnh dễ nhầm với bên bệnh nhân'."),
    ("Màu dòng", "Nền xanh dương nhạt ở cột mã = FracAtlas; nền xanh lá nhạt = BTXRD; ô trạng thái nền hồng = giữ nhưng có cảnh báo."),
    ("Mẫu câu hỏi", "Phần trong ngoặc vuông […] là phần thay đổi theo ảnh (vùng, tư thế, chẩn đoán, xương, tuổi/giới). "
                    "Cột 'Giá trị thay vào […]' liệt kê các giá trị thực tế và số câu."),
    ("Giai đoạn", "GĐ1 Sinh thô: toàn bộ câu do script sinh ra. GĐ2 Bị loại: câu bị bỏ khi lọc (FracAtlas: chỉ do loại 70 ảnh; không loại theo loại câu hỏi). "
                  "GĐ3 Sau lọc: câu dùng trong luận văn. Train/Val/Calibration/Test: FracAtlas lấy fold 0 (5 fold ở sheet 4); BTXRD lấy trung tâm 1. "
                  "Test gộp: FracAtlas = tổng 5 tập test = toàn bộ câu sau lọc; BTXRD = test trung tâm 1 + trung tâm 2–3."),
    ("Nguồn dữ liệu", "FracAtlas thô: data/BONE_VQA\\BaoYen_work\\data\\fracatlas\\vqa_{train,val,test}.json. FracAtlas sau lọc: "
                      ".evaluation_runtime/data/fracatlas_component_cv_v3/ (trùng từng dòng với gói output/bonevqa_qa_dataset_20261214). "
                      "BTXRD: yolo_pilot/datasets/btxrd_vqa/ (trùng với gói 14/12). Ảnh gốc: FracAtlas (figshare 10.6084/m9.figshare.22363012), "
                      "BTXRD (figshare 10.6084/m9.figshare.27865398)."),
    ("Lưu ý chung", "Câu hỏi và đáp án đều bằng tiếng Anh, sinh theo khuôn từ nhãn của bộ dữ liệu gốc, CHƯA được bác sĩ duyệt. "
                    "Đáp án đúng hay sai phụ thuộc vào nhãn gốc (cột 'Nhãn gốc của ảnh' ở sheet 2)."),
]
for i, (a, b) in enumerate(lines, 1):
    ca = ws0.cell(row=i, column=1, value=a)
    ca.font = Font(name=FONT, bold=True, size=14 if i == 1 else 10, color="1F3864")
    ca.alignment = WRAP
    if b is not None:
        cb = ws0.cell(row=i, column=2, value=b)
        cb.font = Font(name=FONT, size=10)
        cb.alignment = WRAP
        cb.border = BORDER
        ca.border = BORDER
        if a == "Ô bác sĩ điền" or a.startswith("Ví dụ cách điền"):
            cb.fill = DOC_FILL
        ws0.row_dimensions[i].height = max(18, 15 * (len(b) // 95 + 1 + b.count("\n")))
ws0.row_dimensions[1].height = 26

for ws in wb.worksheets:
    ws.sheet_view.zoomScale = 100
wb.save(OUT)
print(json.dumps({"out": str(OUT), "types": len(overview), "fa_raw": [fa_imgs_raw, fa_q_raw], "fa_removed": [len(excluded), len(rm_rows)],
                  "fa_final": [imgs(fa_final), len(fa_final)], "bt": [bt_img, bt_q], "examples": n_examples,
                  "reasons_img": dict(reason_cnt), "reasons_q": dict(reason_q)}, ensure_ascii=False))
