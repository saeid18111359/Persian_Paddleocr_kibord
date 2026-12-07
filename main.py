import io
import os
import sys
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
import re 
import warnings
import cv2
import numpy as np

os.environ["FLAGS_use_mkldnn"] = "0" #جلوگیری از اختلالات
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"#جلوگیری از خطا به دلیل وجود چند نسخه
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"#غیرفعال سازی جستجو انلاین

warnings.filterwarnings("ignore")

from fastapi import FastAPI, File, HTTPException, UploadFile,BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from hazm import Normalizer
from paddleocr import PaddleOCR
import uvicorn

# Optional online speech generation used by VajehNegar 2.1.
# Install with: pip install edge-tts
try:
    import edge_tts
except ImportError:
    edge_tts = None


app = FastAPI(
    title="VajehNegar 2.0 - Smart OCR & Image Understanding Platform",
    version="2.1.0",
    contact={
        "name": "Rozhan Agha Alizadeh",   
    }
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DET_MODEL_DIR = os.path.join(BASE_DIR, "det")
REC_MODEL_DIR = os.path.join(BASE_DIR, "rec")
DICT_PATH = os.path.join(BASE_DIR, "dict.txt")
ocr_engine = PaddleOCR(
    use_angle_cls=True,
    det_model_dir=DET_MODEL_DIR,
    rec_model_dir=REC_MODEL_DIR,
    rec_char_dict_path=DICT_PATH,
    det_limit_side_len=1280,#حداکثر اندازه ضلع تصویر برای det
    det_db_thresh=0.25,    #آستانه تشخیص پیکسل‌های متن
    det_db_box_thresh=0.45,#حداقل امتیاز لازم برای قبول یک باکس متن
    det_db_unclip_ratio=2.4,#   میزان گسترش کادر متن بعد از تشخیص
    det_db_score_mode='slow',   
    device="cpu"
)

hazm_normalizer = Normalizer()

def clean_ctc_stutter(text: str) -> str:#جلوگیری از تکرار واژه
    text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text)
    text = re.sub(r"(\w{2,})\1$", r"\1", text)
    return text


def process_and_normalize_text(text: str) -> str:
    cleaned = clean_ctc_stutter(text)
    normalized = hazm_normalizer.normalize(cleaned)
    return normalized.strip()


def group_and_merge_boxes(boxes_with_res):

    if not boxes_with_res:
        return []

    parsed_items = []
    heights = []
    
    for res in boxes_with_res:
        box, (text, score) = res
        pts = np.array(box, dtype=np.float32)
        max_x = np.max(pts[:, 0])#سمت راست ترین گوشه کادر
        min_y = np.min(pts[:, 1])#گوشه های پایین کادر
        max_y = np.max(pts[:, 1])# گوشه های بالا
        center_y = (min_y + max_y) / 2.0#مرکز عمودی کادر
        box_height = max_y - min_y
        
        heights.append(box_height)
        parsed_items.append({
            "res": res, 
            "max_x": max_x, 
            "center_y": center_y, 
            "box": box
        })

    avg_h = float(np.mean(heights)) if heights else 20.0# بررسی ارتفاع میانگین باکس ها
    line_threshold = avg_h * 0.5  # اگر اختلاف مرکز کادر ها کمتر از نصف میانگین باشد یعنی در یک سطر هستند
    x_threshold = avg_h * 0.45 # همان کار بالا را انجام میدهد ولی در سطر   

    parsed_items.sort(key=lambda b: b["center_y"])
    lines = []
   
    for item in parsed_items:
        placed = False
        for line in lines:
            if abs(line["avg_y"] - item["center_y"]) < line_threshold:
                line["items"].append(item)
                line["avg_y"] = sum(i["center_y"] for i in line["items"]) / len(line["items"])
                placed = True
                break
        if not placed:
            lines.append({"avg_y": item["center_y"], "items": [item]})

    sorted_results = []
    for line in lines:
        line["items"].sort(key=lambda item: item["max_x"], reverse=True)#مرتب سازی از راست ترین به چپ ترین
        
        if not line["items"]:
            continue
            
        merged_line = []
        current_item = line["items"][0]["res"] # راست ترین کلمه در سطر اول
        
        for next_item in line["items"][1:]:
            next_res = next_item["res"]
            curr_box, (curr_text, curr_score) = current_item
            next_box, (next_text, next_score) = next_res
            # box = [[x_1, y_1], [x_2, y_2], [x_3, y_3], [x_4, y_4]]
            curr_left = min(p[0] for p in curr_box)
            next_right = max(p[0] for p in next_box)
            distance = curr_left - next_right
            
            if 0 <= distance <= x_threshold or distance < 0:
                '''all_points = [
                     [x1, y1], [x2, y2], [x3, y3], [x4, y4],
                     [x5, y5], [x6, y6], [x7, y7], [x8, y8]]
                '''
                all_points = curr_box + next_box
                new_min_x = float(min(p[0] for p in all_points))
                new_max_x = float(max(p[0] for p in all_points))
                new_min_y = float(min(p[1] for p in all_points))
                new_max_y = float(max(p[1] for p in all_points))
                
                merged_box = [
                    [new_min_x, new_min_y],
                    [new_max_x, new_min_y],
                    [new_max_x, new_max_y],
                    [new_min_x, new_max_y]
                ]
                merged_text = curr_text + " " + next_text
                merged_score = (curr_score + next_score) / 2.0
                
                current_item = [merged_box, (merged_text, merged_score)]
            else:
                merged_line.append(current_item)
                current_item = next_res
                
        merged_line.append(current_item)
        sorted_results.extend(merged_line)

    return sorted_results
'''[100, 30], [50, 40], [100, 40], [50, 30],
                     [200, 100], [200, 70], [150, 100], [150, 70]]
                     
                     x_min = 150
                     x_max = 100
                     ...
                     area = 0 
'''

def box_process(result):
    if not result or not result[0]:
        return []

    sorted_results = group_and_merge_boxes(result[0])

    final_outputs = []
    for res in sorted_results:
        box, (raw_text, score) = res

        if score < 0.60:
            continue

        clean_text = process_and_normalize_text(raw_text)

        if not clean_text or (len(clean_text) <= 1 and not clean_text.isdigit()):
            continue

        final_outputs.append({
            "text": clean_text,
            "confidence": float(score),
            "box": box
        })
    return final_outputs


def deskew_image(img_cv: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return img_cv
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    
    if abs(angle) > 0.3:
        (h, w) = img_cv.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img_cv = cv2.warpAffine(img_cv, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return img_cv

def dynamic_resize(img_cv: np.ndarray) -> np.ndarray:
    h, w = img_cv.shape[:2]
    max_dim = 1600
    min_dim = 600
    
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif max(h, w) < min_dim:
        scale = min_dim / min(h, w)
        img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img_cv

def advanced_binarization(gray_img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_img)
    
    adaptive_thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    blended = cv2.addWeighted(enhanced, 0.6, adaptive_thresh, 0.4, 0)
    return blended
def preprocess_image(img_cv: np.ndarray) -> np.ndarray:
    if img_cv is None:
        return None

    resized = dynamic_resize(img_cv)
    deskewed = deskew_image(resized)
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)
    binarized = advanced_binarization(denoised)
    
    gaussian_3 = cv2.GaussianBlur(binarized, (0, 0), 2.0)
    sharpened = cv2.addWeighted(binarized, 1.5, gaussian_3, -0.5, 0)
    
    processed_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    return processed_bgr


from fastapi.responses import HTMLResponse


@app.get("/", response_class=HTMLResponse)
def home():
    return r"""
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#f5f7fc"><meta name="description" content="واژه‌نگر؛ سامانه هوشمند استخراج متن از تصاویر محیطی">
<title>واژه‌نگر | استخراج هوشمند متن</title>
<link href="https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css" rel="stylesheet">
<style>
:root{--bg:#f5f7fc;--surface:#fff;--ink:#17213b;--muted:#78839b;--line:#e8ebf4;--primary:#6558e8;--primary2:#5144d1;--soft:#efedff;--teal:#1caa91;--danger:#dc5268;--shadow:0 18px 55px rgba(35,43,84,.08);--r:22px}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;min-height:100vh;color:var(--ink);background:radial-gradient(circle at 8% 5%,#786cff19,transparent 27rem),radial-gradient(circle at 95% 18%,#2bbea614,transparent 24rem),var(--bg);font-family:Vazirmatn,Tahoma,sans-serif;-webkit-font-smoothing:antialiased}button,input,textarea{font:inherit}button:focus-visible,[tabindex]:focus-visible{outline:3px solid #6558e846;outline-offset:3px}.shell{width:min(1100px,calc(100% - 40px));margin:auto}
.topbar{height:82px;display:flex;align-items:center;justify-content:space-between;gap:15px}.brand{display:flex;align-items:center;gap:11px}.brand-mark{width:44px;height:44px;display:grid;place-items:center;border-radius:14px;color:#fff;background:linear-gradient(145deg,#8175ff,#5144d1);box-shadow:0 8px 20px #6558e840}.brand-mark svg{width:25px}.brand-name{font-size:1.1rem;font-weight:900}.brand-caption{font-size:.73rem;color:var(--muted)}.top-actions{display:flex;align-items:center;gap:10px}.status-pill{display:flex;align-items:center;gap:8px;padding:8px 12px;border:1px solid var(--line);border-radius:30px;background:#ffffffb8;color:#64718a;font-size:.76rem}.dot{width:7px;height:7px;border-radius:50%;background:var(--teal);box-shadow:0 0 0 4px #1caa911a}.exit-btn{border:0;background:transparent;color:#8992a7;padding:9px 10px;border-radius:9px;cursor:pointer;font-size:.76rem}.exit-btn:hover{color:var(--danger);background:#fff0f2}
.hero{position:relative;overflow:hidden;padding:39px 43px;margin:10px 0 24px;border-radius:var(--r);color:#fff;background:linear-gradient(112deg,#4036ae,#6558e8 58%,#8176f4);box-shadow:0 20px 48px #5345ca33}.hero:before,.hero:after{content:"";position:absolute;border:1px solid #ffffff20;border-radius:50%;pointer-events:none}.hero:before{width:330px;height:330px;left:-100px;top:-205px}.hero:after{width:220px;height:220px;left:100px;bottom:-175px}.hero-content{position:relative;z-index:1;max-width:700px}.eyebrow{display:inline-flex;align-items:center;gap:8px;padding:7px 12px;margin-bottom:13px;border:1px solid #ffffff24;border-radius:30px;background:#ffffff20;font-size:.74rem}.eyebrow svg{width:15px}.hero h1{margin:0 0 9px;font-size:clamp(1.7rem,3.4vw,2.35rem);line-height:1.5;font-weight:900}.hero p{margin:0;color:#ffffffd9;line-height:2;font-size:.92rem}.hero-meta{display:flex;flex-wrap:wrap;gap:15px;margin-top:18px;color:#ffffffc9;font-size:.75rem}.hero-meta span{display:flex;align-items:center;gap:6px}.hero-meta svg{width:15px}
.workspace{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(250px,.8fr);gap:20px;align-items:start}.panel{background:var(--surface);border:1px solid #e2e6f1e6;border-radius:var(--r);box-shadow:0 8px 24px #232b540f}.upload-panel{padding:25px}.heading{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:19px}.heading h2,.side-title,.results-heading h2{margin:0;font-size:1rem;font-weight:900}.heading p,.results-heading p{margin:5px 0 0;color:var(--muted);font-size:.76rem;line-height:1.8}.step{width:33px;height:33px;display:grid;place-items:center;flex:0 0 33px;border-radius:10px;color:var(--primary);background:var(--soft);font-weight:900;font-size:.82rem}
.dropzone{min-height:228px;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:24px 15px;text-align:center;border:2px dashed #cfd2eb;border-radius:18px;background:linear-gradient(#fbfbff,#f8f9ff);cursor:pointer;transition:.2s}.dropzone:hover,.dropzone.dragover{border-color:var(--primary);background:#f2f0ff}.dropzone.dragover{transform:scale(1.006)}.upload-icon{width:62px;height:62px;display:grid;place-items:center;margin-bottom:14px;border-radius:19px;background:var(--soft);color:var(--primary)}.upload-icon svg{width:30px}.drop-title{font-weight:850;font-size:.95rem;margin-bottom:6px}.drop-sub{font-size:.78rem;color:var(--muted)}.browse{color:var(--primary);font-weight:850;text-decoration:underline;text-underline-offset:3px}.formats{display:flex;gap:7px;margin-top:16px}.format{padding:4px 9px;border:1px solid var(--line);border-radius:7px;color:#8790a5;font:700 .65rem Arial,sans-serif;direction:ltr}.file-input{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}
.preview{display:none;margin-top:16px;padding:12px;border:1px solid var(--line);border-radius:15px;background:#f8f9fe}.preview-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}.file-info{display:flex;align-items:center;gap:9px;min-width:0}.file-icon{width:36px;height:36px;display:grid;place-items:center;flex:0 0 36px;border-radius:10px;background:var(--soft);color:var(--primary)}.file-icon svg{width:18px}.file-name{overflow:hidden;max-width:300px;text-overflow:ellipsis;white-space:nowrap;font-size:.78rem;font-weight:850}.file-size{margin-top:2px;color:var(--muted);font-size:.68rem}.remove-btn{width:33px;height:33px;border:0;border-radius:9px;background:#fff;color:#919bb0;cursor:pointer}.remove-btn:hover{color:var(--danger);background:#fff0f2}.remove-btn svg{width:17px}.preview-image-wrap{min-height:140px;display:grid;place-items:center;overflow:hidden;border-radius:11px;background:#eef0f6}.preview-image{display:block;max-width:100%;max-height:320px;object-fit:contain}.image-note{margin:8px 2px 0;color:var(--muted);font-size:.68rem}
.primary-btn{width:100%;min-height:51px;display:flex;justify-content:center;align-items:center;gap:9px;margin-top:18px;padding:12px 16px;border:0;border-radius:13px;color:#fff;background:linear-gradient(105deg,var(--primary),#766aef);box-shadow:0 9px 20px #6558e833;font-size:.88rem;font-weight:850;cursor:pointer;transition:.2s}.primary-btn:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 13px 25px #6558e844}.primary-btn:disabled{opacity:.5;cursor:not-allowed;box-shadow:none}.primary-btn svg{width:19px}
.side-panel{padding:23px 21px}.side-title{margin-bottom:17px}.workflow{display:grid;gap:16px}.workflow-item{display:flex;gap:11px;align-items:flex-start}.workflow-icon{width:37px;height:37px;display:grid;place-items:center;flex:0 0 37px;border-radius:11px;background:var(--soft);color:var(--primary)}.workflow-item:nth-child(2) .workflow-icon{background:#e8f8f4;color:#168f7d}.workflow-item:nth-child(3) .workflow-icon{background:#fff6e8;color:#b47a27}.workflow-icon svg{width:18px}.workflow-item strong{display:block;margin:1px 0 4px;font-size:.78rem}.workflow-item p{margin:0;color:var(--muted);font-size:.71rem;line-height:1.8}.divider{height:1px;margin:19px 0 16px;background:var(--line)}.tip{display:flex;gap:8px;padding:11px;border-radius:12px;background:#f7f8fc;color:#68758c;font-size:.7rem;line-height:1.9}.tip svg{width:17px;height:17px;flex:0 0 17px;margin-top:2px;color:var(--teal)}
.loading{display:none;margin-top:20px;padding:19px 22px}.loading-top{display:flex;align-items:center;justify-content:space-between;gap:10px}.loading-label{display:flex;align-items:center;gap:10px;font-size:.82rem;font-weight:850}.spinner{width:21px;height:21px;border:2.5px solid #e5e3ff;border-top-color:var(--primary);border-radius:50%;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}.progress-number{color:var(--primary);font-size:.76rem;font-weight:900;direction:ltr}.progress-track{height:7px;overflow:hidden;margin-top:14px;border-radius:20px;background:#eeeff7}.progress-fill{width:0;height:100%;border-radius:inherit;background:linear-gradient(90deg,var(--primary),#38b9a4);transition:width .18s}.loading-hint{margin-top:9px;color:var(--muted);font-size:.7rem}
.results{display:none;margin-top:20px;padding:23px}.results-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:17px}.results-heading p{margin:5px 0 0;color:var(--muted);font-size:.73rem}.actions{display:flex;flex-wrap:wrap;gap:7px}.utility{min-height:35px;display:inline-flex;align-items:center;gap:6px;padding:7px 10px;border:1px solid var(--line);border-radius:9px;background:#fff;color:#65718a;font-size:.72rem;font-weight:800;cursor:pointer}.utility:hover{color:var(--primary);border-color:#d6d2ff;background:#faf9ff}.utility svg{width:15px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin-bottom:15px}.stat{padding:11px 13px;border:1px solid #eff0f6;border-radius:12px;background:#f8f9fe}.stat-label{color:var(--muted);font-size:.66rem}.stat-value{margin-top:3px;font-size:1rem;font-weight:900;direction:ltr;text-align:right}.result-label{display:flex;justify-content:space-between;gap:9px;margin-bottom:8px;font-size:.77rem;font-weight:850}.hint{color:var(--muted);font-size:.65rem;font-weight:400}.results-text{width:100%;min-height:145px;resize:vertical;padding:14px 15px;border:1px solid var(--line);border-radius:12px;background:#fbfcff;color:#28334e;font-size:.85rem;line-height:2;direction:rtl;text-align:right}.detections{margin-top:15px}.detections summary{padding:5px 0;color:#66728a;font-size:.74rem;font-weight:850;cursor:pointer}.detection-items{display:grid;gap:7px;margin-top:9px}.detection-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 11px;border:1px solid #eff0f5;border-radius:10px}.detection-text{min-width:0;overflow-wrap:anywhere;font-size:.75rem;line-height:1.8}.confidence{flex:0 0 auto;padding:4px 7px;border-radius:7px;background:#e8f8f4;color:#168b78;font:800 .67rem Arial,sans-serif;direction:ltr}.empty-state{padding:15px;text-align:center;border:1px dashed var(--line);border-radius:11px;background:#fafbfe;color:var(--muted);font-size:.78rem}
.toast{position:fixed;z-index:20;left:50%;bottom:22px;max-width:calc(100% - 30px);padding:11px 16px;border-radius:11px;color:white;background:#202943;box-shadow:0 12px 30px #11182733;font-size:.76rem;opacity:0;pointer-events:none;transform:translate(-50%,18px);transition:.25s}.toast.show{opacity:1;transform:translate(-50%,0)}.toast.error{background:#b83b52}footer{padding:27px 0 22px;text-align:center;color:#9aa2b4;font-size:.69rem}footer strong{color:#68738b}
@media(max-width:800px){.workspace{grid-template-columns:1fr}.side-panel{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:center}.side-title,.workflow,.tip{grid-column:1/-1}.workflow{grid-template-columns:repeat(3,1fr);gap:12px}.workflow-item{display:block}.workflow-icon{margin-bottom:8px}.divider{display:none}}
@media(max-width:560px){.shell{width:calc(100% - 26px)}.topbar{height:70px}.brand-mark{width:39px;height:39px}.brand-name{font-size:1rem}.brand-caption{font-size:.66rem}.status-pill{display:none}.hero{padding:28px 21px;margin-top:8px;border-radius:19px}.hero h1{font-size:1.55rem}.hero p{font-size:.82rem}.hero-meta{gap:9px 12px;font-size:.68rem}.upload-panel,.results{padding:17px;border-radius:19px}.dropzone{min-height:210px}.side-panel{display:block;padding:19px}.workflow{display:grid;grid-template-columns:1fr}.workflow-item{display:flex}.workflow-icon{margin:0}.divider{display:block;margin:16px 0}.results-head{display:block}.actions{margin-top:12px}.stats{gap:6px}.stat{padding:9px}.stat-label{font-size:.59rem}.stat-value{font-size:.9rem}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}

/* Theme, language and interactive detection viewer */
:root[data-theme="dark"]{--bg:#0b1020;--surface:#141d30;--ink:#edf2ff;--muted:#a0abc2;--line:#2b3650;--primary:#958cff;--primary2:#7568ef;--soft:#29264e;--teal:#48c8ad;--danger:#ff7188;--shadow:0 18px 55px rgba(0,0,0,.28)}
:root[data-theme="dark"] body{background:radial-gradient(circle at 8% 5%,#786cff20,transparent 27rem),radial-gradient(circle at 95% 18%,#2bbea611,transparent 24rem),var(--bg)}
:root[data-theme="dark"] .panel{border-color:#293550;box-shadow:0 8px 24px #00000026}
:root[data-theme="dark"] .status-pill,:root[data-theme="dark"] .dropzone,:root[data-theme="dark"] .preview,:root[data-theme="dark"] .stat,:root[data-theme="dark"] .tip,:root[data-theme="dark"] .results-text,:root[data-theme="dark"] .empty-state,:root[data-theme="dark"] .detection-item{background:#1b2740;color:var(--ink);border-color:#34415d}
:root[data-theme="dark"] .dropzone{background:linear-gradient(145deg,#1b2540,#182238)}
:root[data-theme="dark"] .dropzone:hover,:root[data-theme="dark"] .dropzone.dragover{background:#28264c;border-color:var(--primary)}
:root[data-theme="dark"] .preview-image-wrap,:root[data-theme="dark"] .image-viewport{background:#0b1221}
:root[data-theme="dark"] .utility,:root[data-theme="dark"] .remove-btn,:root[data-theme="dark"] .zoom-btn{background:#202b43;color:#d7def0;border-color:#34415d}
:root[data-theme="dark"] .utility:hover,:root[data-theme="dark"] .zoom-btn:hover{background:#302d5b;border-color:#6258be;color:#fff}
:root[data-theme="dark"] .format{border-color:#34415d;color:#bac4d9}
:root[data-theme="dark"] .stat-label,:root[data-theme="dark"] .result-label,:root[data-theme="dark"] .detections summary{color:var(--muted)}
:root[data-theme="dark"] .confidence{background:#153d3a;color:#72e0c5}
:root[data-theme="dark"] footer,:root[data-theme="dark"] footer strong{color:#a8b2c9}
:root[data-theme="dark"] .toolbar-btn{background:#202b43;border-color:#34415d;color:#e6eaff}
:root[data-theme="dark"] .exit-btn:hover{background:#442334}
.top-actions{flex-wrap:wrap}.toolbar-btn{width:37px;height:37px;display:grid;place-items:center;border:1px solid var(--line);border-radius:11px;background:var(--surface);color:var(--ink);font-size:.78rem;font-weight:900;cursor:pointer;transition:.2s}.toolbar-btn:hover{color:var(--primary);border-color:var(--primary)}#themeIcon{font-size:1.1rem;line-height:1}
.visual-panel{margin:0 0 19px;padding:15px;border:1px solid var(--line);border-radius:15px;background:color-mix(in srgb,var(--surface) 92%,var(--primary) 8%)}.visual-header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}.visual-header h3{margin:0;font-size:.86rem;font-weight:900}.visual-header p{margin:4px 0 0;color:var(--muted);font-size:.68rem;line-height:1.7}.zoom-controls{display:flex;align-items:center;gap:6px;flex:0 0 auto}.zoom-btn{min-width:33px;height:32px;padding:0 9px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);font-weight:900;cursor:pointer}.zoom-btn:hover{border-color:var(--primary);color:var(--primary)}.fit-btn{font-size:.67rem;font-weight:800}.zoom-value{min-width:47px;text-align:center;color:var(--muted);font-size:.68rem;font-weight:800;direction:ltr}
.image-viewport{position:relative;max-height:560px;min-height:145px;overflow:auto;display:flex;align-items:flex-start;justify-content:center;padding:14px;border-radius:12px;background:#edf0f7;direction:ltr;overscroll-behavior:contain}.image-stage{position:relative;flex:0 0 auto}.image-stage-inner{position:absolute;top:0;left:0;transform-origin:top left}.image-stage-inner img,.image-stage-inner svg{position:absolute;inset:0;display:block;width:100%;height:100%}.image-stage-inner img{object-fit:fill;user-select:none;-webkit-user-drag:none}.image-stage-inner svg{overflow:visible;pointer-events:none}.box-polygon{pointer-events:all;cursor:pointer;stroke-width:3;vector-effect:non-scaling-stroke;transition:fill .15s,stroke-width .15s}.box-polygon:hover,.box-polygon.selected{stroke-width:5;fill-opacity:.32}.box-polygon:focus{outline:none;stroke-width:6}.no-boxes{display:none;align-self:center;margin:auto;color:var(--muted);font-size:.75rem;text-align:center;direction:rtl}.viewer-footer{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-top:10px;color:var(--muted);font-size:.66rem}.legend-dot{width:9px;height:9px;border-radius:3px;background:#7a6df1;display:inline-block}.viewer-shortcut{margin-inline-start:auto}.detection-item{cursor:pointer;transition:.16s}.detection-item:hover,.detection-item.active{border-color:var(--primary);background:var(--soft)}.detection-item:focus-visible{outline:2px solid var(--primary);outline-offset:2px}
:root[data-theme="dark"] .visual-panel{background:#19243a;border-color:#34415d}
:root[data-theme="dark"] .image-viewport{background:#090f1d}
:root[data-theme="dark"] .detection-item:hover,:root[data-theme="dark"] .detection-item.active{background:#302d5b;border-color:#7569e9}
html[dir="ltr"] body{text-align:left}html[dir="ltr"] .hero-content,html[dir="ltr"] .tip,html[dir="ltr"] .workflow-item,html[dir="ltr"] .dropzone,html[dir="ltr"] .results-text{text-align:left}html[dir="ltr"] .results-text{direction:ltr}html[dir="ltr"] .stat-value{text-align:left}
@media(max-width:560px){.visual-header{align-items:flex-start;flex-direction:column}.zoom-controls{width:100%;justify-content:flex-start}.image-viewport{padding:8px;max-height:440px}.viewer-shortcut{margin-inline-start:0}.top-actions{gap:6px}.toolbar-btn{width:34px;height:34px}.status-pill{display:none}}



/* Color palettes: accent colors can be changed independently from light/dark mode. */
:root[data-palette="purple"]{--primary:#6558e8;--primary2:#5144d1;--soft:#efedff;--hero1:#4036ae;--hero2:#6558e8;--hero3:#8176f4;--accent-glow:#6558e833}
:root[data-palette="blue"]{--primary:#2874df;--primary2:#1d59ba;--soft:#eaf2ff;--hero1:#174b9a;--hero2:#2874df;--hero3:#56a1f2;--accent-glow:#2874df33}
:root[data-palette="green"]{--primary:#109b76;--primary2:#087b5d;--soft:#e6f7f0;--hero1:#075b45;--hero2:#109b76;--hero3:#39bd91;--accent-glow:#109b7633}
:root[data-theme="dark"][data-palette="purple"]{--primary:#a49aff;--primary2:#8578f4;--soft:#29264e;--hero1:#342b91;--hero2:#5144bf;--hero3:#7567dd}
:root[data-theme="dark"][data-palette="blue"]{--primary:#79b2ff;--primary2:#4c91f0;--soft:#1d3558;--hero1:#12366d;--hero2:#1e5ab0;--hero3:#397ed2}
:root[data-theme="dark"][data-palette="green"]{--primary:#5cdbb1;--primary2:#31bd91;--soft:#173b32;--hero1:#064b39;--hero2:#087d5d;--hero3:#1b9f77}
.hero{background:linear-gradient(112deg,var(--hero1),var(--hero2) 58%,var(--hero3))}
.brand-mark{background:linear-gradient(145deg,var(--hero3),var(--primary2));box-shadow:0 8px 20px var(--accent-glow)}
.primary-btn{background:linear-gradient(105deg,var(--primary),var(--primary2));box-shadow:0 9px 20px var(--accent-glow)}
.primary-btn:hover:not(:disabled){box-shadow:0 13px 25px var(--accent-glow)}
.progress-fill{background:linear-gradient(90deg,var(--primary),var(--teal))}
.palette-picker{display:flex;align-items:center;gap:6px;padding:4px 6px;border:1px solid var(--line);border-radius:12px;background:var(--surface)}
.palette-btn{width:20px;height:20px;display:grid;place-items:center;padding:0;border:2px solid transparent;border-radius:50%;background:transparent;cursor:pointer}
.palette-btn span{width:12px;height:12px;border-radius:50%;display:block}
.palette-btn.green span{background:#109b76}.palette-btn.blue span{background:#2874df}.palette-btn.purple span{background:#6558e8}
.palette-btn[aria-pressed="true"]{border-color:var(--ink)}.palette-btn:hover{transform:scale(1.12)}
.batch-selector{display:flex;align-items:center;gap:10px;margin-bottom:16px;padding:11px 13px;border:1px solid var(--line);border-radius:12px;background:var(--surface)}
.batch-selector label{font-size:.75rem;font-weight:850;color:var(--muted);white-space:nowrap}
.batch-selector select{min-width:0;max-width:100%;flex:1;padding:8px 10px;border:1px solid var(--line);border-radius:9px;background:var(--surface);color:var(--ink);font:inherit;font-size:.75rem}
.file-queue{display:grid;gap:8px;max-height:270px;overflow:auto}
.queue-row{display:flex;align-items:center;gap:10px;min-width:0;padding:8px;border:1px solid var(--line);border-radius:11px;background:var(--surface)}
.queue-thumb{width:43px;height:43px;flex:0 0 43px;object-fit:cover;border-radius:8px;background:var(--soft)}
.queue-meta{min-width:0;flex:1}.queue-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--ink);font-size:.73rem;font-weight:850}.queue-size{margin-top:3px;color:var(--muted);font-size:.65rem}
.queue-remove{width:30px;height:30px;flex:0 0 30px;border:0;border-radius:8px;background:var(--soft);color:var(--muted);cursor:pointer}.queue-remove:hover{color:var(--danger);background:#fff0f2}.queue-remove:disabled{opacity:.45;cursor:not-allowed}
.pdf-btn{color:var(--primary);border-color:color-mix(in srgb,var(--primary) 30%,var(--line))}
.author-link{color:var(--primary);text-decoration:none;transition:color .3s ease}.author-link:hover{color:var(--primary2);text-decoration:underline;cursor:pointer}
footer p{margin:4px 0;line-height:1.9}footer strong{color:var(--primary)}
:root[data-theme="dark"] .batch-selector select,:root[data-theme="dark"] .queue-row{background:#1b2740;color:var(--ink);border-color:#34415d}
:root[data-theme="dark"] .queue-remove{background:#202b43;color:#d7def0}
@media(max-width:560px){.top-actions{gap:6px}.palette-picker{gap:3px;padding:3px}.palette-btn{width:19px;height:19px}.batch-selector{align-items:flex-start;flex-direction:column}.batch-selector select{width:100%}.queue-thumb{width:38px;height:38px;flex-basis:38px}}


/* VajehNegar 2.0 feature panels */
.quality-panel,.analytics-panel,.history-panel{margin-top:18px;padding:20px 22px;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);box-shadow:0 8px 24px #232b540b}
.quality-head,.section-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:14px}
.quality-head h3,.section-head h2{margin:0;font-size:.95rem;font-weight:900}
.quality-head p,.section-head p{margin:5px 0 0;color:var(--muted);font-size:.72rem;line-height:1.8}
.quality-badge{display:inline-flex;align-items:center;justify-content:center;white-space:nowrap;padding:6px 10px;border-radius:20px;font-size:.68rem;font-weight:900}
.quality-badge.good{background:#e5f7ef;color:#087b5d}.quality-badge.fair{background:#fff4dc;color:#a66a08}.quality-badge.poor{background:#ffeaec;color:#be354d}.quality-badge.pending{background:var(--soft);color:var(--primary)}
.quality-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}
.quality-metric{min-width:0;padding:11px 12px;border:1px solid var(--line);border-radius:12px;background:color-mix(in srgb,var(--surface) 88%,var(--primary) 12%)}
.quality-metric span,.quality-metric small{display:block;color:var(--muted);font-size:.65rem}
.quality-metric strong{display:block;margin:4px 0;font-size:.93rem;font-weight:900;direction:ltr;text-align:start}
.quality-advice{margin:12px 0 0;padding:10px 12px;border-radius:10px;background:var(--soft);color:var(--ink);font-size:.72rem;line-height:1.9}
.quality-footnote{margin:8px 0 0;color:var(--muted);font-size:.63rem;line-height:1.7}
.quality-chip{display:inline-flex;width:max-content;max-width:100%;margin-top:4px;padding:2px 7px;border-radius:20px;font-size:.61rem;font-weight:850}
.quality-chip.good{background:#e5f7ef;color:#087b5d}.quality-chip.fair{background:#fff4dc;color:#a66a08}.quality-chip.poor{background:#ffeaec;color:#be354d}.quality-chip.pending{background:var(--soft);color:var(--primary)}
.heat-legend-item{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.heat-dot{width:9px;height:9px;display:inline-block;border-radius:50%}.heat-dot.high{background:#16a36a}.heat-dot.medium{background:#e6a323}.heat-dot.low{background:#e05261}
.box-polygon.conf-high{stroke:#16a36a;fill:#16a36a}.box-polygon.conf-medium{stroke:#e6a323;fill:#e6a323}.box-polygon.conf-low{stroke:#e05261;fill:#e05261}
.confidence.high{background:#e5f7ef;color:#087b5d}.confidence.medium{background:#fff4dc;color:#a66a08}.confidence.low{background:#ffeaec;color:#be354d}
.editor-toolbar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:-1px 0 9px}
.editor-state{font-size:.68rem;color:var(--muted)}.editor-state.unsaved{color:#bd791b;font-weight:850}.editor-state.saved{color:#168b70;font-weight:850}
.editor-buttons,.tts-controls{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.editor-save{color:var(--primary);border-color:color-mix(in srgb,var(--primary) 38%,var(--line))}
.utility:disabled{opacity:.42;cursor:not-allowed}
.tts-toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:10px;padding:10px 11px;border:1px solid var(--line);border-radius:11px;background:color-mix(in srgb,var(--surface) 92%,var(--primary) 8%)}
.tts-controls{gap:7px}.tts-controls label,.tts-hint{font-size:.67rem;color:var(--muted)}
.tts-controls select{max-width:130px;padding:7px 8px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);font:inherit;font-size:.68rem}
.tts-play{color:var(--primary)}.tts-hint{line-height:1.7}
.tts-audio{width:100%;height:38px;margin-top:8px;accent-color:var(--primary)}

.analytics-panel,.history-panel{margin-top:20px}
.analytics-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.analytics-card{padding:14px;border:1px solid var(--line);border-radius:13px;background:color-mix(in srgb,var(--surface) 90%,var(--primary) 10%)}
.analytics-card span{display:block;color:var(--muted);font-size:.67rem}.analytics-card strong{display:block;margin-top:6px;font-size:1.25rem;font-weight:950;direction:ltr;text-align:start}
.history-list{display:grid;gap:9px}.history-row{display:flex;align-items:center;gap:12px;padding:10px 12px;border:1px solid var(--line);border-radius:12px;background:var(--surface)}
.history-icon{width:38px;height:38px;display:grid;place-items:center;flex:0 0 38px;border-radius:10px;background:var(--soft);color:var(--primary);font-size:1.1rem}
.history-meta{min-width:0;flex:1}.history-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:.76rem;font-weight:850}.history-detail{margin-top:3px;color:var(--muted);font-size:.64rem;line-height:1.7}
.history-actions{display:flex;gap:6px}.history-actions .utility{min-height:31px;padding:6px 8px}
.history-empty{padding:16px;border:1px dashed var(--line);border-radius:11px;color:var(--muted);font-size:.74rem;text-align:center;background:color-mix(in srgb,var(--surface) 90%,var(--primary) 10%)}
:root[data-theme="dark"] .quality-metric,:root[data-theme="dark"] .analytics-card,:root[data-theme="dark"] .history-row,:root[data-theme="dark"] .tts-toolbar,:root[data-theme="dark"] .tts-controls select{background:#1b2740;border-color:#34415d;color:var(--ink)}
:root[data-theme="dark"] .quality-badge.good,:root[data-theme="dark"] .quality-chip.good,:root[data-theme="dark"] .confidence.high{background:#153d35;color:#72e0ba}
:root[data-theme="dark"] .quality-badge.fair,:root[data-theme="dark"] .quality-chip.fair,:root[data-theme="dark"] .confidence.medium{background:#45371d;color:#f5cf79}
:root[data-theme="dark"] .quality-badge.poor,:root[data-theme="dark"] .quality-chip.poor,:root[data-theme="dark"] .confidence.low{background:#482634;color:#ff9bad}
:root[data-theme="dark"] .quality-advice,:root[data-theme="dark"] .history-empty{background:#202b43;color:#d7def0}
@media(max-width:700px){.quality-grid,.analytics-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:560px){.quality-panel,.analytics-panel,.history-panel{padding:16px}.quality-head,.section-head{align-items:flex-start}.quality-head{flex-direction:column}.editor-toolbar{align-items:flex-start;flex-direction:column}.editor-buttons{width:100%}.history-row{align-items:flex-start}.history-actions{flex-direction:column}.history-actions .utility{font-size:.63rem}.tts-toolbar{align-items:flex-start;flex-direction:column}.tts-controls{width:100%}.tts-controls select{flex:1;max-width:none}}

</style>
</head>
<body>
<div class="shell">
<nav class="topbar" aria-label="نوار بالای صفحه">
  <div class="brand"><div class="brand-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 4.5h9l5 5v10A1.5 1.5 0 0 1 17.5 21h-12A1.5 1.5 0 0 1 4 19.5v-13A2 2 0 0 1 6 4.5Z"/><path d="M14 4.5v5h5M8 13h8M8 16.5h6"/></svg></div><div><div class="brand-name" data-i18n="brandName">واژه‌نگر</div><div class="brand-caption" data-i18n="brandCaption">سامانه هوشمند استخراج متن</div></div></div>
  <div class="top-actions">
    <div class="status-pill"><span class="dot"></span><span data-i18n="statusReady">موتور تشخیص آماده است</span></div>
    <div class="palette-picker" role="group" aria-label="Color theme">
      <button class="palette-btn green" type="button" data-palette="green" aria-label="Green theme" title="Green theme"><span></span></button>
      <button class="palette-btn blue" type="button" data-palette="blue" aria-label="Blue theme" title="Blue theme"><span></span></button>
      <button class="palette-btn purple" type="button" data-palette="purple" aria-label="Purple theme" title="Purple theme"><span></span></button>
    </div>
    <button class="toolbar-btn" id="languageBtn" type="button" aria-label="Change language" title="Change language">EN</button>
    <button class="toolbar-btn" id="themeBtn" type="button" aria-label="تغییر پوسته" title="تغییر پوسته"><span id="themeIcon">☾</span></button>
    <button class="exit-btn" type="button" onclick="shutdownApp()" data-i18n="exit">خروج از برنامه</button>
  </div>
</nav>
<header class="hero"><div class="hero-content">
  <div class="eyebrow" data-i18n="heroEyebrow"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1"/><circle cx="12" cy="12" r="4"/></svg> پردازش هوشمند تصویر · Keyboard AI</div>
  <h1 data-i18n="heroTitle">متنِ داخل تصویر را<br>ساده و دقیق استخراج کن.</h1><p data-i18n="heroDescription">تصویر تابلوها و نوشته‌های محیطی را بارگذاری کن تا واژه‌نگر متن آن‌ها را شناسایی و مرتب‌سازی کند.</p>
  <div class="hero-meta"><span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="m5 12 4 4L19 6"/></svg> <span data-i18n="heroMeta1">تشخیص و استخراج متن</span></span><span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M4 12h16M4 17h10"/></svg> <span data-i18n="heroMeta2">مرتب‌سازی متن فارسی</span></span><span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3v18m9-9H3"/></svg> <span data-i18n="heroMeta3">خروجی قابل ویرایش</span></span></div>
</div></header>
<main>
<div class="workspace">
<section class="panel upload-panel" aria-labelledby="uploadTitle">
  <div class="heading"><div><h2 id="uploadTitle" data-i18n="uploadTitle">بارگذاری تصویر</h2><p data-i18n="uploadDescription">یک تصویر واضح از تابلو یا نوشته موردنظر انتخاب کن.</p></div><span class="step">۰۱</span></div>
  <div class="dropzone" id="dropArea" role="button" tabindex="0" aria-label="انتخاب یا رها کردن تصویر">
    <input class="file-input" type="file" id="fileInput" accept="image/png,image/jpeg,image/webp" multiple>
    <div class="upload-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M5 14v4.5A1.5 1.5 0 0 0 6.5 20h11a1.5 1.5 0 0 0 1.5-1.5V14"/></svg></div>
    <div class="drop-title" data-i18n="dropTitle">تصویرت را اینجا رها کن</div><div class="drop-sub" data-i18n="dropSubtitle">یا <span class="browse">برای انتخاب فایل کلیک کن</span></div>
    <div class="formats"><span class="format">JPG</span><span class="format">PNG</span><span class="format">WEBP</span></div>
  </div>
  <div class="preview" id="previewContainer">
    <div class="preview-head">
      <div><div class="file-name" id="fileCount">۰ تصویر انتخاب‌شده</div><div class="file-size" id="fileQueueSize">۰ بایت</div></div>
      <button class="utility" id="clearFilesBtn" type="button" data-i18n="clearAll">حذف همه</button>
    </div>
    <div class="file-queue" id="fileQueue" aria-live="polite"></div>
    <div class="image-note" data-i18n="queueNote">تصاویر به‌ترتیب انتخاب، به‌صورت جداگانه پردازش می‌شوند.</div>
  </div>

  <section class="quality-panel" id="qualityPanel" aria-labelledby="qualityTitle" style="display:none">
    <div class="quality-head">
      <div>
        <h3 id="qualityTitle" data-i18n="qualityTitle">تحلیل کیفیت تصویر</h3>
        <p data-i18n="qualitySubtitle">بررسی اولیه وضوح، تاری، نور و کنتراست پیش از OCR</p>
      </div>
      <span class="quality-badge pending" id="qualityStatus" data-i18n="qualityAnalyzing">در حال بررسی</span>
    </div>
    <div class="quality-grid">
      <div class="quality-metric"><span data-i18n="qualityResolution">وضوح تصویر</span><strong id="qualityResolution">—</strong><small id="qualityResolutionHint">—</small></div>
      <div class="quality-metric"><span data-i18n="qualityBrightness">روشنایی</span><strong id="qualityBrightness">—</strong><small id="qualityBrightnessHint">—</small></div>
      <div class="quality-metric"><span data-i18n="qualitySharpness">وضوح لبه‌ها</span><strong id="qualitySharpness">—</strong><small id="qualitySharpnessHint">—</small></div>
      <div class="quality-metric"><span data-i18n="qualityContrast">کنتراست</span><strong id="qualityContrast">—</strong><small id="qualityContrastHint">—</small></div>
    </div>
    <p class="quality-advice" id="qualityAdvice" aria-live="polite"></p>
    <p class="quality-footnote" data-i18n="qualityDisclaimer">این تحلیل تقریبی و محلی است؛ نتیجه نهایی به محتوای تصویر و عملکرد OCR بستگی دارد.</p>
  </section>

  <button id="submitBtn" class="primary-btn" type="button" disabled><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 5h16v14H4zM8 9h8M8 13h5"/><path d="m15 17 2 2 4-4"/></svg> <span data-i18n="processButton">شروع پردازش و استخراج متن</span></button>
</section>
<aside class="panel side-panel" aria-labelledby="workflowTitle"><h2 class="side-title" id="workflowTitle" data-i18n="workflowTitle">چطور کار می‌کند؟</h2>
  <div class="workflow">
    <div class="workflow-item"><div class="workflow-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/></svg></div><div><strong data-i18n="step1Title">۱. انتخاب تصویر</strong><p data-i18n="step1Description">تصویر تابلو یا نوشته را از دستگاهت انتخاب کن.</p></div></div>
    <div class="workflow-item"><div class="workflow-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M4 12h11M4 17h7"/><path d="m17 15 2 2 3-4"/></svg></div><div><strong data-i18n="step2Title">۲. تحلیل هوشمند</strong><p data-i18n="step2Description">موتور OCR نواحی متنی را شناسایی و متن را استخراج می‌کند.</p></div></div>
    <div class="workflow-item"><div class="workflow-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M8 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/><path d="M15 3h6v6M10 14 21 3"/><path d="M7 10h3M7 14h2"/></svg></div><div><strong data-i18n="step3Title">۳. دریافت نتیجه</strong><p data-i18n="step3Description">متن نهایی را ویرایش، کپی یا به‌صورت فایل ذخیره کن.</p></div></div>
  </div><div class="divider"></div><div class="tip"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-4"/></svg><span data-i18n="tipText">برای نتیجه بهتر، تصویری واضح و با نور مناسب انتخاب کن. متن‌های خیلی کوچک یا تار ممکن است دقیق تشخیص داده نشوند.</span></div>
</aside>
</div>
<section class="panel loading" id="loadingIndicator" aria-live="polite"><div class="loading-top"><div class="loading-label"><span class="spinner"></span><span id="loadingMessage">در حال ارسال و تحلیل تصویر...</span></div><span class="progress-number" id="progressNumber">۰٪</span></div><div class="progress-track"><div class="progress-fill" id="progressFill"></div></div><div class="loading-hint" data-i18n="loadingHint">لطفاً تا پایان پردازش، این صفحه را نبند.</div></section>
<section class="panel results" id="resultsSection" aria-labelledby="resultsTitle">
  <div class="batch-selector" id="batchSelector" style="display:none">
    <label for="resultImageSelect" data-i18n="viewResultFor">نمایش نتیجه تصویر</label>
    <select id="resultImageSelect" aria-label="Select processed image"></select>
  </div>
  <div class="visual-panel" aria-labelledby="visualTitle">
    <div class="visual-header">
      <div><h3 id="visualTitle" data-i18n="visualTitle">تصویر و کادرهای تشخیص</h3><p data-i18n="visualDescription">برای مشاهده هر بخش، روی کادر یا متن متناظر کلیک کن.</p></div>
      <div class="zoom-controls" aria-label="Image zoom controls">
        <button class="zoom-btn" id="zoomOutBtn" type="button" aria-label="Zoom out" title="Zoom out">−</button>
        <span class="zoom-value" id="zoomValue">۱۰۰٪</span>
        <button class="zoom-btn" id="zoomInBtn" type="button" aria-label="Zoom in" title="Zoom in">+</button>
        <button class="zoom-btn fit-btn" id="zoomFitBtn" type="button" data-i18n="fitImage">نمایش کامل</button>
      </div>
    </div>
    <div class="image-viewport" id="imageViewport">
      <div class="image-stage" id="imageStage">
        <div class="image-stage-inner" id="imageStageInner">
          <img id="overlayImage" alt="تصویر همراه با کادرهای تشخیص">
          <svg id="boxesOverlay" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Detected text regions"></svg>
        </div>
      </div>
      <div class="no-boxes" id="noBoxesMessage" data-i18n="noBoxes">برای این تصویر کادر قابل نمایشی دریافت نشد.</div>
    </div>
    <div class="viewer-footer">
      <span class="heat-legend-item"><i class="heat-dot high"></i><span data-i18n="heatHigh">اطمینان بالا</span></span>
      <span class="heat-legend-item"><i class="heat-dot medium"></i><span data-i18n="heatMedium">اطمینان متوسط</span></span>
      <span class="heat-legend-item"><i class="heat-dot low"></i><span data-i18n="heatLow">اطمینان پایین</span></span>
      <span class="viewer-shortcut" data-i18n="zoomHint">برای بزرگ‌نمایی از دکمه‌های + و − استفاده کن.</span>
    </div>
  </div>
  <div class="results-head"><div class="results-heading"><h2 id="resultsTitle" data-i18n="resultsTitle">نتیجه استخراج متن</h2><p id="resultSubtitle" data-i18n="resultSubtitle">متن شناسایی‌شده در تصویر</p></div><div class="actions"><button class="utility" id="copyBtn" type="button"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></svg> <span data-i18n="copyText">کپی متن</span></button><button class="utility" id="downloadBtn" type="button"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3v12m0 0 4-4m-4 4-4-4"/><path d="M4 17v3h16v-3"/></svg> <span data-i18n="downloadText">دانلود TXT</span></button><button class="utility pdf-btn" id="pdfBtn" type="button"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M6 3h9l4 4v14H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z"/><path d="M14 3v5h5M8 13h8M8 17h5"/></svg> <span data-i18n="pdfExport">خروجی PDF</span></button></div></div>
  <div class="stats"><div class="stat"><div class="stat-label" data-i18n="statDetected">تعداد متن‌های شناسایی‌شده</div><div class="stat-value" id="countStat">۰</div></div><div class="stat"><div class="stat-label" data-i18n="statConfidence">میانگین اطمینان</div><div class="stat-value" id="confidenceStat">—</div></div><div class="stat"><div class="stat-label" data-i18n="statCharacters">تعداد نویسه‌ها</div><div class="stat-value" id="characterStat">۰</div></div></div>
  <label class="result-label" for="resultsText"><span data-i18n="extractedLabel">متن استخراج‌شده</span> <span class="hint" data-i18n="editHint">می‌توانی متن را همین‌جا ویرایش کنی.</span></label>
  <div class="editor-toolbar">
    <span class="editor-state" id="editorSaveState" aria-live="polite" data-i18n="editorOriginal">متن اصلی OCR</span>
    <div class="editor-buttons">
      <button class="utility editor-save" id="saveEditedBtn" type="button" disabled data-i18n="saveEdits">ذخیره اصلاحات</button>
      <button class="utility" id="resetEditedBtn" type="button" disabled data-i18n="restoreOriginal">بازگردانی متن اولیه</button>
    </div>
  </div>
  <textarea class="results-text" id="resultsText" spellcheck="false" placeholder="متن استخراج‌شده اینجا نمایش داده می‌شود..." data-i18n-placeholder="resultPlaceholder"></textarea>
  <div class="tts-toolbar">
    <div class="tts-controls">
      <label for="ttsLanguage" data-i18n="ttsLanguageLabel">زبان گفتار</label>
      <select id="ttsLanguage" aria-label="Speech language">
        <option value="auto" data-i18n-option="ttsAuto">تشخیص خودکار</option>
        <option value="fa" data-i18n-option="ttsPersian">فارسی</option>
        <option value="en" data-i18n-option="ttsEnglish">انگلیسی</option>
      </select>
      <select id="ttsVoice" aria-label="Speech voice">
        <option value="female" data-i18n-option="ttsFemale">صدای زن</option>
        <option value="male" data-i18n-option="ttsMale">صدای مرد</option>
      </select>
      <button class="utility tts-play" id="ttsPlayBtn" type="button"><span aria-hidden="true">▶</span> <span data-i18n="ttsPlay">ساخت و پخش صدا</span></button>
      <button class="utility" id="ttsStopBtn" type="button" disabled><span aria-hidden="true">■</span> <span data-i18n="ttsStop">توقف</span></button>
    </div>
    <span class="tts-hint" data-i18n="ttsHint">برای صدای فارسی از گوینده آنلاین فارسی استفاده می‌شود؛ اتصال اینترنت لازم است.</span>
    <audio class="tts-audio" id="ttsAudio" controls preload="none" style="display:none"></audio>
  </div>

  <details class="detections" id="detectionsDetails"><summary data-i18n="detailsSummary">نمایش جزئیات تشخیص‌ها و میزان اطمینان</summary><div class="detection-items" id="detectionItems"></div></details>
</section>

<section class="analytics-panel panel" id="analyticsPanel" aria-labelledby="analyticsTitle">
  <div class="section-head">
    <div><h2 id="analyticsTitle" data-i18n="analyticsTitle">آمار هوشمند</h2><p data-i18n="analyticsSubtitle">آمار تجمیعی پردازش‌های ذخیره‌شده در همین مرورگر</p></div>
    <button class="utility" id="refreshAnalyticsBtn" type="button" data-i18n="refreshAnalytics">به‌روزرسانی</button>
  </div>
  <div class="analytics-grid">
    <div class="analytics-card"><span data-i18n="analyticsImages">تصاویر پردازش‌شده</span><strong id="analyticsImages">۰</strong></div>
    <div class="analytics-card"><span data-i18n="analyticsRegions">ناحیه‌های متنی</span><strong id="analyticsRegions">۰</strong></div>
    <div class="analytics-card"><span data-i18n="analyticsAverage">میانگین اطمینان</span><strong id="analyticsAverage">—</strong></div>
    <div class="analytics-card"><span data-i18n="analyticsEdited">متن‌های اصلاح‌شده</span><strong id="analyticsEdited">۰</strong></div>
  </div>
</section>
<section class="history-panel panel" id="historyPanel" aria-labelledby="historyTitle">
  <div class="section-head">
    <div><h2 id="historyTitle" data-i18n="historyTitle">تاریخچه پردازش</h2><p data-i18n="historySubtitle">تصاویر و نتایج فقط در حافظه محلی همین مرورگر ذخیره می‌شوند.</p></div>
    <button class="utility" id="clearHistoryBtn" type="button" data-i18n="clearHistory">پاک‌کردن تاریخچه</button>
  </div>
  <div class="history-empty" id="historyEmpty" data-i18n="historyEmpty">هنوز پردازشی در تاریخچه ذخیره نشده است.</div>
  <div class="history-list" id="historyList"></div>
</section>

</main>
<footer>
  <p>
    <span data-i18n="footerCredit">طراحی و توسعه توسط</span>
    <a href="https://www.linkedin.com/in/rozhan-agha-alizadeh-1b9911452/" target="_blank" rel="noopener noreferrer" class="author-link">
      <strong>Rozhan Agha Alizadeh</strong>
    </a>
    · <span data-i18n="footerTeam">تیم ۳۶</span> · <span data-i18n="footerVersion">نسخه ۱.۵.۵</span>
  </p>
  <p data-i18n="footerEvent">ارائه‌شده در رویداد استعدادیابی کی‌بُرد</p>
</footer>
</div>
<div class="toast" id="toast" role="status" aria-live="polite"></div>
<script>
const $ = id => document.getElementById(id);
const dropArea=$('dropArea'), fileInput=$('fileInput'), previewContainer=$('previewContainer'), submitBtn=$('submitBtn'), loadingIndicator=$('loadingIndicator'), resultsSection=$('resultsSection'), resultsText=$('resultsText'), detectionItems=$('detectionItems'), toast=$('toast');
let selectedFiles=[], batchResults=[], activeResultIndex=0, toastTimer=null, currentResults=[], selectedDetection=-1, isProcessing=false;
let currentLanguage='fa', currentTheme='light', currentPalette='purple', currentZoom=1, baseImageWidth=0, baseImageHeight=0;
let activeTtsObjectUrl=null;

const translations={
 fa:{
  pageTitle:'واژه‌نگر | استخراج هوشمند متن',brandName:'واژه‌نگر',brandCaption:'VajehNegar 2.0 · سکوی هوشمند OCR',statusReady:'موتور تشخیص آماده است',exit:'خروج از برنامه',
  heroEyebrow:'پردازش هوشمند تصویر · Keyboard AI',heroTitle:'متنِ داخل تصویر را<br>ساده و دقیق استخراج کن.',heroDescription:'تصویر تابلوها و نوشته‌های محیطی را بارگذاری کن تا واژه‌نگر متن آن‌ها را شناسایی و مرتب‌سازی کند.',heroMeta1:'تشخیص و استخراج متن',heroMeta2:'مرتب‌سازی متن فارسی',heroMeta3:'خروجی قابل ویرایش',
  uploadTitle:'بارگذاری تصاویر',uploadDescription:'یک یا چند تصویر واضح از تابلو یا نوشته موردنظر انتخاب کن.',dropTitle:'تصاویرت را اینجا رها کن',dropSubtitle:'یا <span class="browse">برای انتخاب فایل‌ها کلیک کن</span>',previewNote:'تصاویر انتخاب‌شده در صف پردازش قرار می‌گیرند',processButton:'شروع پردازش و استخراج متن',processCount:n=>`پردازش ${n} تصویر`,selectedImages:n=>`${n} تصویر انتخاب شده`,queueNote:'تصاویر به‌ترتیب انتخاب، به‌صورت جداگانه پردازش می‌شوند.',clearAll:'حذف همه',removeFile:'حذف تصویر',
  workflowTitle:'چطور کار می‌کند؟',step1Title:'۱. انتخاب تصاویر',step1Description:'یک یا چند تصویر تابلو یا نوشته را انتخاب کن.',step2Title:'۲. تحلیل هوشمند',step2Description:'موتور OCR تصاویر را یکی‌یکی تحلیل و متن را استخراج می‌کند.',step3Title:'۳. دریافت نتیجه',step3Description:'نتیجه هر تصویر را بررسی، ویرایش، کپی یا ذخیره کن.',tipText:'برای نتیجه بهتر، تصاویر واضح و با نور مناسب انتخاب کن. متن‌های خیلی کوچک یا تار ممکن است دقیق تشخیص داده نشوند.',loadingHint:'لطفاً تا پایان پردازش همه تصاویر، این صفحه را نبند.',
  visualTitle:'تصویر و کادرهای تشخیص',visualDescription:'برای مشاهده هر بخش، روی کادر یا متن متناظر کلیک کن.',fitImage:'نمایش کامل',noBoxes:'برای این تصویر کادر قابل نمایشی دریافت نشد.',boxLegend:'کادرهای رنگی، نواحی متن شناسایی‌شده را نشان می‌دهند.',zoomHint:'برای بزرگ‌نمایی از دکمه‌های + و − استفاده کن.',
  viewResultFor:'نمایش نتیجه تصویر',resultsTitle:'نتیجه استخراج متن',resultSubtitle:'متن شناسایی‌شده در تصویر',copyText:'کپی متن',downloadText:'دانلود TXT',pdfExport:'خروجی PDF',statDetected:'تعداد متن‌های شناسایی‌شده',statConfidence:'میانگین اطمینان',statCharacters:'تعداد نویسه‌ها',extractedLabel:'متن استخراج‌شده',editHint:'می‌توانی متن را همین‌جا ویرایش کنی.',resultPlaceholder:'متن استخراج‌شده اینجا نمایش داده می‌شود...',detailsSummary:'نمایش جزئیات تشخیص‌ها و میزان اطمینان',
  footerCredit:'طراحی و توسعه توسط',footerTeam:'تیم ۳۶',footerVersion:'نسخه ۲.۱',footerEvent:'ارائه‌شده در رویداد استعدادیابی کی‌بُرد',
  chooseImage:'ابتدا حداقل یک تصویر انتخاب کن.',badFormat:'بعضی فایل‌ها فرمت پشتیبانی‌شده ندارند؛ از JPG، PNG یا WEBP استفاده کن.',uploading:'در حال آماده‌سازی پردازش...',analyzing:'تصویر ارسال شد؛ در حال تحلیل و استخراج متن...',sending:'در حال ارسال تصویر به سرور...',processingImage:(i,n,name)=>`در حال پردازش تصویر ${i} از ${n}: ${name}`,finished:'پردازش به پایان رسید.',success:'پردازش تصویر با موفقیت انجام شد.',batchSuccess:(ok,total)=>`${ok} تصویر از ${total} تصویر با موفقیت پردازش شد.`,batchPartial:(ok,total,failed)=>`${ok} تصویر از ${total} تصویر پردازش شد؛ ${failed} تصویر ناموفق بود.`,batchFailed:'پردازش هیچ‌کدام از تصاویر موفق نبود.',invalidResponse:'پاسخ نامعتبر از سرور دریافت شد.',serverError:'در پردازش تصویر خطایی رخ داد.',connectionError:'ارتباط با سرور برقرار نشد؛ اجرای برنامه را بررسی کن.',timeoutError:'زمان پاسخ‌گویی سرور به پایان رسید. دوباره تلاش کن.',emptyText:'در این تصویر متنی با اطمینان کافی شناسایی نشد.',foundText:n=>`${n} بخش متنی در تصویر شناسایی شد.`,noText:'متنی برای نمایش وجود ندارد. می‌توانی تصویر واضح‌تری انتخاب کنی.',copyEmpty:'متنی برای کپی‌کردن وجود ندارد.',copied:'متن با موفقیت کپی شد.',copyFailed:'کپی خودکار انجام نشد؛ متن را انتخاب و کپی کن.',downloadEmpty:'نتیجه‌ای برای دانلود وجود ندارد.',downloadReady:'فایل متن آماده شد.',pdfEmpty:'نتیجه‌ای برای ساخت PDF وجود ندارد.',pdfReady:'گزارش آماده چاپ است؛ در پنجره بازشده گزینه Save as PDF را انتخاب کن.',pdfBlocked:'پنجره گزارش باز نشد؛ اجازه بازشدن پنجره جدید را در مرورگر فعال کن.',shutdownConfirm:'با خروج، سرور برنامه نیز متوقف می‌شود. مطمئنی؟',shutdownSent:'درخواست بستن برنامه ارسال شد. می‌توانی این صفحه را ببندی.',shutdownFailed:'ارسال درخواست خروج ناموفق بود.',toggleTheme:'تغییر پوسته',darkMode:'فعال‌سازی حالت تاریک',lightMode:'فعال‌سازی حالت روشن',paletteGreen:'تم سبز',paletteBlue:'تم آبی',palettePurple:'تم بنفش',
  qualityTitle:'تحلیل کیفیت تصویر',qualitySubtitle:'بررسی اولیه وضوح، تاری، نور و کنتراست پیش از OCR',qualityAnalyzing:'در حال بررسی',qualityResolution:'وضوح تصویر',qualityBrightness:'روشنایی',qualitySharpness:'وضوح لبه‌ها',qualityContrast:'کنتراست',qualityGood:'مناسب',qualityFair:'متوسط',qualityPoor:'نیازمند توجه',qualityPending:'در انتظار تحلیل',qualityPixels:'پیکسل',qualityAdviceGood:'کیفیت کلی تصویر برای شروع OCR مناسب به نظر می‌رسد؛ با این حال نتیجه نهایی به محتوای تصویر بستگی دارد.',qualityAdviceFair:'کیفیت تصویر متوسط است. در صورت امکان نور بهتر، فوکوس دقیق‌تر یا تصویر با وضوح بالاتر انتخاب کن.',qualityAdvicePoor:'ممکن است کیفیت تصویر روی تشخیص متن اثر منفی بگذارد. تصویر واضح‌تر، روشن‌تر و بدون لرزش تهیه کن.',qualityDimLow:'ابعاد تصویر کوچک است',qualityDimGood:'ابعاد مناسب',qualityBrightLow:'تصویر کم‌نور است',qualityBrightHigh:'تصویر بیش از حد روشن است',qualityBrightGood:'نور مناسب',qualityBlur:'احتمال تاری یا فوکوس ضعیف',qualitySharp:'لبه‌ها نسبتاً واضح‌اند',qualityContrastLow:'کنتراست پایین است',qualityContrastGood:'کنتراست قابل قبول',qualityDisclaimer:'این تحلیل تقریبی و محلی است؛ نتیجه نهایی به محتوای تصویر و عملکرد OCR بستگی دارد.',
   heatHigh:'اطمینان بالا',heatMedium:'اطمینان متوسط',heatLow:'اطمینان پایین',editorOriginal:'متن اصلی OCR',editorUnsaved:'تغییرات ذخیره‌نشده',editorSaved:'اصلاحات ذخیره شد',saveEdits:'ذخیره اصلاحات',restoreOriginal:'بازگردانی متن اولیه',savedEdits:'اصلاحات در تاریخچه ذخیره شد.',restoredOriginal:'متن اولیه بازگردانده شد.',
   ttsLanguageLabel:'زبان گفتار',ttsAuto:'تشخیص خودکار',ttsPersian:'فارسی',ttsEnglish:'انگلیسی',ttsFemale:'صدای زن',ttsMale:'صدای مرد',ttsPlay:'ساخت و پخش صدا',ttsStop:'توقف',ttsHint:'متن برای ساخت صدا به سرویس آنلاین Microsoft Edge TTS فرستاده می‌شود؛ اتصال اینترنت لازم است.',ttsEmpty:'متنی برای خواندن وجود ندارد.',ttsUnsupported:'تبدیل متن به گفتار در دسترس نیست.',ttsStarted:'صدا آماده پخش است.',ttsNoVoice:'صدای موردنظر در دسترس نیست.',ttsGenerating:'در حال ساخت فایل صوتی...',ttsInstallMissing:'کتابخانه edge-tts نصب نیست. دستور نصب را در ترمینال اجرا کن.',ttsNetworkError:'ساخت صدا ناموفق بود؛ اتصال اینترنت را بررسی کن.',ttsClickPlay:'صدا آماده است؛ برای پخش روی دکمه پخش فایل صوتی بزن.',
   analyticsTitle:'آمار هوشمند',analyticsSubtitle:'آمار تجمیعی پردازش‌های ذخیره‌شده در همین مرورگر',refreshAnalytics:'به‌روزرسانی',analyticsImages:'تصاویر پردازش‌شده',analyticsRegions:'ناحیه‌های متنی',analyticsAverage:'میانگین اطمینان',analyticsEdited:'متن‌های اصلاح‌شده',historyTitle:'تاریخچه پردازش',historySubtitle:'تصاویر و نتایج فقط در حافظه محلی همین مرورگر ذخیره می‌شوند.',historyEmpty:'هنوز پردازشی در تاریخچه ذخیره نشده است.',clearHistory:'پاک‌کردن تاریخچه',confirmClearHistory:'تمام موارد تاریخچه این مرورگر پاک شوند؟',historyCleared:'تاریخچه پاک شد.',historyLoad:'بازکردن',historyOpened:'نتیجه از تاریخچه بارگذاری شد.',historyDelete:'حذف',historyMeta:(count,avg,date)=>`${count} ناحیه متنی · میانگین اطمینان ${avg} · ${date}`,historySaveFailed:'ذخیره تاریخچه انجام نشد؛ ممکن است فضای مرورگر کافی نباشد.',historyUnavailable:'ذخیره‌سازی محلی تاریخچه در این مرورگر در دسترس نیست.',historyDeleted:'مورد از تاریخچه حذف شد.',
   detectionItem:(n,text)=>`بخش ${n}: ${text}`,zoomOut:'کوچک‌نمایی',zoomIn:'بزرگ‌نمایی',remove:'حذف'
 },
 en:{
  pageTitle:'VajehNegar | Intelligent Text Extraction',brandName:'VajehNegar',brandCaption:'VajehNegar 2.0 · Smart OCR Platform',statusReady:'OCR engine is ready',exit:'Exit',
  heroEyebrow:'AI-powered image processing · Keyboard AI',heroTitle:'Extract text from images<br>quickly and accurately.',heroDescription:'Upload images of signs and environmental text. VajehNegar detects and organizes the text for you.',heroMeta1:'Text detection & extraction',heroMeta2:'Persian text organization',heroMeta3:'Editable output',
  uploadTitle:'Upload images',uploadDescription:'Choose one or more clear images of signs or text.',dropTitle:'Drop your images here',dropSubtitle:'or <span class="browse">click to browse files</span>',previewNote:'Selected images are queued for processing',processButton:'Start OCR processing',processCount:n=>`Process ${n} images`,selectedImages:n=>`${n} image(s) selected`,queueNote:'Images are processed one at a time in the order selected.',clearAll:'Clear all',removeFile:'Remove image',
  workflowTitle:'How it works',step1Title:'1. Choose images',step1Description:'Select one or more images of signs or text.',step2Title:'2. Smart analysis',step2Description:'The OCR engine analyzes images one by one and extracts their text.',step3Title:'3. Get the results',step3Description:'Review, edit, copy, or save each image result.',tipText:'For better results, use clear, well-lit images. Very small or blurry text may be harder to recognize.',loadingHint:'Please keep this page open until all images have been processed.',
  visualTitle:'Image and detection boxes',visualDescription:'Click a box or its matching text entry to inspect a detected region.',fitImage:'Fit image',noBoxes:'No displayable detection boxes were returned for this image.',boxLegend:'Colored boxes mark the text regions detected by OCR.',zoomHint:'Use + and − to zoom in or out.',
  viewResultFor:'View result for image',resultsTitle:'Extraction results',resultSubtitle:'Text recognized in the image',copyText:'Copy text',downloadText:'Download TXT',pdfExport:'Export PDF',statDetected:'Detected text regions',statConfidence:'Average confidence',statCharacters:'Character count',extractedLabel:'Extracted text',editHint:'You can edit the text here.',resultPlaceholder:'Extracted text will appear here...',detailsSummary:'Detection details and confidence scores',
  footerCredit:'Designed and developed by',footerTeam:'Team 36',footerVersion:'Version 2.1',footerEvent:'Presented at the Kibord Talent Identification Event',
  chooseImage:'Please choose at least one image first.',badFormat:'Some files have unsupported formats. Please use JPG, PNG, or WEBP.',uploading:'Preparing batch processing...',analyzing:'Image uploaded; analyzing and extracting text...',sending:'Uploading image to the server...',processingImage:(i,n,name)=>`Processing image ${i} of ${n}: ${name}`,finished:'Processing completed.',success:'Image processed successfully.',batchSuccess:(ok,total)=>`Successfully processed ${ok} of ${total} images.`,batchPartial:(ok,total,failed)=>`Processed ${ok} of ${total} images; ${failed} failed.`,batchFailed:'None of the images could be processed.',invalidResponse:'The server returned an invalid response.',serverError:'An error occurred while processing the image.',connectionError:'Could not connect to the server. Check that the app is running.',timeoutError:'The server took too long to respond. Please try again.',emptyText:'No text was recognized with sufficient confidence.',foundText:n=>`${n} text regions detected in this image.`,noText:'There is no text to display. Try a clearer image.',copyEmpty:'There is no text to copy.',copied:'Text copied successfully.',copyFailed:'Automatic copying failed. Please select and copy the text manually.',downloadEmpty:'There are no results to download.',downloadReady:'The text file is ready.',pdfEmpty:'There are no results to export as PDF.',pdfReady:'The report is ready to print. Choose Save as PDF in the print dialog.',pdfBlocked:'The report window was blocked. Please allow pop-ups in your browser.',shutdownConfirm:'The application server will also stop when you exit. Continue?',shutdownSent:'The shutdown request was sent. You can close this page.',shutdownFailed:'Could not send the shutdown request.',toggleTheme:'Toggle theme',darkMode:'Enable dark mode',lightMode:'Enable light mode',paletteGreen:'Green theme',paletteBlue:'Blue theme',palettePurple:'Purple theme',
  qualityTitle:'Image Quality Analyzer',qualitySubtitle:'A quick check of resolution, blur, lighting, and contrast before OCR',qualityAnalyzing:'Analyzing',qualityResolution:'Resolution',qualityBrightness:'Brightness',qualitySharpness:'Sharpness',qualityContrast:'Contrast',qualityGood:'Good',qualityFair:'Fair',qualityPoor:'Needs attention',qualityPending:'Pending',qualityPixels:'pixels',qualityAdviceGood:'The image appears suitable for OCR. Actual recognition still depends on the image content.',qualityAdviceFair:'Image quality is moderate. When possible, improve lighting, focus, or resolution.',qualityAdvicePoor:'Image quality may affect recognition. Try a clearer, brighter, and steadier image.',qualityDimLow:'Image dimensions are small',qualityDimGood:'Resolution is suitable',qualityBrightLow:'Image is too dark',qualityBrightHigh:'Image is too bright',qualityBrightGood:'Lighting is suitable',qualityBlur:'Possible blur or weak focus',qualitySharp:'Edges look reasonably sharp',qualityContrastLow:'Low contrast',qualityContrastGood:'Contrast is acceptable',qualityDisclaimer:'This is a local, heuristic estimate; actual results depend on image content and OCR performance.',
   heatHigh:'High confidence',heatMedium:'Medium confidence',heatLow:'Low confidence',editorOriginal:'Original OCR text',editorUnsaved:'Unsaved changes',editorSaved:'Edits saved',saveEdits:'Save edits',restoreOriginal:'Restore original',savedEdits:'Edits saved to history.',restoredOriginal:'Original OCR text restored.',
   ttsLanguageLabel:'Speech language',ttsAuto:'Auto detect',ttsPersian:'Persian',ttsEnglish:'English',ttsFemale:'Female voice',ttsMale:'Male voice',ttsPlay:'Generate and play audio',ttsStop:'Stop',ttsHint:'Text is sent to Microsoft Edge TTS to generate audio; an internet connection is required.',ttsEmpty:'There is no text to read.',ttsUnsupported:'Text-to-speech is unavailable.',ttsStarted:'Audio is ready to play.',ttsNoVoice:'The selected voice is unavailable.',ttsGenerating:'Generating audio...',ttsInstallMissing:'edge-tts is not installed. Run the installation command in your terminal.',ttsNetworkError:'Audio generation failed. Check your internet connection.',ttsClickPlay:'Audio is ready. Press Play in the audio player.',
   analyticsTitle:'Smart Analytics',analyticsSubtitle:'Aggregate statistics for processing records saved in this browser',refreshAnalytics:'Refresh',analyticsImages:'Images processed',analyticsRegions:'Text regions',analyticsAverage:'Average confidence',analyticsEdited:'Edited results',historyTitle:'Processing History',historySubtitle:'Images and results are stored locally in this browser only.',historyEmpty:'No processing records have been saved yet.',clearHistory:'Clear history',confirmClearHistory:'Clear all history records in this browser?',historyCleared:'History cleared.',historyLoad:'Open',historyOpened:'History result loaded.',historyDelete:'Delete',historyMeta:(count,avg,date)=>`${count} text regions · ${avg} average confidence · ${date}`,historySaveFailed:'History could not be saved. Browser storage may be full.',historyUnavailable:'Local history storage is not available in this browser.',historyDeleted:'History item deleted.',
   detectionItem:(n,text)=>`Region ${n}: ${text}`,zoomOut:'Zoom out',zoomIn:'Zoom in',remove:'Remove'
 }
};
function t(key,...args){const value=translations[currentLanguage][key];return typeof value==='function'?value(...args):(value??key);}
function applyLanguage(language){
  currentLanguage=language==='en'?'en':'fa';
  document.documentElement.lang=currentLanguage;document.documentElement.dir=currentLanguage==='fa'?'rtl':'ltr';
  document.title=t('pageTitle');
  document.querySelectorAll('[data-i18n]').forEach(el=>{const key=el.dataset.i18n;if(translations[currentLanguage][key]!==undefined)el.innerHTML=t(key);});
  document.querySelectorAll('[data-i18n-placeholder]').forEach(el=>{el.placeholder=t(el.dataset.i18nPlaceholder);});
   document.querySelectorAll('[data-i18n-option]').forEach(el=>{el.textContent=t(el.dataset.i18nOption);});
  $('languageBtn').textContent=currentLanguage==='fa'?'EN':'FA';
  $('languageBtn').title=currentLanguage==='fa'?'Switch to English':'تغییر زبان به فارسی';
  $('dropArea').setAttribute('aria-label',currentLanguage==='fa'?'انتخاب یا رها کردن چند تصویر':'Choose or drop multiple images');
  $('overlayImage').alt=currentLanguage==='fa'?'تصویر همراه با کادرهای تشخیص':'Image with detection boxes';
  $('resultsText').dir=currentLanguage==='fa'?'rtl':'ltr';
  $('zoomOutBtn').title=t('zoomOut');$('zoomInBtn').title=t('zoomIn');$('themeBtn').title=t('toggleTheme');
  document.querySelectorAll('.palette-btn').forEach(button=>{const key={green:'paletteGreen',blue:'paletteBlue',purple:'palettePurple'}[button.dataset.palette];button.title=t(key);button.setAttribute('aria-label',t(key));});
  renderFileQueue();
  if(selectedFiles.length)renderQualityPanel(selectedFiles[0]);
  updateEditorState(batchResults[activeResultIndex]);
  if(currentResults.length)renderDetectionList();
  if(baseImageWidth)updateZoomLayout();
  updateLoadingLanguage();
  try{localStorage.setItem('vazhenegar-language',currentLanguage);}catch(_){ }
}
function updateLoadingLanguage(){
  const message=$('loadingMessage');
  if(message && isProcessing && !message.dataset.custom)message.textContent=t('uploading');
}
function applyTheme(theme){
  currentTheme=theme==='dark'?'dark':'light';document.documentElement.dataset.theme=currentTheme;
  $('themeIcon').textContent=currentTheme==='dark'?'☀':'☾';
  $('themeBtn').setAttribute('aria-label',currentTheme==='dark'?t('lightMode'):t('darkMode'));
  $('themeBtn').title=currentTheme==='dark'?t('lightMode'):t('darkMode');
  try{localStorage.setItem('vazhenegar-theme',currentTheme);}catch(_){ }
}
function applyPalette(palette){
  currentPalette=['green','blue','purple'].includes(palette)?palette:'purple';
  document.documentElement.dataset.palette=currentPalette;
  document.querySelectorAll('.palette-btn').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.palette===currentPalette)));
  try{localStorage.setItem('vazhenegar-palette',currentPalette);}catch(_){ }
}
$('languageBtn').addEventListener('click',()=>applyLanguage(currentLanguage==='fa'?'en':'fa'));
$('themeBtn').addEventListener('click',()=>applyTheme(currentTheme==='dark'?'light':'dark'));
document.querySelectorAll('.palette-btn').forEach(button=>button.addEventListener('click',()=>applyPalette(button.dataset.palette)));
try{applyTheme(localStorage.getItem('vazhenegar-theme')||'light');applyPalette(localStorage.getItem('vazhenegar-palette')||'purple');applyLanguage(localStorage.getItem('vazhenegar-language')||'fa');}catch(_){applyTheme('light');applyPalette('purple');applyLanguage('fa');}

function showToast(message,type='success'){
  toast.textContent=message;toast.className=`toast show${type==='error'?' error':''}`;
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>toast.classList.remove('show'),3200);
}
function persianNumber(value){return currentLanguage==='fa'?String(value).replace(/\d/g,d=>'۰۱۲۳۴۵۶۷۸۹'[Number(d)]):String(value);}
function formatBytes(bytes){if(!bytes)return currentLanguage==='fa'?'۰ بایت':'0 bytes';const units=currentLanguage==='fa'?['بایت','KB','MB','GB']:['bytes','KB','MB','GB'];const i=Math.min(Math.floor(Math.log(bytes)/Math.log(1024)),3);return `${(bytes/1024**i).toLocaleString(currentLanguage==='fa'?'fa-IR':'en-US',{maximumFractionDigits:1})} ${units[i]}`;}
function supported(file){return ['image/jpeg','image/png','image/webp'].includes(file.type)||/\.(jpe?g|png|webp)$/i.test(file.name);}

function qualityLevelLabel(level){
  return level==='good'?t('qualityGood'):level==='fair'?t('qualityFair'):level==='poor'?t('qualityPoor'):t('qualityPending');
}
async function loadQualityBitmap(item){
  if(typeof createImageBitmap==='function'){
    try{return await createImageBitmap(item.file);}catch(_){}
  }
  return await new Promise((resolve,reject)=>{
    const image=new Image();image.onload=()=>resolve(image);image.onerror=reject;image.src=item.url;
  });
}
async function analyzeImageQuality(item){
  let image=null,bitmap=false;
  try{
    image=await loadQualityBitmap(item);bitmap=typeof ImageBitmap!=='undefined'&&image instanceof ImageBitmap;
    const width=image.width||image.naturalWidth,height=image.height||image.naturalHeight;
    if(!width||!height)throw new Error('Image dimensions unavailable');
    const scale=Math.min(1,320/Math.max(width,height)),w=Math.max(32,Math.round(width*scale)),h=Math.max(32,Math.round(height*scale));
    const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
    const context=canvas.getContext('2d',{willReadFrequently:true});context.drawImage(image,0,0,w,h);
    const rgba=context.getImageData(0,0,w,h).data,gray=new Float32Array(w*h);
    let sum=0,sumSquares=0;
    for(let i=0,p=0;i<rgba.length;i+=4,p++){
      const value=.299*rgba[i]+.587*rgba[i+1]+.114*rgba[i+2];gray[p]=value;sum+=value;sumSquares+=value*value;
    }
    const count=gray.length,brightness=sum/count,contrast=Math.sqrt(Math.max(0,sumSquares/count-brightness*brightness));
    let lapSum=0,lapSq=0,lapCount=0;
    for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
      const i=y*w+x,lap=gray[i-1]+gray[i+1]+gray[i-w]+gray[i+w]-4*gray[i];
      lapSum+=lap;lapSq+=lap*lap;lapCount++;
    }
    const lapMean=lapSum/Math.max(1,lapCount),sharpness=Math.sqrt(Math.max(0,lapSq/Math.max(1,lapCount)-lapMean*lapMean));
    const maxSide=Math.max(width,height);
    const tooBright=brightness>242&&contrast<25,tooDark=brightness<55;
    const poor=maxSide<400||sharpness<12||tooDark&&contrast<12||tooBright||contrast<8;
    const fair=!poor&&(maxSide<950||sharpness<28||tooDark||contrast<16);
    const level=poor?'poor':fair?'fair':'good';
    const issues=[];
    if(maxSide<950)issues.push(t('qualityDimLow'));
    if(brightness<55)issues.push(t('qualityBrightLow'));else if(tooBright)issues.push(t('qualityBrightHigh'));
    if(sharpness<28)issues.push(t('qualityBlur'));
    if(contrast<16)issues.push(t('qualityContrastLow'));
    if(!issues.length)issues.push(t('qualitySharp'),t('qualityBrightGood'),t('qualityContrastGood'));
    return {width,height,brightness,contrast,sharpness,level,issues};
  }catch(error){
    return {width:0,height:0,brightness:null,contrast:null,sharpness:null,level:'fair',issues:[],error:true};
  }finally{if(bitmap&&image&&typeof image.close==='function')image.close();}
}
function renderQualityPanel(item){
  const panel=$('qualityPanel');if(!panel)return;
  if(!item){panel.style.display='none';return;}
  panel.style.display='block';
  const q=item.quality,status=$('qualityStatus');
  if(!q){
    status.className='quality-badge pending';status.textContent=t('qualityAnalyzing');
    $('qualityResolution').textContent=$('qualityBrightness').textContent=$('qualitySharpness').textContent=$('qualityContrast').textContent='—';
    $('qualityResolutionHint').textContent=$('qualityBrightnessHint').textContent=$('qualitySharpnessHint').textContent=$('qualityContrastHint').textContent='—';
    $('qualityAdvice').textContent=t('qualityAnalyzing');return;
  }
  status.className=`quality-badge ${q.level}`;status.textContent=qualityLevelLabel(q.level);
  $('qualityResolution').textContent=q.width?`${persianNumber(q.width)} × ${persianNumber(q.height)}`:'—';
  $('qualityResolutionHint').textContent=q.width?`${persianNumber(Math.max(q.width,q.height))} ${t('qualityPixels')}`:'—';
  $('qualityBrightness').textContent=q.brightness===null?'—':`${persianNumber(Math.round(q.brightness))}/255`;
  $('qualityBrightnessHint').textContent=q.brightness===null?'—':q.brightness<55?t('qualityBrightLow'):(q.brightness>242&&q.contrast<25)?t('qualityBrightHigh'):t('qualityBrightGood');
  $('qualitySharpness').textContent=q.sharpness===null?'—':persianNumber(Math.round(q.sharpness));
  $('qualitySharpnessHint').textContent=q.sharpness===null?'—':q.sharpness<28?t('qualityBlur'):t('qualitySharp');
  $('qualityContrast').textContent=q.contrast===null?'—':persianNumber(Math.round(q.contrast));
  $('qualityContrastHint').textContent=q.contrast===null?'—':q.contrast<16?t('qualityContrastLow'):t('qualityContrastGood');
  const advice=q.level==='good'?t('qualityAdviceGood'):q.level==='fair'?t('qualityAdviceFair'):t('qualityAdvicePoor');
  $('qualityAdvice').textContent=q.issues.length?`${advice} ${q.issues.join(' · ')}`:advice;
}
function ensureQualityAnalysis(item){
  if(!item||item.qualityPromise)return item?.qualityPromise;
  if(selectedFiles[0]===item)renderQualityPanel(item);
  item.qualityPromise=analyzeImageQuality(item).then(quality=>{
    item.quality=quality;renderFileQueue();
    if(selectedFiles[0]===item)renderQualityPanel(item);
    return quality;
  });
  return item.qualityPromise;
}
function handleFiles(fileList){
  if(isProcessing)return;
  const files=Array.from(fileList||[]);if(!files.length)return;
  let accepted=0,rejected=0;
  files.forEach(file=>{
    if(!supported(file)){rejected++;return;}
    selectedFiles.push({file,url:URL.createObjectURL(file)});accepted++;
  });
  fileInput.value='';
  if(accepted){batchResults=[];currentResults=[];resultsSection.style.display='none';renderFileQueue();renderQualityPanel(selectedFiles[0]);selectedFiles.forEach(ensureQualityAnalysis);}
  if(rejected)showToast(t('badFormat'),'error');
}
function renderFileQueue(){
  const queue=$('fileQueue');if(!queue)return;queue.replaceChildren();
  previewContainer.style.display=selectedFiles.length?'block':'none';
  $('fileCount').textContent=t('selectedImages',persianNumber(selectedFiles.length));
  const totalBytes=selectedFiles.reduce((sum,item)=>sum+item.file.size,0);
  $('fileQueueSize').textContent=formatBytes(totalBytes);
  selectedFiles.forEach((item,index)=>{
    const row=document.createElement('div'),thumb=document.createElement('img'),meta=document.createElement('div'),name=document.createElement('div'),size=document.createElement('div'),remove=document.createElement('button');
    row.className='queue-row';thumb.className='queue-thumb';thumb.src=item.url;thumb.alt='';
    meta.className='queue-meta';name.className='queue-name';name.textContent=item.file.name;size.className='queue-size';size.textContent=formatBytes(item.file.size);meta.append(name,size);
    const qualityChip=document.createElement('span');qualityChip.className=`quality-chip ${item.quality?.level||'pending'}`;qualityChip.textContent=qualityLevelLabel(item.quality?.level);meta.appendChild(qualityChip);
    remove.className='queue-remove';remove.type='button';remove.textContent='×';remove.title=t('removeFile');remove.setAttribute('aria-label',`${t('removeFile')}: ${item.file.name}`);remove.disabled=isProcessing;remove.addEventListener('click',()=>removeQueuedFile(index));
    row.append(thumb,meta,remove);queue.appendChild(row);
  });
  const label=submitBtn.querySelector('[data-i18n="processButton"]');
  if(label)label.textContent=selectedFiles.length?t('processCount',persianNumber(selectedFiles.length)):t('processButton');
  submitBtn.disabled=selectedFiles.length===0||isProcessing;
  $('clearFilesBtn').disabled=selectedFiles.length===0||isProcessing;
}
function removeQueuedFile(index){
  if(isProcessing)return;
  const removed=selectedFiles.splice(index,1)[0];if(removed)URL.revokeObjectURL(removed.url);
  batchResults=[];currentResults=[];resultsSection.style.display='none';renderFileQueue();renderQualityPanel(selectedFiles[0]);if(selectedFiles[0])ensureQualityAnalysis(selectedFiles[0]);
}
function clearFiles(){
  if(isProcessing)return;
  selectedFiles.forEach(item=>URL.revokeObjectURL(item.url));selectedFiles=[];batchResults=[];currentResults=[];activeResultIndex=0;
  resultsSection.style.display='none';renderFileQueue();renderQualityPanel(null);fileInput.value='';
}
dropArea.addEventListener('click',()=>fileInput.click());
dropArea.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();fileInput.click();}});
fileInput.addEventListener('change',e=>handleFiles(e.target.files));$('clearFilesBtn').addEventListener('click',clearFiles);
['dragenter','dragover'].forEach(name=>dropArea.addEventListener(name,e=>{e.preventDefault();e.stopPropagation();dropArea.classList.add('dragover');}));
['dragleave','drop'].forEach(name=>dropArea.addEventListener(name,e=>{e.preventDefault();e.stopPropagation();dropArea.classList.remove('dragover');}));
dropArea.addEventListener('drop',e=>handleFiles(e.dataTransfer?.files));
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('drop',e=>{if(!dropArea.contains(e.target))e.preventDefault();});
function progress(value,message){const v=Math.max(0,Math.min(100,value));$('progressFill').style.width=`${v}%`;$('progressNumber').textContent=`${persianNumber(Math.round(v))}${currentLanguage==='fa'?'٪':'%'}`;if(message){$('loadingMessage').textContent=message;$('loadingMessage').dataset.custom='1';}}
function busy(on){isProcessing=on;fileInput.disabled=on;dropArea.setAttribute('aria-disabled',String(on));loadingIndicator.style.display=on?'block':'none';if(!on)$('loadingMessage').dataset.custom='';renderFileQueue();}

function getValidPoints(box){
  if(!Array.isArray(box))return [];
  return box.map(point=>Array.isArray(point)&&point.length>=2?[Number(point[0]),Number(point[1])]:null)
    .filter(point=>point&&Number.isFinite(point[0])&&Number.isFinite(point[1]));
}
function renderDetectionBoxes(){
  const svg=$('boxesOverlay');svg.replaceChildren();
  const image=$('overlayImage');
  if(!image.naturalWidth||!image.naturalHeight){$('noBoxesMessage').style.display='block';return;}
  svg.setAttribute('viewBox',`0 0 ${image.naturalWidth} ${image.naturalHeight}`);
  svg.setAttribute('preserveAspectRatio','none');
  let visible=0;
  currentResults.forEach((item,index)=>{
    const points=getValidPoints(item.box);if(points.length<3)return;
    const polygon=document.createElementNS('http://www.w3.org/2000/svg','polygon');
    polygon.setAttribute('points',points.map(p=>`${p[0]},${p[1]}`).join(' '));
    const confidence=Number(item.confidence);
    const level=Number.isFinite(confidence)&&confidence>=.85?'high':Number.isFinite(confidence)&&confidence>=.70?'medium':'low';
    polygon.setAttribute('stroke',level==='high'?'#16a36a':level==='medium'?'#e6a323':'#e05261');
    polygon.setAttribute('fill',level==='high'?'#16a36a':level==='medium'?'#e6a323':'#e05261');
    polygon.setAttribute('fill-opacity','.14');
    polygon.setAttribute('class',`box-polygon conf-${level}`+(index===selectedDetection?' selected':''));
    polygon.setAttribute('tabindex','0');polygon.setAttribute('role','button');polygon.dataset.index=String(index);
    polygon.setAttribute('aria-label',t('detectionItem',index+1,String(item.text??'')));
    const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=String(item.text??'');polygon.appendChild(title);
    polygon.addEventListener('click',()=>selectDetection(index,true));
    polygon.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectDetection(index,true);}});
    svg.appendChild(polygon);visible++;
  });
  $('noBoxesMessage').style.display=visible?'none':'block';
}
function resizeImageStage(){
  const image=$('overlayImage'),viewport=$('imageViewport');
  if(!image.naturalWidth||!image.naturalHeight||!viewport.clientWidth)return;
  const availableWidth=Math.max(180,viewport.clientWidth-30),maxHeight=500;
  const scale=Math.min(availableWidth/image.naturalWidth,maxHeight/image.naturalHeight,1);
  baseImageWidth=Math.max(1,image.naturalWidth*scale);baseImageHeight=Math.max(1,image.naturalHeight*scale);
  updateZoomLayout();
}
function updateZoomLayout(){
  if(!baseImageWidth||!baseImageHeight)return;
  const stage=$('imageStage'),inner=$('imageStageInner');
  stage.style.width=`${baseImageWidth*currentZoom}px`;stage.style.height=`${baseImageHeight*currentZoom}px`;
  inner.style.width=`${baseImageWidth}px`;inner.style.height=`${baseImageHeight}px`;
  inner.style.transform=`scale(${currentZoom})`;
  $('zoomValue').textContent=`${persianNumber(Math.round(currentZoom*100))}${currentLanguage==='fa'?'٪':'%'}`;
}
function setZoom(next){currentZoom=Math.min(3.5,Math.max(.5,Math.round(next*4)/4));updateZoomLayout();}
$('zoomInBtn').addEventListener('click',()=>setZoom(currentZoom+.25));
$('zoomOutBtn').addEventListener('click',()=>setZoom(currentZoom-.25));
$('zoomFitBtn').addEventListener('click',()=>{setZoom(1);$('imageViewport').scrollTo({top:0,left:0,behavior:'smooth'});});
window.addEventListener('resize',()=>{if($('resultsSection').style.display!=='none')resizeImageStage();});
function selectDetection(index,centerImage=false){
  selectedDetection=index;
  document.querySelectorAll('.detection-item').forEach((row,i)=>row.classList.toggle('active',i===index));
  document.querySelectorAll('.box-polygon').forEach(poly=>poly.classList.toggle('selected',Number(poly.dataset.index)===index));
  if(centerImage){
    const points=getValidPoints(currentResults[index]?.box);
    if(points.length){
      const cx=points.reduce((sum,p)=>sum+p[0],0)/points.length;
      const cy=points.reduce((sum,p)=>sum+p[1],0)/points.length;
      const sx=baseImageWidth/($('overlayImage').naturalWidth||1)*currentZoom;
      const sy=baseImageHeight/($('overlayImage').naturalHeight||1)*currentZoom;
      const viewport=$('imageViewport');viewport.scrollTo({left:Math.max(0,cx*sx-viewport.clientWidth/2),top:Math.max(0,cy*sy-viewport.clientHeight/2),behavior:'smooth'});
    }
  }
}
function renderDetectionList(){
  detectionItems.replaceChildren();
  if(!currentResults.length){const empty=document.createElement('div');empty.className='empty-state';empty.textContent=t('noText');detectionItems.appendChild(empty);return;}
  currentResults.forEach((item,index)=>{
    const row=document.createElement('div'),label=document.createElement('span'),score=document.createElement('span');
    row.className='detection-item';row.tabIndex=0;row.setAttribute('role','button');row.dataset.index=String(index);
    label.className='detection-text';label.textContent=`${persianNumber(index+1)}. ${String(item.text??'')}`;
    const n=Number(item.confidence),level=Number.isFinite(n)&&n>=.85?'high':Number.isFinite(n)&&n>=.70?'medium':'low';
    score.className=`confidence ${level}`;score.textContent=Number.isFinite(n)?`${Math.round(n*100)}%`:'—';
    row.append(label,score);row.addEventListener('click',()=>selectDetection(index,true));
    row.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectDetection(index,true);}});
    detectionItems.appendChild(row);
  });
  if(selectedDetection>=0)selectDetection(selectedDetection,false);
}

function updateEditorState(entry){
  const hasEdit=!!entry&&typeof entry.editedText==='string';
  const saved=hasEdit&&entry.editSaved!==false;
  const state=$('editorSaveState');
  state.textContent=!hasEdit?t('editorOriginal'):saved?t('editorSaved'):t('editorUnsaved');
  state.className=`editor-state ${hasEdit?(saved?'saved':'unsaved'):''}`;
  $('saveEditedBtn').disabled=!hasEdit||saved;
  $('resetEditedBtn').disabled=!hasEdit;
}
let historyDbPromise=null;
function getHistoryDB(){
  if(!('indexedDB' in window))return Promise.resolve(null);
  if(!historyDbPromise){
    historyDbPromise=new Promise((resolve,reject)=>{
      const request=indexedDB.open('VajehNegarLocalHistory',1);
      request.onupgradeneeded=()=>{const db=request.result;if(!db.objectStoreNames.contains('records'))db.createObjectStore('records',{keyPath:'id',autoIncrement:true});};
      request.onsuccess=()=>resolve(request.result);
      request.onerror=()=>reject(request.error||new Error('IndexedDB open failed'));
    });
  }
  return historyDbPromise;
}
async function saveHistoryEntry(entry){
  const db=await getHistoryDB();if(!db)throw new Error('IndexedDB unavailable');
  const record={fileName:entry.file.name,blob:entry.file,mimeType:entry.file.type||'image/jpeg',
    results:Array.isArray(entry.data?.results)?entry.data.results:[],editedText:typeof entry.editedText==='string'?entry.editedText:null,
    createdAt:entry.createdAt||Date.now(),quality:entry.quality||null};
  if(entry.historyId)record.id=entry.historyId;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('records','readwrite'),store=tx.objectStore('records');
    const req=record.id?store.put(record):store.add(record);
    req.onsuccess=()=>{entry.historyId=req.result;entry.createdAt=record.createdAt;resolve(true);};
    req.onerror=()=>reject(req.error||new Error('History write failed'));
    tx.onabort=()=>reject(tx.error||new Error('History transaction aborted'));
  });
}
async function getHistoryRecords(){
  const db=await getHistoryDB();if(!db)return [];
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('records','readonly'),req=tx.objectStore('records').getAll();
    req.onsuccess=()=>resolve((req.result||[]).sort((a,b)=>(b.createdAt||0)-(a.createdAt||0)));
    req.onerror=()=>reject(req.error||new Error('History read failed'));
  });
}
async function deleteHistoryRecord(id){
  const db=await getHistoryDB();if(!db)return;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('records','readwrite'),req=tx.objectStore('records').delete(Number(id));
    req.onsuccess=()=>resolve();req.onerror=()=>reject(req.error||new Error('History delete failed'));
  });
}
async function clearHistoryRecords(){
  const db=await getHistoryDB();if(!db)return;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('records','readwrite'),req=tx.objectStore('records').clear();
    req.onsuccess=()=>resolve();req.onerror=()=>reject(req.error||new Error('History clear failed'));
  });
}
function averageConfidence(items){
  const values=(items||[]).map(item=>Number(item.confidence)).filter(Number.isFinite);
  return values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
}
function renderHistory(records){
  const list=$('historyList');list.replaceChildren();
  $('historyEmpty').style.display=records.length?'none':'block';
  records.slice(0,30).forEach(record=>{
    const row=document.createElement('div'),icon=document.createElement('div'),meta=document.createElement('div'),name=document.createElement('div'),detail=document.createElement('div'),actions=document.createElement('div'),load=document.createElement('button'),remove=document.createElement('button');
    row.className='history-row';icon.className='history-icon';icon.textContent='▧';
    meta.className='history-meta';name.className='history-name';name.textContent=record.fileName||'image';
    detail.className='history-detail';
    const avg=averageConfidence(record.results),avgText=avg===null?'—':`${(avg*100).toFixed(1)}%`;
    const date=new Date(record.createdAt||Date.now()).toLocaleString(currentLanguage==='fa'?'fa-IR':'en-US');
    detail.textContent=t('historyMeta',persianNumber((record.results||[]).length),avgText,date);meta.append(name,detail);
    actions.className='history-actions';
    load.className='utility';load.type='button';load.textContent=t('historyLoad');load.addEventListener('click',()=>openHistoryRecord(record));
    remove.className='utility';remove.type='button';remove.textContent=t('historyDelete');remove.addEventListener('click',async()=>{try{await deleteHistoryRecord(record.id);await refreshHistoryAndAnalytics();showToast(t('historyDeleted'));}catch(_){showToast(t('historySaveFailed'),'error');}});
    actions.append(load,remove);row.append(icon,meta,actions);list.appendChild(row);
  });
}
async function refreshHistoryAndAnalytics(){
  try{
    const records=await getHistoryRecords();renderHistory(records);
    const allResults=records.flatMap(record=>record.results||[]);
    const avg=averageConfidence(allResults);
    $('analyticsImages').textContent=persianNumber(records.length);
    $('analyticsRegions').textContent=persianNumber(allResults.length);
    $('analyticsAverage').textContent=avg===null?'—':`${persianNumber((avg*100).toFixed(1))}${currentLanguage==='fa'?'٪':'%'}`;
    $('analyticsEdited').textContent=persianNumber(records.filter(record=>typeof record.editedText==='string').length);
    return records;
  }catch(error){
    $('historyEmpty').textContent=t('historyUnavailable');$('historyEmpty').style.display='block';
    return [];
  }
}
async function openHistoryRecord(record){
  if(!record.blob){showToast(t('historyUnavailable'),'error');return;}
  if(batchResults[0]?.url)batchResults.forEach(entry=>{try{URL.revokeObjectURL(entry.url);}catch(_){}});
  const file=typeof File==='function'?new File([record.blob],record.fileName||'history-image.jpg',{type:record.mimeType||record.blob.type}):record.blob;
  const entry={file,url:URL.createObjectURL(record.blob),data:{status:'success',results:record.results||[]},
    editedText:typeof record.editedText==='string'?record.editedText:null,editSaved:true,historyId:record.id,createdAt:record.createdAt,quality:record.quality||null};
  batchResults=[entry];renderBatchResults();showToast(t('historyOpened'));
}
$('refreshAnalyticsBtn').addEventListener('click',refreshHistoryAndAnalytics);
$('languageBtn').addEventListener('click',()=>refreshHistoryAndAnalytics());
$('clearHistoryBtn').addEventListener('click',async()=>{
  if(!confirm(t('confirmClearHistory')))return;
  try{await clearHistoryRecords();await refreshHistoryAndAnalytics();showToast(t('historyCleared'));}
  catch(_){showToast(t('historySaveFailed'),'error');}
});
function textForResult(entry){
  if(typeof entry.editedText==='string')return entry.editedText;
  const items=Array.isArray(entry.data?.results)?entry.data.results:[];
  return items.map(item=>String(item.text??'')).filter(Boolean).join('\n');
}
function setActiveResult(index){
  if(!batchResults.length)return;
  activeResultIndex=Math.max(0,Math.min(batchResults.length-1,Number(index)||0));
  const entry=batchResults[activeResultIndex];currentResults=Array.isArray(entry.data.results)?entry.data.results:[];selectedDetection=-1;
  resultsText.value=textForResult(entry);updateEditorState(entry);
  $('countStat').textContent=persianNumber(currentResults.length);$('characterStat').textContent=persianNumber(resultsText.value.length);
  const scores=currentResults.map(x=>Number(x.confidence)).filter(Number.isFinite);
  const avg=scores.length?scores.reduce((a,b)=>a+b,0)/scores.length:null;
  $('confidenceStat').textContent=avg===null?'—':`${persianNumber((avg*100).toFixed(1))}${currentLanguage==='fa'?'٪':'%'}`;
  $('resultSubtitle').textContent=currentResults.length?t('foundText',persianNumber(currentResults.length)):t('emptyText');
  renderDetectionList();resultsSection.style.display='block';currentZoom=1;
  const image=$('overlayImage');image.onload=()=>{resizeImageStage();renderDetectionBoxes();};image.onerror=()=>{$('noBoxesMessage').style.display='block';};
  image.src=entry.url;
  if(image.complete&&image.naturalWidth){resizeImageStage();renderDetectionBoxes();}
  const selector=$('resultImageSelect');if(selector)selector.value=String(activeResultIndex);
}
function renderBatchResults(){
  const selector=$('resultImageSelect');selector.replaceChildren();
  batchResults.forEach((entry,index)=>{const option=document.createElement('option');option.value=String(index);option.textContent=entry.file.name;selector.appendChild(option);});
  $('batchSelector').style.display=batchResults.length>1?'flex':'none';
  setActiveResult(0);resultsSection.scrollIntoView({behavior:'smooth',block:'start'});
}
$('resultImageSelect').addEventListener('change',e=>setActiveResult(e.target.value));
function uploadSingle(item,index,total){
  return new Promise(resolve=>{
    const form=new FormData();form.append('file',item.file);
    const xhr=new XMLHttpRequest();xhr.open('POST','/predict',true);xhr.responseType='text';
    xhr.upload.addEventListener('progress',e=>{
      if(e.lengthComputable){const local=Math.min(.9,e.loaded/e.total);const overall=((index+local)/total)*100;progress(overall,t('processingImage',persianNumber(index+1),persianNumber(total),item.file.name));}
    });
    xhr.addEventListener('load',()=>{
      let data;try{data=JSON.parse(xhr.responseText||'{}');}catch(_){data={message:t('invalidResponse')};}
      if(xhr.status>=200&&xhr.status<300&&data.status==='success')resolve({ok:true,data});
      else resolve({ok:false,error:data.message||data.detail||t('serverError')});
    });
    xhr.addEventListener('error',()=>resolve({ok:false,error:t('connectionError')}));
    xhr.addEventListener('timeout',()=>resolve({ok:false,error:t('timeoutError')}));
    xhr.timeout=180000;xhr.send(form);
  });
}
async function uploadImage(){
  if(!selectedFiles.length){showToast(t('chooseImage'),'error');return;}
  const files=[...selectedFiles];batchResults=[];resultsSection.style.display='none';busy(true);progress(0,t('uploading'));await Promise.all(files.map(ensureQualityAnalysis));
  const failures=[];
  for(let i=0;i<files.length;i++){
    progress((i/files.length)*100,t('processingImage',persianNumber(i+1),persianNumber(files.length),files[i].file.name));
    const outcome=await uploadSingle(files[i],i,files.length);
    if(outcome.ok)batchResults.push({file:files[i].file,url:files[i].url,data:outcome.data,editedText:null,editSaved:true,quality:files[i].quality||null,createdAt:Date.now()});
    else failures.push({name:files[i].file.name,error:outcome.error});
    progress(((i+1)/files.length)*100,t('processingImage',persianNumber(i+1),persianNumber(files.length),files[i].file.name));
  }
  let historySaveOk=true;
  for(const entry of batchResults){try{await saveHistoryEntry(entry);}catch(error){historySaveOk=false;}}
  await refreshHistoryAndAnalytics();
  busy(false);progress(100,t('finished'));
  if(batchResults.length){renderBatchResults();if(failures.length)showToast(t('batchPartial',persianNumber(batchResults.length),persianNumber(files.length),persianNumber(failures.length)),'error');else showToast(t('batchSuccess',persianNumber(batchResults.length),persianNumber(files.length)));if(!historySaveOk)showToast(t('historySaveFailed'),'error');}
  else{loadingIndicator.style.display='none';showToast(t('batchFailed')+(failures[0]?.error?` ${failures[0].error}`:''),'error');}
}
submitBtn.addEventListener('click',uploadImage);
resultsText.addEventListener('input',()=>{
  const entry=batchResults[activeResultIndex];
  if(entry){entry.editedText=resultsText.value;entry.editSaved=false;updateEditorState(entry);}
  $('characterStat').textContent=persianNumber(resultsText.value.length);
});
$('saveEditedBtn').addEventListener('click',async()=>{
  const entry=batchResults[activeResultIndex];if(!entry||typeof entry.editedText!=='string')return;
  try{await saveHistoryEntry(entry);entry.editSaved=true;updateEditorState(entry);await refreshHistoryAndAnalytics();showToast(t('savedEdits'));}
  catch(_){showToast(t('historySaveFailed'),'error');}
});
$('resetEditedBtn').addEventListener('click',async()=>{
  const entry=batchResults[activeResultIndex];if(!entry)return;
  entry.editedText=null;entry.editSaved=true;resultsText.value=textForResult(entry);
  $('characterStat').textContent=persianNumber(resultsText.value.length);updateEditorState(entry);
  try{await saveHistoryEntry(entry);await refreshHistoryAndAnalytics();showToast(t('restoredOriginal'));}
  catch(_){showToast(t('historySaveFailed'),'error');}
});
let activeTtsAudio=null;
function resetTtsPlayer(){
  $('ttsPlayBtn').disabled=false;$('ttsStopBtn').disabled=true;
  if(activeTtsObjectUrl){URL.revokeObjectURL(activeTtsObjectUrl);activeTtsObjectUrl=null;}
}
async function speakCurrentText(){
  const text=resultsText.value.trim();
  if(!text){showToast(t('ttsEmpty'),'error');return;}
  const mode=$('ttsLanguage').value;
  const language=mode==='fa'?'fa':mode==='en'?'en':(/[\u0600-\u06FF]/.test(text)?'fa':'en');
  const gender=$('ttsVoice').value==='male'?'male':'female';
  const button=$('ttsPlayBtn');button.disabled=true;$('ttsStopBtn').disabled=false;
  showToast(t('ttsGenerating'));
  if(activeTtsAudio){activeTtsAudio.pause();activeTtsAudio.src='';activeTtsAudio=null;}
  if(activeTtsObjectUrl){URL.revokeObjectURL(activeTtsObjectUrl);activeTtsObjectUrl=null;}
  try{
    const response=await fetch('/tts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,language,gender})});
    if(!response.ok){let detail='';try{const data=await response.json();detail=String(data.detail||'');}catch(_){}
      if(response.status===503&&detail.includes('edge-tts'))throw new Error('INSTALL');
      throw new Error(detail||'TTS');
    }
    const audioBlob=await response.blob();if(!audioBlob.size)throw new Error('EMPTY_AUDIO');
    activeTtsObjectUrl=URL.createObjectURL(audioBlob);
    const player=$('ttsAudio');player.src=activeTtsObjectUrl;player.style.display='block';player.load();
    activeTtsAudio=player;
    player.onended=resetTtsPlayer;player.onerror=()=>{resetTtsPlayer();showToast(t('ttsNetworkError'),'error');};
    try{await player.play();showToast(t('ttsStarted'));}
    catch(_){button.disabled=false;$('ttsStopBtn').disabled=true;showToast(t('ttsClickPlay'));}
  }catch(error){resetTtsPlayer();showToast(error.message==='INSTALL'?t('ttsInstallMissing'):t('ttsNetworkError'),'error');}
}
$('ttsPlayBtn').addEventListener('click',speakCurrentText);
$('ttsStopBtn').addEventListener('click',()=>{
  if(activeTtsAudio){activeTtsAudio.pause();activeTtsAudio.currentTime=0;}
  $('ttsAudio').style.display='none';$('ttsAudio').removeAttribute('src');$('ttsAudio').load();
  resetTtsPlayer();
});

$('copyBtn').addEventListener('click',async()=>{
  const text=resultsText.value;if(!text.trim()){showToast(t('copyEmpty'),'error');return;}
  try{if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText(text);else{resultsText.focus();resultsText.select();if(!document.execCommand('copy'))throw Error('copy failed');resultsText.setSelectionRange(0,0);}showToast(t('copied'));}
  catch(_){showToast(t('copyFailed'),'error');}
});
$('downloadBtn').addEventListener('click',()=>{
  if(!batchResults.length){showToast(t('downloadEmpty'),'error');return;}
  const content=batchResults.map((entry,index)=>`===== ${index+1}. ${entry.file.name} =====\n${textForResult(entry)}`).join('\n\n');
  const blob=new Blob(['\uFEFF',content],{type:'text/plain;charset=utf-8'}),url=URL.createObjectURL(blob),link=document.createElement('a');
  link.href=url;link.download='vazhenegar-results.txt';document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url);showToast(t('downloadReady'));
});
function escapeHtml(value){return String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));}
function exportPdf(){
  if(!batchResults.length){showToast(t('pdfEmpty'),'error');return;}
  const isFa=currentLanguage==='fa';
  const rows=batchResults.map((entry,index)=>{
    const detections=Array.isArray(entry.data.results)?entry.data.results:[];
    const scoreValues=detections.map(item=>Number(item.confidence)).filter(Number.isFinite);
    const average=scoreValues.length?`${(scoreValues.reduce((a,b)=>a+b,0)/scoreValues.length*100).toFixed(1)}%`:'—';
    const text=escapeHtml(textForResult(entry)).replace(/\r?\n/g,'<br>');
    const details=detections.map((item,i)=>`<li><span>${escapeHtml(item.text)}</span><small>${isFa?'اطمینان':'Confidence'}: ${Number.isFinite(Number(item.confidence))?`${(Number(item.confidence)*100).toFixed(1)}%`:'—'}</small></li>`).join('');
    return `<article class="report-page"><h2>${index+1}. ${escapeHtml(entry.file.name)}</h2><p class="meta">${isFa?'تعداد نواحی تشخیص':'Detected regions'}: ${detections.length} · ${isFa?'میانگین اطمینان':'Average confidence'}: ${average}</p><h3>${isFa?'متن استخراج‌شده':'Extracted text'}</h3><div class="report-text">${text||'—'}</div>${details?`<h3>${isFa?'جزئیات تشخیص‌ها':'Detection details'}</h3><ol>${details}</ol>`:''}</article>`;
  }).join('');
  const win=window.open('','_blank');if(!win){showToast(t('pdfBlocked'),'error');return;}
  const direction=isFa?'rtl':'ltr',title=isFa?'گزارش نتایج واژه‌نگر':'VajehNegar OCR Report';
  win.document.open();
  win.document.write(`<!doctype html><html lang="${currentLanguage}" dir="${direction}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title><link href="https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css" rel="stylesheet"><style>body{font-family:Vazirmatn,Tahoma,Arial,sans-serif;color:#17213b;margin:32px;line-height:1.9;direction:${direction}}h1{font-size:24px;margin:0 0 5px}header{border-bottom:2px solid #6558e8;padding-bottom:16px;margin-bottom:24px}.sub{color:#667085;font-size:12px}.report-page{break-after:page;page-break-after:always;padding:10px 0 25px}.report-page:last-child{break-after:auto;page-break-after:auto}h2{font-size:18px;margin:0 0 5px}.meta{font-size:12px;color:#667085}.report-text{border:1px solid #dfe4ee;border-radius:9px;padding:14px;min-height:80px;white-space:normal;overflow-wrap:anywhere;background:#fafbff}h3{font-size:14px;margin:20px 0 8px}ol{padding-inline-start:24px}li{padding:5px 0;border-bottom:1px solid #edf0f5}li small{display:inline-block;margin-inline-start:10px;color:#16866b;font-size:11px}@page{margin:16mm}@media print{body{margin:0}.report-page{padding:0}}</style></head><body><header><h1>${title}</h1><div class="sub">${isFa?'گزارش پردازش متن با سامانه واژه‌نگر':'Text extraction report generated by VajehNegar'}</div><div class="sub">${new Date().toLocaleString(isFa?'fa-IR':'en-US')}</div></header>${rows}</body></html>`);
  win.document.close();setTimeout(()=>{win.focus();win.print();},650);showToast(t('pdfReady'));
}
$('pdfBtn').addEventListener('click',exportPdf);

refreshHistoryAndAnalytics();

async function shutdownApp(){
  if(!confirm(t('shutdownConfirm')))return;
  try{const response=await fetch('/shutdown',{method:'POST'});if(!response.ok)throw Error('shutdown failed');showToast(t('shutdownSent'));}
  catch(_){showToast(t('shutdownFailed'),'error');}
}
</script>
</body></html>

    """

@app.post("/predict")
def predict_ocr(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="فایل ارسالی باید تصویر باشد.")

    try:
        contents = file.file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_cv is None:
            return JSONResponse(content={"status": "error", "message": "فایل تصویری معتبر نیست"}, status_code=400)
       
        res1 = ocr_engine.ocr(img_cv)
        final_outputs = box_process(res1)
        
        return JSONResponse(
            content={
                "status": "success",
                "total_detected": len(final_outputs),
                "results": final_outputs,
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطا در پردازش تصویر: {str(e)}")
@app.post("/tts")
async def text_to_speech(payload: dict):
    if edge_tts is None:
        raise HTTPException(
            status_code=503,
            detail="edge-tts is not installed. Run: pip install edge-tts",
        )
    text = str(payload.get("text", "")).strip()
    language = str(payload.get("language", "fa")).lower()
    gender = str(payload.get("gender", "female")).lower()
    if not text:
        raise HTTPException(status_code=400, detail="متنی برای تبدیل به گفتار وجود ندارد.")
    if len(text) > 5000:
        raise HTTPException(status_code=413, detail="متن صوتی حداکثر می‌تواند ۵۰۰۰ نویسه باشد.")
    if language not in {"fa", "en"} or gender not in {"female", "male"}:
        raise HTTPException(status_code=400, detail="تنظیمات زبان یا صدا معتبر نیست.")

    voice_map = {
        ("fa", "female"): "fa-IR-DilaraNeural",
        ("fa", "male"): "fa-IR-FaridNeural",
        ("en", "female"): "en-US-AriaNeural",
        ("en", "male"): "en-US-GuyNeural",
    }
    voice = voice_map[(language, gender)]
    try:
        audio_data = bytearray()
        communicator = edge_tts.Communicate(text, voice)
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio":
                audio_data.extend(chunk.get("data", b""))
        if not audio_data:
            raise RuntimeError("The speech service returned no audio data.")
        return StreamingResponse(
            io.BytesIO(bytes(audio_data)),
            media_type="audio/mpeg",
            headers={"Cache-Control": "no-store", "Content-Disposition": "inline; filename=vazhenegar-speech.mp3"},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"خطا در ساخت فایل صوتی: {str(exc)[:240]}")


@app.post("/shutdown")
def shutdown_server(background_tasks: BackgroundTasks):
    def kill_process():
        os._exit(0) 
    
    background_tasks.add_task(kill_process)
    return {"status": "success", "message": "برنامه با موفقیت بسته شد."}
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8090)