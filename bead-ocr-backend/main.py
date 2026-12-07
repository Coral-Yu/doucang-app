r"""
豆仓 · 图纸色号表 OCR 识别后端（骨架 v0.1）
=============================================
接口：
  GET  /api/health          健康检查（顺便预热 OCR 引擎）
  POST /api/recognize-table 接收裁剪后的「色号·数量」表图片，返回配对结果

识别流水线（对应需求四点）：
  1. 预处理去水印：彩图 OCR 为主 + 自适应二值化版为辅（灰度化 + 双边滤波 +
     自适应阈值，浅色水印在阈值下与纸底归并消失）。两轮 token 按位置合并，
     二值图里压在彩图 token 上的垃圾（如色号被误读成数字）直接丢弃。
  2. OCR 提取与坐标配对：RapidOCR 返回每个文本的 4 点 bounding box。
     数量在色号正下方（或同排右侧）的版式写入配对约束，纵向优先
     最近邻一对一贪心；全局漏检的列再逐列裁剪放大 OCR 兜底。
  3. 正则清洗 + 色号白名单：候选片段按 MARD 221 白名单（A1-26/B1-32/
     C1-29/D1-26/E1-24/F1-25/G1-21/H1-23/M1-15）判定，M7 10 不会被
     贪成 M71，水印文字认出的假色号直接丢弃。
  4. 异常容错：置信度低于阈值的字段打 is_low_confidence: true，
     配对落单的色号/数字单独返回，前端标红让人工改。
"""
import asyncio
import io
import os
import re
import time
import traceback
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # 兼容 rapidocr v2 包名
    from rapidocr import RapidOCR

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
# 可选鉴权：云端部署时在平台环境变量里设 OCR_API_KEY，
# 设置后所有 /api/* 请求必须带 header: X-API-Key: <同一个值>。
# 本地不设 = 不校验（保持 file:// 双击直开的零配置体验）。
API_KEY = os.environ.get("OCR_API_KEY", "").strip()

LOW_CONF_THRESHOLD = 0.72     # OCR 置信度低于此值 → is_low_confidence
# 候选片段：字母开头 + 最多两位数字（完整判定靠 KNOWN_CODES 白名单）
CODE_CAND_RE = re.compile(r"[A-Z]{1,2}\d{1,2}")
NUM_RE = re.compile(r"\d{1,3}")

# MARD 221 色号白名单（与豆仓前端 data.js 的 MARD_HEX 完全一致）
# 家族 → 最大编号：A1-26 / B1-32 / C1-29 / D1-26 / E1-24 / F1-25 / G1-21 / H1-23 / M1-15
MARD_FAMILY_MAX = {
    "A": 26, "B": 32, "C": 29, "D": 26,
    "E": 24, "F": 25, "G": 21, "H": 23, "M": 15,
}
KNOWN_CODES = {
    f"{fam}{n}" for fam, mx in MARD_FAMILY_MAX.items() for n in range(1, mx + 1)
}


def resolve_candidate(letter: str, digits: str):
    """把 OCR 候选片段（字母+数字）解析成 [色号, (剩余数字)]。
    例：M710 → M71 不存在 → M7(色号) + 10(数量)。
    色号不在白名单里 → 返回 None（视为乱码丢弃）。"""
    for k in range(len(digits), 0, -1):
        code = letter + digits[:k]
        if code in KNOWN_CODES:
            rest = digits[k:]
            out = [(code, "code")]
            if rest:
                out.append((rest, "num"))
            return out
    return None

app = FastAPI(title="豆仓 OCR 识别服务", version="0.1")
# 豆仓前端是本地直开 / 线上域名，开发期先全放行，上线后可收紧
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def api_key_guard(request, call_next):
    """云端可选鉴权：设了 OCR_API_KEY 就要求 X-API-Key 头。
    /api/health 与预检 OPTIONS 放行（前者给平台健康检查，后者给浏览器 CORS）。"""
    if API_KEY and request.method != "OPTIONS" and request.url.path.startswith("/api/"):
        if request.url.path != "/api/health" and request.headers.get("X-API-Key") != API_KEY:
            return JSONResponse(status_code=200, content={
                "ok": False,
                "error": "X-API-Key 无效或缺失，请在前端「API Key」框填入云端设置的密钥",
                "error_type": "AuthError",
                "colors": [], "total": 0, "elapsed_ms": 0,
                "unmatched_codes": [], "unmatched_numbers": [], "warnings": [],
            })
    return await call_next(request)


_engine: Optional[object] = None


def get_engine():
    """懒加载 OCR 引擎（首次调用约 2~4 秒），进程内复用。"""
    global _engine
    if _engine is None:
        _engine = RapidOCR()
    return _engine


# ----------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------
class Token:
    """一个 OCR token：清洗后的文本 + 归一化坐标 + 置信度"""

    __slots__ = ("text", "kind", "cx", "cy", "w", "h", "score")

    def __init__(self, text: str, kind: str, cx, cy, w, h, score):
        self.text = text
        self.kind = kind          # "code" | "num"
        self.cx, self.cy = cx, cy
        self.w, self.h = w, h
        self.score = score


class ColorItem(BaseModel):
    code: str
    count: int
    score: float
    is_low_confidence: bool
    bbox: List[int]           # [x, y, w, h] 色号 token 的外接框


class RecognizeResponse(BaseModel):
    ok: bool
    elapsed_ms: int
    image_size: List[int]                 # [宽, 高]
    colors: List[ColorItem]
    total: int
    unmatched_codes: List[dict]           # 没配到数量的色号
    unmatched_numbers: List[dict]         # 没配到色号的数字
    warnings: List[str]


# ----------------------------------------------------------------------------
# 0. 垫白边：前端裁出来的「色号·数量」条往往是极扁长条（宽高比可达 10:1 以上），
#    检测模型在这种极端比例下会返回 0 框。OCR 前统一垫一圈白边。
# ----------------------------------------------------------------------------
def pad_for_ocr(img: np.ndarray):
    h, w = img.shape[:2]
    pad_y = max(64, int(h * 0.8)) if w / max(h, 1) > 4 else 64
    pad_x = 64
    padded = cv2.copyMakeBorder(
        img, pad_y, pad_y, pad_x, pad_x,
        cv2.BORDER_CONSTANT, value=(255, 255, 255),
    )
    return padded, pad_x, pad_y


# ----------------------------------------------------------------------------
# 1. 预处理去水印
# ----------------------------------------------------------------------------
def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """灰度化 + 降噪 + 自适应二值化，压掉浅色水印，留深色印刷文字。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # 双边滤波：磨掉纸纹/压缩噪点，同时保住文字边缘
    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    # 自适应阈值：比局部均值暗 15 以上的判为文字（黑），
    # 浅色水印与背景亮度接近，会被拉回白色 → 消失
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31, C=15,
    )
    return binary


# ----------------------------------------------------------------------------
# 3. 正则清洗：一段 OCR 文本 → token 序列（混排时按字符位置切分坐标）
#    规则：从左往右扫，遇到「字母+数字」先按白名单解析成色号，
#    挤出来的多余数字自动降级成数量；纯数字区间才算数量。
#    这样 H18 不会被抠出「18」自己配自己，M7 10 也不会被贪成 M71。
# ----------------------------------------------------------------------------
def extract_tokens(ocr_items) -> List[Token]:
    tokens: List[Token] = []
    for box, text, score in ocr_items:
        t = re.sub(r"\s+", "", str(text)).upper()
        if not t:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, y0 = min(xs), min(ys)
        w, h = max(xs) - x0, max(ys) - y0

        # 从左往右扫描出 (start, end, text, kind) 序列
        spans = []
        i = 0
        while i < len(t):
            m = CODE_CAND_RE.match(t, i)
            if m and m.group()[0].isalpha():
                resolved = resolve_candidate(m.group()[0], m.group()[1:])
                if resolved:
                    pos = i
                    for frag, kind in resolved:
                        spans.append((pos, pos + len(frag), frag, kind))
                        pos += len(frag)
                    i = pos
                    continue
            m2 = NUM_RE.match(t, i)
            if m2:
                spans.append((i, m2.end(), m2.group(), "num"))
                i = m2.end()
                continue
            i += 1

        if not spans:
            continue
        # 多 token 混排时按字符位置等比分宽度；单个 token 整段占满
        n = len(spans)
        L = max(len(t), 1)
        for s, e, g, kind in spans:
            if n == 1:
                tx0, tw = x0, w
            else:
                tx0 = x0 + w * s / L
                tx1 = x0 + w * e / L
                tw = max(tx1 - tx0, 2.0)
            cx = tx0 + tw / 2
            cy = y0 + h / 2
            tokens.append(Token(g, kind, cx, cy, tw, h, float(score)))
    return tokens


# ----------------------------------------------------------------------------
# 2. 坐标配对
#    首选：逐列裁剪 OCR —— 色号行认得准且等距，按列中心竖裁小图单独认数量，
#    彻底绕开「相邻列数字被 OCR 粘成长串」的问题。
#    回退：全 token 纵向优先最近邻一对一贪心（应对横排版式）。
# ----------------------------------------------------------------------------
def merge_tokens(primary: List[Token], secondary: List[Token]) -> List[Token]:
    """合并两轮 OCR 的 token。二级（二值图）里与一级任意 token 位置重叠的
    一律丢弃——二值图常把色号行误读成数字（如 C25→425），这些垃圾
    坐标恰好压在色号上，留着会抢配对；只保留位置全新的发现。"""
    out = list(primary)

    def overlaps(a: Token, b: Token) -> bool:
        return (abs(a.cx - b.cx) < (a.w + b.w) / 2 * 0.9 and
                abs(a.cy - b.cy) < (a.h + b.h) / 2 * 0.9)

    for s in secondary:
        if any(overlaps(p, s) for p in primary):
            continue
        out.append(s)
    return out


def group_rows(codes: List[Token]) -> List[List[Token]]:
    """按 cy 把色号聚成行（同一行内 cy 差不超过 1.4 倍字高）"""
    rows: List[List[Token]] = []
    for c in sorted(codes, key=lambda t: t.cy):
        for row in rows:
            if abs(c.cy - row[0].cy) <= max(c.h, row[0].h) * 1.4:
                row.append(c)
                break
        else:
            rows.append([c])
    return rows


def ocr_counts_by_column(img0, all_codes: List[Token], targets: set, engine) -> dict:
    """对漏检列（targets）裁剪其正下方区域单独 OCR。
    列间距必须用整行全部色号计算——漏检列之间往往隔得很远，
    用它们算间距会裁出吞掉邻居数字的超宽框。返回 {code: (count, score)}"""
    out = {}
    for row in group_rows(all_codes):
        row = sorted(row, key=lambda t: t.cx)
        if len(row) >= 2:
            diffs = sorted(row[k + 1].cx - row[k].cx for k in range(len(row) - 1))
            pitch = diffs[len(diffs) // 2]          # 中位数列间距
        else:
            pitch = max(row[0].w * 3.0, 60.0)
        for c in row:
            if c.text not in targets:
                continue
            got = None
            for scale in (2.5, 4.0):
                if got:
                    break
                for y_factor in (3.2, 4.8):
                    x0 = int(c.cx - pitch * 0.38)
                    x1 = int(c.cx + pitch * 0.38)
                    y0 = int(c.cy + c.h * 0.4)
                    y1 = int(c.cy + c.h * y_factor)
                    crop = img0[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
                    if crop.size == 0:
                        continue
                    big = cv2.resize(crop, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_CUBIC)
                    pc, px, py = pad_for_ocr(big)
                    items, _ = engine(pc)
                    toks = [t for t in extract_tokens(items or []) if t.kind == "num"]
                    for t in toks:
                        t.cx = t.cx / scale - px / scale + x0
                        t.cy = t.cy / scale - py / scale + y0
                    if toks:
                        best = min(toks, key=lambda t: abs(t.cx - c.cx))
                        got = (int(best.text), best.score)
                        break
            if got:
                out[c.text] = got
    return out


def rec_counts_by_contour(img0, all_codes: List[Token], targets: set, engine) -> dict:
    """终极兜底：检测模型对孤立小数字（如单字「4」）经常返回 0 框，
    这里用 OpenCV 连通域找数字轮廓、拼成一行小图，再直接调识别模块
    （rec-only，绕过 det）。返回 {code: (count, score)}"""
    out = {}
    rec = getattr(engine, "text_recognizer", None)
    if rec is None:
        return out
    for row in group_rows(all_codes):
        row = sorted(row, key=lambda t: t.cx)
        if len(row) >= 2:
            diffs = sorted(row[k + 1].cx - row[k].cx for k in range(len(row) - 1))
            pitch = diffs[len(diffs) // 2]
        else:
            pitch = max(row[0].w * 3.0, 60.0)
        for c in row:
            if c.text not in targets or c.text in out:
                continue
            x0 = int(c.cx - pitch * 0.38)
            x1 = int(c.cx + pitch * 0.38)
            y0 = int(c.cy + c.h * 0.4)
            y1 = int(c.cy + c.h * 3.2)
            crop = img0[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
            if crop.size == 0:
                continue
            big = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
            _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = []
            for cn in cnts:
                bx, by, bw2, bh2 = cv2.boundingRect(cn)
                # 数字尺寸窗口（6x 下）：排除色块大轮廓与噪点
                if 20 < bh2 < 120 and bw2 < 200 and cv2.contourArea(cn) > 30:
                    boxes.append((bx, by, bw2, bh2))
            if not boxes:
                continue
            xa = min(b[0] for b in boxes)
            xb = max(b[0] + b[2] for b in boxes)
            ya = min(b[1] for b in boxes)
            yb = max(b[1] + b[3] for b in boxes)
            snip = big[max(ya - 10, 0):yb + 10, max(xa - 10, 0):xb + 10]
            snip = cv2.copyMakeBorder(snip, 16, 16, 16, 16,
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
            try:
                res, _ = rec([snip])
            except Exception:
                continue
            if not res:
                continue
            text, score = res[0][0], float(res[0][1])
            m = NUM_RE.search(text)
            if m and score > 0.3:
                out[c.text] = (int(m.group()), score)
    return out


def pair_tokens(tokens: List[Token]):
    codes = [t for t in tokens if t.kind == "code"]
    nums = [t for t in tokens if t.kind == "num"]
    cands = []
    for i, c in enumerate(codes):
        for j, n in enumerate(nums):
            dx = abs(c.cx - n.cx)
            dy = n.cy - c.cy                     # 带符号：数量应在色号下方
            ref = max(c.h, n.h, 8.0)
            if ref * 0.25 < dy <= ref * 3.2 and dx <= ref * 2.5:
                dist = dy + dx * 0.35            # 正下方版式（横向收紧，防跨列抢配）
            elif abs(dy) <= ref * 0.5 and dx <= ref * 4.0:
                dist = dx + ref * 0.8            # 同排横排版式（数量在右侧）
            else:
                continue
            cands.append((dist, i, j))
    cands.sort(key=lambda x: x[0])
    used_c, used_n, pairs = set(), set(), {}
    for d, i, j in cands:
        if i in used_c or j in used_n:
            continue
        used_c.add(i)
        used_n.add(j)
        pairs[i] = j
    return codes, nums, pairs


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
@app.post("/api/recognize-table")
async def recognize_table(file: UploadFile = File(...)):
    """识别接口。任何异常都转成 JSON 直接回传浏览器（带 traceback），
    不用再翻终端。HTTP 状态保持 200 + ok:false，避免 Safari 把
    非 2xx 当成网络层失败（TypeError: Load failed）。"""
    t0 = time.time()
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_recognize_bytes, t0, await file.read()),
            timeout=45.0,
        )
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=200,
            content={
                "ok": False,
                "error": "TimeoutError: 识别超过 45 秒已主动中止",
                "error_type": "TimeoutError",
                "traceback": "（超时中止，非崩溃；大概率上传了整图或超高分辨率图片）",
                "elapsed_ms": int((time.time() - t0) * 1000),
                "image_size": [], "colors": [], "total": 0,
                "unmatched_codes": [], "unmatched_numbers": [],
                "warnings": ["请只上传「色号·数量表」裁剪条，不要传整张图纸"],
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content={
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc()[-6000:],
                "elapsed_ms": int((time.time() - t0) * 1000),
                "image_size": [],
                "colors": [], "total": 0,
                "unmatched_codes": [], "unmatched_numbers": [],
                "warnings": ["接口内部报错，完整信息见 error / traceback 字段"],
            },
        )


def _recognize_bytes(t0, raw: bytes):
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图片解码失败，请确认上传的是 JPG/PNG")
    H, W = img.shape[:2]
    warnings: List[str] = []

    # 大图保护：原图（整张图纸）不是色号表，OCR 面积太大容易拖死请求。
    # 最长边压到 3000 以内；同时若内容过多（见下方 missing 闸门）就不再兜底。
    MAX_SIDE = 3000
    if max(H, W) > MAX_SIDE:
        scale = MAX_SIDE / max(H, W)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        warnings.append(f"原图过大，已等比缩小到 {W}×{H} 再识别（建议只上传色号表裁剪条）")

    # ⓪ 极扁长条先垫白边，坐标统一按垫边量平移回原图系
    img0 = img                      # 垫边前的原图，列裁剪用
    img, PAD_X, PAD_Y = pad_for_ocr(img)

    # ① 彩图 OCR 为主（干净表格上彩图识别最全），二值图（去水印版）为辅
    items_raw, _ = get_engine()(img)
    tokens = extract_tokens(items_raw or [])
    for t in tokens:
        t.cx -= PAD_X
        t.cy -= PAD_Y
    if len(tokens) < 3:
        warnings.append("彩图识别 token 过少，裁剪区域可能不含文字")
    binary = preprocess(img)
    items_bin, _ = get_engine()(binary)
    toks_bin = extract_tokens(items_bin or [])
    for t in toks_bin:
        t.cx -= PAD_X
        t.cy -= PAD_Y
    tokens = merge_tokens(tokens, toks_bin)
    if not tokens:
        return RecognizeResponse(
            ok=False, elapsed_ms=int((time.time() - t0) * 1000),
            image_size=[W, H], colors=[], total=0,
            unmatched_codes=[], unmatched_numbers=[],
            warnings=warnings + ["未识别到任何文字，检查裁剪区域是否含色号表"],
        )

    # ② 数量配对：全局最近邻（带方向约束）为主，
    #    全局漏检的列再逐列裁剪放大 OCR 兜底
    codes = [t for t in tokens if t.kind == "code"]
    nums = [t for t in tokens if t.kind == "num"]
    _, _, pairs = pair_tokens(tokens)
    missing = {c.text for i, c in enumerate(codes) if pairs.get(i) is None}
    # 闸门：真色号表一般 25~30 列；若色号/漏检列过多，说明传的是整张图纸
    # 或水印区，兜底逻辑会对每列 OCR 数十次，直接把请求拖到 Safari 超时。
    # 这种情况跳过重型兜底，立刻返回结果 + 提示，让前端看到原因。
    if len(codes) > 60 or len(missing) > 40:
        warnings.append(
            f"检测到 {len(codes)} 个色号 / {len(missing)} 列未配对，"
            "疑似上传了整张图纸而非色号表裁剪条；已跳过逐列兜底以加快返回"
        )
        col_counts = {}
    else:
        col_counts = ocr_counts_by_column(img0, codes, missing, get_engine()) if missing else {}
        # 检测模型仍然看不到的列（多为孤立小数字）→ 连通域 + rec-only 终极兜底
        still = missing - set(col_counts)
        if still:
            col_counts.update(rec_counts_by_contour(img0, codes, still, get_engine()))

    # ③④ 组装 + 置信度标记 + 重复色号合并
    merged: dict = {}
    for i, c in enumerate(codes):
        count, sc = None, None
        j = pairs.get(i)
        if j is not None:
            n = nums[j]
            count, sc = int(n.text), n.score
        if count is None and c.text in col_counts:
            count, sc = col_counts[c.text]
        item = {
            "code": c.text, "count": count,
            "score": c.score if sc is None else min(c.score, sc),
            "is_low_confidence": c.score < LOW_CONF_THRESHOLD or (
                sc is not None and sc < LOW_CONF_THRESHOLD),
            "cx": c.cx, "cy": c.cy,
            "bbox": [int(c.cx - c.w / 2), int(c.cy - c.h / 2), int(c.w), int(c.h)],
        }
        key = item["code"]
        if key in merged:                       # 同色号出现两次 → 数量相加并标记
            prev = merged[key]
            if prev["count"] is not None and item["count"] is not None:
                prev["count"] += item["count"]
                prev["is_low_confidence"] = True
                warnings.append(f"色号 {key} 出现多次，数量已相加，请人工核对")
            elif item["count"] is not None:
                merged[key] = item
        else:
            merged[key] = item

    colors = [v for v in merged.values() if v["count"] is not None]
    unmatched_codes = [
        {"code": v["code"], "bbox": v["bbox"], "is_low_confidence": v["is_low_confidence"]}
        for v in merged.values() if v["count"] is None
    ]
    matched_nums = {pairs[i] for i in pairs}
    unmatched_numbers = [
        {"value": int(n.text), "bbox": [int(n.cx - n.w / 2), int(n.cy - n.h / 2), int(n.w), int(n.h)]}
        for k, n in enumerate(nums) if k not in matched_nums
    ]

    total = sum(c["count"] for c in colors)
    for v in colors:
        v.pop("cx"); v.pop("cy")

    # 去重 + 限量：整图上会出现几百条「色号 X 出现多次」，别把浏览器塞爆
    seen_w, dedup = set(), []
    for w in warnings:
        if w not in seen_w:
            seen_w.add(w)
            dedup.append(w)
    warnings = dedup[:20]

    return RecognizeResponse(
        ok=True,
        elapsed_ms=int((time.time() - t0) * 1000),
        image_size=[W, H],
        colors=[ColorItem(**c) for c in colors],
        total=total,
        unmatched_codes=unmatched_codes,
        unmatched_numbers=unmatched_numbers,
        warnings=warnings,
    )


@app.get("/api/health")
async def health():
    get_engine()  # 首次访问预热模型
    return {"status": "ok", "ocr": "ready", "auth_required": bool(API_KEY)}


if __name__ == "__main__":
    import uvicorn
    # 本地双击/命令行启动默认 8000；云平台通过 PORT 环境变量注入端口
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
