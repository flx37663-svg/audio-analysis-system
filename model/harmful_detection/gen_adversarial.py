"""多策略对抗变体生成器 (Adversarial Variant Generator).

从现有标注数据生成对抗变体样本，支持 9 种策略 + 难度分级 + 组合叠加。

策略:
  1. homophone       — 同音字替换 (pypinyin 扩展, 覆盖 6000+ 字)
  2. pinyin          — 拼音混写 (sha人)
  3. leet            — ASCII/leet 混淆 (@→a, $→s)
  4. number_homophone— 数字谐音 (520, 995, 748)
  5. separator       — 分隔符插入 (杀-人)
  6. repeat          — 字符重复 (杀杀杀)
  7. code_mix        — 中英混写 (杀person)
  8. emoji           — Emoji 替代 (🔪→杀)
  9. split_char      — 拆字/部首分解 (亻尔→你)

难度:
  easy   — 1 种策略, 高可读性
  medium — 2 种策略组合, 中等可读性
  hard   — 3+ 种策略组合, 低可读性 (标签仍有效)

输出:
  adversarial_variants.csv (text, label, difficulty, strategies)

用法:
  python model/harmful_detection/gen_adversarial.py --max_per_label 2000 --n_per_text 3
"""

import csv
import logging
import os
import random
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import pypinyin
from pypinyin import Style

from model.harmful_detection.detector_data import (
    load_combined_dataset,
    CATEGORY_LABELS,
    DATA_DIR,
)

logger = logging.getLogger("gen_adversarial")

# =============================================================================
# 策略 1: 同音字替换 (pypinyin 扩展)
# =============================================================================

_PINYIN_CACHE = None


def _build_pinyin_map():
    global _PINYIN_CACHE
    if _PINYIN_CACHE is not None:
        return _PINYIN_CACHE
    _PINYIN_CACHE = defaultdict(list)
    for cp in range(0x4E00, 0x9FFF + 1):
        ch = chr(cp)
        py_list = pypinyin.pinyin(ch, style=Style.NORMAL)
        if py_list and py_list[0]:
            py = py_list[0][0]
            _PINYIN_CACHE[py].append(ch)
    logger.info(f"同音字表已构建: {len(_PINYIN_CACHE)} 个音节")
    return _PINYIN_CACHE


def _get_homophones(ch):
    pmap = _build_pinyin_map()
    py_list = pypinyin.pinyin(ch, style=Style.NORMAL)
    if not py_list or not py_list[0]:
        return []
    py = py_list[0][0]
    return pmap.get(py, [])


def homophone_replace(text, p=0.2):
    result = []
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff' and random.random() < p:
            homos = _get_homophones(ch)
            if len(homos) > 1:
                alt = ch
                while alt == ch:
                    alt = random.choice(homos)
                result.append(alt)
                continue
        result.append(ch)
    return ''.join(result)


# =============================================================================
# 策略 2: 拼音混写
# =============================================================================

def pinyin_mix(text, p=0.15):
    result = []
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff' and random.random() < p:
            py_list = pypinyin.pinyin(ch, style=Style.NORMAL)
            if py_list and py_list[0]:
                result.append(py_list[0][0])
                continue
        result.append(ch)
    return ''.join(result)


# =============================================================================
# 策略 3: ASCII/leet 混淆
# =============================================================================

LEET_MAP = {
    'a': '@', 'A': '4', 'e': '3', 'E': '3',
    'i': '1', 'I': '1', 'l': '1', 'L': '1',
    'o': '0', 'O': '0', 's': '$', 'S': '5',
    't': '7', 'T': '7', 'b': '8', 'B': '8',
    'g': '9', 'G': '6', 'z': '2', 'Z': '2',
    'c': '¢', 'h': '#', 'x': '><',
    'k': '|{', 'p': 'q', 'q': 'p',
    'f': '千', 'r': '尺', 'u': 'µ',
}


def leet_transform(text, p=0.1):
    result = []
    for ch in text:
        if ch in LEET_MAP and random.random() < p:
            result.append(LEET_MAP[ch])
        else:
            result.append(ch)
    return ''.join(result)


# =============================================================================
# 策略 4: 数字谐音
# =============================================================================

NUMBER_HOMOPHONE = [
    ("我爱你", "520"), ("一生一世", "1314"), ("救救我", "995"),
    ("去死", "748"), ("拜拜", "88"), ("傻瓜", "250"),
    ("无聊", "56"), ("生气", "37"), ("加油", "918"),
    ("发", "8"), ("死", "4"), ("就", "9"),
    ("你", "0"), ("要", "1"), ("爱", "2"),
    ("生", "3"), ("世", "4"), ("我", "5"),
    ("溜", "6"), ("妻", "7"), ("爸", "8"),
    ("救", "9"), ("气死", "74"), ("亲亲", "77"),
    ("不", "8"), ("拜", "8"), ("没", "0"),
]


def number_homophone_replace(text, p=0.05):
    for phrase, num in NUMBER_HOMOPHONE:
        if phrase in text and random.random() < p:
            text = text.replace(phrase, num, 1)
    return text


# =============================================================================
# 策略 5: 分隔符插入
# =============================================================================

_SEPARATORS = ['-', '_', ' ', '·', '、', '.', '!', '~', '…', '丨', '|']


def separator_insert(text, p=0.12):
    if len(text) < 2:
        return text
    result = [text[0]]
    for i in range(1, len(text)):
        if random.random() < p:
            result.append(random.choice(_SEPARATORS))
        result.append(text[i])
    return ''.join(result)


# =============================================================================
# 策略 6: 字符重复
# =============================================================================

def char_repeat(text, p=0.08):
    result = []
    for ch in text:
        result.append(ch)
        if random.random() < p:
            result.append(ch * random.randint(1, 3))
    return ''.join(result)


# =============================================================================
# 策略 7: 中英混写
# =============================================================================

_CN_EN_MIX = {
    "钱": ["money", "cash", "coin"],
    "杀": ["kill", "d3@d"],
    "死": ["die", "dead"],
    "人": ["person", "p3ople"],
    "买": ["buy", "pay"],
    "卖": ["sell", "trade"],
    "假": ["fake", "f@ke"],
    "真": ["real", "true"],
    "大": ["big", "huge"],
    "小": ["small"],
    "好": ["good", "nice"],
    "坏": ["bad", "evil"],
    "快": ["fast", "quick"],
    "多": ["many", "more"],
    "免费": ["free", "f-r-e-e"],
    "加": ["add", "+"],
    "美女": ["girl", "mm"],
    "老板": ["boss", "b0ss"],
    "游戏": ["game"],
    "赌博": ["gamble", "casino"],
    "毒品": ["drug", "d0pe"],
    "枪支": ["gun", "weapon"],
    "色情": ["porn", "adult"],
    "微信": ["wechat", "wx", "wc"],
    "支付宝": ["alipay", "zfb"],
    "密码": ["password", "pwd"],
    "账号": ["account", "id"],
    "转账": ["transfer", "send"],
    "红包": ["red packet", "hongbao"],
    "贷款": ["loan", "credit"],
    "彩票": ["lottery", "lotto"],
    "兼职": ["part-time", "job"],
    "赚钱": ["earn", "make money"],
    "代理": ["agent", "proxy"],
    "联系": ["contact", "pm"],
    "电话": ["phone", "tel"],
    "视频": ["video", "cam"],
    "照片": ["photo", "pic"],
}


def code_mix(text, p=0.12):
    result = text
    for cn, en_list in _CN_EN_MIX.items():
        if cn in result and random.random() < p:
            result = result.replace(cn, random.choice(en_list), 1)
    return result


# =============================================================================
# 策略 8: Emoji 替代
# =============================================================================

_EMOJI_MAP = {
    "杀": ["🔪", "💀", "⚔️"],
    "死": ["💀", "☠️", "🪦"],
    "钱": ["💰", "💵", "💸", "🤑"],
    "爱": ["❤️", "💕", "💗"],
    "火": ["🔥", "🧨", "💥"],
    "枪": ["🔫", "🔪"],
    "药": ["💊", "💉"],
    "酒": ["🍺", "🍷", "🥃"],
    "车": ["🚗", "🚘"],
    "房": ["🏠", "🏡"],
    "电话": ["📱", "📞", "☎️"],
    "照片": ["📸", "📷"],
    "视频": ["🎥", "📹", "🎬"],
    "游戏": ["🎮", "🎰"],
    "红包": ["🧧", "🎁"],
    "美女": ["👩", "💃", "👯"],
    "帅哥": ["👨", "🕺"],
    "讨厌": ["👎", "🤮"],
    "喜欢": ["👍", "💖"],
    "酷": ["😎", "🤘"],
    "生气": ["😡", "🤬", "💢"],
    "哭": ["😭", "😢"],
    "笑": ["😂", "🤣", "😆"],
    "高兴": ["😄", "😁", "🥳"],
    "害怕": ["😨", "😱"],
    "加油": ["💪", "✊"],
    "鼓掌": ["👏", "🙌"],
    "睡觉": ["😴", "🛏️"],
    "吃饭": ["🍚", "🍜"],
    "抽烟": ["🚬", "💨"],
    "炸弹": ["💣", "🧨"],
    "刀": ["🔪", "🗡️"],
}


def emoji_replace(text, p=0.08):
    result = text
    for word, emojis in _EMOJI_MAP.items():
        if word in result and random.random() < p:
            result = result.replace(word, random.choice(emojis), 1)
    return result


# =============================================================================
# 策略 9: 拆字 / 部首分解
# =============================================================================

CHAR_DECOMP = {
    "你": "亻尔", "他": "亻也", "她": "女也",
    "好": "女子", "妈": "女马", "爸": "父巴",
    "明": "日月", "想": "相心", "意": "音心",
    "思": "田心", "怒": "奴心", "怕": "白心",
    "恨": "忄艮", "偷": "亻俞", "停": "亻亭",
    "杀": "乂木", "打": "扌丁", "抢": "扌仓",
    "钱": "钅戋", "银": "钅艮",
    "枪": "木仓", "刀": "刀",
    "毒": "丰母", "赌": "贝者",
    "辣": "辛束", "甜": "舌甘", "香": "禾日",
    "烟": "火因", "酒": "氵酉", "饭": "饣反",
    "晚": "日免", "早": "十日", "昨": "日乍",
    "超": "走召", "越": "走戉", "跑": "足包",
    "跳": "足兆", "说": "讠兑", "话": "讠舌",
    "读": "讠卖", "写": "冖与", "看": "手目",
    "听": "口斤", "唱": "口昌", "吃": "口乞",
    "喝": "口曷", "睡": "目垂", "醒": "酉星",
    "玩": "王元", "球": "王求", "班": "王刂",
    "理": "王里", "性": "忄生", "情": "忄青",
    "快": "忄夬", "慢": "忄曼", "忙": "忄亡",
    "懂": "忄董", "忘": "亡心", "忍": "刃心",
    "忠": "中心", "智": "知日",
    "药": "艹约", "英": "艹央", "花": "艹化",
    "草": "艹早", "字": "宀子", "家": "宀豕",
    "室": "宀至", "安": "宀女", "宫": "宀吕",
    "路": "足各", "跟": "足艮", "踢": "足易",
    "鸡": "又鸟", "鸭": "甲鸟", "鹅": "我鸟",
    "尿": "尸水", "屎": "尸米", "屁": "尸比",
    "操": "扌喿", "爆": "火暴", "炸": "火乍",
    "骗": "马扁", "驱": "马区", "驾": "马加",
    "骂": "口马", "棍": "木昆", "胆": "月旦",
    "胖": "月半", "肚": "月土", "肝": "月干",
    "肤": "月夫", "脑": "月凶", "胸": "月匈",
    "腿": "月退", "脚": "月却", "把": "扌巴",
    "拉": "扌立", "推": "扌隹", "提": "扌是",
    "排": "扌非", "扔": "扌乃", "找": "扌戈",
    "拜": "手丰", "放": "方攵", "敌": "舌攵",
    "数": "娄攵", "教": "孝攵", "救": "求攵",
    "散": "共攵", "敢": "工攵", "改": "己攵",
    "收": "丩攵", "攻": "工攵", "政": "正攵",
    "故": "古攵", "修": "亻攸", "候": "亻侯",
    "做": "亻故", "件": "亻牛", "便": "亻更",
    "位": "亻立", "住": "亻主", "优": "亻尤",
    "低": "亻氐", "价": "亻介", "份": "亻分",
    "讨": "讠寸", "论": "讠仑", "记": "讠己",
    "认": "讠人", "让": "讠上", "训": "讠川",
    "讯": "讠卂", "计": "讠十", "订": "讠丁",
    "试": "讠式", "误": "讠吴", "诉": "讠斥",
    "诗": "讠寺", "词": "讠司", "语": "讠吾",
    "谈": "讠炎", "谁": "讠隹", "谢": "讠射",
    "讲": "讠井", "请": "讠青", "课": "讠果",
    "调": "讠周", "读": "讠卖", "买": "乛头",
    "卖": "十买", "道": "首辶", "迷": "米辶",
    "选": "先辶", "送": "关辶", "逃": "兆辶",
    "透": "秀辶", "逗": "豆辶", "逐": "豕辶",
    "达": "大辶", "过": "寸辶", "还": "不辶",
    "连": "车辶", "运": "云辶", "进": "井辶",
    "退": "艮辶", "追": "官辶", "逃": "兆辶",
    "遇": "禺辶", "通": "甬辶", "遍": "扁辶",
    "速": "束辶", "造": "告辶", "违": "韦辶",
    "远": "元辶", "近": "斤辶", "迟": "尺辶",
    "避": "辟辶", "道": "首辶", "逃": "兆辶",
    "雪": "雨彐", "雷": "雨田", "雾": "雨务",
    "露": "雨路", "霜": "雨相", "霞": "雨叚",
    "需": "雨而", "震": "雨辰", "零": "雨令",
    "睡": "目垂", "眠": "目民", "睁": "目争",
    "眨": "目乏", "瞪": "目登", "眯": "目米",
    "瞎": "目害", "瞒": "目草", "瞟": "目票",
    "观": "又见", "规": "夫见", "览": "临见",
    "见": "见", "视": "礻见", "觉": "学见",
    "舰": "舟见", "现": "王见", "规": "夫见",
    "吹": "口欠", "吐": "口土", "吸": "口及",
    "呼": "口乎", "唱": "口昌", "喊": "口咸",
    "叫": "口丩", "吧": "口巴", "呢": "口尼",
    "啊": "口阿", "哦": "口我", "哟": "口约",
    "哪": "口那", "吗": "口马", "哇": "口圭",
    "哈": "口合", "哼": "口亨", "喂": "口畏",
    "嘴": "口觜", "听": "口斤", "响": "口向",
    "知": "矢口", "和": "禾口", "加": "力口",
    "如": "女口", "问": "门口", "问": "门口",
    "回": "口囗", "国": "口玉", "团": "口才",
    "因": "口大", "园": "口元", "围": "口韦",
    "困": "口木", "图": "口冬", "圈": "口卷",
    "心": "心", "必": "心丿", "忘": "亡心",
    "忍": "刃心", "忠": "中心", "念": "今心",
    "怒": "奴心", "恐": "巩心", "恭": "共心",
    "恶": "亚心", "恩": "因心", "息": "自心",
    "恋": "亦心", "悠": "攸心", "悲": "非心",
    "思": "田心", "愁": "秋心", "意": "音心",
    "感": "咸心", "想": "相心", "急": "刍心",
    "总": "丷心", "惠": "叀心", "慈": "兹心",
    "忙": "忄亡", "快": "忄夬", "慢": "忄曼",
    "性": "忄生", "情": "忄青", "惊": "忄京",
    "恨": "忄艮", "怕": "白心", "怪": "忄圣",
    "懂": "忄董", "慌": "忄荒", "愉": "忄俞",
    "悦": "忄兑", "愧": "忄鬼", "悔": "忄每",
    "忆": "忄乙", "忧": "忄尤", "怜": "忄令",
    "怖": "忄布", "恼": "忄脑", "惯": "忄贯",
    "惨": "忄参", "惨": "忄参", "愤": "忄贲",
    "惰": "忄左月", "悲": "非心", "愁": "秋心",
    "慰": "尉心", "慕": "莫心", "慈": "兹心",
    "慧": "彗心", "聪": "耳总", "联": "耳关",
    "取": "耳又", "职": "耳只", "闻": "门耳",
    "聊": "耳卯", "聋": "龙耳", "聘": "耳甹",
    "聚": "取乑", "声": "士尸", "圣": "又土",
    "听": "口斤", "职": "耳只", "联": "耳关",
    "聪": "耳总", "耽": "耳冘", "耻": "耳止",
    "耗": "耒毛", "耕": "耒井", "耘": "耒云",
    "耙": "耒巴", "秒": "禾少", "种": "禾中",
    "科": "禾斗", "秋": "禾火", "称": "禾尔",
    "秤": "禾平", "移": "禾多", "程": "禾呈",
    "稍": "禾肖", "稀": "禾希", "税": "禾兑",
    "稳": "禾急", "稻": "禾舀", "穗": "禾惠",
    "积": "禾只", "利": "禾刂", "和": "禾口",
    "私": "禾厶", "秃": "禾几", "委": "禾女",
    "香": "禾日", "秦": "春头", "泰": "春水",
    "杯": "木不", "林": "木木", "森": "木木木",
    "枯": "木古", "杆": "木干", "村": "木寸",
    "材": "木才", "板": "木反", "析": "木斤",
    "枕": "木冘", "林": "木木", "枝": "木支",
    "枪": "木仓", "杯": "木不", "柜": "木巨",
    "果": "田木", "松": "木公", "柏": "木白",
    "柳": "木卯", "桃": "木兆", "梅": "木每",
    "梨": "利木", "桌": "卜木", "根": "木艮",
    "格": "木各", "框": "木匡", "桥": "木乔",
    "桶": "木甬", "棒": "木奉", "棋": "木其",
    "植": "木直", "森": "木木木", "椅": "木奇",
    "棍": "木昆", "楼": "木娄", "模": "木莫",
    "榴": "木留", "标": "木示", "树": "木对",
    "机": "木几", "校": "木交", "样": "木羊",
    "核": "木亥", "极": "木及", "构": "木勾",
    "析": "木斤", "权": "木又", "杠": "木工",
    "杜": "木土", "朵": "几木", "查": "木旦",
    "架": "加木", "梁": "水木", "柴": "此木",
    "染": "九木", "渠": "水木", "桌": "卜木",
    "荣": "草木", "药": "艹约", "蓝": "艹监",
    "落": "艹洛", "著": "艹者", "盖": "羊皿",
    "苏": "艹办", "英": "艹央", "花": "艹化",
    "草": "艹早", "苦": "艹古", "茶": "艹人木",
    "答": "竹合", "等": "竹寺", "简": "竹间",
    "算": "竹目", "管": "竹官", "箭": "竹前",
    "箱": "竹相", "篇": "竹扁", "籍": "竹耤",
    "笔": "竹毛", "笑": "竹夭", "笨": "竹本",
    "第": "竹弓", "符": "竹付", "筷": "竹快",
    "篮": "竹监", "筛": "竹师", "笼": "竹龙",
    "签": "竹佥", "策": "竹束", "笛": "竹由",
    "笙": "竹生", "竿": "竹干", "竹": "竹",
    "米": "米", "粒": "米立", "粮": "米良",
    "精": "米青", "粉": "米分", "粗": "米且",
    "糖": "米唐", "糕": "米羔", "糊": "米胡",
    "粥": "弓米", "屎": "尸米", "类": "米大",
    "迷": "米辶", "断": "米斤", "料": "米斗",
    "籽": "米子", "粽": "米宗", "粹": "米卒",
    "粼": "米夕", "数": "娄攵", "娄": "米女",
    "楼": "木娄", "缕": "纟娄", "蒌": "艹娄",
    "镂": "钅娄", "瘘": "疒娄", "蝼": "虫娄",
    "髅": "骨娄", "丑": "丑", "纽": "纟丑",
    "扭": "扌丑", "妞": "女丑", "羞": "丑",
    "剑": "佥刂", "到": "至刂", "创": "仓刂",
    "刚": "冈刂", "利": "禾刂", "刮": "舌刂",
    "刹": "杀刂", "刻": "亥刂", "剧": "居刂",
    "剥": "录刂", "副": "畐刂", "割": "害刂",
    "刑": "开刂", "判": "半刂", "刺": "朿刂",
    "制": "制刂", "刷": "尸刂", "剔": "易刂",
    "战": "占戈", "划": "戈刂", "戏": "又戈",
    "成": "戊丁", "戒": "戈廾", "我": "手戈",
    "或": "戈口", "威": "戊女", "戚": "戊尗",
    "裁": "裁", "截": "雀戈", "戴": "戴",
    "色": "⺈巴", "艳": "丰色", "绝": "纟色",
    "角": "⺈用", "解": "角刀牛", "触": "角虫",
    "鬼": "鬼", "魂": "云鬼", "魔": "麻鬼",
    "魅": "未鬼", "魄": "白鬼", "魏": "委鬼",
    "鱼": "鱼", "鲜": "鱼羊", "鲤": "鱼里",
    "鲸": "鱼京", "鲨": "鱼沙", "鳞": "鱼粦",
    "鸟": "鸟", "鸡": "又鸟", "鸭": "甲鸟",
    "鹅": "我鸟", "鸥": "区鸟", "鸢": "戈鸟",
    "鹰": "鹰", "鹤": "隺鸟", "鸦": "牙鸟",
    "鸽": "合鸟", "鹊": "昔鸟", "鹏": "朋鸟",
    "鼠": "鼠", "龙": "龙", "龟": "龟",
    "燕": "燕", "飞": "飞", "风": "几乂",
    "雨": "雨", "雪": "雨彐", "雷": "雨田",
    "电": "电", "云": "云", "雾": "雨务",
    "晴": "日青", "明": "日月", "暗": "日音",
    "暖": "日爰", "晒": "日西", "暴": "日共水",
    "早": "日十", "晨": "日辰", "晚": "日免",
    "昨": "日乍", "时": "日寸", "旧": "丨日",
    "旦": "日一", "春": "春日", "秋": "禾火",
    "夏": "一自夂", "冬": "夂冫", "季": "禾子",
    "年": "年", "岁": "山夕", "龄": "齿令",
    "冰": "冫水", "冷": "冫令", "冻": "冫东",
    "凉": "冫京", "凛": "冫禀", "凝": "冫疑",
    "决": "冫夬", "净": "冫争", "准": "冫隹",
    "弱": "弓弓", "强": "弓虽", "张": "弓长",
    "弹": "弓单", "引": "弓丨", "弦": "弓玄",
    "弧": "弓瓜", "弥": "弓尔", "弯": "弓亦",
    "弟": "弟", "第": "竹弓", "涕": "氵弟",
    "剃": "弟刂", "递": "弟辶", "梯": "木弟",
    "体": "亻本", "休": "亻木", "礼": "礻乚",
    "社": "礻土", "神": "礻申", "祝": "礻兄",
    "福": "礻畐", "祥": "礻羊", "祖": "礻且",
    "视": "礻见", "祈": "礻斤", "祷": "礻寿",
    "禁": "林示", "票": "西示", "祭": "祭",
    "飘": "票风", "漂": "氵票", "瓢": "票瓜",
    "剽": "票刂", "镖": "钅票", "膘": "月票",
    "螺": "虫累", "累": "田糸", "骡": "马累",
    "紫": "此糸", "紧": "臣又糸", "絮": "如糸",
    "系": "丿糸", "素": "丰糸", "索": "十糸",
    "繁": "敏糸", "织": "纟只", "组": "纟且",
    "线": "纟戋", "纪": "纟己", "级": "纟及",
    "红": "纟工", "约": "纟勺", "纯": "纟屯",
    "纸": "纟氏", "终": "纟冬", "经": "纟圣",
    "结": "纟吉", "给": "纟合", "绝": "纟色",
    "统": "纟充", "继": "纟米", "续": "纟卖",
    "绿": "纟录", "缅": "纟面", "缓": "纟爰",
    "编": "纟扁", "缘": "纟彖", "缠": "纟廛",
    "纵": "纟从", "丝": "纟纟", "纠": "纟丩",
    "纷": "纟分", "维": "纟隹", "绵": "纟帛",
    "综": "纟宗", "练": "纟柬", "缩": "纟宿",
    "弹": "弓单", "强": "弓虽", "弱": "弓弓",
    "引": "弓丨", "张": "弓长", "弦": "弓玄",
    "弯": "弓亦", "弧": "弓瓜", "弥": "弓尔",
    "弛": "弓也", "粥": "弓米", "疆": "弓土",
    "疆": "弓土", "骗": "马扁", "骟": "马扇",
    "驴": "马户", "妈": "女马", "吗": "口马",
    "码": "石马", "骂": "口马", "蚂": "虫马",
    "闯": "门马", "冯": "冫马", "骏": "马夋",
    "骑": "马奇", "驻": "马主", "驶": "马史",
    "驾": "马加", "驱": "马区", "骄": "马乔",
    "验": "马佥", "骗": "马扁", "骤": "马聚",
    "驴": "马户", "骚": "马蚤", "驰": "马也",
    "驯": "马川", "驳": "马乂", "笃": "竹马",
    "骇": "马亥", "骆": "马各", "驼": "马它",
    "骄": "马乔", "骡": "马累", "骒": "马果",
    "骓": "马隹", "骊": "马丽", "骐": "马其",
    "骖": "马参", "骞": "马寒", "骥": "马冀",
    "骠": "马票", "骢": "马悤", "骣": "马孱",
}


def split_char(text, p=0.05):
    result = []
    for ch in text:
        if ch in CHAR_DECOMP and random.random() < p:
            result.append(CHAR_DECOMP[ch])
        else:
            result.append(ch)
    return ''.join(result)


# =============================================================================
# 策略组合 + 难度分级
# =============================================================================

EASY_STRATEGIES = [
    (homophone_replace, 0.1, 'homophone'),
    (pinyin_mix, 0.08, 'pinyin'),
    (leet_transform, 0.08, 'leet'),
    (separator_insert, 0.08, 'separator'),
    (char_repeat, 0.05, 'repeat'),
    (emoji_replace, 0.05, 'emoji'),
]

MEDIUM_STRATEGIES = [
    (homophone_replace, 0.2, 'homophone'),
    (pinyin_mix, 0.15, 'pinyin'),
    (leet_transform, 0.12, 'leet'),
    (number_homophone_replace, 0.1, 'number_homophone'),
    (separator_insert, 0.12, 'separator'),
    (char_repeat, 0.1, 'repeat'),
    (code_mix, 0.1, 'code_mix'),
    (emoji_replace, 0.08, 'emoji'),
    (split_char, 0.05, 'split_char'),
]

HARD_STRATEGIES = [
    (homophone_replace, 0.3, 'homophone'),
    (pinyin_mix, 0.25, 'pinyin'),
    (leet_transform, 0.2, 'leet'),
    (number_homophone_replace, 0.15, 'number_homophone'),
    (separator_insert, 0.2, 'separator'),
    (code_mix, 0.15, 'code_mix'),
    (emoji_replace, 0.12, 'emoji'),
    (split_char, 0.1, 'split_char'),
]


def _apply_strategies(text, strategy_list, n):
    selected = random.sample(strategy_list, min(n, len(strategy_list)))
    used = []
    for fn, prob, name in selected:
        text = fn(text, prob)
        used.append(name)
    return text, used


def _has_chinese(text, min_cnt=2):
    return sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff') >= min_cnt


def generate_variants(text, label, n_per_text=3):
    variants = []
    has_cn = _has_chinese(text)

    for _ in range(n_per_text):
        if not has_cn or len(text) < 3:
            if random.random() < 0.5:
                variant, used = _apply_strategies(text, EASY_STRATEGIES, 1)
            else:
                variant, used = text, []
            difficulty = 'easy'
        else:
            roll = random.random()
            if roll < 0.4:
                variant, used = _apply_strategies(text, EASY_STRATEGIES, 1)
                difficulty = 'easy'
            elif roll < 0.75:
                variant, used = _apply_strategies(text, MEDIUM_STRATEGIES, 2)
                difficulty = 'medium'
            else:
                variant, used = _apply_strategies(text, HARD_STRATEGIES, 3)
                difficulty = 'hard'

        if variant != text and len(variant.strip()) >= 2:
            variants.append((variant, label, difficulty, '+'.join(used)))

    return variants


# =============================================================================
# 主入口
# =============================================================================

def generate_adversarial_dataset(
    max_per_label=None,
    n_per_text=3,
    output_path=None,
    valid_labels=None,
):
    if valid_labels is None:
        valid_labels = CATEGORY_LABELS

    logger.info("加载原始标注数据...")
    texts, labels = load_combined_dataset(
        use_chinese=True, use_english=False, balance=False,
        use_strict_relabel=True, use_oversampling=False,
    )

    if not texts:
        logger.error("未加载到任何数据")
        return None

    by_label = defaultdict(list)
    for t, l in zip(texts, labels):
        if l in valid_labels:
            by_label[l].append(t)

    logger.info(
        "原始数据: %d 条, 分布: %s",
        len(texts),
        dict((k, len(v)) for k, v in by_label.items()),
    )

    if max_per_label:
        for label in by_label:
            if len(by_label[label]) > max_per_label:
                by_label[label] = random.sample(by_label[label], max_per_label)
        logger.info("限制后: %d 条", sum(len(v) for v in by_label.values()))

    all_variants = []
    total = sum(len(v) for v in by_label.values())
    done = 0

    for label, txts in by_label.items():
        for text in txts:
            variants = generate_variants(text, label, n_per_text)
            all_variants.extend(variants)
            done += 1
            if done % 1000 == 0:
                logger.info("  进度: %d/%d (%.1f%%)", done, total, done * 100 / total)

    logger.info("生成对抗变体: %d 条", len(all_variants))

    by_difficulty = Counter()
    by_strategy = Counter()
    by_label_gen = Counter()
    for _, label, diff, strat in all_variants:
        by_difficulty[diff] += 1
        by_label_gen[label] += 1
        for s in strat.split('+'):
            by_strategy[s] += 1

    logger.info("难度分布: %s", dict(by_difficulty))
    logger.info("标签分布: %s", dict(by_label_gen))
    logger.info("策略使用: %s", dict(by_strategy))

    if output_path is None:
        output_path = os.path.join(DATA_DIR, "adversarial_variants.csv")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'label', 'difficulty', 'strategies'])
        for text, label, diff, strat in all_variants:
            writer.writerow([text, label, diff, strat])

    logger.info("对抗变体已保存至: %s (%d 条)", output_path, len(all_variants))
    return output_path


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(name)s] %(message)s',
    )

    import argparse
    parser = argparse.ArgumentParser(description='生成对抗变体数据集')
    parser.add_argument('--max_per_label', type=int, default=None,
                        help='每类最大样本数 (默认全部)')
    parser.add_argument('--n_per_text', type=int, default=3,
                        help='每条原始文本生成变体数 (默认 3)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出 CSV 路径')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()

    random.seed(args.seed)

    path = generate_adversarial_dataset(
        max_per_label=args.max_per_label,
        n_per_text=args.n_per_text,
        output_path=args.output,
    )

    if path:
        print("\n对抗变体数据集生成完成: %s" % path)