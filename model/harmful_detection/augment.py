"""Text data augmentation for harmful content detection.

三种增强策略：
1. random_delete — 随机删除 p% 的字符（模拟输入残缺）
2. homophone_replace — 同音字/形近字替换（对抗谐音绕过）
3. random_swap — 相邻字符交换（模拟语序扰动）

增强在训练时在线进行，不修改原始数据。
"""
import random

HOMOPHONE_MAP = {
    "微": ["薇", "威", "维"], "信": ["讯", "芯"],
    "加": ["嘉", "佳"], "微": ["薇"], "钱": ["前", "乾"],
    "杀": ["钑", "纱", "沙"], "死": ["巳", "四"],
    "黄": ["煌", "磺"], "色": ["瑟", "涩"],
    "卖": ["脉", "麦"], "买": ["脉", "麦"],
    "骗": ["偏", "篇"], "假": ["甲", "贾"],
    "枪": ["抢", "呛"], "刀": ["刁"],
    "毒": ["独", "读"], "赌": ["堵", "睹"],
    "操": ["草", "糙"], "滚": ["衮"],
    "逼": ["壁", "碧"], "草": ["操"],
    "钱": ["金币"], "免费": ["面费", "兔费"],
    "微信": ["薇信", "V信", "vx"], "QQ": ["扣扣", "企鹅"],
}

PUNCTUATION = "，。！？、；：…~·-—"


def random_delete(text, p=0.1):
    """以概率 p 随机删除每个字符。"""
    return ''.join(ch for ch in text if random.random() > p)


def homophone_replace(text, p=0.15):
    """以概率 p 将字符替换为同音/形近字。"""
    result = []
    for ch in text:
        if ch in HOMOPHONE_MAP and random.random() < p:
            result.append(random.choice(HOMOPHONE_MAP[ch]))
        else:
            result.append(ch)
    return ''.join(result)


def random_swap(text, n=1):
    """随机交换 n 对相邻字符。"""
    chars = list(text)
    for _ in range(n):
        if len(chars) < 2:
            break
        i = random.randint(0, len(chars) - 2)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return ''.join(chars)


def augment(text, p_delete=0.08, p_homophone=0.12, p_swap=0.08):
    """随机组合三种增强策略，每次至少用一种。"""
    strategies = []
    if random.random() < 0.5:
        strategies.append(lambda t: random_delete(t, p_delete))
    if random.random() < 0.5:
        strategies.append(lambda t: homophone_replace(t, p_homophone))
    if random.random() < 0.5:
        strategies.append(lambda t: random_swap(t, 1))
    if not strategies:
        strategies.append(lambda t: random_delete(t, p_delete))
    for fn in strategies:
        text = fn(text)
    return text
