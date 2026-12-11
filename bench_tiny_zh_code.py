"""Small-Model-Friendly Benchmark: 20 Simple Chinese Common-Sense + 20 Executable Python Pass@1."""

import re
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
from model import CausalConvLLM, ConvLLMConfig

device = torch.device("cuda")

CODE_TASKS = [
    ("add", "请用Python写一个函数 add(a, b)，返回两个数的和。", "assert add(2, 3) == 5 and add(-1, 4) == 3"),
    ("sub", "请用Python写一个函数 sub(a, b)，返回 a 减去 b 的差。", "assert sub(10, 3) == 7 and sub(2, 5) == -3"),
    ("mul", "请用Python写一个函数 mul(a, b)，返回两个数的乘积。", "assert mul(3, 4) == 12 and mul(0, 9) == 0"),
    ("square", "请用Python写一个函数 square(x)，返回 x 的平方。", "assert square(4) == 16 and square(-3) == 9"),
    ("is_even", "请用Python写一个函数 is_even(n)，判断整数 n 是否为偶数，返回布尔值。", "assert is_even(4) is True and is_even(7) is False"),
    ("is_odd", "请用Python写一个函数 is_odd(n)，判断整数 n 是否为奇数，返回布尔值。", "assert is_odd(5) is True and is_odd(8) is False"),
    ("abs_val", "请用Python写一个函数 abs_val(x)，返回 x 的绝对值。", "assert abs_val(-5) == 5 and abs_val(3) == 3"),
    ("max_two", "请用Python写一个函数 max_two(a, b)，返回两个数中较大的那个。", "assert max_two(3, 9) == 9 and max_two(10, 2) == 10"),
    ("min_two", "请用Python写一个函数 min_two(a, b)，返回两个数中较小的那个。", "assert min_two(3, 9) == 3 and min_two(10, 2) == 2"),
    ("find_max", "请用Python写一个函数 find_max(nums)，返回列表 nums 中的最大值。", "assert find_max([1, 7, 3]) == 7 and find_max([-5, -2]) == -2"),
    ("find_min", "请用Python写一个函数 find_min(nums)，返回列表 nums 中的最小值。", "assert find_min([4, 1, 9]) == 1 and find_min([-1, -8]) == -8"),
    ("sum_list", "请用Python写一个函数 sum_list(nums)，返回列表 nums 中所有数字的和。", "assert sum_list([1, 2, 3, 4]) == 10 and sum_list([]) == 0"),
    ("avg_list", "请用Python写一个函数 avg_list(nums)，返回非空列表 nums 的平均值。", "assert abs(avg_list([2, 4, 6]) - 4.0) < 1e-6"),
    ("reverse_str", "请用Python写一个函数 reverse_str(s)，返回反转后的字符串。", 'assert reverse_str("abc") == "cba" and reverse_str("hello") == "olleh"'),
    ("str_len", "请用Python写一个函数 str_len(s)，返回字符串 s 的长度。", 'assert str_len("hello") == 5 and str_len("") == 0'),
    ("to_upper", "请用Python写一个函数 to_upper(s)，将字符串 s 全部转为大写并返回。", 'assert to_upper("abc") == "ABC"'),
    ("is_palin", "请用Python写一个函数 is_palin(s)，判断字符串 s 是否为回文串，返回布尔值。", 'assert is_palin("aba") is True and is_palin("abc") is False'),
    ("count_even", "请用Python写一个函数 count_even(nums)，统计列表 nums 中偶数的个数。", "assert count_even([1, 2, 3, 4, 6]) == 3"),
    ("fact", "请用Python写一个函数 fact(n)，返回非负整数 n 的阶乘。", "assert fact(0) == 1 and fact(5) == 120"),
    ("fib", "请用Python写一个函数 fib(n)，返回斐波那契数列的第 n 项（fib(0)=0, fib(1)=1）。", "assert fib(0) == 0 and fib(1) == 1 and fib(6) == 8"),
]

ZH_PAIRS = [
    ("太阳每天早上从", "东方升起。", "地下钻出来。"),
    ("冬天天气很冷，出门应该多穿", "羽绒服保暖。", "短袖泳衣防暑。"),
    ("口渴的时候，最解渴的是喝一杯", "温开水。", "细沙子。"),
    ("鱼儿生活在", "水里。", "沙漠的沙丘里。"),
    ("鸟儿长着翅膀，可以在天空中", "自由飞翔。", "开汽车。"),
    ("下雨天出门，为了不被淋湿应该带上", "雨伞。", "枕头。"),
    ("中国的首都是", "北京。", "伦敦。"),
    ("一年有", "十二个月。", "五十个月。"),
    ("红绿灯亮起红灯时，行人应该", "停下来等待。", "加速冲过马路。"),
    ("晚上睡觉前，我们通常会把房间里的灯", "关掉。", "砸碎。"),
    ("医生工作的地方主要是", "医院。", "海底火山。"),
    ("学生每天背着书包去", "学校上课。", "月球种菜。"),
    ("冰块放在温暖的房间里，过一会儿就会", "融化成水。", "燃烧起火。"),
    ("春暖花开，万物复苏，这是描写", "春天的景象。", "冬天的暴雪。"),
    ("用剪刀可以剪断", "一张白纸。", "一栋大楼。"),
    ("切菜时要用刀，喝汤时通常要用", "勺子。", "锤子。"),
    ("晚上天黑了，天空中常常可以看到星星和", "月亮。", "草坪。"),
    ("图书馆是一个安静看书的地方，进去后应该", "保持安静。", "大声唱歌。"),
    ("写错铅笔字时，可以用", "橡皮擦掉。", "酱油涂掉。"),
    ("树叶在秋天变黄后，被风一吹就会", "纷纷飘落。", "飞向太空。"),
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    idx = code.find("def ")
    if idx != -1:
        code = code[idx:]
    lines = []
    for line in code.splitlines():
        if lines and line and not line.startswith((" ", "\t", "def ", "return", "if ", "else", "elif", "for ", "while ", "import ", "#")):
            break
        lines.append(line)
    return "\n".join(lines)


def check_code(text: str, fn_name: str, test_stmt: str) -> bool:
    code = extract_code(text)
    ns: dict = {}
    try:
        exec(code, ns, ns)
        if fn_name not in ns:
            funcs = [v for k, v in ns.items() if callable(v) and not k.startswith("__")]
            if funcs:
                ns[fn_name] = funcs[0]
        exec(test_stmt, ns, ns)
        return True
    except Exception:
        return False


def eval_cnn() -> None:
    tok = Tokenizer.from_file("tokenizer_750m_16k.json")
    bos, eos = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")

    ckpt_b = torch.load("checkpoints_64m_deep/best.pt", map_location=device, weights_only=True)
    m_b = CausalConvLLM(ConvLLMConfig(**ckpt_b["config"])).to(device).eval()
    m_b.load_state_dict(ckpt_b["model"])
    zh_ok = 0
    with torch.no_grad():
        for ctx, good, bad in ZH_PAIRS:
            p_ids = [bos] + tok.encode(ctx).ids
            scores = []
            for cand in (good, bad):
                c_ids = tok.encode(cand).ids
                seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = m_b(seq, n_loops=3)
                lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                tok_lp = lp.gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
                scores.append(tok_lp[0, len(p_ids) - 1 :].sum().item() / len(cand))
            if scores[0] > scores[1]:
                zh_ok += 1
    del m_b

    ckpt_c = torch.load("checkpoints_57m_chat_v3/best.pt", map_location=device, weights_only=True)
    m_c = CausalConvLLM(ConvLLMConfig(**ckpt_c["config"])).to(device).eval()
    m_c.load_state_dict(ckpt_c["model"])
    code_ok, passed = 0, []
    for fn, q, stmt in CODE_TASKS:
        torch.manual_seed(42)
        p_ids = [bos] + tok.encode(f"用户：{q}\n助手：").ids
        idx = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = m_c.generate(idx, max_new_tokens=90, temperature=0.2, top_k=20, repetition_penalty=1.05, n_loops=3, eos_token_id=eos)
        g = out[0, len(p_ids) :].tolist()
        if eos in g:
            g = g[: g.index(eos)]
        if check_code(tok.decode(g), fn, stmt):
            code_ok += 1
            passed.append(fn)
    del m_c
    torch.cuda.empty_cache()
    print(f"Ours Pure-CNN 57M      | 中文常识2选1: {zh_ok:2d}/20 ({zh_ok*5:3d}%) | Python Pass@1: {code_ok:2d}/20 ({code_ok*5:3d}%) | 通过: {passed}")


def eval_hf(name: str, model_dir: str, is_minimind: bool = False) -> None:
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

    zh_ok = 0
    with torch.no_grad():
        for ctx, good, bad in ZH_PAIRS:
            p_ids = tok.encode(ctx, add_special_tokens=True)
            scores = []
            for cand in (good, bad):
                c_ids = tok.encode(cand, add_special_tokens=False)
                seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                logits = m(seq).logits
                lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                tok_lp = lp.gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
                scores.append(tok_lp[0, len(p_ids) - 1 :].sum().item() / len(cand))
            if scores[0] > scores[1]:
                zh_ok += 1

    code_ok, passed = 0, []
    for fn, q, stmt in CODE_TASKS:
        torch.manual_seed(42)
        if is_minimind:
            p_str = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        else:
            p_str = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        inp = tok(p_str, return_tensors="pt").to(device)
        with torch.no_grad():
            out = m.generate(**inp, max_new_tokens=110, do_sample=True, temperature=0.2, top_k=20, repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        if check_code(ans, fn, stmt):
            code_ok += 1
            passed.append(fn)
    del m
    torch.cuda.empty_cache()
    print(f"{name:22s} | 中文常识2选1: {zh_ok:2d}/20 ({zh_ok*5:3d}%) | Python Pass@1: {code_ok:2d}/20 ({code_ok*5:3d}%) | 通过: {passed}")


if __name__ == "__main__":
    eval_cnn()
    eval_hf("MiniMind2-Small 26M", "arena/minimind2_small", is_minimind=True)
    eval_hf("MiniMind2 104M", "arena/minimind2", is_minimind=True)
    eval_hf("Qwen2.5-0.5B 494M", "arena/qwen25_05b", is_minimind=False)
