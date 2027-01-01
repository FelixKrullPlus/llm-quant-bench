"""给 spec_decode 准备提示词，或者把它生成的 token 变回文字。

用法：python npu/make_spec_prompts.py 模型目录 课程目录 data/spec_prompts.txt
      python npu/make_spec_prompts.py 模型目录 --decode spec_tokens.txt
课程目录：github.com/missing-semester/missing-semester 的 _2026 文件夹。
提示词文件一行一条：类型 名字 token token ...
"""

import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

# 自己编的中文短文，总结和问答共用
LIBRARY = """社区图书馆借阅须知

一、办证。本社区居民凭身份证到一楼服务台办理借书证，当场领取，不收费用。十四岁以下的儿童由家长代办，使用家长的身份证登记。非本社区居民需要交一百元押金，退证时全额退还。

二、借书。每张借书证最多同时借五本书，借期三十天。新书架上的书只能借十五天，不能续借。工具书、报纸和当月的杂志只能在馆内阅读，不能借出。

三、续借。借期结束前三天内可以续借一次，续借后延长十五天。续借可以在服务台办理，也可以打电话办理。如果这本书已经有人预约，就不能续借，需要按时归还。

四、逾期。逾期不收罚款，但每逾期一天，借书证暂停使用一天。逾期超过六十天的，借书证停用半年。

五、损坏和丢失。书页有少量折痕或笔迹的，工作人员会提醒注意，不需要赔偿。书页缺失或者整本丢失的，可以买一本同样的新书归还，也可以按定价赔偿。

六、开放时间。周二到周五上午九点到晚上八点，周六和周日上午九点到下午六点，周一闭馆整理。春节假期的开放时间另行通知。"""


def section(course, file, heading):
    """取出一个标题下面的正文，到下一个标题为止。"""
    text = (Path(course) / file).read_text()
    body = text.split(f"\n{heading}\n", 1)[1]
    return re.split(r"(?m)^#+ ", body)[0].strip()


def build(course):
    ci = section(course, "code-quality.md", "# Continuous integration")
    ai = section(course, "debugging-profiling.md", "## AI for Debugging")
    gdb = section(course, "debugging-profiling.md", "## Debuggers")
    version = section(course, "shipping-code.md", "# Releases & Versioning")
    summarize = "Summarize the following text in one paragraph.\n\n"
    answer = "Answer the question using the text below.\n\n"
    return [
        ("总结", "en-ci", summarize + ci),
        ("总结", "en-ai-debug", summarize + ai),
        ("总结", "zh-library", "用一段话总结下面的内容。\n\n" + LIBRARY),
        ("问答", "en-gdb", f"{answer}{gdb}\n\nQuestion: When are debuggers better than print debugging, and which GDB commands set a breakpoint, print a variable and show the call stack?"),
        ("问答", "en-version", f"{answer}{version}\n\nQuestion: What do the three numbers in semantic versioning mean, and when should each one be increased?"),
        ("问答", "zh-library", f"根据下面的内容回答问题。\n\n{LIBRARY}\n\n问题：我借的书快到期了还没看完，怎么续借？如果逾期了会怎样？"),
        # 对照：提示词里没有可以抄的内容，预计猜不对几个
        ("对照", "en-story", "Write a short story about a robot that learns to paint."),
        ("对照", "zh-season", "写一段话，介绍你最喜欢的季节，并说明理由。"),
    ]


tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
if sys.argv[2] == "--decode":
    for line in Path(sys.argv[3]).read_text().splitlines():
        kind, name, mode, *ids = line.split()
        print(f"\n【{kind} {name}，{mode}，{len(ids)} 个 token】\n{tokenizer.decode([int(i) for i in ids])}")
else:
    with open(sys.argv[3], "w") as f:
        for kind, name, prompt in build(sys.argv[2]):
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            print(kind, name, *ids, file=f)
            print(f"{kind} {name}：{len(ids)} 个 token")
