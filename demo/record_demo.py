"""录下板子上的真实对话：每段输出都记时间戳，给 render_demo.py 按原速渲染。
用法：python record_demo.py session.json    （先固定板子频率）"""
import json, os, pty, select, sys, time

CMD = ["ssh", "-tt", "opi", "~/llm-quant-bench/chat /dev/shm/qwen2.5-1.5b-w8a8.rkllm 2>/dev/null"]
LONG = ("请用两句话总结这段文字：大模型生成回答分成两个阶段。第一个阶段是读提示词，所有的词可以成批计算，"
        "权重从内存读进来一次，就能给一整批词使用，所以速度主要取决于芯片的算力。第二个阶段是生成，每次只能产生一个词，"
        "每产生一个词都要把全部权重从内存里重新读一遍，所以速度主要取决于内存带宽。在 RK3588 上，NPU 和 CPU 共用同一块内存。"
        "因此 NPU 读提示词比 CPU 快很多，生成时两者却差不多。把权重量化成更少的位数，可以减少每次要读的数据，生成就会变快，"
        "但是位数太少，精度会下降，需要用困惑度这样的指标来检查。")
PROMPTS = ["把这句话翻译成英文：今天天气很好，我们下午去湖边散步吧。", "把“下午”改成“明天早上”，再翻译一次。", "clear", LONG]

events, t0 = [], time.time()
pid, fd = pty.fork()
if pid == 0:
    os.execvp(CMD[0], CMD)

def read_until(mark, limit=120):
    """一直读到出现 mark（提示符“你：”），边读边记时间。"""
    buf, end = b"", time.time() + limit
    while mark.encode() not in buf:
        if time.time() > end:
            sys.exit("超时，没等到提示符")
        if select.select([fd], [], [], 0.5)[0]:
            data = os.read(fd, 65536)
            buf += data
            events.append([time.time() - t0, data.hex()])

read_until("你：")
for text in PROMPTS:
    time.sleep(1.0)
    step = 1 if len(text) < 60 else len(text)  # 短的逐字输入，长的一次粘贴
    for i in range(0, len(text), step):
        os.write(fd, text[i:i + step].encode())
        time.sleep(0.08)
    time.sleep(0.5)
    os.write(fd, b"\n")
    read_until("你：")
os.write(fd, b"exit\n")
json.dump(events, open(sys.argv[1], "w"))
print(b"".join(bytes.fromhex(h) for _, h in events).decode(errors="replace"))
print("总时长", round(events[-1][0], 1), "秒")
