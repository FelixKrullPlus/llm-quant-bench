"""把 record_demo.py 录下的对话按原速渲染成 MP4 和 GIF（不加速、不剪掉等待）。
用法：python render_demo.py session.json 输出名 ffmpeg路径    （需要 Pillow 和 Noto Sans CJK 字体）"""
import codecs, json, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, PAD, LINE = 1280, 720, 10, 36, 38
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font, small = ImageFont.truetype(FONT, 25, index=2), ImageFont.truetype(FONT, 21, index=2)
TITLE = "Qwen2.5-1.5B W8A8 · RK3588 NPU（3 核，固定频率）· 原速"

def wrap(line):
    """按像素宽度折行。"""
    out, cur, width = [], "", 0
    for ch in line:
        w = font.getlength(ch)
        if width + w > W - 2 * PAD:
            out.append(cur); cur, width = "", 0
        cur += ch; width += w
    return out + [cur]

def frame(text, clock):
    img = Image.new("RGB", (W, H), "#1a1b26"); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 50), fill="#24283b")
    d.text((PAD, 10), TITLE, font=small, fill="#a9b1d6")
    d.text((W - PAD, 10), f"{clock:4.1f} s", font=small, fill="#a9b1d6", anchor="ra")
    rows = []
    for line in text.split("\n"):
        color = "#7aa2f7" if line.startswith("你：") else "#9ece6a" if line.startswith("[首字") else "#e6e9f5"
        rows += [(r, color) for r in wrap(line)]
    for i, (r, color) in enumerate(rows[-((H - 70) // LINE):]):
        d.text((PAD, 62 + i * LINE), r, font=font, fill=color)
    return img

events = json.load(open(sys.argv[1])); out, ffmpeg = sys.argv[2], sys.argv[3]
start = next(t for t, h in events if "你：".encode() in bytes.fromhex(h)) - 0.5  # 跳过加载模型
end = events[-1][0] + 2.5
dec, text, i = codecs.getincrementaldecoder("utf-8")("replace"), "", 0
enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                        "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out + ".mp4"], stdin=subprocess.PIPE)
for n in range(int((end - start) * FPS)):
    now = start + n / FPS
    while i < len(events) and events[i][0] <= now:
        text += dec.decode(bytes.fromhex(events[i][1])).replace("\r", ""); i += 1
    shown = "\n".join(l for l in text.split("\n") if not l.startswith("I rkllm")).lstrip("\n")
    enc.stdin.write(frame(shown, n / FPS).tobytes())
enc.stdin.close()
if enc.wait() != 0: sys.exit("编码失败")
subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", out + ".mp4", "-vf",
                "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=32[p];[b][p]paletteuse=dither=none", out + ".gif"], check=True)
