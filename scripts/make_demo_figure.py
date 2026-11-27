"""Runs a scripted parking scenario through the real demo functions and renders a dashboard figure
(report/latex/figures/v2_parking_demo.png) + a log of the scenario (runs/eval_v2/parking_scenario.json)."""
import os, sys, json, importlib.util, time
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("app", "app/gradio_app.py"); app = importlib.util.module_from_spec(spec); spec.loader.exec_module(app)
app.park.reset(); st = [15, 1000, 20000, True, 3, 0.5, 0.4, 0.85]
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
steps = [("орох", "entry_1.jpg", 0), ("орох", "entry_2.jpg", 0), ("орох", "entry_3.jpg", 0), ("гарах", "exit_1.jpg", 95), ("гарах", "exit_2_two_cars.jpg", 240)]
log = []; frames = {}
for gate, f, off in steps:
    out = app.park_image(gate, rd(f"samples/parking/{f}"), off, *st); frames[f] = out[0]
    log.append({"gate": gate, "image": f, "offset_min": off, "events": app.park.table_events()[:3]})
last = None
for last in app.park_video("орох", "samples/video/street_landscape.mp4", 0, *st): pass
log.append({"gate": "орох", "video": "street_landscape.mp4", "events": app.park.table_events()[:12]})
for last2 in app.park_video("гарах", "samples/video/street_landscape.mp4", 130, *st): pass
log.append({"gate": "гарах", "video": "street_landscape.mp4", "offset_min": 130, "events": app.park.table_events()[:12]})
json.dump({"log": log, "stats": app.park.stats(), "open": app.park.table_open(), "closed": app.park.table_closed(), "events": app.park.table_events(60)},
          open("runs/eval_v2/parking_scenario.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# ---- render dashboard
W = 1800; F = lambda s: ImageFont.truetype("assets/fonts/DejaVuSans-Bold.ttf", s); R = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s)
cam = Image.fromarray(frames["exit_2_two_cars.jpg"]).resize((860, int(860 * frames["exit_2_two_cars.jpg"].shape[0] / frames["exit_2_two_cars.jpg"].shape[1])))
vid = Image.fromarray(last2[0]); vid = vid.resize((860, int(860 * vid.height / vid.width)))
H = 60 + max(cam.height, vid.height) + 40 + 1250
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
d.text((20, 15), "Зогсоолын систем — demo (бодит гаралт)", font=F(30), fill=(20, 20, 20))
img.paste(cam, (20, 60)); img.paste(vid, (920, 60)); y = 60 + max(cam.height, vid.height) + 10
d.text((20, y), "Гарах камер: хоёр машинтай зураг", font=R(18), fill=(80, 80, 80)); d.text((920, y), "Бичлэгээр гарах хаалга (олон кадрын санал)", font=R(18), fill=(80, 80, 80)); y += 40
ev = app.park.table_events(60)
gate_rows = [e for e in ev if e[1] == "гарах"][:3]
for e in gate_rows:
    col = (27, 138, 58) if e[3] == "НЭЭСЭН" else (199, 119, 0)
    d.rounded_rectangle([20, y, W - 20, y + 62], 10, fill=col)
    d.text((35, y + 6), ("ХААЛГА НЭЭГДЛЭЭ: " if e[3] == "НЭЭСЭН" else "ОПЕРАТОР: ") + (e[2] or "—"), font=F(24), fill="white")
    d.text((35, y + 36), e[4][:150], font=R(17), fill="white"); y += 70
def table(title, headers, rows, y, widths):
    d.text((20, y), title, font=F(22), fill=(20, 20, 20)); y += 34; x = 20
    for h, w in zip(headers, widths): d.text((x + 6, y), h, font=F(16), fill=(60, 60, 60)); x += w
    y += 26; d.line([20, y, 20 + sum(widths), y], fill=(150, 150, 150), width=2)
    for r in rows:
        x = 20; y += 4
        for v, w in zip(r, widths): d.text((x + 6, y), str(v)[: int(w / 9)], font=R(16), fill=(30, 30, 30)); x += w
        y += 24
    return y + 18
s = app.park.stats()
d.text((20, y), f"Дотор: {s['open']} машин   Гарсан: {s['closed']}   Орлого: {s['revenue']:,}₮   Операторт шилжсэн: {s['operator']} / {s['events']} үйл явдал", font=F(20), fill=(20, 60, 140)); y += 40
y = table("Дотор байгаа машинууд", ["Дугаар", "Орсон", "Бүс", "Итгэл"], app.park.table_open()[:8], y, [220, 260, 260, 120])
y = table("Гарсан (түүх, төлбөр)", ["Дугаар", "Орсон", "Гарсан", "Минут", "Төлбөр ₮", "Тулгалт"], app.park.table_closed()[:8], y, [200, 220, 220, 100, 140, 760])
y = table("Үйл явдлын лог (сүүлийн)", ["Цаг", "Хаалга", "Дугаар", "Шийдвэр", "Дэлгэрэнгүй"], ev[:12], y, [200, 110, 170, 150, 1100])
img = img.crop((0, 0, W, y + 10)); img.save("report/latex/figures/v2_parking_demo.png"); print("demo figure ok", s)
