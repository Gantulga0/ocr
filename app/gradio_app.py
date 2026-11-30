"""Mongolian ALPR demo (v2):  python app/gradio_app.py   ->  http://127.0.0.1:7860

Tabs
  1. Зураг        : upload an image -> plates, region, layout, confidences, the grayscale crops the
                    recogniser actually sees, latency.
  2. Бичлэг       : upload a video -> live annotated frames, per-track multi-frame consensus.
  3. Зогсоол      : parking-system demo: entry / exit gates, barrier decision, open sessions, history,
                    fee, event log, operator correction (SQLite: parking_data/parking.db).
Set HOST=0.0.0.0 to expose on the LAN, PORT to change the port.
"""
import os, sys, time
import cv2, numpy as np, gradio as gr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from mn_alpr.pipeline import ALPR, draw
from mn_alpr.crnn import to_gray3
from mn_alpr.parking import ParkingSystem, Tariff, GateRule
from mn_alpr import plate_rules as PR

alpr = ALPR()
DATA = os.path.join(ROOT, "parking_data"); os.makedirs(f"{DATA}/crops", exist_ok=True)
park = ParkingSystem(f"{DATA}/parking.db")
S = lambda *p: os.path.join(ROOT, "samples", *p)
LAYOUT_MN = {"single-line": "нэг мөрт", "two-line": "хоёр мөрт"}


def rgb(bgr): return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------ image tab
def run_image(img):
    if img is None:
        return None, [], [], ""
    frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    res, tm = alpr.process_frame(frame)
    rows = [[r["pretty"], r["region"] or ("Дипломат" if r["diplomatic"] else "—"), LAYOUT_MN[r["layout"]], f"{r['det_conf']:.2f}",
             f"{r['rec_conf']:.2f}", "✓" if r["valid"] else "✗"] for r in res]
    crops = [(rgb(to_gray3(r["crop"])), r["pretty"]) for r in res]
    lat = f"илрүүлэлт {tm['t_det_ms']:.1f} мс + уншилт {tm['t_rec_ms']:.1f} мс = {tm['t_total_ms']:.1f} мс ({alpr.device})"
    return rgb(draw(frame, res, use_voted=False)), rows, crops, lat


# ------------------------------------------------------------------------------------ video tab
def track_rows(min_frames=1):
    out = []
    for t in sorted(alpr.all_tracks(), key=lambda t: -t.n):
        text, margin, n = t.consensus()
        if n < min_frames or not text: continue
        cm = t.char_margins()
        out.append([t.id, PR.pretty(text), n, f"{min(cm) if cm else 0:.2f}", f"{t.agreement():.2f}", "✓" if PR.is_valid(text) else "✗", PR.region_of(text) or ""])
    return out


def run_video(path, every_n=2, max_frames=900):
    if not path:
        yield None, [], ""; return
    alpr.reset_tracks(); cap = cv2.VideoCapture(path); i = k = 0; times = []; last = None
    while True:
        ok, frame = cap.read()
        if not ok or k >= max_frames: break
        if i % every_n == 0:
            res, tm = alpr.process_frame(frame, track=True); times.append(tm["t_total_ms"]); k += 1
            last = rgb(draw(frame, res))
            if k % 2 == 1:
                yield last, track_rows(), f"кадр {k}, дундаж {np.mean(times):.1f} мс/кадр"
        i += 1
    cap.release()
    yield last, track_rows(2), (f"Дууслаа: {k} кадр, дундаж {np.mean(times):.1f} мс, p95 {np.percentile(times, 95):.1f} мс" if times else "Кадр уншигдсангүй")


# ------------------------------------------------------------------------------------ parking tab
def gate_html(results):
    if not results:
        return "<div style='padding:14px;border-radius:10px;background:#eee;font-size:18px'>Хаалга хүлээж байна…</div>"
    parts = []
    for r in results:
        col = "#1b8a3a" if r["open"] else "#c77700"
        head = "ХААЛГА НЭЭГДЛЭЭ" if r["open"] else "ХААЛГА ХААЛТТАЙ — ОПЕРАТОР"
        parts.append(f"<div style='padding:14px;margin:6px 0;border-radius:10px;background:{col};color:white'>"
                     f"<div style='font-size:22px;font-weight:700'>{head}: {PR.pretty(r['plate']) or '—'}</div><div style='font-size:15px'>{r['msg']}</div></div>")
    return "".join(parts)


def park_tables():
    s = park.stats()
    summary = f"Дотор: **{s['open']}** машин · Гарсан: **{s['closed']}** · Орлого: **{s['revenue']:,}₮** · Оператор руу шилжүүлсэн: **{s['operator']}** / {s['events']} үйл явдал"
    return park.table_open(), park.table_closed(), park.table_events(), summary


def _apply_settings(free_min, per_hour, cap, dip_free, min_frames, min_margin, min_agree, min_conf):
    park.tariff = Tariff(int(free_min), int(per_hour), int(cap), bool(dip_free))
    park.rule = GateRule(int(min_frames), float(min_margin), float(min_agree), float(min_conf))


def _save_crop(crop, plate):
    p = os.path.join(DATA, "crops", f"{int(time.time()*1000)}_{plate or 'unk'}.jpg"); cv2.imwrite(p, crop); return p


def park_image(gate, img, offset_min, *settings):
    _apply_settings(*settings)
    if img is None:
        return None, gate_html([]), *park_tables()
    frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR); res, _ = alpr.process_frame(frame)
    ts = time.time() + (float(offset_min) * 60 if gate == "гарах" else 0); out = []
    if not res:
        park._log(ts, gate, "", "ОПЕРАТОР", "дугаар илрээгүй"); out.append({"open": False, "plate": "", "msg": "Дугаар илрээгүй — оператор шалгана"})
    for r in sorted(res, key=lambda r: -(r["box"][2] - r["box"][0])):
        obs = {"plate": r["text"], "conf": r["rec_conf"], "margin": r["rec_conf"], "n_frames": 1, "source": "image"}
        f = park.entry if gate == "орох" else park.exit
        out.append(f(obs, ts, _save_crop(r["crop"], r["text"])))
    return rgb(draw(frame, res, use_voted=False)), gate_html(out), *park_tables()


def park_video(gate, path, offset_min, *settings):
    _apply_settings(*settings)
    if not path:
        yield None, gate_html([]), *park_tables(); return
    alpr.reset_tracks(); cap = cv2.VideoCapture(path); i = k = 0; last = None
    while True:
        ok, frame = cap.read()
        if not ok or k >= 900: break
        if i % 2 == 0:
            res, _ = alpr.process_frame(frame, track=True); k += 1; last = rgb(draw(frame, res))
            if k % 3 == 1:
                yield last, gate_html([{"open": False, "plate": r.get("voted", ""), "msg": f"шалгаж байна… кадр {r.get('n_frames', 0)}, min margin {r.get('vote_min_margin', 0):.2f}"} for r in res][:3]), *park_tables()
        i += 1
    cap.release()
    ts = time.time() + (float(offset_min) * 60 if gate == "гарах" else 0); out = []
    for t in sorted(alpr.all_tracks(), key=lambda t: -t.n):
        text, margin, n = t.consensus()
        if n < 2: continue                      # ignore one-frame flickers
        cm = t.char_margins()
        obs = {"plate": text, "conf": t.best_conf, "margin": margin, "min_margin": min(cm) if cm else 0.0, "agreement": t.agreement(), "n_frames": n, "source": "video"}
        crop_path = _save_crop(t.best_crop, text) if t.best_crop is not None else ""
        out.append((park.entry if gate == "орох" else park.exit)(obs, ts, crop_path))
    if not out:
        out = [{"open": False, "plate": "", "msg": "Баталгаажсан дугаар олдсонгүй — оператор шалгана"}]
    yield last, gate_html(out), *park_tables()


def park_manual(gate, plate, offset_min):
    if not PR.is_valid(plate or ""):
        return gate_html([{"open": False, "plate": plate or "", "msg": "Дугаар буруу форматтай (жишээ: 1234 УБА эсвэл 1234 ДК)"}]), *park_tables()
    ts = time.time() + (float(offset_min) * 60 if gate == "гарах" else 0)
    r = park.manual(gate, plate, ts=ts); r["msg"] = "[Оператор] " + r["msg"]
    return gate_html([r]), *park_tables()


def park_reset():
    park.reset(); return gate_html([]), *park_tables()


# ------------------------------------------------------------------------------------ UI
CSS = ".gate {min-height: 90px}"
with gr.Blocks(title="Монгол улсын дугаар таних — зогсоолын demo") as demo:
    gr.Markdown("# Монгол улсын дугаар таних систем\nYOLO11n илрүүлэгч → grayscale CRNN+CTC уншигч (дүрмээр хязгаарласан декод: 4 орон + **ДК** эсвэл 3 үсэг) → олон кадрын санал → зогсоолын шийдвэр")
    with gr.Tab("Зураг"):
        with gr.Row():
            inp = gr.Image(type="numpy", label="Зураг оруулах")
            out = gr.Image(label="Үр дүн")
        tbl = gr.Dataframe(headers=["Дугаар", "Бүс", "Хэлбэр", "Илрүүлэлт", "Уншилт", "Дүрэм"], label="Уншсан дугаарууд", interactive=False)
        gal = gr.Gallery(label="Уншигчид орж буй тайралт (grayscale, томруулсан зах)", columns=4, height=180)
        lat = gr.Textbox(label="Хугацаа")
        gr.Button("Таних", variant="primary").click(run_image, inp, [out, tbl, gal, lat])
        inp.change(run_image, inp, [out, tbl, gal, lat])   # recognise right after upload / example click
        gr.Examples([[S("sample_single_line.jpg")], [S("sample_two_line.jpg")], [S("parking", "exit_2_two_cars.jpg")]], inp)
    with gr.Tab("Бичлэг"):
        with gr.Row():
            vin = gr.Video(label="Бичлэг оруулах")
            vout = gr.Image(label="Боловсруулж буй кадр")
        every = gr.Slider(1, 5, 2, step=1, label="Кадр алгасалт (N кадр тутамд 1)")
        vtbl = gr.Dataframe(headers=["Мөр", "Санал нэгдсэн дугаар", "Кадр", "Min margin", "Нийцэл", "Дүрэм", "Бүс"], label="Мөрүүд (олон кадрын баталгаажуулалт)", interactive=False)
        vstat = gr.Textbox(label="Статистик")
        gr.Button("Боловсруулах", variant="primary").click(run_video, [vin, every], [vout, vtbl, vstat], concurrency_limit=1)
        gr.Examples([[S("video", "street_landscape.mp4")], [S("video", "street_portrait.mp4")]], vin)
    with gr.Tab("Зогсоолын систем (demo)"):
        gr.Markdown("Орох хаалганы камер машиныг бүртгэж хаалга нээнэ; гарах хаалга дээр дугаарыг нээлттэй сессүүдтэй (яг эсвэл 1 тэмдэгтийн зөрүүтэй) тулгаж төлбөр бодно. "
                    "Баталгаажаагүй уншилт **операторт** шилжинэ. *Гарах цагийн симуляц* нь демо дээр урт хугацааны төлбөрийг харуулах зорилготой.")
        with gr.Accordion("Тохиргоо (тариф, хаалга нээх дүрэм)", open=False):
            with gr.Row():
                free_min = gr.Number(15, label="Үнэгүй минут"); per_hour = gr.Number(1000, label="₮ / цаг"); cap = gr.Number(20000, label="Хоногийн дээд ₮")
                dip_free = gr.Checkbox(True, label="ДК (дипломат) үнэгүй")
            with gr.Row():
                min_frames = gr.Slider(1, 10, 3, step=1, label="Бичлэг: хамгийн бага кадр")
                min_margin = gr.Slider(0.3, 1.0, 0.5, step=0.05, label="Бичлэг: тэмдэгт бүрийн хамгийн бага санал (min margin)")
                min_agree = gr.Slider(0.0, 1.0, 0.4, step=0.05, label="Бичлэг: кадрын нийцэл (agreement)")
                min_conf = gr.Slider(0.5, 1.0, 0.85, step=0.05, label="Зураг: хамгийн бага итгэл")
        settings = [free_min, per_hour, cap, dip_free, min_frames, min_margin, min_agree, min_conf]
        offset = gr.Slider(0, 600, 95, step=5, label="Гарах цагийн симуляц: орсноос хойш + минут")
        gate = gr.HTML(gate_html([]), elem_classes="gate")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Орох хаалга")
                e_img = gr.Image(type="numpy", label="Орох камер — зураг")
                e_vid = gr.Video(label="Орох камер — бичлэг")
                with gr.Row():
                    b_ei = gr.Button("Орох (зураг)", variant="primary"); b_ev = gr.Button("Орох (бичлэг)")
                gr.Examples([[S("parking", "entry_1.jpg")], [S("parking", "entry_2.jpg")], [S("parking", "entry_3.jpg")]], e_img, label="Орох жишээ")
            with gr.Column():
                gr.Markdown("### Гарах хаалга")
                x_img = gr.Image(type="numpy", label="Гарах камер — зураг")
                x_vid = gr.Video(label="Гарах камер — бичлэг")
                with gr.Row():
                    b_xi = gr.Button("Гарах (зураг)", variant="primary"); b_xv = gr.Button("Гарах (бичлэг)")
                gr.Examples([[S("parking", "exit_1.jpg")], [S("parking", "exit_2_two_cars.jpg")]], x_img, label="Гарах жишээ")
        p_frame = gr.Image(label="Хаалганы камерын кадр")
        summary = gr.Markdown()
        with gr.Row():
            t_open = gr.Dataframe(headers=["Дугаар", "Орсон", "Бүс", "Итгэл"], label="Дотор байгаа машинууд", interactive=False)
            t_closed = gr.Dataframe(headers=["Дугаар", "Орсон", "Гарсан", "Минут", "Төлбөр ₮", "Тулгалт"], label="Гарсан (түүх)", interactive=False)
        t_events = gr.Dataframe(headers=["Цаг", "Хаалга", "Дугаар", "Шийдвэр", "Дэлгэрэнгүй"], label="Үйл явдлын лог", interactive=False)
        with gr.Row():
            m_gate = gr.Radio(["орох", "гарах"], value="гарах", label="Оператор: хаалга")
            m_plate = gr.Textbox(label="Оператор: зөв дугаар (жишээ 1234 УБА / 1234 ДК)")
            b_m = gr.Button("Оператороор баталгаажуулах"); b_r = gr.Button("Бүртгэл цэвэрлэх", variant="stop")
        tables = [t_open, t_closed, t_events, summary]
        b_ei.click(lambda *a: park_image("орох", *a), [e_img, offset] + settings, [p_frame, gate] + tables, concurrency_limit=1)
        b_xi.click(lambda *a: park_image("гарах", *a), [x_img, offset] + settings, [p_frame, gate] + tables, concurrency_limit=1)
        b_ev.click(lambda *a: (yield from park_video("орох", *a)), [e_vid, offset] + settings, [p_frame, gate] + tables, concurrency_limit=1)
        b_xv.click(lambda *a: (yield from park_video("гарах", *a)), [x_vid, offset] + settings, [p_frame, gate] + tables, concurrency_limit=1)
        b_m.click(park_manual, [m_gate, m_plate, offset], [gate] + tables)
        b_r.click(park_reset, None, [gate] + tables)
        demo.load(park_tables, None, tables)

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1"); port = int(os.environ.get("PORT", 7860))
    print(f"\n  Demo:  http://127.0.0.1:{port}   (Ctrl+C to stop)\n")
    demo.queue().launch(server_name=host, server_port=port, css=CSS)
