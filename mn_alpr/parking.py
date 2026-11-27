"""Parking-lot logic on top of the ALPR pipeline (demo-grade, SQLite).

Entry gate : a confirmed reading opens the barrier and starts a session.
Exit gate  : the reading is matched to an open session (exact, else edit distance <= 1 with a
             unique candidate), the stay is billed and the barrier opens.
Anything not confirmed (too few frames, low vote margin, invalid grammar, no / ambiguous match,
duplicate entry) goes to the operator, whose correction is logged (future training data).
"""
import os, sqlite3, time, math, datetime, json
from . import plate_rules as PR
from .metrics import levenshtein


class Tariff:
    def __init__(self, free_minutes=15, per_hour=1000, daily_cap=20000, diplomatic_free=True):
        self.free_minutes, self.per_hour, self.daily_cap, self.diplomatic_free = free_minutes, per_hour, daily_cap, diplomatic_free

    def fee(self, plate, minutes):
        if self.diplomatic_free and PR.is_diplomatic(plate):
            return 0
        if minutes <= self.free_minutes:
            return 0
        days, rem = divmod(minutes, 24 * 60)
        return int(days * self.daily_cap + min(self.daily_cap, math.ceil(rem / 60) * self.per_hour))


class GateRule:
    """Decision rule for opening the barrier."""
    def __init__(self, min_frames=3, min_margin=0.5, min_agreement=0.4, min_conf_single=0.85):
        """Defaults chosen on 28 manually labelled video tracks (v3: 11 correct opens, 0 wrong opens,
        17 to the operator); re-tune on footage from the real gate camera."""
        self.min_frames, self.min_margin, self.min_agreement, self.min_conf_single = min_frames, min_margin, min_agreement, min_conf_single

    def confirmed(self, obs):
        """obs: dict(plate, conf, margin, min_margin, n_frames, source='video'|'image').
        For video the WEAKEST character's vote share (min_margin) is used: a mean margin hides a
        position that flips between two characters (e.g. 1116 / 1111)."""
        if not PR.is_valid(obs["plate"]):
            return False, "дүрэмд нийцэхгүй уншилт"
        if obs.get("source") == "video":
            if obs["n_frames"] < self.min_frames:
                return False, f"кадр хангалтгүй ({obs['n_frames']} < {self.min_frames})"
            mm = obs.get("min_margin", obs["margin"]); ag = obs.get("agreement", 1.0)
            if mm < self.min_margin:
                return False, f"тэмдэгтийн санал нэгдэл бага (min {mm:.2f} < {self.min_margin})"
            if ag < self.min_agreement:
                return False, f"кадрын нийцэл бага ({ag:.2f} < {self.min_agreement})"
            return True, f"{obs['n_frames']} кадр, тэмдэгтийн min margin {mm:.2f}, нийцэл {ag:.2f}"
        if obs["conf"] < self.min_conf_single:
            return False, f"итгэл бага ({obs['conf']:.2f} < {self.min_conf_single})"
        return True, f"нэг зураг, итгэл {obs['conf']:.2f}"


def _fmt(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else ""


class ParkingSystem:
    def __init__(self, db_path, tariff=None, rule=None):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.tariff, self.rule = tariff or Tariff(), rule or GateRule()
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, plate TEXT, entry_ts REAL, exit_ts REAL,
            minutes INTEGER, fee INTEGER, entry_conf REAL, exit_conf REAL, entry_img TEXT, exit_img TEXT, status TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, gate TEXT, plate TEXT, decision TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS corrections(id INTEGER PRIMARY KEY, ts REAL, gate TEXT, read_plate TEXT, true_plate TEXT, img TEXT);
        """)
        self.db.commit()

    # ------------------------------------------------------------------ helpers
    def _log(self, ts, gate, plate, decision, detail):
        self.db.execute("INSERT INTO events(ts,gate,plate,decision,detail) VALUES(?,?,?,?,?)", (ts, gate, plate, decision, detail)); self.db.commit()

    def open_sessions(self):
        return self.db.execute("SELECT id, plate, entry_ts, entry_conf, entry_img FROM sessions WHERE status='open' ORDER BY entry_ts").fetchall()

    def match_open(self, plate):
        """Exact match, else unique open session at edit distance <= 1."""
        rows = self.open_sessions()
        exact = [r for r in rows if r[1] == plate]
        if exact:
            return exact[0], "яг таарсан"
        near = [r for r in rows if levenshtein(r[1], plate) <= 1]
        if len(near) == 1:
            return near[0], f"засварлах зай 1-ээр тулгасан ({near[0][1]} ↔ {plate})"
        if len(near) > 1:
            return None, f"олон боломжит сесс ({', '.join(r[1] for r in near)})"
        return None, "нээлттэй сесс олдсонгүй"

    # ------------------------------------------------------------------ gates
    def entry(self, obs, ts=None, img_path=""):
        ts = ts or time.time(); plate = PR.normalize(obs["plate"])
        ok, why = self.rule.confirmed(obs)
        if not ok:
            self._log(ts, "орох", plate, "ОПЕРАТОР", why); return {"open": False, "plate": plate, "msg": f"Оператор шалгана: {why}"}
        if any(r[1] == plate for r in self.open_sessions()):
            self._log(ts, "орох", plate, "ОПЕРАТОР", "дотор нээлттэй сесс аль хэдийн байна")
            return {"open": False, "plate": plate, "msg": "Энэ дугаар дотор бүртгэлтэй байна (давхар орох) — оператор шалгана"}
        self.db.execute("INSERT INTO sessions(plate,entry_ts,entry_conf,entry_img,status) VALUES(?,?,?,?, 'open')",
                        (plate, ts, obs.get("margin", obs.get("conf", 0)), img_path)); self.db.commit()
        self._log(ts, "орох", plate, "НЭЭСЭН", why)
        return {"open": True, "plate": plate, "msg": f"Тавтай морил! {PR.pretty(plate)} ({PR.region_of(plate) or ''}) — {why}"}

    def exit(self, obs, ts=None, img_path=""):
        ts = ts or time.time(); plate = PR.normalize(obs["plate"])
        ok, why = self.rule.confirmed(obs)
        if not ok:
            self._log(ts, "гарах", plate, "ОПЕРАТОР", why); return {"open": False, "plate": plate, "msg": f"Оператор шалгана: {why}"}
        row, how = self.match_open(plate)
        if row is None:
            self._log(ts, "гарах", plate, "ОПЕРАТОР", how); return {"open": False, "plate": plate, "msg": f"Оператор шалгана: {how}"}
        sid, splate, entry_ts = row[0], row[1], row[2]
        minutes = max(0, int(round((ts - entry_ts) / 60))); fee = self.tariff.fee(splate, minutes)
        self.db.execute("UPDATE sessions SET exit_ts=?, minutes=?, fee=?, exit_conf=?, exit_img=?, status='closed', note=? WHERE id=?",
                        (ts, minutes, fee, obs.get("margin", obs.get("conf", 0)), img_path, how, sid)); self.db.commit()
        self._log(ts, "гарах", splate, "НЭЭСЭН", f"{how}; {minutes} мин; төлбөр {fee:,}₮")
        return {"open": True, "plate": splate, "msg": f"Баярлалаа! {PR.pretty(splate)} — {minutes} мин, төлбөр {fee:,}₮ ({how})", "fee": fee, "minutes": minutes}

    def manual(self, gate, true_plate, read_plate="", ts=None, img_path=""):
        """Operator override: logs the correction and performs the gate action with the true plate."""
        ts = ts or time.time(); tp = PR.normalize(true_plate)
        self.db.execute("INSERT INTO corrections(ts,gate,read_plate,true_plate,img) VALUES(?,?,?,?,?)", (ts, gate, read_plate, tp, img_path)); self.db.commit()
        obs = {"plate": tp, "conf": 1.0, "margin": 1.0, "n_frames": 99, "source": "video"}
        return self.entry(obs, ts, img_path) if gate == "орох" else self.exit(obs, ts, img_path)

    # ------------------------------------------------------------------ views
    def table_open(self):
        return [[PR.pretty(r[1]), _fmt(r[2]), PR.region_of(r[1]) or "", f"{r[3]:.2f}"] for r in self.open_sessions()]

    def table_closed(self, limit=50):
        rows = self.db.execute("SELECT plate, entry_ts, exit_ts, minutes, fee, note FROM sessions WHERE status='closed' ORDER BY exit_ts DESC LIMIT ?", (limit,)).fetchall()
        return [[PR.pretty(r[0]), _fmt(r[1]), _fmt(r[2]), r[3], f"{r[4]:,}", r[5] or ""] for r in rows]

    def table_events(self, limit=50):
        rows = self.db.execute("SELECT ts, gate, plate, decision, detail FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [[_fmt(r[0]), r[1], PR.pretty(r[2]), r[3], r[4]] for r in rows]

    def stats(self):
        n_open = self.db.execute("SELECT COUNT(*) FROM sessions WHERE status='open'").fetchone()[0]
        n_closed, revenue = self.db.execute("SELECT COUNT(*), COALESCE(SUM(fee),0) FROM sessions WHERE status='closed'").fetchone()
        n_op = self.db.execute("SELECT COUNT(*) FROM events WHERE decision='ОПЕРАТОР'").fetchone()[0]
        n_ev = self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        return {"open": n_open, "closed": n_closed, "revenue": revenue, "operator": n_op, "events": n_ev}

    def reset(self):
        self.db.executescript("DELETE FROM sessions; DELETE FROM events; DELETE FROM corrections;"); self.db.commit()
