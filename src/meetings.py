"""Réunions Discord (Craig) → transcription Whisper gratuite → compte rendu Claude → page Notion.

Craig dépose chaque enregistrement dans un sous-dossier « craig-… » du dossier Drive CRAIG_FOLDER_ID.
Pour chaque dossier pas encore traité : une piste .aac par participant, transcrite séparément
(le pseudo = le nom de la piste), fusionnée dans l'ordre chronologique, résumée par Claude,
puis une page est créée dans la base Notion « Réunions ». Un fichier marqueur « compte-rendu-ok.txt »
est écrit dans le dossier une fois fini (pas de doublon). « python -m src.meetings cleanup » met à la
corbeille (jamais de suppression définitive) les dossiers traités du mois précédent."""
import io, os, re, sys, json, subprocess, tempfile, datetime as dt
import requests
import numpy as np
from googleapiclient.http import MediaIoBaseUpload
from . import drive

MARK = "compte-rendu-ok.txt"
NOTION = "https://api.notion.com/v1"

def env(k, d=""): return os.environ.get(k, d)
def log(*a): print("[meetings]", *a, flush=True)

def ls(parent, extra=""):
    out, tok = [], None
    while True:
        r = drive._svc().files().list(q=f"'{parent}' in parents and trashed=false {extra}",
            fields="nextPageToken, files(id,name,mimeType,createdTime)", pageSize=200, pageToken=tok).execute()
        out += r["files"]; tok = r.get("nextPageToken")
        if not tok: return out

def craig_folders(root):
    return [f for f in ls(root, "and mimeType='application/vnd.google-apps.folder'") if f["name"].lower().startswith("craig")]

def parse_info(txt):
    m = re.search(r"Start time:\s*(.+)", txt)
    start = None
    if m:
        for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%a %b %d %Y %H:%M:%S"):
            try: start = dt.datetime.strptime(m.group(1).strip().split(" GMT")[0], fmt); break
            except ValueError: pass
    return start

def pseudo(fname):
    s = re.sub(r"\.(aac|flac|ogg|wav)$", "", fname, flags=re.I)
    s = re.sub(r"^\d+[-_]", "", s)
    return re.sub(r"_\d{3,}$", "", s).strip("_- ") or s

_MODEL = []
def transcribe(path):
    from faster_whisper import WhisperModel
    if not _MODEL: _MODEL.append(WhisperModel(env("WHISPER_MODEL", "small"), device="cpu", compute_type="int8"))
    segs, _ = _MODEL[0].transcribe(path, language="fr", vad_filter=True, beam_size=1,
                                   vad_parameters={"min_silence_duration_ms": 700}, condition_on_previous_text=False)
    return [(s.start, s.text.strip()) for s in segs if s.text.strip()]

def process(folder):
    tmp = tempfile.mkdtemp(); lines, start, tracks = [], None, []
    for f in ls(folder["id"]):
        data_name = f["name"]
        if data_name.lower() == "info.txt":
            start = parse_info(drive.download(f["id"]).decode("utf-8", "ignore"))
        elif data_name.lower().endswith((".aac", ".flac", ".ogg")):
            tracks.append(f)
    if not tracks: log("aucune piste dans", folder["name"]); return None
    for f in tracks:
        p = os.path.join(tmp, f["id"] + ".aac")
        open(p, "wb").write(drive.download(f["id"]))
        w = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], check=True, capture_output=True).stdout, dtype=np.float32)   # audio décodé ici (évite le bug faster-whisper/av)
        pass
        who = pseudo(f["name"]); log("transcription", who)
        lines += [(t, who, txt) for t, txt in transcribe(w)]
        os.remove(p)
    lines.sort(key=lambda x: x[0])
    merged = []
    for t, who, txt in lines:                       # regroupe les phrases consécutives d'une même personne
        if merged and merged[-1][1] == who and t - merged[-1][3] < 8:
            merged[-1][2] += " " + txt; merged[-1][3] = t
        else: merged.append([t, who, txt, t])
    transcript = "\n".join(f"[{int(t//3600)}:{int(t%3600//60):02d}] {w}: {x}" for t, w, x, _ in merged)
    return start or dt.datetime.fromisoformat(folder["createdTime"].replace("Z", "")), sorted({pseudo(f["name"]) for f in tracks}), transcript

PROMPT = """Voici la transcription automatique (Whisper, donc avec des erreurs possibles) d'une réunion de l'association d'airsoft PKP sur Discord.
Rédige le compte rendu en français, concis, au format JSON strict :
{"resume": "5 à 8 lignes", "decisions": ["..."], "actions": [{"qui": "pseudo", "quoi": "...", "quand": "si cité sinon vide"}], "sujets_reportes": ["points abordés sans conclusion"]}
N'invente rien : si un point est incertain, écris-le comme tel. Pas de texte hors JSON."""

def summarize(transcript):
    import anthropic
    c = anthropic.Anthropic(); model = env("CLAUDE_MODEL", "claude-sonnet-5-5")
    def ask(p, txt, n=4000):
        r = c.messages.create(model=model, max_tokens=n, messages=[{"role": "user", "content": p + "\n\n" + txt}])
        return next(b.text for b in r.content if getattr(b, "type", "") == "text")
    if len(transcript) > 200_000:                   # très longue réunion : résumés partiels d'abord
        parts = [transcript[i:i + 100_000] for i in range(0, len(transcript), 100_000)]
        transcript = "\n\n".join(ask("Résume fidèlement cette partie de réunion (décisions, actions avec responsable, sujets) en gardant les pseudos :", p, 3000) for p in parts)
    raw = ask(PROMPT, transcript)
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)) if m else {"resume": raw, "decisions": [], "actions": [], "sujets_reportes": []}

def nh(): return {"Authorization": "Bearer " + env("NOTION_TOKEN"), "Notion-Version": "2022-06-28", "Content-Type": "application/json"}

def blocks(cr, transcript):
    def para(t): return {"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": t[:1900]}}]}}
    def h(t): return {"object": "block", "type": "heading_2", "heading_2": {"rich_text": [{"type": "text", "text": {"content": t}}]}}
    def li(t): return {"object": "block", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": [{"type": "text", "text": {"content": t[:1900]}}]}}
    b = [h("Résumé"), para(cr.get("resume", ""))]
    b += [h("Décisions")] + [li(d) for d in cr.get("decisions", [])]
    b += [h("Actions")] + [li(f"{a.get('qui','?')} — {a.get('quoi','')} {('('+a['quand']+')') if a.get('quand') else ''}") for a in cr.get("actions", [])]
    b += [h("Sujets à reporter")] + [li(s) for s in cr.get("sujets_reportes", [])]
    b += [{"object": "block", "type": "toggle", "toggle": {"rich_text": [{"type": "text", "text": {"content": "Transcription complète"}}],
           "children": [para(transcript[i:i + 1900]) for i in range(0, min(len(transcript), 90_000), 1900)][:95]}}]
    return b[:100]

def notion_page(start, people, cr, transcript):
    db = env("NOTION_REUNIONS_DB").replace("-", "")
    schema = requests.get(f"{NOTION}/databases/{db}", headers=nh(), timeout=30).json()
    props = {}
    for name, p in schema["properties"].items():
        if p["type"] == "title": props[name] = {"title": [{"text": {"content": f"Réunion du {start:%d/%m/%Y}"}}]}
        elif p["type"] == "date" and "date" not in "".join(props).lower() and name.lower().startswith("date"):
            props[name] = {"date": {"start": start.date().isoformat()}}
        elif p["type"] == "rich_text" and "présent" in name.lower():
            props[name] = {"rich_text": [{"text": {"content": ", ".join(people)}}]}
    body = {"parent": {"database_id": db}, "properties": props, "children": blocks(cr, transcript)}
    r = requests.post(f"{NOTION}/pages", headers=nh(), json=body, timeout=60)
    if r.status_code >= 300: raise RuntimeError(f"Notion {r.status_code}: {r.text[:300]}")
    return r.json()["url"]

def mark_done(folder_id, url):
    media = MediaIoBaseUpload(io.BytesIO(url.encode()), mimetype="text/plain")
    drive._svc().files().create(body={"name": MARK, "parents": [folder_id]}, media_body=media).execute()

def run():
    root = env("CRAIG_FOLDER_ID"); done = 0
    for f in craig_folders(root):
        if any(x["name"] == MARK for x in ls(f["id"])): continue
        log("traitement", f["name"])
        res = process(f)
        if not res: continue
        start, people, transcript = res
        url = notion_page(start, people, summarize(transcript), transcript)
        mark_done(f["id"], url); done += 1; log("OK", url)
    log(done, "réunion(s) traitée(s)")

def cleanup():
    """Corbeille (récupérable 30 jours) des dossiers DÉJÀ traités datant d'un mois précédent."""
    root = env("CRAIG_FOLDER_ID"); first = dt.date.today().replace(day=1)
    for f in craig_folders(root):
        d = dt.datetime.fromisoformat(f["createdTime"].replace("Z", "")).date()
        if d < first and any(x["name"] == MARK for x in ls(f["id"])):
            drive._svc().files().update(fileId=f["id"], body={"trashed": True}).execute(); log("corbeille", f["name"])

if __name__ == "__main__":
    {"run": run, "cleanup": cleanup}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
