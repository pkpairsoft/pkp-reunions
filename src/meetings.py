"""Réunions Discord (Opérateur Bravo) → transcription Whisper gratuite → compte rendu Claude → page Notion.

Opérateur Bravo dépose chaque enregistrement dans un sous-dossier « reunion-… » du dossier Drive REUNIONS_FOLDER_ID.
Pour chaque dossier pas encore traité : une piste .aac par participant, transcrite séparément
(le pseudo = le nom de la piste), fusionnée dans l'ordre chronologique, résumée par Claude,
puis une page est créée dans la base Notion « Réunions ». Un fichier marqueur « compte-rendu-ok.txt »
est écrit dans le dossier une fois fini (pas de doublon). « python -m src.meetings cleanup » met à la
corbeille (jamais de suppression définitive) les dossiers traités du mois précédent."""
import time, io, os, re, sys, json, subprocess, tempfile, datetime as dt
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
            fields="nextPageToken, files(id,name,mimeType,createdTime,appProperties)", pageSize=200, pageToken=tok).execute()
        out += r["files"]; tok = r.get("nextPageToken")
        if not tok: return out

def reunion_folders(root):
    return [f for f in ls(root, "and mimeType='application/vnd.google-apps.folder'") if f["name"].lower().startswith("reunion")]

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
    old = next((x for x in ls(folder["id"]) if x["name"] == "transcription.txt"), None)
    if old:
        log("transcription déjà faite, réutilisée")
        return start or dt.datetime.fromisoformat(folder["createdTime"].replace("Z", "")), sorted({pseudo(t["name"]) for t in tracks}), drive.download(old["id"]).decode("utf-8")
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
    try:
        media = MediaIoBaseUpload(io.BytesIO(transcript.encode("utf-8")), mimetype="text/plain")
        drive._svc().files().create(body={"name": "transcription.txt", "parents": [folder["id"]]}, media_body=media, fields="id").execute()
        log("transcription sauvegardée dans le dossier Drive")
    except Exception as e:
        log("sauvegarde de la transcription impossible :", repr(e)[:200])
    return start or dt.datetime.fromisoformat(folder["createdTime"].replace("Z", "")), sorted({pseudo(f["name"]) for f in tracks}), transcript

PROMPT = """Voici la transcription automatique (Whisper, donc avec des erreurs possibles) d'une réunion de l'association d'airsoft PKP sur Discord. Les pseudos sont ceux de Discord.
Rédige le compte rendu en français, au format JSON strict :
{"resume": "...", "decisions": ["..."], "actions": [{"qui": "pseudo", "quoi": "...", "quand": "si cité sinon vide"}], "sujets_reportes": ["..."], "doutes": ["..."]}
Règles :
- Ne garde QUE ce qui concerne l'association et son AG : organisation, dates, terrain, matériel, assurance, finances, événements, membres, décisions à prendre. IGNORE totalement les discussions personnelles, la vie privée, les blagues et les hors-sujets.
- Style court et direct, comme les comptes rendus précédents (lignes brèves, faits). Résumé : 3 à 6 lignes maximum.
- N'invente rien.
- "doutes" : UNIQUEMENT si un point important pour l'association est réellement incertain (mal compris, contradictoire, date ou pseudo flou). Sinon laisse la liste VIDE []. Formule chaque doute en une question courte.
Pas de texte hors JSON."""

def summarize(transcript, style=""):
    import anthropic
    c = anthropic.Anthropic(); model = env("CLAUDE_MODEL", "claude-sonnet-5-5")
    def ask(p, txt, n=16000):
        for m in dict.fromkeys([model, env("CLAUDE_MODEL_SECOURS", "claude-opus-5-5")]):
            for essai in (1, 2):
                try:
                    r = c.messages.create(model=m, max_tokens=n, messages=[{"role": "user", "content": p + "\n\n" + txt}])
                except Exception as e:
                    log("API Claude", m, "essai", essai, "erreur :", repr(e)[:300]); continue
                txts = [b.text for b in r.content if getattr(b, "type", "") == "text" and b.text.strip()]
                if txts: return txts[0]
                log("réponse Claude sans texte", m, "essai", essai, "stop_reason =", r.stop_reason, "types =", [getattr(b, "type", "?") for b in r.content])
        raise RuntimeError("Claude n'a renvoyé aucun texte (voir les lignes ci-dessus)")
    if len(transcript) > 200_000:                   # très longue réunion : résumés partiels d'abord
        parts = [transcript[i:i + 100_000] for i in range(0, len(transcript), 100_000)]
        transcript = "\n\n".join(ask("Résume fidèlement cette partie de réunion (décisions, actions avec responsable, sujets) en gardant les pseudos :", p, 12000) for p in parts)
    raw = ask(PROMPT + (("\n\nExemples du style des comptes rendus précédents (à imiter pour la forme, le contenu est différent) :\n" + style) if style else ""), transcript)
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)) if m else {"resume": raw, "decisions": [], "actions": [], "sujets_reportes": [], "doutes": []}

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
    if cr.get("doutes"):
        b += [h("À vérifier (doutes de l'IA)")] + [li(d) for d in cr["doutes"]]
    return b[:100]

def text_of(b):
    t = b.get("type"); v = b.get(t) or {}
    return "".join(x.get("plain_text", "") for x in v.get("rich_text", [])) if isinstance(v, dict) else ""

def schema_of(db):
    schema = requests.get(f"{NOTION}/databases/{db}", headers=nh(), timeout=30).json()
    if "properties" not in schema:
        raise RuntimeError(f"Notion {schema.get('code')}: {schema.get('message')} (la connexion a-t-elle accès à la base ?)")
    return schema

def date_prop(schema):
    return next((n for n, p in schema["properties"].items() if p["type"] == "date" and n.lower().startswith("date")), None)

def is_robot(page):
    t = next((p for p in page["properties"].values() if p["type"] == "title"), {}).get("title", [])
    return "".join(x.get("plain_text", "") for x in t).startswith("Réunion du ")

def query(db, body):
    r = requests.post(f"{NOTION}/databases/{db}/query", headers=nh(), json=body, timeout=30)
    return r.json().get("results", []) if r.status_code < 300 else []

def style_examples(db, schema, start):
    """Texte des 2 derniers comptes rendus rédigés à la main : sert d'exemple de style à Claude."""
    dp = date_prop(schema)
    if not dp: return ""
    pages = [p for p in query(db, {"filter": {"property": dp, "date": {"before": start.date().isoformat()}},
                                    "sorts": [{"property": dp, "direction": "descending"}], "page_size": 8}) if not is_robot(p)]
    out = []
    for p in pages[:2]:
        r = requests.get(f"{NOTION}/blocks/{p['id']}/children?page_size=100", headers=nh(), timeout=30).json()
        txt = "\n".join(t for t in (text_of(b) for b in r.get("results", [])) if t.strip())
        if txt.strip(): out.append(txt[:2000])
    return "\n---\n".join(out)

def _anchor(page_id):
    """Où écrire dans la page du jour : juste après le texte d'attente du modèle sous « Compte rendu (rempli automatiquement… ».
    Renvoie (id du bloc après lequel insérer, id du texte d'attente à supprimer ou None) ; (None, None) si le titre n'est pas trouvé."""
    res = requests.get(f"{NOTION}/blocks/{page_id}/children?page_size=100", headers=nh(), timeout=30).json().get("results", [])
    for i, b in enumerate(res):
        if text_of(b).startswith("Compte rendu"):
            nxt = res[i + 1] if i + 1 < len(res) else None
            if nxt and "apparaîtront ici" in text_of(nxt): return nxt["id"], nxt["id"]
            return b["id"], None
    return None, None

def notion_page(start, people, cr, transcript, schema=None):
    db = env("NOTION_REUNIONS_DB").replace("-", "")
    schema = schema or schema_of(db); dp = date_prop(schema)
    if dp:                                           # page de la réunion déjà créée à la main (modèle) à cette date ?
        for p in query(db, {"filter": {"property": dp, "date": {"equals": start.date().isoformat()}}}):
            if not is_robot(p):
                aid, ph = _anchor(p["id"])
                if aid:  # on complète le compte rendu à sa place dans la page du jour
                    r = requests.patch(f"{NOTION}/blocks/{p['id']}/children", headers=nh(), json={"children": blocks(cr, transcript)[:100], "after": aid}, timeout=60)
                    if r.status_code < 300 and ph: requests.delete(f"{NOTION}/blocks/{ph}", headers=nh(), timeout=30)
                else:  # titre introuvable : ancien comportement, ajout en bas de page
                    kids = [{"object": "block", "type": "divider", "divider": {}},
                            {"object": "block", "type": "heading_1", "heading_1": {"rich_text": [{"type": "text", "text": {"content": "Compte rendu automatique"}}]}}] + blocks(cr, transcript)
                    r = requests.patch(f"{NOTION}/blocks/{p['id']}/children", headers=nh(), json={"children": kids[:100]}, timeout=60)
                if r.status_code >= 300: raise RuntimeError(f"Notion {r.status_code}: {r.text[:300]}")
                return p["url"]
    props = {}
    for name, p in schema["properties"].items():
        if p["type"] == "title": props[name] = {"title": [{"text": {"content": f"Réunion du {start:%d/%m/%Y}"}}]}
        elif p["type"] == "date" and name == dp:
            props[name] = {"date": {"start": start.date().isoformat()}}
        elif p["type"] == "rich_text" and "présent" in name.lower():
            props[name] = {"rich_text": [{"text": {"content": ", ".join(people)}}]}
    body = {"parent": {"database_id": db}, "properties": props, "children": blocks(cr, transcript)}
    r = requests.post(f"{NOTION}/pages", headers=nh(), json=body, timeout=60)
    if r.status_code >= 300: raise RuntimeError(f"Notion {r.status_code}: {r.text[:300]}")
    return r.json()["url"]

def mark_done(folder_id, url):
    pass
    drive._svc().files().update(fileId=folder_id, body={"appProperties": {"crok": "1"}}).execute()

def discord_post(cr, start, url):
    """Envoie le compte rendu dans le canal Discord « compte rendu » (webhook), découpé en messages de 1900 caractères max. Jamais bloquant."""
    hook = env("DISCORD_COMPTE_RENDU_WEBHOOK")
    if not hook:
        log("pas de webhook Discord configuré, envoi ignoré"); return
    try:
        L = [f"Hey les gars, voilà le compte rendu de la réunion du {start.strftime('%d/%m/%Y')} 👇", "", "**Résumé**", str(cr.get("resume", "")).strip()]
        def section(titre, items):
            if items: L.extend(["", f"**{titre}**"] + ["• " + i for i in items if i.strip()])
        section("Décisions", [str(d) for d in cr.get("decisions", [])])
        section("Actions", [f"{a.get('qui', '?')} — {a.get('quoi', '')}" + (f" ({a['quand']})" if a.get("quand") else "") if isinstance(a, dict) else str(a) for a in cr.get("actions", [])])
        section("Sujets à reporter", [str(s) for s in cr.get("sujets_reportes", [])])
        if url: L.extend(["", f"Page complète (avec la transcription) : <{url}>"])
        chunks, cur = [], ""
        for line in "\n".join(L).split("\n"):
            while len(line) > 1900: line, rest = line[:1900], line[1900:]; chunks.append(line); line = rest
            if len(cur) + len(line) + 1 > 1900:
                if cur.strip(): chunks.append(cur)
                cur = ""
            cur += line + "\n"
        if cur.strip(): chunks.append(cur)
        for c in chunks:
            r = requests.post(hook, json={"content": c.strip(), "allowed_mentions": {"parse": []}}, timeout=30)
            if r.status_code >= 300: log("Discord erreur", r.status_code); break
            time.sleep(1)
        log("compte rendu envoyé sur Discord en", len(chunks), "message(s)")
    except Exception as e:
        log("Discord : échec (sans conséquence pour Notion)", repr(e)[:200])

def discord_depuis_notion(d):
    """Test / rattrapage : renvoie sur Discord le compte rendu déjà écrit dans Notion pour la réunion du jour d (AAAA-MM-JJ), sans rien retraiter."""
    db = env("NOTION_REUNIONS_DB").replace("-", ""); schema = schema_of(db); dp = date_prop(schema)
    for p in query(db, {"filter": {"property": dp, "date": {"equals": d}}}):
        if is_robot(p): continue
        kids, cur = [], None
        while True:
            u = f"{NOTION}/blocks/{p['id']}/children?page_size=100" + (f"&start_cursor={cur}" if cur else "")
            r = requests.get(u, headers=nh(), timeout=30).json(); kids += r.get("results", [])
            cur = r.get("next_cursor")
            if not r.get("has_more"): break
        cr, sec = {"resume": "", "decisions": [], "actions": [], "sujets_reportes": []}, None
        cles = {"Résumé": "resume", "Décisions": "decisions", "Actions": "actions", "Sujets à reporter": "sujets_reportes"}
        for b in kids:
            typ = b.get("type"); x = text_of(b).strip()
            if typ == "heading_2": sec = cles.get(x); continue
            if typ == "toggle": sec = None; continue
            if not x or not sec: continue
            if sec == "resume": cr["resume"] += x + "\n"
            elif typ == "bulleted_list_item": cr[sec].append(x)
        if cr["resume"].strip():
            discord_post(cr, dt.datetime.fromisoformat(d), p.get("url")); return
    log("aucune page avec compte rendu pour", d)

def run(force=False):
    root = env("REUNIONS_FOLDER_ID"); done = 0
    db = env("NOTION_REUNIONS_DB").replace("-", ""); schema = schema_of(db)   # échoue vite si Notion est inaccessible
    for f in reunion_folders(root):
        if f.get("appProperties", {}).get("crok") and not force: continue
        log("traitement", f["name"])
        res = process(f)
        if not res: continue
        start, people, transcript = res
        cr = summarize(transcript, style_examples(db, schema, start))
        url = notion_page(start, people, cr, transcript, schema)
        discord_post(cr, start, url)
        mark_done(f["id"], url); done += 1; log("OK", url)
    log(done, "réunion(s) traitée(s)")

def cleanup():
    """Corbeille (récupérable 30 jours) des dossiers DÉJÀ traités datant d'un mois précédent."""
    root = env("REUNIONS_FOLDER_ID"); first = dt.date.today().replace(day=1)
    for f in reunion_folders(root):
        d = dt.datetime.fromisoformat(f["createdTime"].replace("Z", "")).date()
        if d < first and f.get("appProperties", {}).get("crok"):
            drive._svc().files().update(fileId=f["id"], body={"trashed": True}).execute(); log("corbeille", f["name"])

if __name__ == "__main__":
    a = (sys.argv[1] if len(sys.argv) > 1 else "run").split()
    if a[0] == "discord": discord_depuis_notion(a[1])
    else: {"run": run, "force": lambda: run(True), "cleanup": cleanup}[a[0]]()
