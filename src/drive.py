import io, json, os
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]
_SVC = []

def _svc():
    if not _SVC:
        info = json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"])
        _SVC.append(build("drive", "v3", credentials=Credentials.from_service_account_info(info, scopes=SCOPES), cache_discovery=False))
    return _SVC[0]

def download(file_id) -> bytes:
    buf = io.BytesIO()
    dl = MediaIoBaseDownload(buf, _svc().files().get_media(fileId=file_id))
    done = False
    while not done:
        _, done = dl.next_chunk()
    return buf.getvalue()
