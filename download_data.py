"""Downloads the two public reader studies and checks that they are the versions used in the paper."""
import hashlib, os, shutil, urllib.request

FILES = {
    # Collab-CXR, Open Science Framework, project z7apq, CC BY 4.0
    "data/collab_cxr.txt.gz": ("https://osf.io/download/g9rxd/",
                               "dc510cb01da6d1eaf00f12d73d987867a6985381b5abe0446eeda4ed3e52f0a9"),
    # HAIID, github.com/kailas-v/human-ai-interactions, MIT licence, fixed commit
    "data/haiid.csv": ("https://raw.githubusercontent.com/kailas-v/human-ai-interactions/960950c710d1fe68b4da452175ef0cf3f5d920fd/haiid_dataset.csv",
                       "be9223b6bf34f996cdace9b1c0d43876df0e480bcb9322e6a7f774de0f2f0eed"),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    for path, (url, want) in FILES.items():
        if not (os.path.exists(path) and sha256(path) == want):
            print("downloading", path, flush=True)
            with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            if sha256(path + ".part") != want:
                raise SystemExit(f"{path}: the file differs from the version used in the paper")
            os.replace(path + ".part", path)
        print(path, "ok")
