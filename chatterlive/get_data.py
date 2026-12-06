"""Downloads the public third-party data used by the interaction notebooks into data/ (which is not in git).

    python get_data.py --dry-run                 # list what would be downloaded and check that the URLs answer
    python get_data.py --what annotations        # AMI manual annotations (small)
    python get_data.py --what librispeech        # LibriSpeech dev-clean + test-clean (about 1 GB)
    python get_data.py --what ami                # AMI headset audio of the 35 selected meetings (about 6 GB)
    python get_data.py --what all

SALSA (floor positions and conversation groups) has to be downloaded by hand from http://tev.fbk.eu/salsa: put
SALSA_Annotation_cpp.tgz and SALSA_Annotation_ps.tgz (and optionally the two Badge archives) into data/salsa/archives/ and
extract them into data/salsa/annotation/ (see 01_synthesize_dataset.ipynb for the paths it reads).
Licences: AMI CC BY 4.0, LibriSpeech CC BY 4.0, SALSA CC BY-NC-SA 3.0.
"""
import argparse, json, pathlib, shutil, tarfile, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
AMI = "https://groups.inf.ed.ac.uk/ami"
ANNOT = f"{AMI}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
LIBRI = ["https://www.openslr.org/resources/12/dev-clean.tar.gz", "https://www.openslr.org/resources/12/test-clean.tar.gz"]


def fetch(url, dest, dry):
    dest = pathlib.Path(dest)
    if dry:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            print(f"{r.status} {int(r.headers.get('Content-Length', 0)) / 1e6:8.1f} MB  {url}")
        return
    if dest.exists():
        print("have", dest); return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print("get ", url)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["annotations", "librispeech", "ami", "all"])
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data = pathlib.Path(a.data)
    if a.what in ("annotations", "all"):
        fetch(ANNOT, data / "ami" / "ami_public_manual_1.6.2.zip", a.dry_run)
        z = data / "ami" / "ami_public_manual_1.6.2.zip"
        if not a.dry_run and not (data / "ami" / "manual").exists():
            shutil.unpack_archive(z, data / "ami" / "manual")
    if a.what in ("librispeech", "all"):
        for u in LIBRI:
            fetch(u, data / "librispeech" / u.rsplit("/", 1)[1], a.dry_run)
            if not a.dry_run:
                split = u.rsplit("/", 1)[1].replace(".tar.gz", "")
                if not (data / "librispeech" / "LibriSpeech" / split).exists():
                    with tarfile.open(data / "librispeech" / u.rsplit("/", 1)[1]) as t:
                        t.extractall(data / "librispeech")
    if a.what in ("ami", "all"):
        sel = json.load(open(HERE / "ami_selected_meetings.json"))
        (data / "ami").mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "ami_selected_meetings.json", data / "ami" / "selected_meetings.json")
        for m, info in sorted(sel.items()):
            for ch in sorted(set(info["channels"].values())):
                fetch(f"{AMI}/AMICorpusMirror/amicorpus/{m}/audio/{m}.Headset-{ch}.wav", data / "ami" / "audio" / f"{m}.Headset-{ch}.wav", a.dry_run)
    print("done. Next: run 00_ami_voice_check.ipynb and 01_synthesize_dataset.ipynb (they build the voice pool and the clips).")


if __name__ == "__main__":
    main()
