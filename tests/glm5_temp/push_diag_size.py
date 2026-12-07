# Diagnostic only: transfer size of unpushed objects vs previous pushed commits.
import subprocess

ROOT = r"D:/AI2050/Ai2050-OpenOne"
OUT = ROOT + r"/tests/glm5_temp/_push_size_report.txt"


def git(*args, stdin=None):
    p = subprocess.run(["git", "-C", ROOT, *args], input=stdin, capture_output=True)
    return p.returncode, p.stdout, p.stderr


def stats(rng):
    rc, out, err = git("rev-list", "--objects", rng)
    shas = [l.split()[0] for l in out.splitlines() if l.strip()]
    rc2, out2, err2 = git("cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectsize:disk)", stdin=b"\n".join(shas) + b"\n")
    n = raw = disk = 0
    for l in out2.decode("utf-8", "replace").splitlines():
        p = l.split()
        if len(p) >= 3 and p[0] == "blob":
            n += 1; raw += int(p[1]); disk += int(p[2])
    return n, raw, disk, rc, rc2


lines = []
for label, rng in [
    ("UNPUSHED HEAD (origin/main..HEAD)", "origin/main..HEAD"),
    ("prev pushed 489d2ec2a", "489d2ec2a^..489d2ec2a"),
    ("prev pushed af7f6e872", "af7f6e872^..af7f6e872"),
]:
    n, raw, disk, rc, rc2 = stats(rng)
    lines.append(f"{label}: blobs={n} raw={raw/1048576:.1f} MiB packed={disk/1048576:.1f} MiB (rc {rc}/{rc2})")

open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print("written")
