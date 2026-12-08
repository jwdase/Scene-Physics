import io, sys, zipfile, requests
URL = "https://zenodo.org/api/records/13952210/files/MentalPong.zip/content"
class RangeFile(io.RawIOBase):
    def __init__(s, url):
        s.url = requests.head(url, allow_redirects=True).url
        s.size = int(requests.head(s.url).headers['Content-Length']); s.pos = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w==0 else s.pos+o if w==1 else s.size+o; return s.pos
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        if n == 0: return b''
        r = requests.get(s.url, headers={'Range': f'bytes={s.pos}-{s.pos+n-1}'}); r.raise_for_status()
        s.pos += len(r.content); return r.content
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
z = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=64<<20))
if len(sys.argv) == 1:
    for i in z.infolist(): print(f"{i.file_size/1e6:9.1f} MB  {i.filename}")
else:
    for name in sys.argv[2:]:
        z.extract(name, sys.argv[1]); print("extracted", name)
